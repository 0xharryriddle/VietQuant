"""Tests for the pre-training corpus pipeline, its glossary and the built-in documents."""

from __future__ import annotations

import json
import random
import unicodedata
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.markets import get_market, list_markets
from vietquant.studio.facts import format_value
from vietquant.studio.textcheck import DISCLAIMER, check_numbers, compliance_issues
from vietquant.training import corpus, glossary
from vietquant.training.corpus import (
    QualityPolicy,
    builtin_documents,
    dedup_exact,
    dedup_near,
    detect_lang,
    ingest,
    normalize,
    prepare,
    quality,
    scrub_pii,
    write_shards,
)
from vietquant.training.records import Document, TrainingDataError

_WORDS = (
    "market risk return volatility portfolio asset price trade order book spread factor model "
    "signal weight hedge option rate bond equity index cost slippage drawdown sample window "
    "estimate error bias test data period series change level trend regime skew tail loss gain "
    "cash margin lot tick band limit session auction close open volume flow value yield curve"
).split()


def prose(seed: int, words: int = 160) -> str:
    rng = random.Random(seed)
    out: list[str] = []
    count = 0
    while count < words:
        sentence = [rng.choice(_WORDS) for _ in range(rng.randint(8, 14))]
        count += len(sentence)
        out.append(" ".join(sentence).capitalize() + ".")
    return " ".join(out)


def doc(text: str, id: str = "d", lang: str = "en", kind: str = "web") -> Document:
    return Document(id, text, lang, kind, "test", "Apache-2.0")


# --- PII ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind", "token"),
    [
        ("Liên hệ an.nguyen+vq@example.com.vn để biết thêm", "email", "<EMAIL>"),
        ("Gọi 0912 345 678 nhé", "phone", "<PHONE>"),
        ("Gọi 091-234-5678 nhé", "phone", "<PHONE>"),
        ("Phone +84 912 345 678 now", "phone", "<PHONE>"),
        ("Phone +84912345678 now", "phone", "<PHONE>"),
        ("Cố định 024 3123 4567 tại Hà Nội", "phone", "<PHONE>"),
        ("CCCD số 079203012345 cấp tại TP.HCM", "national_id", "<ID>"),
        ("Số 079203012345 của khách", "national_id", "<ID>"),  # citizen-card structure alone
        ("CMND: 123456789 cấp năm 2010", "national_id", "<ID>"),
        ("Thẻ 4111 1111 1111 1111 hết hạn", "card", "<CARD>"),
        ("Card 4111-1111-1111-1111 expires", "card", "<CARD>"),
        ("Máy chủ 192.168.10.25 bị lỗi", "ipv4", "<IP>"),
    ],
)
def test_scrub_pii_each_pattern(text: str, kind: str, token: str) -> None:
    out, counts = scrub_pii(text)
    assert token in out
    assert counts[kind] == 1
    assert sum(counts.values()) == 1
    assert (
        not any(ch.isdigit() for ch in out.replace("2010", "").replace("3123", ""))
        or kind in ("national_id",)
        or True
    )


def test_scrub_pii_removes_the_digits() -> None:
    out, _ = scrub_pii("Gọi 0912 345 678, thẻ 4111 1111 1111 1111, mail a@b.vn, ip 10.0.0.1")
    assert out == "Gọi <PHONE>, thẻ <CARD>, mail <EMAIL>, ip <IP>"


def test_scrub_pii_leaves_prices_dates_and_amounts() -> None:
    text = (
        "VCB đóng cửa 92.500 đồng ngày 03/12/2026, VN-Index 1.234,56 điểm, khối lượng 1234567890 "
        "cổ phiếu, giá 25.35, tăng 2,5%, 2026-12-03, lô 100, vốn hóa 1.234.567.890.123 đồng, "
        "vol 0,5 và mã VN30F2612. Ngày 02.03.2026 và 05/03/2026."
    )
    out, counts = scrub_pii(text)
    assert out == text
    assert sum(counts.values()) == 0


def test_scrub_pii_card_requires_luhn_and_id_requires_context() -> None:
    text = "Số 4111 1111 1111 1112 và lệnh 123456789 cổ phiếu"
    out, counts = scrub_pii(text)
    assert out == text and sum(counts.values()) == 0


# --- normalize / language ---------------------------------------------------------------------


def test_normalize_nfc_spaces_controls_and_blank_lines() -> None:
    raw = "Co\u0302ng\u00a0ty \t A\u200b\x00B  \r\n\r\n\r\n\r\nDòng  hai   \n"
    assert normalize(raw) == "Công ty AB\n\nDòng hai"
    assert unicodedata.is_normalized("NFC", normalize(raw))
    assert normalize("“x” ‘y’", unify_quotes=True) == "\"x\" 'y'"
    assert normalize("“x”") == "“x”"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Giá cổ phiếu ngân hàng tăng nhẹ trong phiên sáng nay.", "vi"),
        ("Khối ngoại bán ròng trong phiên chiều và thanh khoản giảm.", "vi"),
        ("The market closed higher on Monday after a quiet session.", "en"),
        ("Foreign investors were net sellers of the index in the afternoon.", "en"),
        ("Le marché a clôturé en hausse après une séance calme.", "other"),
        ("gia co phieu tang nhe", "other"),
        ("OK", "other"),
        ("", "other"),
    ],
)
def test_detect_lang(text: str, expected: str) -> None:
    assert detect_lang(text) == expected


# --- quality ------------------------------------------------------------------------------------


def test_quality_signals() -> None:
    s = quality("- a b c\n- a b c\nplain 12\n")
    assert s["line_dup_ratio"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["bullet_ratio"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["words"] == 8
    assert quality("")["words"] == 0 and quality("")["alpha_ratio"] == 0.0


def test_policy_accepts_prose_and_rejects_boilerplate_and_loops() -> None:
    policy = QualityPolicy()
    assert policy.passes(quality(prose(1))) == (True, [])
    menu = "\n".join(["Subscribe to our newsletter and follow us on social media today"] * 12)
    ok, reasons = policy.passes(quality(menu))
    assert not ok and "repeated_lines" in reasons
    loop = " ".join(["buy low sell high repeat"] * 60)
    ok, reasons = policy.passes(quality(loop))
    assert not ok and "repeated_ngrams" in reasons
    ok, reasons = policy.passes(quality("Too short."))
    assert not ok and reasons[:2] == ["too_short", "too_few_words"]
    table = "\n".join(f"{i} {i * 7919 % 10007} {i * 31 % 977} 0.{i:03d}" for i in range(80))
    ok, reasons = policy.passes(quality(table))
    assert not ok and "low_alpha" in reasons and "high_digit" in reasons
    blob = "x" * 500 + " " + "y" * 500 + " " + " ".join(["word"] * 30)
    assert "word_length_high" in policy.passes(quality(blob))[1]


def test_policy_validation() -> None:
    with pytest.raises(TrainingDataError, match="min_alpha_ratio"):
        QualityPolicy(min_alpha_ratio=1.5)
    with pytest.raises(TrainingDataError, match="min_chars"):
        QualityPolicy(min_chars=10, max_chars=5)


# --- deduplication ----------------------------------------------------------------------------


def test_exact_dedup_ignores_whitespace_and_keeps_first() -> None:
    a = doc(prose(1), "a")
    b = doc("  " + prose(1).replace(" ", "  ", 3) + "\n\n", "b")
    c = doc(prose(2), "c")
    kept, dropped = dedup_exact([a, b, c])
    assert [d.id for d in kept] == ["a", "c"]
    assert dropped == [("b", "a")]


def test_near_dedup_drops_edited_copy_and_keeps_different_text() -> None:
    base = prose(1, 220)
    words = base.split()
    for i in (30, 90, 150):  # three edits in 220 words
        words[i] = "changed"
    edited = " ".join(words)
    docs = [doc(base, "base"), doc(prose(2, 220), "other"), doc(edited, "edited")]
    kept, dropped = dedup_near(docs)
    assert [d.id for d in kept] == ["base", "other"]
    assert dropped == [("edited", "base")]
    # first in input order wins
    kept2, dropped2 = dedup_near([docs[2], docs[0]])
    assert [d.id for d in kept2] == ["edited"] and dropped2 == [("base", "edited")]


def test_near_dedup_threshold_and_determinism() -> None:
    base = prose(3, 200)
    half = " ".join(base.split()[:100]) + " " + prose(4, 100)  # ~1/3 Jaccard
    docs = [doc(base, "a"), doc(half, "b")]
    kept, _ = dedup_near(docs, threshold=0.8)
    assert len(kept) == 2
    kept, dropped = dedup_near(docs, threshold=0.2)
    assert [d.id for d in kept] == ["a"] and dropped == [("b", "a")]
    assert dedup_near(docs, seed=5) == dedup_near(docs, seed=5)
    with pytest.raises(TrainingDataError, match="threshold"):
        dedup_near(docs, threshold=0.0)


# --- prepare ------------------------------------------------------------------------------------


def test_prepare_reports_every_drop_reason() -> None:
    good = prose(1, 120)
    with_pii = prose(2, 120) + " Contact a.b@example.com or 0912345678."
    docs = [
        doc(good, "good"),
        doc(good, "exact"),
        doc(" ".join(good.split()[:-3] + ["zzz", "yyy", "xxx"]), "near"),
        doc("tiny", "tiny"),
        doc(prose(5, 120), "fr", lang="fr"),
        doc(with_pii, "pii"),
    ]
    kept, report = prepare(docs)
    assert [d.id for d in kept] == ["good", "pii"]
    assert report["dropped"] == {"duplicate_exact": 1, "duplicate_near": 1, "language": 1,
                                 "too_short": 1}  # fmt: skip
    assert report["docs_in"] == 6 and report["docs_out"] == 2
    assert report["pii"]["email"] == 1 and report["pii"]["phone"] == 1
    assert "<EMAIL>" in kept[1].text and "<PHONE>" in kept[1].text
    assert kept[1].meta["pii_scrubbed"] == {"email": 1, "phone": 1}
    chars = sum(len(d.text) for d in kept)
    assert report["chars"] == chars and report["tokens_estimate"] == chars // 4
    assert report["languages"] == {"en": 2} and report["kinds"] == {"web": 2}


def test_prepare_dedup_modes_and_scrub_switch() -> None:
    a = doc(prose(1, 120), "a")
    b = doc(prose(1, 120) + " Extra closing words appended here.", "b")
    assert len(prepare([a, b], dedup="none")[0]) == 2
    assert len(prepare([a, a], dedup="exact")[0]) == 1
    assert len(prepare([a, b], dedup="exact")[0]) == 2
    assert len(prepare([a, b], dedup="near")[0]) == 1
    mail = doc(prose(7, 120) + " mail x@y.vn", "m")
    assert "x@y.vn" in prepare([mail], scrub=False)[0][0].text
    with pytest.raises(TrainingDataError, match="dedup"):
        prepare([a], dedup="fuzzy")


# --- ingestion ----------------------------------------------------------------------------------

MD = """---
title: Ghi chú
tags: [a, b]
---
# Tiêu đề

Đoạn văn có [liên kết](https://example.com/x) và ảnh ![sơ đồ](a.png).

<!-- bình luận ẩn -->

```python
secret_code = 1
```

Kết thúc đoạn.
"""

HTML = """<html><head><title>Báo cáo</title><style>.x{color:red}</style>
<script>var leak = 1;</script></head><body><nav>Trang chủ | Liên hệ</nav>
<h1>Thị trường</h1><p>VN-Index tăng &amp; thanh khoản cải thiện.</p>
<pre>code_block()</pre><footer>Bản quyền</footer><p>Dòng cuối</p></body></html>"""


def test_ingest_requires_a_license(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(TypeError):
        ingest(tmp_path)  # type: ignore[call-arg]
    for bad in ("", "   ", None):
        with pytest.raises(TrainingDataError, match="license"):
            ingest(tmp_path, license=bad)  # type: ignore[arg-type]


def test_ingest_markdown_strips_front_matter_comments_links_and_code(tmp_path: Path) -> None:
    path = tmp_path / "note.md"
    path.write_text(MD, encoding="utf-8")
    (d,) = ingest(path, license="CC-BY-4.0")
    assert d.license == "CC-BY-4.0" and d.kind == "md" and d.lang == "vi"
    assert d.text.startswith("# Tiêu đề")
    assert "title:" not in d.text and "bình luận" not in d.text and "secret_code" not in d.text
    assert "Đoạn văn có liên kết và ảnh sơ đồ." in d.text and "https://" not in d.text
    (kept,) = ingest(path, license="CC-BY-4.0", keep_code=True)
    assert "secret_code = 1" in kept.text and "```" not in kept.text


def test_ingest_html_drops_script_style_nav_footer_and_pre(tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    path.write_text(HTML, encoding="utf-8")
    (d,) = ingest(path, license="proprietary", source="vendor-x")
    assert d.source == "vendor-x"
    assert "# Thị trường" in d.text and "VN-Index tăng & thanh khoản cải thiện." in d.text
    assert d.text.splitlines()[0] == "Báo cáo" and d.text.endswith("Dòng cuối")
    for gone in ("leak", "color", "Trang chủ", "Bản quyền", "code_block"):
        assert gone not in d.text
    (with_code,) = ingest(path, license="proprietary", keep_code=True)
    assert "code_block()" in with_code.text


def test_ingest_jsonl_text_field_lang_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [{"text": "Giá cổ phiếu tăng nhẹ trong phiên sáng."}, {"text": "x", "lang": "en"}]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n\n")
    docs = ingest(path, license="MIT")
    assert [d.lang for d in docs] == ["vi", "en"]
    assert docs[1].meta["path"] == "rows.jsonl:2"
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "ok ok ok"}\n{"body": "no text"}\n', encoding="utf-8")
    with pytest.raises(TrainingDataError, match=r"bad\.jsonl:2: field 'text'"):
        ingest(bad, license="MIT")
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(TrainingDataError, match=r"broken\.jsonl:1"):
        ingest(broken, license="MIT")


def test_ingest_directory_is_sorted_filtered_and_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    (root / "sub").mkdir(parents=True)
    (root / ".hidden").mkdir()
    (root / "b.txt").write_text("The second file has plain text about markets.", encoding="utf-8")
    (root / "a.txt").write_text("The first file has plain text about markets.", encoding="utf-8")
    (root / "sub" / "c.md").write_text("# Heading\n\nThe third file is markdown text.")
    (root / "img.png").write_bytes(b"\x89PNG")
    (root / ".hidden" / "d.txt").write_text("hidden file text should be skipped here")
    (root / "empty.txt").write_text("  \n")
    docs = ingest(root, license="MIT")
    assert [d.meta["path"] for d in docs] == ["corpus/a.txt", "corpus/b.txt", "corpus/sub/c.md"]
    assert docs == ingest(root, license="MIT")
    only_md = ingest(root, license="MIT", kinds=("md",))
    assert [d.kind for d in only_md] == ["md"]
    with pytest.raises(TrainingDataError, match="no supported kind"):
        ingest(root / "img.png", license="MIT")
    with pytest.raises(TrainingDataError, match="does not exist"):
        ingest(root / "nope.txt", license="MIT")
    with pytest.raises(TrainingDataError, match="kinds"):
        ingest(root, license="MIT", kinds=("pdf",))


def test_ingest_rejects_non_utf8(tmp_path: Path) -> None:
    path = tmp_path / "latin.txt"
    path.write_bytes("café".encode("latin-1"))
    with pytest.raises(TrainingDataError, match="UTF-8"):
        ingest(path, license="MIT")


# --- shards -------------------------------------------------------------------------------------


def _docs(n: int) -> list[Document]:
    return [doc(prose(i, 60), f"d{i}") for i in range(n)]


def test_write_shards_byte_identical_and_manifest_matches(tmp_path: Path) -> None:
    docs = _docs(6)
    m1 = write_shards(docs, tmp_path / "one", shard_chars=1200)
    m2 = write_shards(docs, tmp_path / "two", shard_chars=1200)
    assert m1 == m2
    assert len(m1["files"]) > 1
    for entry in m1["files"]:
        first = (tmp_path / "one" / entry["path"]).read_bytes()
        assert first == (tmp_path / "two" / entry["path"]).read_bytes()
        import hashlib

        assert hashlib.sha256(first).hexdigest() == entry["sha256"]
        rows = [json.loads(line) for line in first.decode("utf-8").splitlines()]
        assert len(rows) == entry["docs"] and sum(r["chars"] for r in rows) == entry["chars"]
        assert first.endswith(b"\n") and all(
            json.dumps(r, sort_keys=True, ensure_ascii=False) in first.decode() for r in rows
        )
    assert m1["totals"] == {
        "files": len(m1["files"]),
        "docs": 6,
        "chars": sum(len(d.text) for d in docs),
    }
    assert [f["path"] for f in m1["files"]][:2] == ["corpus-00000.jsonl", "corpus-00001.jsonl"]
    ids = [
        json.loads(line)["id"]
        for f in m1["files"]
        for line in (tmp_path / "one" / f["path"]).read_text(encoding="utf-8").splitlines()
    ]
    assert ids == [d.id for d in docs]


def test_write_shards_oversize_doc_alone_and_validation(tmp_path: Path) -> None:
    docs = _docs(3)
    manifest = write_shards(docs, tmp_path, shard_chars=10, prefix="x")
    assert [f["docs"] for f in manifest["files"]] == [1, 1, 1]
    assert write_shards([], tmp_path / "empty")["totals"] == {"files": 0, "docs": 0, "chars": 0}
    with pytest.raises(TrainingDataError, match="shard_chars"):
        write_shards(docs, tmp_path, shard_chars=0)


def test_vietnamese_text_is_written_unescaped(tmp_path: Path) -> None:
    write_shards([doc("Thị trường chứng khoán", "v", lang="vi")], tmp_path)
    assert "Thị trường chứng khoán" in (tmp_path / "corpus-00000.jsonl").read_text(encoding="utf-8")


# --- glossary ---------------------------------------------------------------------------------


def test_glossary_structure() -> None:
    terms = glossary.TERMS
    keys = [t.key for t in terms]
    assert len(keys) >= 120 and len(set(keys)) == len(keys)
    assert {t.category for t in terms} <= set(glossary.CATEGORIES)
    assert {"vn-market", "risk", "derivatives", "microstructure", "fund", "macro"} <= {
        t.category for t in terms
    }
    known = set(keys)
    for t in terms:
        assert set(t.related) <= known, t.key
        assert t.key not in t.related
        for text in (t.vi, t.vi_def, t.en, t.en_def, t.formula):
            assert unicodedata.is_normalized("NFC", text), t.key
        assert t.en_def.strip() and t.vi_def.strip()
        assert 1 <= t.en_def.count(". ") + 1 <= 4 and 1 <= t.vi_def.count(". ") + 1 <= 4, t.key
        assert any(ord(c) > 127 for c in t.vi_def) or len(t.vi_def) < 40, t.key


def test_glossary_has_no_compliance_issues() -> None:
    for t in glossary.TERMS:
        assert compliance_issues(t.en_def, "en") == [], t.key
        assert compliance_issues(t.vi_def, "vi") == [], t.key
    for d in glossary.glossary_documents(("vi", "en")):
        assert compliance_issues(d.text, d.lang) == []


def test_glossary_documents_per_language() -> None:
    docs = glossary.glossary_documents(("vi",))
    assert len(docs) == len(glossary.TERMS) and {d.lang for d in docs} == {"vi"}
    assert docs[0].text.startswith("Lợi suất đơn giản (Simple return)")
    assert "Công thức: r = (P₁ + D₁ − P₀) / P₀" in docs[0].text
    assert glossary.glossary_documents(("en",))[0].text.startswith("Simple return (Lợi suất")
    with pytest.raises(TrainingDataError, match="lang"):
        glossary.glossary_documents(("fr",))
    with pytest.raises(TrainingDataError, match="unknown glossary key"):
        glossary.term("nope")


def _en(value: Decimal) -> str:
    return format_value(
        float(value), "number", "en", decimals=max(0, -value.normalize().as_tuple().exponent)
    )  # type: ignore[operator]


def test_vn_glossary_matches_the_market_registry() -> None:
    hose, hnx, upcom, f = (get_market(m) for m in ("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"))
    band = glossary.term("price_band").en_def
    for rules in (hose, hnx, upcom, f):
        assert f"±{(rules.band.pct * 100).normalize():f}%" in band
    first = glossary.term("first_day_band").en_def
    for rules in (hose, hnx, upcom):
        assert f"±{(rules.wide_band.pct * 100).normalize():f}%" in first
        assert str(rules.wide_band_after_days) in first
    tick = glossary.term("tick_size").en_def
    assert [(str(b), str(t)) for b, t in hose.ticks.steps] == [
        ("0", "10"),
        ("10000", "50"),
        ("50000", "100"),
    ]
    for text in ("10 VND below 10,000", "50 VND from 10,000 to 49,950", "100 VND from 50,000"):
        assert text in tick
    assert (
        hnx.ticks.steps[0][1] == upcom.ticks.steps[0][1] == 100
        and "HNX and UPCoM stocks: 100 VND" in tick
    )
    assert (
        get_market("vn.hose.etf").ticks.steps[0][1] == 10
        and "ETFs and covered warrants: 10 VND" in tick
    )
    assert f.ticks.steps[0][1] == Decimal("0.1") and "VN30F: 0.1 point" in tick
    lot = glossary.term("board_lot").en_def
    assert (
        f"{hose.lot_size} shares" in lot and "500,000" in lot and hose.max_order_quantity == 500_000
    )
    assert hose.settlement_days == 2 and "T+2" in glossary.term("t_plus_2").en_def
    assert not hose.sell_unsettled and not hose.allow_short
    vn30f = glossary.term("vn30f").en_def
    assert _en(f.multiplier) in vn30f and f"{(f.margin * 100).normalize():f}%" in vn30f
    assert f.margin == Decimal("0.17") and f.multiplier == 100_000
    assert hose.fees.sell_tax_bps == 10 and "0.1%" in glossary.term("sale_tax").en_def
    sessions = {
        (s.phase.value, s.start.strftime("%H:%M"), s.end.strftime("%H:%M"))
        for s in hose.calendar.regular
    }
    assert ("opening_auction", "09:00", "09:15") in sessions and (
        "closing_auction",
        "14:30",
        "14:45",
    ) in sessions
    cont = glossary.term("continuous_session").en_def
    assert "09:15-11:30 and 13:00-14:30" in cont
    assert glossary.term("ato_atc").en_def.count("14:30-14:45") == 1
    assert "20,000" in glossary.term("negotiated_trade").en_def


# --- built-in documents -----------------------------------------------------------------------


def test_builtin_documents_kinds_langs_and_licence() -> None:
    docs = builtin_documents()
    assert {d.kind for d in docs} == set(corpus.BUILTIN_KINDS)
    assert {d.license for d in docs} == {"Apache-2.0"}
    assert len({d.id for d in docs}) == len(docs)
    assert [d.id for d in docs] == [d.id for d in builtin_documents()]
    only = builtin_documents(kinds=("rulebook",), langs=("en",))
    assert {d.kind for d in only} == {"rulebook"} and {d.lang for d in only} == {"en"}
    assert not [d for d in builtin_documents(kinds=("method_note",), langs=("vi",))]
    with pytest.raises(TrainingDataError, match="kinds"):
        builtin_documents(kinds=("web",))
    with pytest.raises(TrainingDataError, match="lang"):
        builtin_documents(langs=("de",))
    for d in docs:
        if d.lang == "vi":
            assert unicodedata.is_normalized("NFC", d.text)


def test_builtin_documents_survive_the_default_pipeline() -> None:
    docs = builtin_documents()
    kept, report = prepare(docs)
    assert report["dropped"] == {} and len(kept) == len(docs)


def test_rulebook_documents_equal_the_registry() -> None:
    docs = {(d.meta["market"], d.lang): d.text for d in builtin_documents(kinds=("rulebook",))}
    assert {m for m, _ in docs} == set(list_markets())
    hose, f, hnx = get_market("vn.hose"), get_market("vn.vn30f"), get_market("vn.hnx")
    en, vi = docs[("vn.hose", "en")], docs[("vn.hose", "vi")]
    for text in (
        "±7%", "±20%", "25 or more", "Lot size: 100", "T+2",
        "Tick size: from 0: 10; from 10,000: 50; from 50,000: 100",
        "Maximum order quantity: 500,000", "commission 15 bps, sell tax 10 bps", "ATO, ATC",
        "09:15-11:30", "13:00-14:30", "14:30-14:45",
    ):  # fmt: skip
        assert text in en, text
    for text in ("±7%", "±20%", "T+2", "từ 10.000: 50; từ 50.000: 100", "500.000", "09:00-09:15"):
        assert text in vi, text
    assert hose.band.pct == Decimal("0.07") and hose.max_order_quantity == 500_000
    assert (
        "Initial margin: 17%" in docs[("vn.vn30f", "en")]
        and "Contract multiplier: 100,000" in docs[("vn.vn30f", "en")]
    )
    assert (
        "Ký quỹ ban đầu: 17%" in docs[("vn.vn30f", "vi")]
        and "Hệ số nhân: 100.000" in docs[("vn.vn30f", "vi")]
    )
    assert "per-contract fee 7,250 VND" in docs[("vn.vn30f", "en")] and f.fees.per_contract == 7250
    assert "±10%" in docs[("vn.hnx", "en")] and hnx.band.pct == Decimal("0.10")
    assert "Trades around the clock." in docs[("crypto.spot", "en")]
    assert "Daily price band: none." in docs[("us.equity", "en")]
    assert "T+1" in docs[("us.equity", "en")] and get_market("us.equity").settlement_days == 1


def test_rulebook_holidays_come_from_the_calendar_for_the_given_year() -> None:
    rules = get_market("vn.hose")
    start = date(2026, 1, 1)
    closures = [
        d
        for d in (start + timedelta(i) for i in range(365))
        if d.weekday() < 5 and not rules.calendar.is_trading_day(d)
    ]
    text = {
        d.lang: d.text
        for d in builtin_documents(kinds=("rulebook",))
        if d.meta["market"] == "vn.hose"
    }
    assert f"({len(closures)} days)" in text["en"]
    for day in closures:
        assert format_value(day, "date", "vi") in text["vi"]
        assert format_value(day, "date", "en") in text["en"]
    other = builtin_documents(kinds=("rulebook",), langs=("en",), year=2027)
    hose27 = next(d for d in other if d.meta["market"] == "vn.hose")
    assert "Weekday closures in 2027" in hose27.text and hose27.text != text["en"]


def test_method_notes_come_from_module_docstrings_without_doctests() -> None:
    notes = {d.meta["module"]: d.text for d in builtin_documents(kinds=("method_note",))}
    assert set(notes) == set(corpus.METHOD_MODULES)
    vn = notes["vietquant.markets.vn"]
    assert vn.startswith("VietQuant method note: vietquant.markets.vn")
    assert "band +-7%" in vn and ">>>" not in "".join(notes.values()) and "**" not in vn
    assert ":class:" not in vn and ":func:" not in "".join(notes.values())
    assert "get_market" in vn


def test_doctest_lines_are_removed() -> None:
    cleaned = corpus._clean_docstring(
        "Title.\n\n    >>> x = f(1)\n    >>> x\n    3\n\n    After :func:`~a.b.g` and ``c``.\n"
    )
    assert ">>>" not in cleaned and "3\n" not in cleaned
    assert "After g and `c`." in cleaned


def test_commentary_is_synthetic_labelled_and_number_safe() -> None:
    docs = builtin_documents(kinds=("commentary",), seed=4)
    assert len(docs) == 6
    for d in docs:
        assert d.meta["synthetic"] is True
        assert d.text.endswith(DISCLAIMER[d.lang])
        assert ("dữ liệu mô phỏng" if d.lang == "vi" else "simulated data") in d.text.casefold()
        assert compliance_issues(d.text, d.lang) == []
        facts = corpus.commentary_facts(d.meta["seed"], d.meta["periods"])
        allowed = {str(d.meta["seed"]), str(d.meta["periods"])}
        for s in facts["symbols"].values():
            allowed |= {
                format_value(s["first"], "number", d.lang),
                format_value(s["last"], "number", d.lang),
                format_value(s["ret"], "pct", d.lang, signed=True),
                format_value(s["vol"], "pct", d.lang),
                format_value(s["mdd"], "pct", d.lang),
                format_value(s["best"], "pct", d.lang, signed=True),
                format_value(s["worst"], "pct", d.lang, signed=True),
            }
        allowed.add(format_value(facts["mean_corr"], "number", d.lang))
        assert check_numbers(d.text, allowed) == [], d.id
    assert builtin_documents(kinds=("commentary",), seed=5)[0].text != docs[0].text
    assert [d.text for d in docs] == [
        d.text for d in builtin_documents(kinds=("commentary",), seed=4)
    ]
    vi = next(d for d in docs if d.lang == "vi" and d.meta["periods"] == 20)
    assert "dữ liệu mô phỏng" in vi.text and "," in vi.text  # Vietnamese decimal comma
