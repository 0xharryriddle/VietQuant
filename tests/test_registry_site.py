"""The static registry site: every card renders, filters are pages, output is reproducible."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from registry_support import make_card

from vietquant.card import load_card
from vietquant.registry import RegistryError, add_card, record_reproduction
from vietquant.registry import site as site_module
from vietquant.registry.site import build_site


@pytest.fixture
def reg(tmp_path: Path) -> Path:
    root = tmp_path / "registry"
    cards = [
        make_card(seed=3, kind="backtest", verdict="supported"),
        make_card(seed=4, kind="study", verdict="inconclusive", limits=()),  # not verified
        make_card(
            seed=5,
            kind="fund",
            verdict="descriptive",
            lang="vi",
            title="Báo cáo quỹ mô phỏng",
            claim="Quỹ mô phỏng lãi 4,2% trong năm.",
            limits=("Dữ liệu tổng hợp.",),
            evidence={"trials": {"n": 1, "budget": None}},
        ),
        make_card(seed=6, title="<b onmouseover=alert(1)>crossover</b>"),
    ]
    for card in cards:
        add_card(root, card, by="alice", at="2026-12-01")
    record_reproduction(root, cards[0].id, by="bob", at="2026-12-02", rerun=lambda c: c)
    record_reproduction(root, cards[0].id, by="carol", at="2026-12-03", rerun=lambda c: "0" * 64)
    return root


def read(out: Path, rel: str) -> str:
    return (out / rel).read_text(encoding="utf-8")


def test_every_card_gets_a_page_and_a_json_copy_that_still_verifies(reg, tmp_path):
    out = tmp_path / "site"
    written = build_site(reg, out)
    ids = [p.stem for p in sorted((reg / "cards").glob("*.json"))]
    assert len(ids) == 4
    for card_id in ids:
        assert f"cards/{card_id}.html" in written and f"cards/{card_id}.json" in written
        page = read(out, f"cards/{card_id}.html")
        assert '<nav class="vq-crumb"><a href="../index.html">' in page
        assert page.count("<main>") == 1
        # the embedded card JSON is the registered card: hashes still verify
        assert load_card(out / f"cards/{card_id}.html") == load_card(reg / f"cards/{card_id}.json")
    assert written == sorted(written)


def test_index_lists_all_cards_with_badges_and_reproduction_counts(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    page = read(out, "index.html")
    for card in (reg / "cards").glob("*.json"):
        assert f'href="cards/{card.stem}.html"' in page
    assert page.count("<tr>") == 5  # header + four cards
    assert "1 matched, 1 mismatched" in page and "none" in page
    assert 'aria-label="VietQuant: reproduced"' in page
    assert 'aria-label="VietQuant: verified"' in page
    assert "Báo cáo quỹ mô phỏng" in page and 'lang="vi"' in page


def test_filters_by_kind_verdict_and_badge_are_static_pages(reg, tmp_path):
    out = tmp_path / "site"
    written = build_site(reg, out)
    assert {
        "by/kind-backtest.html",
        "by/kind-study.html",
        "by/kind-fund.html",
        "by/verdict-supported.html",
        "by/verdict-descriptive.html",
        "by/badge-verified.html",
        "by/badge-reproduced.html",
    } <= set(written)
    assert "by/badge-lockbox.html" not in written  # nobody earned it: no empty page
    study = read(out, "by/kind-study.html")
    assert study.count("<tr>") == 2 and 'aria-current="page"' in study
    assert 'href="../cards/' in study and 'href="../index.html"' in study
    reproduced = read(out, "by/badge-reproduced.html")
    assert reproduced.count("<tr>") == 2 and ">1 card<" in reproduced
    supported = read(out, "by/verdict-supported.html")
    assert supported.count("<tr>") == 2


def test_card_page_shows_unmet_rules_reproductions_and_who_added_it(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    reproduced = next(
        p for p in (out / "cards").glob("*.html") if "Match" in p.read_text(encoding="utf-8")
    )
    page = reproduced.read_text(encoding="utf-8")
    assert "bob" in page and "carol" in page and "Mismatch" in page
    assert "Added by alice on 2026-12-01" in page
    assert "Lockbox: Not met" in page and "lockbox_opened" in page
    unverified = read(out, f"cards/{next(iter(sorted(reg.glob('cards/study-*.json')))).stem}.html")
    assert "Verified: Not met" in unverified and "limits" in unverified
    assert 'aria-label="VietQuant: not verified"' in unverified


def test_vietnamese_card_pages_and_index_use_vietnamese_words(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out, lang="vi")
    index = read(out, "index.html")
    assert "Kho nghiên cứu" in index and "Tất cả" in index and "Tái lập" in index
    vi_card = next(p for p in (out / "cards").glob("fund-*.html"))
    page = vi_card.read_text(encoding="utf-8")
    assert "Chưa đạt" in page and "Tất cả thẻ" in page
    assert "Lockbox: Chưa đạt" in page
    assert "a strategy card needs" not in page  # reasons are not shown in English here
    assert "Thẻ đã niêm phong" not in page  # the verified rules are met for this card


def test_untrusted_card_text_is_escaped(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    for rel in ("index.html", *[f"cards/{p.stem}.html" for p in (reg / "cards").glob("*.json")]):
        html = re.sub(r"<script.*?</script>", "", read(out, rel), flags=re.DOTALL)
        assert "<b onmouseover" not in html, rel
    assert "&lt;b onmouseover=alert(1)&gt;crossover&lt;/b&gt;" in read(out, "index.html")


def test_site_needs_no_scripts_and_fetches_nothing(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    for path in out.rglob("*.html"):
        text = path.read_text(encoding="utf-8")
        scripts = re.findall(r"<script[^>]*>", text)
        assert all('type="application/vnd.vietquant.card+json"' in s for s in scripts), path
        assert "src=" not in text and "@import" not in text, path
        assert "http://" not in text.replace("http://www.w3.org/2000/svg", ""), path
        assert 'name="viewport"' in text and "prefers-color-scheme: dark" in text, path
        assert "max-width: 640px" in text, path


def test_site_css_uses_tokens_only():
    for css in (site_module._CSS, site_module._CARD_CSS, site_module._CARD_TABLE_CSS):
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b", css)
        assert "transition" not in css and "animation" not in css
        assert "gradient" not in css


def test_badge_files_are_written_and_well_formed(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    names = sorted(p.name for p in (out / "badges").glob("*.svg"))
    assert names == [
        "lockbox-not.svg",
        "lockbox.svg",
        "reproduced-not.svg",
        "reproduced.svg",
        "verified-not.svg",
        "verified.svg",
    ]
    for p in (out / "badges").glob("*.svg"):
        ET.fromstring(p.read_text(encoding="utf-8"))


def test_the_same_registry_always_builds_the_same_bytes(reg, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build_site(reg, a)
    build_site(reg, b)
    files_a = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    assert files_a == sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    assert all((a / f).read_bytes() == (b / f).read_bytes() for f in files_a)


def test_site_refuses_a_registry_that_does_not_verify(reg, tmp_path):
    victim = next((reg / "cards").glob("backtest-*.json"))
    victim.write_text(victim.read_text(encoding="utf-8").replace("Sharpe", "Sharpe!"), "utf-8")
    with pytest.raises(RegistryError, match="fails verification"):
        build_site(reg, tmp_path / "site")
    assert not (tmp_path / "site").exists()


def test_an_empty_registry_is_an_error_and_an_unknown_language_too(tmp_path, reg):
    with pytest.raises(RegistryError, match="no index.json"):
        build_site(tmp_path / "empty", tmp_path / "site")
    with pytest.raises(RegistryError, match="lang"):
        build_site(reg, tmp_path / "site", lang="fr")
