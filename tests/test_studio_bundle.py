"""Tests for studio.writer, studio.llm and studio.bundle on synthetic fact sheets."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from vietquant.studio.bundle import verify_bundle, write_bundle
from vietquant.studio.facts import FactSheet
from vietquant.studio.llm import LLMConfig, LLMError, polish, rewrite_thread
from vietquant.studio.textcheck import DISCLAIMER, finalize_thread
from vietquant.studio.writer import Draft, article_markdown, render


def _sheet() -> FactSheet:
    sheet = FactSheet("demo", date(2026, 11, 25), "Báo cáo thử", "Demo report")
    sheet.add("ret", 0.0123, "pct", label_vi="lợi suất", label_en="return")
    sheet.add("flow", 1_234_500_000.0, "vnd", decimals=1)
    sheet.add("n", 5, "int")
    sheet.notes.append("Synthetic data.")
    sheet.provenance["data_sha256"] = "ab12cd"
    return sheet


def _draft(sheet: FactSheet) -> Draft:
    threads = {}
    articles = {}
    for lang, tpl in (
        ("vi", "VN30 tăng {ret:+} trong {n} phiên; dòng tiền {flow}."),
        ("en", "VN30 rose {ret:+} in {n} sessions; flows {flow}."),
    ):
        threads[lang] = finalize_thread([render(tpl, sheet, lang), "Thêm."], lang, sheet)
        articles[lang] = article_markdown(
            sheet, lang, [("Kết quả", render(tpl, sheet, lang))], charts=["c1"]
        )
    return Draft(threads, articles)


def test_render() -> None:
    sheet = _sheet()
    assert (
        render("{ret} {ret:+} {{literal}} {flow}", sheet, "en")
        == "1.23% +1.23% {literal} VND 1.2bn"
    )
    with pytest.raises(KeyError, match="missing"):
        render("{missing}", sheet, "vi")
    with pytest.raises(ValueError):
        render("oops {", sheet, "vi")
    with pytest.raises(ValueError):
        render("{ret:x}", sheet, "vi")


def test_article_markdown() -> None:
    sheet = _sheet()
    text = article_markdown(sheet, "en", [("Result", " Body {x} ")], charts=["a", "b.png"])
    assert text.startswith("# Demo report\n\n*25 Nov 2026*")
    assert "## Result\n\nBody {x}" in text
    assert "![a](charts/a.png)" in text and "![b](charts/b.png)" in text
    assert "Method and data" in text and "Synthetic data." in text and "`ab12cd`" in text
    assert DISCLAIMER["en"] in text


def test_bundle_round_trip_and_tamper(tmp_path: Path) -> None:
    sheet = _sheet()
    root = write_bundle(
        tmp_path / "b", sheet, _draft(sheet), charts={"c1": b"\x89PNG"}, files={"notes/x.txt": "hi"}
    )
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sheet_sha256"] == sheet.sha256()
    assert manifest["data_sha256"] == "ab12cd"
    assert set(manifest["files"]) == {
        "facts.json",
        "thread.vi.txt",
        "thread.en.txt",
        "article.vi.md",
        "article.en.md",
        "charts/c1.png",
        "notes/x.txt",
    }
    thread = (root / "thread.en.txt").read_text(encoding="utf-8")
    assert thread.startswith("[1/2] ") and "/280\n" in thread and "\n-----\n" in thread
    assert verify_bundle(root) == []

    (root / "charts" / "c1.png").write_bytes(b"swapped")
    assert verify_bundle(root) == ["hash mismatch: charts/c1.png"]
    (root / "charts" / "c1.png").write_bytes(b"\x89PNG")
    assert verify_bundle(root) == []
    (root / "extra.txt").write_text("x", encoding="utf-8")
    assert verify_bundle(root) == ["unlisted file: extra.txt"]
    (root / "extra.txt").unlink()
    (root / "notes" / "x.txt").unlink()
    assert verify_bundle(root) == ["missing file: notes/x.txt"]


def test_bundle_records_the_commit_of_the_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vietquant.experiments import registry

    # what code_version() returns in a git checkout with uncommitted changes
    monkeypatch.setattr(registry, "_VERSION", "0.4.0+g0123456789ab.dirty")
    sheet = _sheet()
    root = write_bundle(tmp_path / "b", sheet, _draft(sheet))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["code_version"] == "0.4.0+g0123456789ab.dirty"
    assert verify_bundle(root) == []


def test_verify_rechecks_numbers_and_compliance(tmp_path: Path) -> None:
    sheet = _sheet()
    root = write_bundle(tmp_path / "b", sheet, _draft(sheet))
    path = root / "thread.en.txt"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace("1.23%", "9.99%"), encoding="utf-8")
    problems = verify_bundle(root)
    assert any("thread.en.txt post 1" in p and "9.99%" in p for p in problems)
    assert any(p == "hash mismatch: thread.en.txt" for p in problems)
    path.write_text(original.replace("rose", "should buy, rose"), encoding="utf-8")
    assert any("should buy" in p for p in verify_bundle(root))
    path.write_text(original.replace(DISCLAIMER["en"], "bye"), encoding="utf-8")
    assert any("lacks the disclaimer" in p for p in verify_bundle(root))
    path.write_text(original, encoding="utf-8")
    article = root / "article.vi.md"
    article.write_text(
        article.read_text(encoding="utf-8").replace(
            "## Kết quả", "## Kết quả\n\nKhuyến nghị mua 77\n"
        ),
        encoding="utf-8",
    )
    problems = verify_bundle(root)
    assert any("article.vi.md" in p and "khuyến nghị mua" in p for p in problems)
    assert any("article.vi.md" in p and "77" in p for p in problems)


def test_verify_facts_and_manifest_tamper(tmp_path: Path) -> None:
    sheet = _sheet()
    root = write_bundle(tmp_path / "b", sheet, _draft(sheet))
    facts = json.loads((root / "facts.json").read_text(encoding="utf-8"))
    facts["facts"]["n"]["value"] = 6
    (root / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
    problems = verify_bundle(root)
    assert "hash mismatch: facts.json" in problems
    assert "facts.json does not match manifest sheet_sha256" in problems
    (root / "manifest.json").unlink()
    assert verify_bundle(root) == ["manifest.json is missing"]


def test_write_bundle_rejects_bad_paths(tmp_path: Path) -> None:
    sheet = _sheet()
    draft = _draft(sheet)
    with pytest.raises(ValueError):
        write_bundle(tmp_path / "a", sheet, draft, files={"../x": "y"})
    with pytest.raises(ValueError):
        write_bundle(tmp_path / "b", sheet, draft, files={"facts.json": "y"})
    with pytest.raises(ValueError):
        write_bundle(tmp_path / "c", sheet, draft, charts={"a/b": b""})


# --- LLM -----------------------------------------------------------------------------------

CONFIG = LLMConfig("https://llm.test/v1/", "sk-secret", "m")


def _reply(posts: list[str]) -> bytes:
    content = "```json\n" + json.dumps({"posts": posts}) + "\n```"
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode()


def test_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("BASE_URL", "API_KEY", "MODEL"):
        monkeypatch.delenv(f"VIETQUANT_LLM_{name}", raising=False)
    assert LLMConfig.from_env() is None
    monkeypatch.setenv("VIETQUANT_LLM_BASE_URL", "http://x/v1")
    monkeypatch.setenv("VIETQUANT_LLM_MODEL", "m")
    monkeypatch.setenv("VIETQUANT_LLM_API_KEY", "k")
    config = LLMConfig.from_env()
    assert config == LLMConfig("http://x/v1", "k", "m")
    assert "k" not in repr(config).replace("http", "").replace("base_url", "").replace("model", "")


def test_rewrite_request_shape_and_key_use() -> None:
    sheet = _sheet()
    seen = {}

    def transport(url: str, headers: dict[str, str], body: bytes) -> bytes:
        seen.update(url=url, headers=headers, body=json.loads(body))
        return _reply(["Mới 1.23%.", "Hai."])

    out = rewrite_thread(["a", "b"], sheet, "en", CONFIG, transport=transport)
    assert out == ["Mới 1.23%.", "Hai."]
    assert seen["url"] == "https://llm.test/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer sk-secret"
    user = json.loads(seen["body"]["messages"][1]["content"])
    assert user["post_count"] == 2
    assert {"key": "ret", "label": "return", "formatted": "1.23%"} in user["facts"]
    assert "sk-secret" not in json.dumps(seen["body"])
    assert "sk-secret" not in repr(CONFIG)


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        json.dumps({"choices": []}).encode(),
        _reply(["only one"]),
        json.dumps({"choices": [{"message": {"content": '{"posts":' * 20_000}}]}).encode(),
    ],
    ids=["text", "no choice", "one post", "nested"],
)
def test_rewrite_rejects_bad_replies(raw: bytes) -> None:
    with pytest.raises(LLMError):
        rewrite_thread(["a", "b"], _sheet(), "en", CONFIG, transport=lambda *_: raw)


def test_polish_accepts_valid_rewrite() -> None:
    sheet = _sheet()
    posts, notes = polish(
        ["VN30 rose 1.23%.", "More."],
        sheet,
        "en",
        CONFIG,
        transport=lambda *_: _reply(["Index rose 1.23% today.", "Plus context."]),
    )
    assert notes == []
    assert posts[0].startswith("Index rose 1.23% today.")
    assert DISCLAIMER["en"] in posts[-1]


def test_polish_falls_back_when_model_invents_number() -> None:
    sheet = _sheet()
    draft = ["VN30 rose 1.23%.", "More."]
    posts, notes = polish(
        draft, sheet, "en", CONFIG, transport=lambda *_: _reply(["Rose 7.77%.", "More."])
    )
    assert posts == finalize_thread(draft, "en", sheet)
    assert len(notes) == 1 and "7.77%" in notes[0] and "sk-secret" not in notes[0]


def test_polish_keeps_the_draft_when_the_model_drops_the_synthetic_label() -> None:
    sheet = _sheet()
    sheet.provenance["source"] = "synthetic"
    draft = ["[Synthetic data] VN30 rose 1.23%.", "More."]
    posts, notes = polish(
        draft, sheet, "en", CONFIG, transport=lambda *_: _reply(["VN30 rose 1.23%.", "More."])
    )
    assert posts == finalize_thread(draft, "en", sheet)
    assert posts[0].startswith("[Synthetic data] ")
    assert len(notes) == 1 and "synthetic" in notes[0]


def test_verify_flags_a_synthetic_thread_without_its_label(tmp_path: Path) -> None:
    sheet = _sheet()
    sheet.provenance["source"] = "synthetic"
    threads = {
        lang: finalize_thread([label + render("VN30 {ret:+}.", sheet, lang), "x"], lang, sheet)
        for lang, label in (("vi", "[Dữ liệu mô phỏng] "), ("en", "[Synthetic data] "))
    }
    root = write_bundle(tmp_path / "b", sheet, Draft(threads, {}))
    assert verify_bundle(root) == []
    path = root / "thread.en.txt"
    path.write_text(path.read_text(encoding="utf-8").replace("[Synthetic data] ", ""), "utf-8")
    problems = verify_bundle(root)
    assert any("thread.en.txt post 1" in p and "[Synthetic data]" in p for p in problems)


def test_polish_falls_back_on_transport_error_and_advice() -> None:
    sheet = _sheet()
    draft = ["VN30 rose 1.23%."]

    def boom(*_: object) -> bytes:
        raise LLMError("LLM request failed (TimeoutError)")

    posts, notes = polish(draft, sheet, "en", CONFIG, transport=boom)
    assert posts == finalize_thread(draft, "en", sheet)
    assert "unavailable" in notes[0]
    posts, notes = polish(
        draft, sheet, "en", CONFIG, transport=lambda *_: _reply(["You should buy now."])
    )
    assert posts == finalize_thread(draft, "en", sheet)
    assert "should buy" in notes[0]
