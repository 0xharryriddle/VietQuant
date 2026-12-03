"""Text checks: clean storyboards pass; each injected defect gives its code."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from vietquant.studio.textcheck import DISCLAIMER
from vietquant.video.brief import example_brief, parse_brief
from vietquant.video.checks import check_text
from vietquant.video.plan import TEMPLATES, plan


def _sb(lang: str = "en", template: str = "market_wrap"):
    d = copy.deepcopy(example_brief(lang))
    d["template"] = template
    if template in ("explainer", "deep_dive"):
        d["platform"], d["format"] = "youtube", "landscape"
    return plan(parse_brief(d))


def _with_scene(sb, scene_id: str, **changes):
    return replace(
        sb, scenes=tuple(replace(s, **changes) if s.id == scene_id else s for s in sb.scenes)
    )


def _codes(issues, severity: str | None = None) -> set[str]:
    return {i.code for i in issues if severity in (None, i.severity)}


@pytest.mark.parametrize("lang", ["vi", "en"])
@pytest.mark.parametrize("template", list(TEMPLATES))
def test_planned_storyboards_have_no_errors(lang: str, template: str) -> None:
    issues = check_text(_sb(lang, template))
    assert [i for i in issues if i.severity == "error"] == []
    assert all(i.fix for i in issues)


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_invented_number_is_an_error(lang: str) -> None:
    sb = _sb(lang)
    kpi = next(s for s in sb.scenes if s.kind == "kpi")
    bad = _with_scene(sb, kpi.id, narration=kpi.narration + " Mức tăng 9,99% nữa.")
    issues = [i for i in check_text(bad) if i.code == "unsourced_number"]
    assert issues and issues[0].severity == "error" and issues[0].scene == kpi.id
    assert "9,99%" in issues[0].message
    ok = check_text(sb)
    assert "unsourced_number" not in _codes(ok)


@pytest.mark.parametrize(
    ("lang", "phrase"), [("vi", "Bạn nên mua cổ phiếu này ngay"), ("en", "You should buy now")]
)
def test_advice_is_an_error_in_narration_and_headline(lang: str, phrase: str) -> None:
    sb = _sb(lang)
    hook = sb.scenes[0]
    for change in ({"narration": phrase}, {"headline": phrase}):
        issues = check_text(_with_scene(sb, hook.id, **change))
        assert any(i.code == "advice" and i.severity == "error" for i in issues)


def test_missing_disclaimer_variants() -> None:
    sb = _sb("en")
    no_outro = replace(sb, scenes=sb.scenes[:-1])
    assert "missing_disclaimer" in _codes(check_text(no_outro), "error")
    blank = _with_scene(sb, "outro", data={"disclaimer": "", "credit": "x"})
    assert "missing_disclaimer" in _codes(check_text(blank), "error")
    good = _with_scene(sb, "outro", data={"disclaimer": DISCLAIMER["en"]})
    assert "missing_disclaimer" not in _codes(check_text(good))


def test_sources_must_be_listed_and_news_must_cite() -> None:
    sb = _sb("en")
    src = next(s for s in sb.scenes if s.kind == "sources")
    partial = _with_scene(sb, src.id, data={"items": src.data["items"][:1]})
    assert any(i.code == "missing_source" and i.severity == "error" for i in check_text(partial))
    without = replace(sb, scenes=tuple(s for s in sb.scenes if s.kind != "sources"))
    assert "missing_source" in _codes(check_text(without), "error")
    news = next(s for s in sb.scenes if s.kind == "news")
    items = [dict(i, source="") for i in news.data["items"]]
    assert "missing_source" in _codes(check_text(_with_scene(sb, news.id, data={"items": items})))
    unknown = _with_scene(sb, src.id, data={"items": [*src.data["items"], "ghost"]})
    assert any("ghost" in i.message for i in check_text(unknown))


def test_reading_speed_severity() -> None:
    sb = _sb("en")
    kpi = next(s for s in sb.scenes if s.kind == "kpi")
    way_short = check_text(_with_scene(sb, kpi.id, duration=2.0))
    assert any(i.code == "reading_speed" and i.severity == "error" for i in way_short)
    assert "reading_speed" not in _codes(check_text(sb))


def test_platform_duration_hook_and_scene_count() -> None:
    sb = _sb("en")
    long = _with_scene(sb, "line", duration=200.0)
    assert "duration_platform" in _codes(check_text(long), "error")
    slow_hook = _with_scene(sb, sb.scenes[0].id, duration=5.0)
    assert "hook_length" in _codes(check_text(slow_hook), "warning")
    many = replace(
        sb, scenes=tuple(replace(sb.scenes[1], id=f"k{i}") for i in range(13)) + sb.scenes[-1:]
    )
    assert "scene_count" in _codes(check_text(many), "warning")


def test_headline_checks_and_causal_wording() -> None:
    sb = _sb("en")
    kpi = next(s for s in sb.scenes if s.kind == "kpi")
    long = _with_scene(sb, kpi.id, headline="A headline that is much too long for a phone screen")
    assert "headline_length" in _codes(check_text(long), "warning")
    shout = _with_scene(sb, kpi.id, headline="Stocks soar!")
    assert "headline_style" in _codes(check_text(shout), "warning")
    causal = _with_scene(sb, kpi.id, narration="VN-Index fell because of the news.")
    issues = check_text(causal)
    assert any(i.code == "causal_claim" and i.severity == "warning" for i in issues)
    vi = _sb("vi")
    kpi_vi = next(s for s in vi.scenes if s.kind == "kpi")
    bad = _with_scene(vi, kpi_vi.id, narration="Chỉ số giảm vì tin này.")
    assert "causal_claim" in _codes(check_text(bad))


def test_kpi_fact_references_are_verified() -> None:
    sb = _sb("en")
    kpi = next(s for s in sb.scenes if s.kind == "kpi")
    items = [dict(kpi.data["items"][0], fact="ghost")] + list(kpi.data["items"][1:])
    assert "unknown_fact" in _codes(
        check_text(_with_scene(sb, kpi.id, data={"items": items})), "error"
    )
    items = [dict(kpi.data["items"][0], value="1,234.56")] + list(kpi.data["items"][1:])
    assert "fact_mismatch" in _codes(
        check_text(_with_scene(sb, kpi.id, data={"items": items})), "error"
    )


def test_caption_speed_reported_not_dropped() -> None:
    sb = _sb("en")
    kpi = next(s for s in sb.scenes if s.kind == "kpi")
    crammed = _with_scene(sb, kpi.id, duration=4.0)
    assert "caption_speed" in _codes(check_text(crammed))
