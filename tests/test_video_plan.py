"""Planning: every template and language yields a valid, deterministic storyboard."""

from __future__ import annotations

import copy
import json

import pytest

from vietquant.studio.textcheck import DISCLAIMER
from vietquant.video.analyze import analyze
from vietquant.video.brief import example_brief, parse_brief
from vietquant.video.plan import TEMPLATES, headline_limit, plan
from vietquant.video.storyboard import PLATFORMS, VideoError, parse_storyboard

_EMOJI = __import__("re").compile("[\U0001f000-\U0001faff\u2600-\u27bf]")


def _brief(lang: str, template: str):
    d = copy.deepcopy(example_brief(lang))
    d["template"] = template
    if template in ("explainer", "deep_dive"):
        d["platform"], d["format"] = "youtube", "landscape"
    return parse_brief(d)


@pytest.mark.parametrize("lang", ["vi", "en"])
@pytest.mark.parametrize("template", list(TEMPLATES))
def test_every_template_roundtrips_and_is_well_formed(lang: str, template: str) -> None:
    brief = _brief(lang, template)
    sb = plan(brief)
    again = parse_storyboard(json.loads(json.dumps(sb.to_dict())))
    assert again.sha256() == sb.sha256()
    assert sb.sha256() == plan(brief).sha256()  # deterministic
    kinds = [s.kind for s in sb.scenes]
    assert kinds[0] == "title" and kinds[-1] == "outro" and "sources" in kinds
    assert sb.scenes[-1].data["disclaimer"] == DISCLAIMER[lang]
    assert sb.meta["template"] == template and sb.meta["generator"] == "vietquant.video.plan"
    assert sb.meta["brief_sha256"] == brief.sha256() and sb.meta["synthetic"] is True
    limit = headline_limit(sb.format)
    for scene in sb.scenes:
        assert len(scene.headline) <= limit, scene.headline
        assert "!" not in scene.headline and not _EMOJI.search(scene.headline)
        assert scene.headline[0] == scene.headline[0].upper()
        assert scene.duration >= 2.5
    assert sb.duration <= PLATFORMS[sb.platform]["max_seconds"]
    tpl = TEMPLATES[template]
    assert tpl.min_seconds * 0.9 <= sb.duration <= tpl.max_seconds * 1.1
    # scenes cite only declared sources and every fact key is unique
    ids = {s.id for s in sb.sources}
    assert all(set(s.sources) <= ids for s in sb.scenes)
    assert len({f.key for f in sb.facts}) == len(sb.facts)


def test_market_wrap_shape_and_builds() -> None:
    sb = plan(_brief("vi", "market_wrap"))
    by = {s.id: s for s in sb.scenes}
    assert sb.scenes[0].duration <= 3.0  # hook on a short-video platform
    line = by["line"]
    assert line.builds == 3 and len(line.data["series"]) == 2
    assert line.data["baseline"] == 100.0
    assert all(s["y"][0] == 100.0 for s in line.data["series"])
    news_scene = by["news"]
    tags = [i["tag"] for i in news_scene.data["items"]]
    assert [a["label"] for a in line.data["annotations"]] == tags
    for ann in line.data["annotations"]:
        assert ann["x"] in line.data["series"][0]["x"]
    assert all(i["move"]["direction"] in ("up", "down", "flat") for i in news_scene.data["items"])


def test_news_is_coincidence_never_cause() -> None:
    for lang, phrase in (("vi", "cùng lúc với"), ("en", "same time as")):
        sb = plan(_brief(lang, "explainer"))
        news = next(s for s in sb.scenes if s.kind == "news")
        assert phrase in news.narration
        text = " ".join(s.narration for s in sb.scenes).casefold()
        assert "because" not in text and " vì " not in text


def test_series_are_decimated_keeping_last_point() -> None:
    d = copy.deepcopy(example_brief("en"))
    from datetime import date, timedelta

    start = date(2020, 1, 1)
    for s in d["series"]:
        s["points"] = [
            [(start + timedelta(days=i)).isoformat(), 100.0 + i * 0.1 + (i % 7)]
            for i in range(2000)
        ]
    d["as_of"] = (start + timedelta(days=1999)).isoformat()
    d["news"] = []
    sb = plan(parse_brief(d))
    line = next(s for s in sb.scenes if s.kind == "line")
    for series in line.data["series"]:
        assert len(series["x"]) <= 400
        assert series["x"][-1] == d["as_of"] and series["x"][0] == "2020-01-01"
        assert series["x"] == sorted(series["x"])


def test_target_seconds_drops_optional_scenes_and_keeps_required() -> None:
    d = copy.deepcopy(example_brief("en"))
    d["target_seconds"] = 30.0
    sb = plan(parse_brief(d))
    kinds = {s.kind for s in sb.scenes}
    assert {"title", "kpi", "line", "sources", "outro"} <= kinds
    assert "callout" not in kinds and "bars" not in kinds
    assert any("dropped" in n for n in sb.meta["notes"])
    full = plan(parse_brief(example_brief("en")))
    assert sb.duration < full.duration


def test_plan_errors() -> None:
    brief = parse_brief(example_brief("en"))
    with pytest.raises(VideoError, match="template"):
        plan(brief, template="nope")
    other = analyze(parse_brief(example_brief("vi")))
    with pytest.raises(VideoError, match="different brief"):
        plan(brief, other)
    d = copy.deepcopy(example_brief("en"))
    d["news"] = []
    with pytest.raises(VideoError, match="news_brief needs"):
        plan(parse_brief(d), template="news_brief")


def test_no_benchmark_no_news_still_plans() -> None:
    d = copy.deepcopy(example_brief("en"))
    d["series"] = d["series"][:1]
    d["news"] = []
    sb = plan(parse_brief(d))
    kinds = [s.kind for s in sb.scenes]
    assert "news" not in kinds and "bars" not in kinds
    line = next(s for s in sb.scenes if s.kind == "line")
    assert len(line.data["series"]) == 1 and "baseline" not in line.data
    assert "annotations" not in line.data and line.builds == 2


def test_numbers_quoted_from_the_brief_become_text_facts() -> None:
    sb = plan(parse_brief(example_brief("en")))
    quoted = [f for f in sb.facts if f.key.startswith("quoted_")]
    assert any(f.value == "4.5%" for f in quoted) and all(f.kind == "text" for f in quoted)


def test_vietnamese_text_is_nfc_with_diacritics() -> None:
    import unicodedata

    sb = plan(_brief("vi", "explainer"))
    for scene in sb.scenes:
        for text in (scene.headline, scene.narration):
            assert unicodedata.is_normalized("NFC", text)
    assert any("ă" in s.narration or "ư" in s.narration for s in sb.scenes)
