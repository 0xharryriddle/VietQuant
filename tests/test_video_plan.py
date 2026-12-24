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


def test_decimated_profile_line_keeps_the_drawdown_low() -> None:
    from datetime import date, timedelta

    d = copy.deepcopy(example_brief("en"))
    d["template"], d["platform"], d["format"] = "deep_dive", "youtube", "landscape"
    start = date(2020, 1, 1)
    values = [100.0 + i * 0.01 for i in range(2000)]
    values[1001] = 40.0  # one deep low between evenly spaced picks
    d["series"] = d["series"][:1]
    d["series"][0]["points"] = [
        [(start + timedelta(days=i)).isoformat(), v] for i, v in enumerate(values)
    ]
    d["as_of"] = (start + timedelta(days=1999)).isoformat()
    d["news"] = []
    sb = plan(parse_brief(d))
    sid = d["series"][0]["id"]
    line = next(s for s in sb.scenes if s.id == f"{sid}-line")
    drawn = dict(zip(line.data["series"][0]["x"], line.data["series"][0]["y"], strict=True))
    low_day = (start + timedelta(days=1001)).isoformat()
    assert "28 Sep 2022" in line.narration  # the narration names the day of the low ...
    assert drawn[low_day] == 40.0  # ... and the chart draws it
    assert len(drawn) <= 400


def _weekdays(start, end):
    from datetime import timedelta

    out, day = [], start
    while day <= end:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _window_brief(bench_from, bench_to=None, peer_from=None):
    """Subject from 2 Jan 2025; the benchmark rose 0.13% a day in 2024, then fell 0.03% a day."""
    from datetime import date

    end = date(2025, 3, 28)
    bench_days = _weekdays(bench_from, bench_to or end)
    bench, level = {}, 100.0
    for day in bench_days:
        level *= 1.0013 if day.year == 2024 else 0.9997
        bench[day] = round(level, 4)
    subject_days = _weekdays(date(2025, 1, 2), end)
    subject = {day: round(1200.0 * 1.001**i, 2) for i, day in enumerate(subject_days)}
    series = [
        {"id": "vni", "name": "VN-Index", "unit": "pts", "role": "subject", "source": "s"},
        {"id": "spx", "name": "S&P 500", "unit": "pts", "role": "benchmark", "source": "s"},
    ]
    series[0]["points"] = [[k.isoformat(), v] for k, v in subject.items()]
    series[1]["points"] = [[k.isoformat(), v] for k, v in bench.items()]
    if peer_from is not None:
        peer_days = _weekdays(peer_from, end)
        series.append(
            {
                "id": "vn30",
                "name": "VN30",
                "unit": "pts",
                "source": "s",
                "points": [[k.isoformat(), 50.0 + i] for i, k in enumerate(peer_days)],
            }
        )
    raw = {
        "title": "t",
        "lang": "en",
        "template": "deep_dive",
        "platform": "youtube",
        "format": "landscape",
        "as_of": end.isoformat(),
        "sources": [{"id": "s", "name": "Synthetic src"}],
        "series": series,
    }
    return parse_brief(raw), subject, bench


def test_benchmark_with_a_longer_history_is_compared_on_the_shared_dates() -> None:
    from datetime import date

    brief, subject, bench = _window_brief(date(2024, 6, 3))
    first, last = date(2025, 1, 2), date(2025, 3, 28)
    sub_chg = subject[last] / subject[first] - 1  # +6.29 %
    bench_chg = bench[last] / bench[first] - 1  # -1.81 %, not the +19.4 % since June 2024
    sb = plan(brief)
    scenes = {s.id: s for s in sb.scenes}
    assert scenes["line"].headline == "VN-Index beat S&P 500 by 8.10 pp"
    facts = {f.key: f.value for f in sb.facts}
    assert facts["vni_vs_spx_rel"] == pytest.approx((sub_chg - bench_chg) * 100, abs=1e-6)
    assert facts["spx_chg_cmp"] == pytest.approx(bench_chg, abs=1e-8)
    for drawn in scenes["line"].data["series"]:
        assert drawn["x"][0] == "2025-01-02" and drawn["y"][0] == 100.0
    assert scenes["line"].data["series"][1]["y"][-1] == pytest.approx(100 * (1 + bench_chg), 1e-6)
    bars = scenes["bars"].data["items"]
    assert [b["label"] for b in bars] == ["VN-Index", "S&P 500"]
    assert bars[1]["value"] == pytest.approx(bench_chg * 100, abs=1e-4)
    assert scenes["compare"].data["right"]["value"] == "-1.81%"
    assert any(
        "2025-01-02 to 2025-03-28" in w and "2024-06-03 to 2025-03-28" in w
        for w in sb.meta["analysis_warnings"]
    )


def test_series_that_do_not_share_the_window_are_not_compared() -> None:
    from datetime import date

    brief, _, _ = _window_brief(date(2024, 6, 3), date(2024, 12, 31), date(2025, 2, 3))
    a = analyze(brief)
    scenes = {s.id for s in plan(brief, a).scenes}
    assert not {"compare", "bars", "table"} & scenes
    assert a.series_stats["_relative"] is None
    assert [r["id"] for r in a.series_stats["_ranking"]] == ["vni"]
    assert a.series_stats["_window"]["series"] == ["vni"]  # no shared date, a late peer
    assert sum("left out" in w or "not compared" in w for w in a.warnings) == 2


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


def _pair(subject: float, bench: float, lang: str = "en", bench_unit: str = "pts"):
    """Two series on the same 40 weekdays whose period changes are ``subject`` and ``bench``."""
    from datetime import date

    days = _weekdays(date(2025, 1, 2), date(2025, 2, 26))
    series = []
    for sid, role, unit, change in (
        ("vni", "subject", "pts", subject),
        ("spx", "benchmark", bench_unit, bench),
    ):
        values = [100.0 + i % 2 for i in range(len(days) - 1)] + [100.0 * (1 + change)]
        points = [[d.isoformat(), v] for d, v in zip(days, values, strict=True)]
        series.append(
            {"id": sid, "name": sid.upper(), "unit": unit, "role": role, "source": "s"}
            | {"points": points}
        )
    raw = {"title": "t", "lang": lang, "template": "deep_dive", "platform": "youtube"}
    raw |= {"format": "landscape", "sources": [{"id": "s", "name": "src"}], "series": series}
    return {s.id: s for s in plan(parse_brief(raw)).scenes}


@pytest.mark.parametrize(
    ("subject", "bench", "en", "vi"),
    [
        (0.05, 0.02, "was up 5.00%, the most in the group", "cao nhất nhóm"),
        (0.05, -0.02, "was up 5.00%, the most in the group", "cao nhất nhóm"),
        (-0.02, -0.05, "was down 2.00%, the smallest fall in the group", "mức giảm ít nhất nhóm"),
        (0.0, -0.02, "the best in the group", "tốt nhất nhóm"),
        (0.03, 0.03, None, None),
        (-0.03, -0.03, None, None),
    ],
)
def test_table_words_follow_the_sign_of_the_best_change(subject, bench, en, vi) -> None:
    for lang, clause in (("en", en), ("vi", vi)):
        table = _pair(subject, bench, lang)["table"]
        text = f"{table.headline} {table.narration}"
        if clause is None:  # a tie: nobody is the most or the best
            assert not any(w in text for w in ("in the group", "nhóm", "most", "fell least"))
        else:
            assert clause in table.narration
        if subject < 0:
            assert "gained" not in text and "cao nhất" not in text and "tăng" not in text


def test_one_series_of_returns_is_not_the_most_of_a_group() -> None:
    table = _pair(0.05, 0.02, bench_unit="%")["table"]  # a rate is not ranked with returns
    assert "in the group" not in table.narration and "gained most" not in table.headline


def test_equal_changes_have_no_leader() -> None:
    bars = _pair(0.03, 0.03)["bars"]
    assert bars.headline == "The series changed by the same amount"
    assert "no series leads" in bars.narration and "trails" not in bars.narration


def test_scenes_name_the_shared_dates_when_a_series_covers_others() -> None:
    from datetime import date

    brief, _, _ = _window_brief(date(2025, 1, 2), date(2025, 2, 26))  # benchmark stops early
    scenes = {s.id: s for s in plan(brief).scenes}
    for name in ("line", "bars", "compare"):
        spoken_text = scenes[name].narration
        shown = json.dumps(scenes[name].data, ensure_ascii=False)
        for day in ("2 Jan 2025", "26 Feb 2025"):
            assert day in spoken_text and day in shown, (name, day)
    same = _pair(0.05, 0.02)
    assert same["compare"].data["left"]["caption"] == "Same period"
    assert "2025" not in same["line"].narration and same["bars"].data["unit"] == "%"
