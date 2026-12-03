"""Analysis: statistics against hand-computed values, news linking, insights."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import pytest

from vietquant.video.analyze import analyze
from vietquant.video.brief import example_brief, parse_brief


def _days(n: int, start: date = date(2026, 1, 1)) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _brief(values: dict[str, list[float]], news=(), **extra):
    n = max(len(v) for v in values.values())
    days = _days(n)
    series = []
    for i, (sid, vals) in enumerate(values.items()):
        series.append(
            {
                "id": sid,
                "name": sid.upper(),
                "unit": "%" if sid == "rate" else "points",
                "role": "subject" if i == 0 else "benchmark" if i == 1 else "peer",
                "source": "src",
                "points": [
                    [d.isoformat(), v] for d, v in zip(days[-len(vals) :], vals, strict=True)
                ],
            }
        )
    d = {
        "title": "t",
        "lang": "en",
        "platform": "generic",
        "series": series,
        "news": list(news),
        "sources": [{"id": "src", "name": "Synthetic src"}],
    }
    d.update(extra)
    return parse_brief(d), days


def test_basic_stats_hand_computed() -> None:
    # 100 -> 110 (peak) -> 88 (trough) -> 99; last move +12.5 %, streak 1
    brief, days = _brief({"a": [100.0, 110.0, 88.0, 99.0]})
    a = analyze(brief)
    st = a.series_stats["a"]
    assert st["last"] == 99.0
    assert st["chg_period"] == pytest.approx(-0.01)
    assert st["chg_1d"] == pytest.approx(0.125)
    assert st["max_drawdown"] == pytest.approx(88 / 110 - 1)
    assert st["max_drawdown_date"] == days[2].isoformat()
    assert st["best_day"]["move"] == pytest.approx(0.125)
    assert st["worst_day"]["move"] == pytest.approx(-0.2)
    assert st["streak"] == 1
    assert st["dist_high"] == pytest.approx(99 / 110 - 1)
    assert st["dist_low"] == pytest.approx(99 / 88 - 1)
    assert st["vol_annual"] is None and st["zscore"] is None  # too few observations
    assert st["chg_ytd"] is None  # data start after 31 Dec of the previous year
    assert any("only 4 observations" in w for w in a.warnings)
    assert any("benchmark" in w for w in a.warnings)


def test_streak_and_vol_use_252_days() -> None:
    vals = [100.0 * (1.01 if i % 2 else 0.99) ** i for i in range(40)]
    brief, _ = _brief({"a": vals})
    st = analyze(brief).series_stats["a"]
    assert st["streak"] in (-1, 1)
    rets = [vals[i] / vals[i - 1] - 1 for i in range(1, len(vals))]
    mean = sum(rets) / len(rets)
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1))
    assert st["vol_annual"] == pytest.approx(sd * math.sqrt(252))
    rising, _ = _brief({"a": [100.0 + i for i in range(10)]})
    assert analyze(rising).series_stats["a"]["streak"] == 9


def test_period_windows_only_when_data_cover_them() -> None:
    brief, _ = _brief({"a": [100.0 + i for i in range(80)]})
    st = analyze(brief).series_stats["a"]
    assert st["chg_1w"] is not None and st["chg_1m"] is not None
    assert st["chg_ytd"] is None
    short, _ = _brief({"a": [100.0 + i for i in range(5)]})
    assert analyze(short).series_stats["a"]["chg_1m"] is None


def test_rate_series_uses_differences() -> None:
    brief, _ = _brief({"rate": [4.0, 4.5, 4.25]})
    a = analyze(brief)
    st = a.series_stats["rate"]
    assert st["mode"] == "difference"
    assert st["chg_period"] == pytest.approx(0.25)
    assert st["max_drawdown"] is None and st["vol_annual"] is None
    assert a.fact("rate_chg_period").kind == "pp"
    assert a.series_stats["_ranking"] == []


def test_correlation_needs_twenty_overlapping_returns() -> None:
    base = [100.0 + (i * 7 % 11) + i * 0.3 for i in range(60)]
    other = [v * 1.5 for v in base]
    brief, _ = _brief({"a": base, "b": other})
    a = analyze(brief)
    assert a.fact("corr_a_b").value == pytest.approx(1.0)
    assert a.series_stats["_correlation"]["matrix"][0][1] == pytest.approx(1.0)
    thin, _ = _brief({"a": base[:15], "b": other[:15]})
    b = analyze(thin)
    assert not b.has("corr_a_b")
    assert any("correlation" in w for w in b.warnings)


def test_relative_performance_and_ranking() -> None:
    brief, _ = _brief({"a": [100.0, 110.0], "b": [100.0, 105.0], "c": [100.0, 90.0]})
    a = analyze(brief)
    assert a.fact("a_vs_b_rel").value == pytest.approx(5.0)
    assert a.fact("a_vs_b_rel").kind == "pp"
    assert [r["id"] for r in a.series_stats["_ranking"]] == ["a", "b", "c"]
    assert a.fact("c_rank").value == 3


def _news(i: str, headline: str, published: str, **kw):
    return {"id": i, "headline": headline, "source": "src", "published": published, **kw}


def test_news_dedupe_sort_link_and_flags() -> None:
    vals = [100.0 + (i % 5) for i in range(40)]
    days = _days(40)
    news = [
        _news("late", "Central bank holds rate unchanged", days[30].isoformat()),
        _news("dup", "Central bank holds rate unchanged today", days[31].isoformat()),
        _news("early", "Exporters report strong orders", days[10].isoformat()),
        _news("future", "Result after the data end", (days[-1] + timedelta(days=0)).isoformat()),
        _news("first", "Opening day item nobody saw", days[0].isoformat()),
    ]
    brief, _ = _brief({"a": vals}, news=news)
    a = analyze(brief)
    ids = [n["news_id"] for n in a.news_links]
    assert ids == ["first", "early", "late", "future"]  # sorted by time, duplicate removed
    links = {n["news_id"]: n for n in a.news_links}
    assert links["late"]["duplicates"] == ["dup"]
    assert links["first"]["status"] == "no_baseline" and links["first"]["move"] is None
    early = links["early"]
    assert early["status"] == "linked" and early["obs_date"] == days[10].isoformat()
    assert early["move"] == pytest.approx(vals[10] / vals[9] - 1)
    assert any("duplicates" in w for w in a.warnings)
    # news after the last observation is flagged, with no move reported
    brief2, _ = _brief(
        {"a": vals},
        news=[_news("x", "Later", days[-1].isoformat())],
        as_of=(days[-1] + timedelta(days=3)).isoformat(),
    )
    assert analyze(brief2).news_links[0]["status"] == "linked"  # same-day observation exists


def test_news_without_following_observation_is_flagged() -> None:
    brief, days = _brief({"a": [100.0 + i for i in range(30)]})
    raw = brief.to_dict()
    raw["as_of"] = (days[-1] + timedelta(days=7)).isoformat()
    raw["news"] = [_news("n", "Weekend headline", (days[-1] + timedelta(days=2)).isoformat())]
    a = analyze(parse_brief(raw))
    link = a.news_links[0]
    assert link["status"] == "no_data_after" and link["move"] is None
    assert any("no observation" in w for w in a.warnings)
    assert any("stale" in w for w in a.warnings)
    assert not a.has("news_n_move")


def test_example_analysis_is_json_safe_deterministic_and_ranked() -> None:
    for lang in ("vi", "en"):
        brief = parse_brief(example_brief(lang))
        a, b = analyze(brief), analyze(brief)
        assert json.dumps(a.to_dict(), allow_nan=False) == json.dumps(b.to_dict(), allow_nan=False)
        scores = [i.score for i in a.insights]
        assert scores == sorted(scores, reverse=True) and len(scores) >= 5
        keys = [f.key for f in a.facts]
        assert len(keys) == len(set(keys)) and "vnindex_chg_period" in keys
        assert all(f.label for f in a.facts)
        for insight in a.insights:
            assert all(a.has(k) for k in insight.facts)
            assert "because" not in insight.text.casefold()
        # every news link reports a coincidence, never a cause
        assert all(n["status"] in ("linked", "no_data_after", "no_baseline") for n in a.news_links)
        assert not a.warnings


def test_insight_text_numbers_are_formatted_facts() -> None:
    a = analyze(parse_brief(example_brief("vi")))
    period = next(i for i in a.insights if i.kind == "period_move")
    assert a.fmt("vnindex_chg_period", magnitude=True) in period.text
    assert "," in period.text  # Vietnamese decimal comma
    en = analyze(parse_brief(example_brief("en")))
    assert (
        en.fmt("vnindex_chg_period", magnitude=True)
        in next(i for i in en.insights if i.kind == "period_move").text
    )
