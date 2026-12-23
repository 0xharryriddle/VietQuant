"""Search accounting: trial ledger, deflated verdicts, PBO, lockbox, sweep/lab/CLI integration."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sqlite3
import statistics
import subprocess
import sys
import warnings
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace
from typing import Any

import pytest

from vietquant import analytics
from vietquant.cli.study import add_study_parser, run_study
from vietquant.core.domain import Bar
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.research.study import (
    LockboxSpent,
    Study,
    StudyError,
    _fingerprint_v0_4,
    equity_returns,
    list_studies,
)
from vietquant.stats.overfitting import cscv

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "experiments.db"


def _noise(seed: int, n: int = 250, mean: float = 0.0, sd: float = 0.01) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(mean, sd) for _ in range(n)]


_DAY = 86_400 * 10**9
_MONDAY = int(datetime(2022, 1, 3, tzinfo=UTC).timestamp()) * 10**9


def _days(n: int, step: int = _DAY) -> list[int]:
    """``n`` stamps ``step`` apart from Monday 3 January 2022 (UTC)."""
    return [_MONDAY + i * step for i in range(n)]


def _market(days: int = 120) -> MarketData:
    _, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=days, seed=11
    )
    return MarketData.from_bars(bars)


# ---------------------------------------------------------------------- significance


def test_pure_noise_search_is_not_significant(db: Path) -> None:
    study = Study.open("noise", path=db, hypothesis="nothing works")
    for seed in range(300):
        study.record(_noise(seed), config={"seed": seed}, source="sweep", label=f"s{seed}")
    report = study.report()
    assert report.n_trials == 300
    assert report.best is not None and report.best["annualized_sharpe"] > 2.0
    assert report.verdict == "not_significant"
    assert report.deflated_sharpe is not None and report.deflated_sharpe < 0.95
    # the same best trial judged alone (no search accounting) looks significant
    best = max(study.trials(), key=lambda t: t.sharpe)
    alone = analytics.probabilistic_sharpe_ratio(
        best.sharpe, 0.0, best.n_obs, best.skew, best.kurtosis
    )
    assert alone is not None and alone > 0.95
    assert report.pbo is not None and 0.0 <= report.pbo <= 1.0
    assert report.pbo_detail["n_aligned_trials"] == 300
    json.dumps(report.to_dict(), allow_nan=False)


def test_strong_signal_with_few_trials_is_significant(db: Path) -> None:
    study = Study.open("signal", path=db)
    study.record(_noise(1, 500, mean=0.002), config={"v": "real"}, label="real")
    for seed in (2, 3):
        study.record(_noise(seed, 500), config={"v": seed}, label=f"noise{seed}")
    report = study.report()
    assert report.verdict == "significant"
    assert report.best["label"] == "real"
    assert report.deflated_sharpe >= 0.95


def test_insufficient_with_one_trial_or_short_series(db: Path) -> None:
    study = Study.open("tiny", path=db)
    assert study.report().verdict == "insufficient"
    study.record(_noise(1, 250, mean=0.01), config=1)
    assert study.report().verdict == "insufficient"
    short = Study.open("short", path=db)
    short.record(_noise(1, 10), config=1)
    short.record(_noise(2, 10), config=2)
    assert short.report().verdict == "insufficient"


def test_every_source_counts_and_duplicates_are_noted(db: Path) -> None:
    study = Study.open("mixed", path=db)
    study.record(_noise(1), config={"a": 1}, source="user")
    study.record(_noise(2), config={"a": 1}, source="agent", kind="agent")
    study.record(_noise(3), config={"a": 2}, source="sweep", kind="sweep")
    report = study.report()
    assert report.n_trials == 3 and report.n_unique_configs == 2
    assert report.by_source == {"user": 1, "agent": 1, "sweep": 1}
    assert any("more than once" in note for note in report.notes)


def test_record_validates_input(db: Path) -> None:
    study = Study.open("bad", path=db)
    with pytest.raises(StudyError, match="at least 2"):
        study.record([0.1], config=1)
    with pytest.raises(StudyError, match="finite"):
        study.record([0.1, float("nan")], config=1)
    with pytest.raises(StudyError, match="kind"):
        study.record([0.1, 0.2], config=1, kind="magic")
    with pytest.raises(StudyError, match="increasing"):
        study.record([0.1, 0.2], config=1, timestamps=[5, 5])
    assert study.n_trials == 0


# ---------------------------------------------------------------------- persistence


def test_trials_persist_across_open_and_processes(db: Path) -> None:
    first = Study.open("persist", path=db, hypothesis="h")
    first.record(_noise(1), config={"x": 1}, label="a", timestamps=list(range(1, 251)))
    again = Study.open("persist", path=db)
    assert again.n_trials == 1
    (trial,) = again.trials()
    assert trial.label == "a" and trial.timestamps[0] == 1 and len(trial.returns) == 250
    code = (
        "import sys; from vietquant.research.study import Study;"
        "s = Study.open('persist', path=sys.argv[1]);"
        "s.record([0.01, -0.02, 0.03], config={'x': 2}, source='agent', kind='agent');"
        "print(s.n_trials)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(db)], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "2"
    assert Study.open("persist", path=db).n_trials == 2
    assert Study.open("persist", path=db).report().hypothesis == "h"
    assert [s["name"] for s in list_studies(db)] == ["persist"]


def test_open_without_create_rejects_unknown(db: Path) -> None:
    with pytest.raises(StudyError, match="no study"):
        Study.open("ghost", path=db, create=False)


# ---------------------------------------------------------------------- PBO


def test_diagnostic_is_unchanged_but_not_publishable_after_contamination(db: Path, capsys) -> None:
    study = Study.open("diagnostic", path=db)
    data = _market()
    start = study.seal(data.timeline[80])
    study.research_view(data)
    for k, drift in enumerate([0.008, 0.0, -0.001]):
        study.record(_noise(k, 80, drift), config=k, timestamps=data.timeline[:80])
    clean = study.report()
    assert clean.verdict == "significant" and clean.eligibility == "eligible_within_record"
    study.open_lockbox(data, _evaluate, config=0)
    study.open_lockbox(data, _evaluate, config=1, force=True)
    spent = study.report()
    assert spent.eligibility == "blocked" and "contaminated" in spent.eligibility_reasons
    assert spent.deflated_sharpe == clean.deflated_sharpe
    assert _cli(["study", "--db", str(db), "report", "diagnostic"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "BLOCKED" in lines[0] and "SIGNIFICANT" not in lines[0]
    assert data.timeline[80] == start
    study.record(_noise(77, 80), timestamps=data.timeline[1:81], config=7)
    assert {"contaminated", "after_open", "touching_lockbox", "incomplete_cohort"} <= set(
        study.report().eligibility_reasons
    )


def test_one_database_cannot_certify_the_same_holdout_as_fresh_twice(db: Path) -> None:
    data = _market()
    first, retry = [Study.open(name, path=db) for name in ("a", "b")]
    for study in first, retry:
        study.seal(data.timeline[70])
        study.research_view(data)
    first.open_lockbox(data, _evaluate, config=1)
    assert "lockbox_reused" in retry.report().eligibility_reasons
    retry.open_lockbox(data, _evaluate, config=2)
    for study in first, retry:
        report = study.report()
        assert report.eligibility == "blocked" and report.lockbox["used_in_other_study"]


@pytest.mark.parametrize("shift, longer", [(1, False), (-1, False), (0, True)])
def test_a_lockbox_shifted_by_a_bar_or_one_bar_longer_is_still_reused(
    db: Path, shift: int, longer: bool
) -> None:
    data = _market()
    stamps = data.timeline
    shorter = data.between(stamps[0], stamps[-2])
    first = Study.open("first", path=db)
    first.seal(stamps[70])
    first.research_view(shorter)
    first.open_lockbox(shorter, _evaluate, config=1)
    retry = Study.open("retry", path=db)
    retry.seal(stamps[70 + shift])
    view = data if longer else shorter
    retry.research_view(view)
    report = retry.report(include_snooping=False)
    assert report.eligibility == "blocked" and "lockbox_reused" in report.eligibility_reasons
    assert report.lockbox["reused_with"] == ["first"]
    reasons = report.lockbox["reuse_reasons"]["first"]
    assert {r.split(":")[0] for r in reasons} == {"AAA", "BBB"}
    assert all("the sampled returns match" in r for r in reasons)
    assert any("also opened in another study on overlapping dates" in n for n in report.notes)
    retry.open_lockbox(view, _evaluate, config=2)
    assert first.report(include_snooping=False).lockbox["reused_with"] == ["retry"]


def test_other_symbols_or_an_earlier_period_are_not_the_same_lockbox(db: Path) -> None:
    data = _market()
    stamps = data.timeline
    first = Study.open("first", path=db)
    first.seal(stamps[70])
    first.research_view(data)
    first.open_lockbox(data, _evaluate, config=1)
    earlier = Study.open("earlier", path=db)
    earlier.seal(stamps[40])
    earlier.research_view(data.between(stamps[0], stamps[69]))
    _, bars = synthetic_universe(
        ["CCC"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=120, seed=11
    )
    other = Study.open("other", path=db)
    other.seal(stamps[70])
    other.research_view(MarketData.from_bars(bars))
    for study in earlier, other:
        assert not study.report(include_snooping=False).lockbox["used_in_other_study"]


def _rescaled(data: MarketData, factor: Decimal) -> MarketData:
    """Every price times ``factor`` at 4 decimals: a series re-adjusted for a split."""

    def scale(price: Decimal) -> Decimal:
        return (price * factor).quantize(Decimal("0.0001"))

    return MarketData.from_bars(
        replace(b, open=scale(b.open), high=scale(b.high), low=scale(b.low), close=scale(b.close))
        for symbol in data.symbols
        for b in data.rows(symbol)
    )


def _restamped(data: MarketData, shift: int = 0, suffix: str = "", every: int = 1) -> MarketData:
    """``data`` with bars ``shift`` ns later, ``suffix`` added to each symbol, every n-th bar."""
    return MarketData.from_bars(
        replace(b, symbol=b.symbol + suffix, ts_ns=b.ts_ns + shift)
        for symbol in data.symbols
        for b in list(data.rows(symbol))[::every]
    )


def test_a_lockbox_is_other_data_only_when_every_symbol_shows_it(db: Path) -> None:
    data = _market()  # AAA and BBB, seed 11, 120 days from 2020-01-01
    stamps = data.timeline
    first = Study.open("first", path=db)
    first.seal(stamps[70])
    first.research_view(data)
    first.open_lockbox(data, _evaluate, config=1)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    reseeded = MarketData.from_bars(
        synthetic_universe(["AAA", "BBB"], start=start, periods=120, seed=12)[1]
    )
    longer = MarketData.from_bars(
        synthetic_universe(["AAA", "BBB"], start=start, periods=400, seed=13)[1]
    )
    views = {
        "adjusted": (stamps[70], _rescaled(data, Decimal(1) / Decimal(3))),
        "at_close": (stamps[71], _restamped(data, shift=_DAY)),
        "renamed": (stamps[70], _restamped(data, suffix=".VN")),
        "weekly": (stamps[70], _restamped(data, every=7)),
        # AAA is the same data, BBB other data: one reused symbol is enough
        "one_symbol": (
            stamps[70],
            MarketData.from_bars([*data.rows("AAA"), *reseeded.rows("BBB")]),
        ),
        # one lockbox bar per symbol: too few shared points to tell the data apart
        "last_bar": (stamps[119], reseeded),
        "reseeded": (stamps[70], reseeded),
        "reseeded_longer": (stamps[70], longer),
        "reseeded_bbb": (stamps[70], MarketData.from_bars(reseeded.rows("BBB"))),
    }
    reasons = {}
    for name, (seal, view) in views.items():
        study = Study.open(name, path=db)
        study.seal(seal)
        study.research_view(view)
        reasons[name] = study.report(include_snooping=False).lockbox["reuse_reasons"]
    assert {name: sorted(found) for name, found in reasons.items()} == {
        **{name: ["first"] for name in list(views)[:6]},
        **{name: [] for name in list(views)[6:]},
    }
    assert reasons["at_close"]["first"][0].startswith("AAA: the sampled returns match")
    assert reasons["renamed"]["first"][0].startswith("AAA.VN has returns almost equal to AAA")
    assert "bar spacing differs" in reasons["weekly"]["first"][0]
    assert [r.split(":")[0] for r in reasons["one_symbol"]["first"]] == ["AAA"]
    assert "sampled bars are shared (need 8)" in reasons["last_bar"]["first"][0]


def test_trials_and_the_lockbox_take_the_clock_of_their_bars(db: Path) -> None:
    week = 7 * 86_400 * 10**9
    study = Study.open("clock", path=db)
    weekly = study.record(_noise(1, 60), config=1, timestamps=[week * k for k in range(1, 61)])
    assert weekly.periods_per_year == 52
    assert study.record(_noise(2, 60), config=2).periods_per_year == 252  # no timestamps
    study.record_batch([{"returns": _noise(3, 60), "config": 3, "timestamps": range(60)}])
    assert study.trials()[-1].periods_per_year == 252  # bar numbers are not times

    data = _market()
    for name, clock in (("alone", None), ("recorded", 365)):
        study = Study.open(name, path=db)
        study.seal(data.timeline[80])
        if clock is not None:
            stamps = data.timeline[:80]
            study.record(_noise(4, 80), config=4, timestamps=stamps, periods_per_year=clock)
        opened = study.open_lockbox(data, _evaluate, config=0)
        assert opened.periods_per_year == (clock or 252)  # the trials' clock, else the bars'


def test_the_lockbox_clock_follows_its_own_bars(db: Path) -> None:
    daily = _market(400)  # synthetic bars on all seven days
    weekly = _restamped(daily, every=7)
    week = 7 * _DAY

    def opened(name: str, data: MarketData, trial: dict[str, Any]) -> Any:
        study = Study.open(name, path=db)
        study.seal(data.timeline[30])
        study.record(_noise(1, 30), config=1, **trial)
        return study.open_lockbox(data, _evaluate, config=0)

    # weekly trials do not set the clock of daily lockbox bars
    stamps = [daily.timeline[0] + week * k for k in range(30)]
    with pytest.warns(UserWarning, match="every day of the week"):
        result = opened("weekly_trials", daily, {"timestamps": stamps, "periods_per_year": 52})
    assert result.periods_per_year == 252
    assert result.annualized_sharpe == pytest.approx(result.sharpe * math.sqrt(252))
    # nor does an unstamped trial at 252 set that of weekly lockbox bars
    result = opened("unstamped", weekly, {"periods_per_year": 252})
    assert result.periods_per_year == 52


def test_trials_on_the_same_bars_compare_whatever_clock_they_were_given(db: Path) -> None:
    def single_cohort(name: str, stamps: list[int], clocks: tuple[int, ...]) -> Any:
        study = Study.open(name, path=db)
        for k, clock in enumerate(clocks):
            returns = _noise(k, len(stamps), 0.002 * k)
            study.record(returns, config=k, timestamps=stamps, periods_per_year=clock)
        report = study.report(include_snooping=False)
        assert "mixed_clocks_or_bases" not in report.eligibility_reasons, name
        assert len(report.cohorts) == 1, name
        return report

    # Real 7-day daily bars: the lab gives 365, Study.record and fast.sweep 252.
    stamps = _days(300)
    report = single_cohort("seven_day", stamps, (252, 365, 252))
    cohort = report.cohorts[0]
    assert (cohort["spacing"], cohort["clocks"], cohort["periods_per_year"]) == (
        "daily",
        [252, 365],
        365,  # the clock of daily bars on every day of the week
    )
    best = _noise(2, 300, 0.004)
    per_period = statistics.mean(best) / statistics.stdev(best)
    assert report.best["annualized_sharpe"] == pytest.approx(per_period * math.sqrt(365))
    assert any("clocks of 252 and 365" in n and "annualised with 365" in n for n in report.notes)
    # Weekly bars: the best trial was stored at the old default of 252, another one at 52.
    report = single_cohort("weekly", _days(150, 7 * _DAY), (52, 252, 252))
    assert report.cohorts[0]["periods_per_year"] == 52
    per_period = statistics.mean(best[:150]) / statistics.stdev(best[:150])
    assert report.best["annualized_sharpe"] == pytest.approx(per_period * math.sqrt(52))
    # Weekday daily bars beside a longer 7-day series: the best trial keeps its own clock.
    weekdays = [t for t in _days(280) if (t - _MONDAY) // _DAY % 7 < 5]
    study = Study.open("weekdays", path=db)
    study.record(_noise(3, 300), config="crypto", timestamps=_days(300), periods_per_year=365)
    study.record(best[:200], config="stock", timestamps=weekdays, periods_per_year=252)
    report = study.report(include_snooping=False)
    assert report.cohorts[0]["clocks"] == [252, 365]
    per_period = statistics.mean(best[:200]) / statistics.stdev(best[:200])
    assert report.best["annualized_sharpe"] == pytest.approx(per_period * math.sqrt(252))


@pytest.mark.parametrize(
    "slow, fast",
    [((_DAY, 252), (_DAY // 2, 504)), ((3_600 * 10**9, 8_760), (1_800 * 10**9, 17_520))],
)
def test_two_timeframes_in_one_study_are_not_pooled(
    db: Path, slow: tuple[int, int], fast: tuple[int, int]
) -> None:
    # daily against two bars a day, hourly against half-hourly: average gaps differ by 2
    study = Study.open("timeframes", path=db)
    for k, (step, clock) in enumerate((slow, fast)):
        returns = _noise(k, 200, 0.002 * (k == 0))
        study.record(returns, config=k, timestamps=_days(200, step), periods_per_year=clock)
    report = study.report(include_snooping=False)
    assert [c["n_trials"] for c in report.cohorts] == [1, 1]
    assert "mixed_clocks_or_bases" in report.eligibility_reasons and report.best is None


def test_clock_warnings_point_at_the_recording_call_and_reports_raise_none(db: Path) -> None:
    study = Study.open("rows", path=db)
    with pytest.warns(UserWarning, match="nanoseconds") as caught:
        study.record(_noise(1, 60), config=1, timestamps=range(60))  # row numbers, not times
        study.record_batch([{"returns": _noise(2, 60), "config": 2, "timestamps": range(60)}])
    assert len(caught) == 2 and {w.filename for w in caught} == {__file__}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        study.report(include_snooping=False)


def test_record_backtest_takes_the_clock_record_takes(db: Path) -> None:
    study = Study.open("backtest", path=db)
    rng = random.Random(4)
    equity = [100.0]
    for _ in range(59):
        equity.append(equity[-1] * (1 + rng.gauss(0, 0.01)))
    seven_day = SimpleNamespace(equity=equity, timestamps=_days(60), flows=())
    with pytest.warns(UserWarning, match="every day of the week"):
        assert study.record_backtest(seven_day, config=1).periods_per_year == 252
    weekdays = [t for t in _days(84) if (t - _MONDAY) // _DAY % 7 < 5]
    result = SimpleNamespace(equity=equity, timestamps=weekdays, flows=())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert study.record_backtest(result, config=2).periods_per_year == 252
        trial = study.record_backtest(seven_day, config=3, periods_per_year=365)
    assert trial.periods_per_year == 365


def test_lockbox_opens_recorded_without_a_sample_count_on_overlapping_dates(db: Path) -> None:
    data = _market()
    stamps = data.timeline
    first = Study.open("first", path=db)
    first.seal(stamps[70])
    first.open_lockbox(data, _evaluate, config=1)
    reseeded = MarketData.from_bars(
        synthetic_universe(
            ["AAA", "BBB"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=120, seed=12
        )[1]
    )

    def reasons(name: str, seal: int, view: MarketData) -> dict[str, list[str]]:
        study = Study.open(name, path=db)
        study.seal(seal)
        study.research_view(view)
        return study.report(include_snooping=False).lockbox["reuse_reasons"]

    with sqlite3.connect(db) as conn:  # an opening stored without a return sample
        conn.execute("UPDATE study_lockbox_events SET sample = NULL")
    assert reasons("no_sample", stamps[70], reseeded) == {
        "first": ["AAA, BBB: recorded without a return sample, so the data cannot be compared"]
    }
    with sqlite3.connect(db) as conn:  # ... and without its symbols and dates
        conn.execute(
            "UPDATE study_lockbox_events SET symbols = NULL, first_ns = NULL, last_ns = NULL"
        )
    # nothing says whether that was the same data: a caution, not a blocker
    assert reasons("no_span", stamps[70], reseeded) == {}
    report = Study.open("no_span", path=db).report(include_snooping=False)
    assert report.lockbox["reuse_unknown"] == ["first"]
    assert "lockbox_reuse_unknown" in report.eligibility_reasons
    assert "lockbox_reused" not in report.eligibility_reasons
    assert reasons("same", stamps[70], data) == {"first": ["the same lockbox data"]}
    assert reasons("earlier", stamps[40], data.between(stamps[0], stamps[69])) == {}


def test_a_lockbox_researched_before_the_upgrade_opens_with_its_unchanged_data(db: Path) -> None:
    # VietQuant 0.4.0 stored this digest; the value was computed with its released registry.
    day, start = 86_400 * 10**9, 1_641_168_000 * 10**9
    pinned = MarketData.from_bars(
        [
            Bar("VNM", start, *map(Decimal, ("70.50", "71.20", "70.10", "71.00", "1000"))),
            Bar("VNM", start + day, *map(Decimal, ("71.00", "71.90", "70.80", "71.80", "1500.0"))),
            Bar("FPT", start, *map(Decimal, ("95.1", "96", "94.75", "95.5", "200"))),
            Bar("FPT", start + day, *map(Decimal, ("95.5", "97.25", "95.5", "97", "250"))),
        ]
    )
    assert _fingerprint_v0_4(pinned) == (
        "e9050b8d7513f456934567c5d267c92e37745193db1bb90e1d993bb86f77d648"
    )
    data = _market()
    stamps = data.timeline
    legacy = _fingerprint_v0_4(data.between(stamps[70], stamps[-1]))
    for name in ("old", "unchanged", "changed"):
        Study.open(name, path=db).seal(stamps[70])
    with sqlite3.connect(db) as conn:  # what 0.4.0 left: research hashes and one opening
        conn.execute("UPDATE studies SET lockbox_hash = ?", (legacy,))
        conn.execute(
            "INSERT INTO study_lockbox_events (study, opened_at, forced, status, start_ns,"
            " config_hash, data_hash) VALUES ('old', '2024-01-01T00:00:00+00:00', 0, 'ok', ?,"
            " 'c', ?)",
            (stamps[70], legacy),
        )
    unchanged = Study.open("unchanged", path=db)
    unchanged.research_view(data)
    unchanged.open_lockbox(data, _evaluate, config=1)
    box = unchanged.report(include_snooping=False).lockbox
    assert not box["data_changed"] and box["data_hash_at_research"] == box["data_hash_at_open"]
    # the old opening is recognised as exactly these bars, not an unknown overlap
    assert box["reuse_reasons"]["old"] == ["the same lockbox data"]
    assert box["reuse_unknown"] == []
    changed = Study.open("changed", path=db)
    changed.open_lockbox(_rescaled(data, Decimal(2)), _evaluate, config=1)
    assert changed.report(include_snooping=False).lockbox["data_changed"]


def _walk(symbol: str, stamps: Sequence[int], seed: int, noise: float = 0.0) -> list[Bar]:
    """Hourly-sized random-walk bars; ``noise`` perturbs each reported price (another vendor)."""
    rng, quote = random.Random(seed), random.Random(seed + 1000)
    price, bars = 100.0, []
    for ts in stamps:
        before = price
        price *= math.exp(rng.gauss(0, 0.004))
        o, c = (Decimal(f"{p * (1 + quote.gauss(0, noise)):.4f}") for p in (before, price))
        bars.append(Bar(symbol, ts, o, max(o, c), min(o, c), c, Decimal(1000)))
    return bars


def test_the_same_bars_shifted_in_time_or_renamed_with_vendor_noise_are_reused(db: Path) -> None:
    hour = 3_600 * 10**9
    hours = [_MONDAY + k * hour for k in range(600)]
    bars = _walk("BTC", hours, 1)
    first = Study.open("first", path=db)
    first.seal(hours[400])
    first.open_lockbox(MarketData.from_bars(bars), _evaluate, config=1)
    views = {
        "utc7": [replace(b, ts_ns=b.ts_ns + 7 * hour) for b in bars],  # read as UTC+7
        "two_bars_later": [replace(b, ts_ns=b.ts_ns + 2 * hour) for b in bars],
        "renamed_noisy": _walk("BTC.X", hours, 1, noise=0.0001),
        "other": _walk("BTC", hours, 2),
    }
    reasons = {}
    for name, view in views.items():
        study = Study.open(name, path=db)
        study.seal(hours[400])
        study.research_view(MarketData.from_bars(view))
        reasons[name] = study.report(include_snooping=False).lockbox["reuse_reasons"]
    assert reasons["other"] == {}
    shifted = r"BTC: \d+ sampled returns are equal with stamps 7 hours apart"
    assert re.fullmatch(shifted, reasons["utc7"]["first"][0])
    assert reasons["two_bars_later"]["first"][0].endswith("with stamps 2 hours apart")
    assert reasons["renamed_noisy"]["first"][0].startswith("BTC.X has returns almost equal to BTC")


def test_reuse_reasons_keep_three_per_study_and_count_the_rest(db: Path) -> None:
    _, bars = synthetic_universe(
        [f"S{k}" for k in range(5)], start=datetime(2020, 1, 1, tzinfo=UTC), periods=120, seed=11
    )
    data = MarketData.from_bars(bars)
    first = Study.open("first", path=db)
    first.seal(data.timeline[70])
    first.open_lockbox(data, _evaluate, config=1)
    retry = Study.open("retry", path=db)
    retry.seal(data.timeline[70])
    retry.research_view(_rescaled(data, Decimal(1) / Decimal(3)))  # every symbol matches
    report = retry.report(include_snooping=False)
    box = json.loads(json.dumps(report.to_dict()))["lockbox"]
    assert [r.split(":")[0] for r in box["reuse_reasons"]["first"]] == ["S0", "S1", "S2"]
    assert box["reuse_reason_counts"] == {"first": 5}
    assert any("and 2 more" in note for note in report.notes)


def test_another_seed_with_a_short_lockbox_is_other_data(db: Path) -> None:
    data = _market()
    stamps = data.timeline
    first = Study.open("first", path=db)
    first.seal(stamps[105])  # 15 lockbox bars
    first.open_lockbox(data, _evaluate, config=1)
    _, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=120, seed=12
    )
    other = Study.open("other", path=db)
    other.seal(stamps[105])
    other.research_view(MarketData.from_bars(bars))
    assert other.report(include_snooping=False).lockbox["reused_with"] == []


def test_honest_trials_on_one_kind_of_bar_share_a_cohort(db: Path) -> None:
    weekdays = [t for t in _days(420) if (t - _MONDAY) // _DAY % 7 < 5]
    hour = 3_600 * 10**9
    sessions = [t + offset for t in weekdays for offset in (9 * hour // 2, 31 * hour // 4)]
    months = [
        int(datetime(2010 + k // 12, k % 12 + 1, 28, tzinfo=UTC).timestamp()) * 10**9
        for k in range(120)
    ]
    cases = {
        "unstamped": [(weekdays, 252), (None, 252)],
        "two_bars_a_session": [(sessions, 504), (sessions[1:], 504)],
        "trade_days_only": [(weekdays, 252), (weekdays[::2], 252)],
        "monthly": [(months, 12), (months[30:], 12)],
    }
    for name, trials in cases.items():
        study = Study.open(name, path=db)
        for k, (stamps, clock) in enumerate(trials):
            returns = _noise(k, len(stamps) if stamps else len(weekdays))
            study.record(returns, config=k, timestamps=stamps, periods_per_year=clock)
        report = study.report(include_snooping=False)
        assert len(report.cohorts) == 1 and report.cohorts[0]["n_trials"] == 2, name
        assert report.eligibility == "limited" and report.deflated_sharpe is not None, name


def test_identical_trials_are_never_a_selected_subset(db: Path) -> None:
    for seed in range(20):  # one trial recorded twice, as a rerun under another label
        returns = _noise(seed, 250, 0.0005)
        study = Study.open(f"twice{seed}", path=db)
        study.record(returns, config={"cost": 0})
        study.record(returns, config={"cost": 0, "seed": 2})
        assert study.report(include_snooping=False).trial_dispersion is None


def test_late_seal_or_deleted_last_row_blocks_interpretation(db: Path) -> None:
    study = Study.open("late", path=db)
    for k in range(3):
        study.record(_noise(k), config=k, timestamps=range(250))
    study.seal(300)
    assert "late_seal" in study.report().eligibility_reasons
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM study_trials WHERE study='late' AND seq=3")
    assert "ledger_gap" in study.report().eligibility_reasons
    assert Study.open("late", path=db).record(_noise(4), config=4).seq == 4
    assert "ledger_gap" in study.report().eligibility_reasons


def test_missing_timestamps_limit_a_sealed_study_even_for_high_dsr(db: Path) -> None:
    study = Study.open("unstamped", path=db)
    study.seal(1000)
    study.record(_noise(9, mean=0.005), config=0)
    study.record(_noise(10), config=1)
    report = study.report()
    assert report.verdict == "significant"
    assert report.eligibility == "limited" and "unstamped" in report.eligibility_reasons


@pytest.mark.parametrize(
    "step, ppy, hurdle",
    [(7 * _DAY, 52, 0.0), (_DAY, 252, 0.05), (_DAY, 252, [0.001] * 48)],
)
def test_no_pooled_winner_across_incompatible_clocks_or_rates(db, step, ppy, hurdle) -> None:
    # daily trials against weekly ones, or against a nonzero hurdle
    study = Study.open("mixed", path=db)
    for k in range(2):
        study.record(_noise(k, 48), config=k, timestamps=_days(48), periods_per_year=252)
    study.record(
        _noise(8, 48, 0.01),
        config=8,
        timestamps=_days(48, step),
        periods_per_year=ppy,
        risk_free=hurdle,
    )
    report = study.report()
    assert report.n_trials == 3 and report.eligibility == "blocked"
    assert report.verdict == "insufficient" and report.best is None
    assert report.deflated_sharpe is report.pbo is report.snooping is None
    assert [c["n_trials"] for c in report.cohorts] == [2, 1]


def test_old_trials_have_no_inferred_return_basis(db: Path) -> None:
    study = Study.open("v1", path=db)
    trial = study.record(_noise(1), config={"risk_free": 0.05})
    with sqlite3.connect(db) as conn:
        conn.execute("ALTER TABLE study_trials DROP COLUMN risk_free")
        conn.execute("ALTER TABLE studies DROP COLUMN sealed_after")
        conn.execute("ALTER TABLE studies DROP COLUMN last_seq")
    reopened = Study.open("v1", path=db)
    (old,) = reopened.trials()
    assert old.return_basis == "unknown" and old.config_hash == trial.config_hash
    assert old.returns == trial.returns and old.sharpe == trial.sharpe
    assert "unknown_basis" in reopened.report().eligibility_reasons
    reopened.record(_noise(2), config=2)
    assert reopened.report().best is None


def test_cash_interest_is_not_skill_over_the_same_hurdle(db: Path) -> None:
    cash = [0.05 * days / 365 for days in [1, 1, 1, 1, 3] * 100]
    study = Study.open("carry", path=db)
    raw = Study.open("raw", path=db)
    for ledger, hurdle in [(study, 0.05), (raw, 0.0)]:
        ledger.record(cash, config="cash", timestamps=range(500), risk_free=hurdle)
        ledger.record(_noise(2, 500), config="noise", timestamps=range(500), risk_free=hurdle)
    assert raw.trials()[0].annualized_sharpe > 25
    adjusted = study.trials()[0]
    assert adjusted.annualized_sharpe == pytest.approx(
        (statistics.mean(cash) - 0.05 / 252) / statistics.stdev(cash) * math.sqrt(252)
    )
    assert adjusted.annualized_sharpe < 0 and adjusted.returns == tuple(cash)
    assert study.report().verdict == "not_significant"
    assert raw.report().eligibility == "limited"
    with pytest.raises(StudyError, match="risk_free"):
        study.record(cash, config=3, risk_free=[0.01])
    with pytest.raises(StudyError, match="finite"):
        study.record(cash, config=4, risk_free=float("inf"))


def test_series_rate_applies_to_all_statistical_diagnostics_not_capital(db):
    rates = [0.01, -0.008] * 50
    gross, net = (Study.open(label, path=db) for label in ("series", "net"))
    for seed in range(4):
        values = _noise(seed, 100)
        gross.record(values, config=seed, risk_free=rates)
        net.record([r - f for r, f in zip(values, rates, strict=True)], config=seed)
    a, b = gross.report(), net.report()
    assert a.best["return_basis"] == "excess_series"
    assert a.deflated_sharpe == b.deflated_sharpe and a.pbo == b.pbo and a.snooping == b.snooping
    assert gross.trials()[0].returns != net.trials()[0].returns
    gross.record(_noise(5, 100), config=5, risk_free=list(reversed(rates)))
    assert gross.report().best is None


def test_a_promoted_top_five_is_flagged_as_selected_and_seen_before(db: Path) -> None:
    # 200 noise trials explored, the best five recorded again in a "confirm" study.
    returns = [_noise(7000 + k, 252) for k in range(200)]
    stamps = list(range(252))
    explore = Study.open("explore", path=db)
    explore.record_batch(
        [{"returns": r, "config": {"i": i}, "timestamps": stamps} for i, r in enumerate(returns)]
    )
    confirm = Study.open("confirm", path=db)
    top = sorted(range(200), key=lambda i: -analytics.sharpe_ratio(returns[i], 1))
    for i in top[:5]:
        confirm.record(returns[i], config={"i": i}, timestamps=stamps)
    first = explore.report(include_snooping=False)
    assert first.verdict == "not_significant" and first.seen_elsewhere["n_trials"] == 0
    assert not first.trial_dispersion["low"]
    report = confirm.report(include_snooping=False)
    # The reported deflated probability stays; the spread expected of five unskilled trials,
    # about 1/(T-1) as their returns are nearly uncorrelated, shows what it hides.
    assert report.verdict == "significant"
    assert report.deflated_sharpe == pytest.approx(0.989, abs=1e-3)
    spread = report.trial_dispersion
    assert spread["low"] and spread["noise_variance"] == pytest.approx(1 / 251, rel=0.05)
    assert spread["deflated_sharpe_at_floor"] == pytest.approx(0.934, abs=5e-3)
    assert {"low_trial_dispersion", "seen_in_other_study"} <= set(report.eligibility_reasons)
    assert report.eligibility == "limited"
    assert report.seen_elsewhere == {"n_trials": 5, "studies": {"explore": 200}}
    assert any("5 of 5 trials were recorded earlier" in note for note in report.notes)
    assert "expected of unskilled trials; at the expected spread" in report.format()


def test_a_complete_sweep_of_correlated_cells_is_not_a_selected_subset(db: Path) -> None:
    # Twelve unskilled cells that share most of their returns (correlation about 0.92), as the
    # cells of one parameter grid do: their Sharpe ratios vary little because the returns are
    # alike, not because they were picked.  At a 5% level few of 20 sweeps may be flagged.
    stamps = list(range(250))
    flagged = 0
    for seed in range(20):
        rng = random.Random(seed)
        common = [rng.gauss(0, 0.01) for _ in stamps]
        study = Study.open(f"sweep{seed}", path=db)
        study.record_batch(
            [
                {"returns": [c + rng.gauss(0, 0.003) for c in common], "config": k}
                | {"timestamps": stamps}
                for k in range(12)
            ]
        )
        spread = study.report(include_snooping=False).trial_dispersion
        assert spread["noise_variance"] < 0.2 / 249  # (1 - mean correlation) / (T - 1)
        flagged += spread["low"]
    assert flagged <= 3


def test_a_repeat_needs_the_same_data_not_only_the_same_config(db: Path) -> None:
    stamps = list(range(250))
    fpt, vnm, rerun = (Study.open(name, path=db) for name in ("fpt", "vnm", "rerun"))
    # The same sweep point on two symbols: same config and dates, other returns.
    fpt.record(_noise(1), config={"fast": 5}, timestamps=stamps)
    vnm.record(_noise(2), config={"fast": 5}, timestamps=stamps)
    assert vnm.report(include_snooping=False).seen_elsewhere["n_trials"] == 0
    rerun.record(_noise(1), config={"fast": 5}, timestamps=stamps)
    assert rerun.report(include_snooping=False).seen_elsewhere == {
        "n_trials": 1,
        "studies": {"fpt": 1},
    }
    # Equal data fingerprints make a repeat even when other code changed the returns; equal
    # returns that vary make one whatever fingerprint was stored.
    same, other = "a" * 64, "b" * 64
    fpt.record(_noise(3), config={"slow": 20}, timestamps=stamps, data_fingerprint=same)
    vnm.record(_noise(4), config={"slow": 20}, timestamps=stamps, data_fingerprint=same)
    rerun.record(_noise(3), config={"slow": 20}, timestamps=stamps, data_fingerprint=other)
    assert vnm.report(include_snooping=False).seen_elsewhere == {
        "n_trials": 1,
        "studies": {"fpt": 2},
    }
    assert rerun.report(include_snooping=False).seen_elsewhere == {
        "n_trials": 2,
        "studies": {"fpt": 2},
    }
    # A cell that never trades returns zeros on any data: equal flat returns are no repeat.
    flat = Study.open("flat", path=db)
    fpt.record([0.0] * 250, config={"slow": 50}, timestamps=stamps)
    flat.record([0.0] * 250, config={"slow": 50}, timestamps=stamps)
    flat.record(_noise(5), config={"slow": 60}, timestamps=stamps)
    assert flat.report(include_snooping=False).seen_elsewhere["n_trials"] == 0


def test_autocorrelated_returns_are_judged_on_the_lower_deflated_probability(db: Path) -> None:
    rng = random.Random(3)
    trending, shock = [], 0.0
    for _ in range(500):
        shock = 0.4 * shock + rng.gauss(0, 0.01)
        trending.append(0.002 + shock)
    study = Study.open("ar1", path=db)
    study.record(trending, config="trend", timestamps=range(500))
    for seed in (1, 2):
        study.record(_noise(seed, 500), config=seed, timestamps=range(500))
    report = study.report(include_snooping=False)
    best = max(study.trials(), key=lambda t: t.sharpe)
    mean = statistics.fmean(trending)
    dev = [x - mean for x in trending]
    rho = sum(a * b for a, b in zip(dev, dev[1:], strict=False)) / sum(d * d for d in dev)
    sr, skew, kurt = best.sharpe, best.skew, best.kurtosis
    variance = (
        (1 + rho) / (1 - rho)
        - (1 + rho + rho**2) / (1 - rho**2) * skew * sr
        + (1 + rho**2) / (1 - rho**2) * (kurt - 1) / 4 * sr**2
    )
    adjusted = NormalDist().cdf((sr - report.expected_max_sharpe) * math.sqrt(499 / variance))
    serial = report.serial_correlation
    assert serial["lag1"] == pytest.approx(rho) and serial["rho"] == serial["lag1"]
    assert rho > 2 / math.sqrt(500)
    assert serial["deflated_sharpe_adjusted"] == pytest.approx(adjusted)
    assert serial["deflated_sharpe_adjusted"] < serial["deflated_sharpe_iid"]
    assert report.deflated_sharpe == serial["deflated_sharpe_adjusted"]
    z = NormalDist().inv_cdf(0.95)
    assert report.track_record["min_trl_obs"] == math.ceil(1 + variance * (z / sr) ** 2)
    assert "the lower is judged" in report.format()
    plain = Study.open("plain", path=db)
    for seed in (1, 2, 3):
        plain.record(_noise(seed, 500, 0.001), config=seed, timestamps=range(500))
    calm = plain.report(include_snooping=False)
    assert calm.serial_correlation["rho"] == 0.0
    assert calm.serial_correlation["deflated_sharpe_adjusted"] is None
    assert calm.deflated_sharpe == calm.serial_correlation["deflated_sharpe_iid"]


def test_pbo_shows_its_sampling_error_and_out_of_sample_loss_rate(db: Path) -> None:
    study = Study.open("pbo", path=db)
    for seed in range(20):
        study.record(_noise(seed), config=seed, timestamps=range(250))
    report = study.report(include_snooping=False)
    detail = report.pbo_detail
    assert detail["n_combinations_total"] == 12870 and 0.0 < detail["pbo_se"] < 0.05
    assert detail["prob_oos_loss"] == detail["degradation"]["prob_oos_loss"]
    line = next(x for x in report.format().splitlines() if x.startswith("  PBO:"))
    assert f"± {2 * detail['pbo_se']:.3f} (2 s.e." in line and "P(out-of-sample loss)" in line
    lone = Study.open("lone", path=db)
    lone.record(_noise(1), config=1)
    assert "  PBO: unavailable (fewer than 2 trials" in lone.report().format()


def test_a_market_benchmark_separates_beta_from_skill(db: Path) -> None:
    rng = random.Random(4)
    market = [0.0015 + rng.gauss(0, 0.01) for _ in range(500)]
    stamps = list(range(1, 501))
    study = Study.open("beta", path=db)
    for k in range(10):
        study.record([m + rng.gauss(0, 0.004) for m in market], config=k, timestamps=stamps)
    zero = study.report()
    assert zero.snooping["benchmark"] == "zero"
    assert zero.snooping["spa_pvalues"]["consistent"] < 0.05
    assert "(against zero)" in zero.format()
    assert any("needs a market benchmark" in note for note in zero.notes)
    excess = study.report(benchmark=dict(zip(stamps, market, strict=True)))
    assert excess.snooping["benchmark"] == "series"
    assert excess.snooping["spa_pvalues"]["consistent"] > 0.05
    assert "(against the benchmark)" in excess.format()
    assert excess.deflated_sharpe == zero.deflated_sharpe and excess.pbo == zero.pbo
    with pytest.raises(StudyError, match="no return at 1 trial timestamp"):
        study.report(benchmark=dict(zip(stamps[1:], market[1:], strict=True)))


def test_pbo_requires_aligned_trials(db: Path) -> None:
    study = Study.open("align", path=db)
    study.record(_noise(1, 250), config=1)
    report = study.report()
    assert report.pbo is None and "fewer than 2" in report.pbo_reason
    study.record(_noise(2, 300), config=2)  # different length: not aligned
    report = study.report()
    assert report.pbo is None and report.pbo_reason
    assert any("PBO unavailable" in note for note in report.notes)
    study.record(_noise(3, 250), config=3)
    report = study.report()
    assert report.pbo is not None
    assert (
        report.pbo_detail["n_aligned_trials"] == 2 and report.pbo_detail["n_excluded_trials"] == 1
    )


def test_pbo_uses_timestamp_grid_and_flags_short_series(db: Path) -> None:
    study = Study.open("grid", path=db)
    study.record(_noise(1, 100), config=1, timestamps=range(100))
    study.record(_noise(2, 100), config=2, timestamps=range(1, 101))  # same length, other grid
    assert study.report().pbo is None
    short = Study.open("short", path=db)
    short.record(_noise(1, 12), config=1)
    short.record(_noise(2, 12), config=2)
    assert short.report().pbo is None and "too few" in short.report().pbo_reason


def test_cscv_moved_to_stats_and_still_exported_by_rl() -> None:
    from vietquant.rl import cscv as rl_cscv
    from vietquant.rl.validation import cscv as rl_validation_cscv

    assert rl_cscv is cscv is rl_validation_cscv


# ---------------------------------------------------------------------- lockbox


def test_seal_is_idempotent_and_frozen_once_trials_exist(db: Path) -> None:
    study = Study.open("seal", path=db)
    ns = study.seal(date(2020, 3, 1))
    assert ns == int(datetime(2020, 3, 1, tzinfo=UTC).timestamp()) * 10**9
    assert study.seal(datetime(2020, 3, 1, tzinfo=UTC)) == ns
    assert study.seal(ns) == ns
    study.seal(date(2020, 3, 2))  # no trials yet: may still move
    study.record(_noise(1), config=1)
    study.seal(date(2020, 3, 2))
    with pytest.raises(StudyError, match="already sealed"):
        study.seal(date(2020, 3, 3))
    with pytest.raises(StudyError, match="timezone"):
        Study.open("naive", path=db).seal(datetime(2020, 3, 1))


def test_research_view_excludes_lockbox_bars(db: Path) -> None:
    data = _market()
    study = Study.open("view", path=db)
    assert study.research_view(data) is data  # not sealed
    study.seal(date(2020, 3, 1))
    start = study.sealed_start_ns
    view = study.research_view(data)
    assert view.timeline[-1] < start <= data.timeline[-1]
    assert view.timeline == tuple(t for t in data.timeline if t < start)
    assert study.report().lockbox["data_hash_at_research"]


def _evaluate(full: MarketData) -> list[float]:
    return [0.001 * ((i % 5) - 1) for i in range(len(full.timeline))]


def test_lockbox_opens_once_and_force_contaminates(db: Path) -> None:
    data = _market()
    study = Study.open("box", path=db)
    with pytest.raises(StudyError, match="seal"):
        study.open_lockbox(data, _evaluate, config={"k": 1})
    study.seal(date(2020, 3, 1))
    study.research_view(data)
    result = study.open_lockbox(data, _evaluate, config={"k": 1})
    expected = sum(t >= study.sealed_start_ns for t in data.timeline)
    assert result.n_obs == expected and not result.forced
    assert result.config_hash and result.opened_at and result.data_hash
    report = study.report()
    assert report.lockbox["opened"] == 1 and not report.lockbox["contaminated"]
    assert not report.lockbox["data_changed"]
    with pytest.raises(LockboxSpent):
        study.open_lockbox(data, _evaluate, config={"k": 1})
    forced = study.open_lockbox(data, _evaluate, config={"k": 2}, force=True)
    assert forced.forced
    report = study.report()
    assert report.lockbox["contaminated"] and report.lockbox["opened"] == 2
    assert any("CONTAMINATED" in note for note in report.notes)
    json.dumps(report.to_dict(), allow_nan=False)


def test_lockbox_accepts_mapping_and_rejects_misaligned_returns(db: Path) -> None:
    data = _market()
    study = Study.open("map", path=db)
    study.seal(date(2020, 3, 1))
    mapping = {ts: 0.001 * (i % 3 - 1) for i, ts in enumerate(data.timeline)}
    assert study.open_lockbox(data, lambda _full: mapping, config=1).n_obs > 2
    other = Study.open("bad-align", path=db)
    other.seal(date(2020, 3, 1))
    with pytest.raises(StudyError, match="timeline"):
        other.open_lockbox(data, lambda _full: [0.0, 0.1], config=1)
    # a failed evaluation still spends the lockbox
    with pytest.raises(LockboxSpent):
        other.open_lockbox(data, _evaluate, config=1)
    failed = other.report().lockbox["events"][0]
    assert failed["status"] == "failed"


def test_lockbox_data_change_is_visible(db: Path) -> None:
    data = _market()
    study = Study.open("changed", path=db)
    study.seal(date(2020, 3, 1))
    study.research_view(data)
    _, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=120, seed=12
    )
    study.open_lockbox(MarketData.from_bars(bars), _evaluate, config=1)
    report = study.report()
    assert report.lockbox["data_changed"]
    assert any("fingerprints differ" in note for note in report.notes)


def test_trials_touching_lockbox_are_reported(db: Path) -> None:
    study = Study.open("touch", path=db)
    study.seal(100)
    study.record([0.01, -0.01, 0.02], config=1, timestamps=[50, 100, 150])
    study.record([0.01, -0.01, 0.02], config=2, timestamps=[10, 20, 30])
    assert study.report().lockbox["trials_touching_lockbox"] == 1


# ---------------------------------------------------------------------- integrations


def test_sweep_records_every_evaluated_set(db: Path) -> None:
    pytest.importorskip("numpy")
    from vietquant.fast import Panel, sweep

    _, bars = synthetic_universe(
        ["S0", "S1", "S2"], start=datetime(2019, 1, 1, tzinfo=UTC), periods=200, seed=7
    )
    panel = Panel.from_market_data(MarketData.from_bars(bars))
    study = Study.open("sweeps", path=db)
    grid = {"fast": [3, 5, 8], "slow": [20, 30]}
    result = sweep(panel, "sma_crossover", grid, costs_bps=5, study=study)
    assert result.n_trials == 6 and study.n_trials == 6
    sweep(panel, "sma_crossover", {"fast": [4, 6], "slow": [25]}, study=study)
    report = study.report()
    assert report.n_trials == 8 and report.by_source == {"sweep": 8}
    trial = study.trials()[0]
    assert trial.kind == "sweep" and trial.label == "fast=3, slow=20"
    assert trial.config["params"] == {"fast": 3, "slow": 20}
    assert trial.timestamps is not None and len(trial.timestamps) == len(trial.returns) == 199
    assert report.pbo is not None  # all sweep trials share the panel's grid


def test_lab_backtest_records_run_and_sweep(db: Path) -> None:
    from vietquant import lab

    config = {
        "title": "study run",
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 200, "seed": 3}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        "sweep": {
            "x": {"param": "fast", "values": [3, 5]},
            "y": {"param": "slow", "values": [20, 30]},
        },
    }
    study = Study.open("lab", path=db)
    run = lab.run_backtest_config(deepcopy(config), study=study)
    assert study.n_trials == 5  # 4 grid points + the run itself
    assert {t.source for t in study.trials()} == {"sweep", "user"}
    last = study.trials()[-1]
    assert last.label == "study run" and last.n_obs == len(run.result.equity) - 1
    # An explicit clock overrides inference for both the selected run and the grid.
    annual = 0.12
    revised = Study.open("monthly", path=db)
    adjusted = lab.run_backtest_config(
        {**config, "analysis": {"periods_per_year": 12, "risk_free": annual}}, study=revised
    )
    rows = revised.trials()
    assert all(t.periods_per_year == 12 and t.risk_free == annual for t in rows)
    excess = [r - 0.01 for r in rows[-1].returns]
    expected = statistics.mean(excess) / statistics.stdev(excess) * math.sqrt(12)
    assert adjusted.summary["performance"]["sharpe"] == pytest.approx(expected)
    assert adjusted.summary["significance"]["probabilistic_sharpe"] == pytest.approx(
        analytics.psr(excess)
    )
    assert adjusted.summary["sweep"]["best"]["score"] == pytest.approx(
        max(t.annualized_sharpe for t in rows[:-1])
    )
    assert (
        adjusted.summary["performance"]["total_return"]
        == run.summary["performance"]["total_return"]
    )
    keyed = deepcopy(config)
    keyed["study"] = {"name": "lab-config", "path": str(db)}
    lab.run_backtest_config(keyed)
    assert Study.open("lab-config", path=db).n_trials == 5
    with pytest.raises(lab.LabConfigError, match="not both"):
        lab.run_backtest_config(keyed, study=study)


def test_lab_runs_on_a_sealed_study_never_see_the_lockbox(db: Path) -> None:
    from vietquant import lab

    config = {
        "data": {
            "synthetic": {
                "symbols": ["AAA", "BBB"],
                "periods": 300,
                "seed": 3,
                "start": "2024-01-01T00:00:00Z",
            }
        },
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        "sweep": {"x": {"param": "fast", "values": [3, 5]}},
    }
    study = Study.open("sealed-lab", path=db)
    seal = study.seal(date(2024, 8, 1))
    run = lab.run_backtest_config(deepcopy(config), study=study)
    assert run.data.timeline[-1] < seal
    assert max(run.result.timestamps) < seal
    assert study.n_trials == 3


def _bars_csv(path: Path, *, lockbox: date | None = None, scale: float = 1.0) -> None:
    rng = random.Random(5)
    price, rows = 100.0, ["symbol,timestamp,open,high,low,close,volume"]
    for i in range(300):
        day = date(2024, 1, 1) + timedelta(i)
        price *= 1 + rng.gauss(0.0005, 0.02)
        p = price * (scale if lockbox is not None and day >= lockbox else 1.0)
        ohlc = f"{p:.2f},{p * 1.01:.2f},{p * 0.99:.2f},{p:.2f}"
        rows.append(f"AAA,{day}T08:00:00+00:00,{ohlc},100000")
    path.write_text("\n".join(rows) + "\n")


def test_optimize_on_a_sealed_study_never_touches_the_lockbox(db: Path, tmp_path: Path) -> None:
    """R02 P11: research.optimize on a sealed study searches the research view, as lab runs do;
    new lockbox prices change nothing and full-history cache entries are not reused."""
    from vietquant.research.optimize import ResultCache, optimize

    seal_day = date(2024, 8, 1)
    seal = int(datetime(2024, 8, 1, tzinfo=UTC).timestamp()) * 10**9
    _bars_csv(tmp_path / "bars.csv")
    _bars_csv(tmp_path / "future.csv", lockbox=seal_day, scale=3.0)
    config = {
        "data": {"csv": "bars.csv"},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    }
    grid = {"fast": [3, 5, 8], "slow": [20, 30]}
    search = {"sampler": "grid", "n_trials": 6, "base_dir": tmp_path}
    cache = tmp_path / "cache.jsonl"
    unsealed = Study.open("full-history", path=db)
    optimize(config, grid, study=unsealed, cache=cache, **search)
    assert max(t.timestamps[-1] for t in unsealed.trials()) >= seal  # the data reaches the seal
    runs = []
    for name, csv in (("seen", "bars.csv"), ("future-changed", "future.csv")):
        study = Study.open(name, path=db)
        assert study.seal(seal_day) == seal
        sealed = {**config, "data": {"csv": csv}}
        runs.append(optimize(sealed, grid, study=study, cache=cache, **search))
        assert study.n_trials == 6 and all(t.timestamps[-1] < seal for t in study.trials())
        report = study.report()
        assert report.lockbox["trials_touching_lockbox"] == 0
        assert report.lockbox["data_hash_at_research"]
    assert runs[0].n_cached == 0 and len(ResultCache(cache)) == 18
    assert runs[1].best_params == runs[0].best_params
    assert [t.score for t in runs[1].trials] == [t.score for t in runs[0].trials]


def test_record_backtest_derives_returns_from_equity(db: Path) -> None:
    from decimal import Decimal

    class Result:
        equity = (Decimal(100), Decimal(110), Decimal(99), Decimal(99))
        timestamps = (1, 2, 3, 4)

    returns, stamps = equity_returns(Result.equity, Result.timestamps)
    assert returns == pytest.approx([0.1, -0.1, 0.0]) and stamps == [2, 3, 4]
    trial = Study.open("bt", path=db).record_backtest(Result, config={"s": 1}, label="x")
    assert trial.kind == "backtest" and trial.n_obs == 3 and trial.timestamps == (2, 3, 4)


# ---------------------------------------------------------------------- CLI


def _cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    add_study_parser(parser.add_subparsers(dest="command", required=True))
    return run_study(parser.parse_args(argv))


def test_cli_report_json_on_temp_db(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    study = Study.open("cli", path=db, hypothesis="cli hypothesis")
    for seed in range(5):
        study.record(_noise(seed), config={"s": seed}, label=f"t{seed}")
    assert _cli(["study", "--db", str(db), "report", "cli", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_trials"] == 5 and payload["verdict"] in {"significant", "not_significant"}
    assert payload["hypothesis"] == "cli hypothesis"

    assert _cli(["study", "--db", str(db), "list"]) == 0
    assert "cli" in capsys.readouterr().out
    assert _cli(["study", "--db", str(db), "show", "cli", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["trials"]) == 5
    assert _cli(["study", "--db", str(db), "report", "cli"]) == 0
    assert "study cli:" in capsys.readouterr().out
    assert _cli(["study", "--db", str(db), "seal", "cli", "--start", "2020-03-01"]) == 0
    capsys.readouterr()
    assert _cli(["study", "--db", str(db), "seal", "cli", "--start", "2020-04-01"]) == 2
    assert "already sealed" in capsys.readouterr().err
    assert _cli(["study", "--db", str(db), "seal", "fresh", "--start", "2020-03-01"]) == 0
    assert Study.open("fresh", path=db).sealed_start_ns is not None


def test_trials_keep_code_version_and_data_fingerprint_and_old_ledgers_open(
    db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from vietquant.experiments import code_version, fingerprint

    study = Study.open("prov", path=db)
    study.record(_noise(1), config=1)
    with sqlite3.connect(db) as conn:  # the ledger as it was before provenance and spans
        conn.execute("DROP INDEX study_trials_by_config")
        for table, column in [
            ("study_trials", "code_version"), ("study_trials", "data_fingerprint"),
            ("studies", "lockbox_symbols"), ("studies", "lockbox_first_ns"),
            ("studies", "lockbox_last_ns"), ("studies", "lockbox_sample"),
            ("study_lockbox_events", "symbols"), ("study_lockbox_events", "first_ns"),
            ("study_lockbox_events", "last_ns"), ("study_lockbox_events", "sample"),
        ]:  # fmt: skip
            conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    db.chmod(0o444)  # listing an old ledger reads it only
    try:
        assert [s["name"] for s in list_studies(db)] == ["prov"]
        assert _cli(["study", "--db", str(db), "list"]) == 0
    finally:
        db.chmod(0o644)
    assert "prov" in capsys.readouterr().out
    reopened = Study.open("prov", path=db)
    with sqlite3.connect(db) as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "study_trials_by_config" in names  # opening upgrades the ledger
    digest = fingerprint(_market())
    trial = reopened.record(_noise(2), config=2, data_fingerprint=digest)
    old = reopened.trials()[0]
    assert old.code_version is None and old.data_fingerprint is None
    assert trial.code_version == code_version() and trial.data_fingerprint == digest
    with pytest.raises(StudyError, match="data_fingerprint"):
        reopened.record(_noise(3), config=3, data_fingerprint="")
    assert _cli(["study", "--db", str(db), "show", "prov"]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert rows[1].split()[-2:] == ["code", "data"]
    assert rows[2].split()[-2:] == ["-", "-"] and rows[3].split()[-1] == digest[:10]
    assert _cli(["study", "--db", str(db), "show", "prov", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)["trials"]
    assert [t["data_fingerprint"] for t in shown] == [None, digest]


def test_cli_unknown_study_fails_cleanly(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli(["study", "--db", str(db), "report", "ghost"]) == 2
    assert "no study" in capsys.readouterr().err
