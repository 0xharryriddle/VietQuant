"""Annualization follows the bar spacing unless the caller fixes it, on every reporting path.

Numbers are derived by hand: 1% a month compounds to ``1.01**12 - 1 = 12.68%`` a year, a 4-hour
session of 5-minute bars has 48 bars and a 5-day market 252 sessions a year.
"""

from __future__ import annotations

import csv
import math
import random
import warnings
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from vietquant import analytics as va
from vietquant import lab
from vietquant.ask import ask
from vietquant.core.domain import NS_PER_DAY
from vietquant.data.bars import synthetic_universe
from vietquant.mcp.tools import ResearchSession
from vietquant.research.optimize import LabEvaluator
from vietquant.research.study import Study

DAY = NS_PER_DAY
MINUTE = 60 * 1_000_000_000
MONDAY = 4  # 1970-01-05, day 4 since the epoch (1970-01-01 was a Thursday)


def _write(path: Path, step: timedelta, n: int, *, weekdays: bool = False, seed: int = 1) -> None:
    """One symbol, a random walk with ``n`` bars ``step`` apart from Monday 2010-01-04."""
    rng = random.Random(seed)
    t, price = datetime(2010, 1, 4, tzinfo=UTC), 100.0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
        for _ in range(n):
            last, price = price, price * (1 + rng.gauss(0.002, 0.02))
            hi, lo = max(last, price) * 1.001, min(last, price) * 0.999
            w.writerow(["AAA", t.isoformat(), f"{last:.4f}", f"{hi:.4f}", f"{lo:.4f}",
                        f"{price:.4f}", 10**9])  # fmt: skip
            t += step
            while weekdays and t.weekday() > 4:
                t += step


def _cagr(equity: list[float], ppy: int) -> float:
    return (equity[-1] / equity[0]) ** (ppy / (len(equity) - 1)) - 1.0


# ------------------------------------------------------------------ the shared helper


def test_one_percent_a_month_compounds_to_12_68_percent_a_year() -> None:
    stamps = [i * 30 * DAY for i in range(25)]
    equity = [1.01**k for k in range(25)]
    clock = va.resolve_periods_per_year(stamps)
    assert (clock.periods_per_year, clock.inferred, clock.warning) == (12, True, None)
    cagr = va.performance_summary(stamps, equity, periods_per_year=clock.periods_per_year)["cagr"]
    assert cagr == pytest.approx(0.126825, abs=1e-6)
    # performance_summary infers the same clock from its timestamps when none is given
    assert va.performance_summary(stamps, equity)["cagr"] == pytest.approx(0.126825, abs=1e-6)
    # 252 periods a year would report 1.01**252 - 1, about 1127%; bar numbers carry no time
    fixed = va.performance_summary(stamps, equity, periods_per_year=252)["cagr"]
    assert fixed == pytest.approx(1.01**252 - 1)
    with pytest.warns(UserWarning, match="do not look like nanoseconds") as seen:
        numbered = va.performance_summary(list(range(25)), equity)["cagr"]
    assert numbered == pytest.approx(1.01**252 - 1)
    assert [w.filename for w in seen] == [__file__]  # the warning names the caller's line


@pytest.mark.parametrize(("days", "ppy"), [(3, 122), (14, 26)])
def test_bars_between_the_named_spacings_use_their_measured_spacing(days: int, ppy: int) -> None:
    # 365.25 / 3 = 121.75 and 365.25 / 14 = 26.1: not 365 or 252 (daily) and not 52 (weekly)
    stamps = [(MONDAY + days * i) * DAY for i in range(80)]
    assert va.infer_periods_per_year(stamps) == ppy
    assert va.resolve_periods_per_year(stamps) == va.Annualization(ppy, True, None)


def test_weekly_bars_are_52_periods_a_year() -> None:
    stamps = [i * 7 * DAY for i in range(105)]
    equity = [1.003**k for k in range(105)]
    ppy = va.resolve_periods_per_year(stamps).periods_per_year
    assert ppy == 52
    cagr = va.performance_summary(stamps, equity, periods_per_year=ppy)["cagr"]
    assert cagr == pytest.approx(1.003**52 - 1, rel=1e-12)


Sessions = list[tuple[date, list[tuple[int, int, int]]]]  # (day, [(UTC hour, minute, bars)])


def _utc(day: date, hour: int, minute: int) -> int:
    moment = datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)
    return int(moment.timestamp()) * 10**9


def _weekdays(start: date, n: int) -> list[date]:
    days, day = [], start
    while len(days) < n:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def _five_minute_bars(sessions: Sessions, missing: float, seed: int) -> list[int]:
    """5-minute bars of the sessions, each bar dropped with probability ``missing``."""
    rng = random.Random(seed)
    return sorted(
        _utc(day, hour, minute) + 5 * MINUTE * k
        for day, blocks in sessions
        for hour, minute, n in blocks
        for k in range(n)
        if rng.random() >= missing
    )


def _hose(days: list[date]) -> Sessions:
    # 09:15-11:30 and 13:00-14:30 Hanoi time (UTC+7) then the closing auction at 14:45:
    # 27 + 18 + 1 = 46 bars, with no bars over lunch or the pause before the auction
    return [(d, [(2, 15, 27), (6, 0, 18), (7, 45, 1)]) for d in days]


def _us(days: list[date], half: frozenset[date] = frozenset()) -> Sessions:
    # 09:30-16:00 New York: 78 bars, from 14:30 UTC in winter and 13:30 UTC from 2024-03-11
    # (daylight-saving time); a half day closes at 13:00 New York (42 bars)
    return [
        (d, [(13 if d >= date(2024, 3, 11) else 14, 30, 42 if d in half else 78)]) for d in days
    ]


def _futures(weeks: int) -> Sessions:
    # Sunday 23:00 UTC to Monday 22:00 UTC and so on to Friday: 23 hours = 276 bars a session
    first = date(2024, 1, 7)  # a Sunday
    return [
        (first + timedelta(days=7 * w + k), [(23, 0, 276)]) for w in range(weeks) for k in range(5)
    ]


Days = list[tuple[date, list[int]]]  # (session day, the times of its slots)
Keep = Callable[[date, random.Random], bool]


def _slots(sessions: Sessions, seconds: int) -> Days:
    """The slot times of each session day: each block's ``bars`` slots, ``seconds`` apart."""
    step = seconds * 10**9
    return [
        (day, [_utc(day, hour, minute) + step * k for hour, minute, n in blocks for k in range(n)])
        for day, blocks in sessions
    ]


def _seen_path(
    days: Days, present: float, spread: float, seed: int, keep: Keep | None = None
) -> tuple[list[int], list[float]]:
    """A price path that moves N(0, 0.1%) at every slot of every session day.  The file holds a
    day when ``keep(day, rng)`` says so (every day without ``keep``), and a slot of a held day
    has a bar with probability ``present`` times a lognormal factor of that day (log standard
    deviation ``spread``, mean 1), at most 1."""
    rng = random.Random(seed)
    stamps, equity, level = [], [], 0.0
    for day, slots in days:
        held = keep is None or keep(day, rng)
        share = min(1.0, present * math.exp(rng.gauss(0.0, spread) - spread**2 / 2))
        for t in slots:
            level += rng.gauss(0.0, 0.001)
            if held and rng.random() < share:
                stamps.append(t)
                equity.append(math.exp(level))
    return stamps, equity


def _share_of_days(share: float) -> Keep:
    return lambda day, rng: rng.random() < share


#: Reported volatility must be within this fraction of the true volatility of the path.
_VOL_BAND = 0.06
_FIVE_DAY_YEAR = 365.25 * 5 / 7  # sessions a year of a weekday calendar without holidays


def test_reported_volatility_is_the_paths_whatever_bars_exist() -> None:
    """The price moves 0.1% (sd) at every slot of every session day, also on the sessions a file
    does not hold, so the true annual volatility is 0.001 * sqrt(mean slots of a session day *
    sessions a year), and a missing bar or session only moves its moves into the next return.
    Every sample below must report that volatility within 6% (the root mean square over
    ``seeds`` paths): the rule keeps a calendar count within 10% of the returns a sample holds
    (5% in volatility), and the samples are long enough that sampling error adds about 2%."""
    hose = [(2, 15, 135), (6, 0, 90), (7, 45, 1)]  # HOSE 1-minute: 226 slots, lunch, auction
    hose5 = [(2, 15, 27), (6, 0, 18), (7, 45, 1)]  # HOSE 5-minute: 46 slots
    weekdays = _weekdays(date(2023, 1, 2), 120)
    year = _weekdays(date(2024, 1, 1), 262)
    hose_days = _slots([(d, hose) for d in weekdays], 60)
    us_half = [(d, [(14, 30, 42 if i % 5 == 4 else 78)]) for i, d in enumerate(weekdays)]
    every_day = [date(2024, 1, 1) + timedelta(days=k) for k in range(366)]
    long_run = _weekdays(date(2014, 1, 6), 2600)
    fx = _slots([(date(2024, 1, 7) + timedelta(weeks=w), [(22, 0, 120)]) for w in range(52)], 3600)
    fx[0] = (fx[0][0], fx[0][1][60:])  # the file starts on Wednesday 10:00 UTC, mid-session

    def cme(day: date) -> tuple[date, list[tuple[int, int, int]]]:
        # 17:00-16:00 Chicago: 23:00-22:00 UTC in winter, an hour earlier in US summer time
        summer = date(2024, 3, 10) <= day < date(2024, 11, 3)
        return day - timedelta(days=1), [(22 if summer else 23, 0, 46)]

    expiry = _slots([(d, [(2, 15, 3), (6, 0, 2)]) for d in _weekdays(date(2004, 1, 5), 5218)], 3600)
    cases: dict[str, tuple[Days, float, float, float, Keep | None, int]] = {
        "HOSE 1-minute, complete": (hose_days, 1.0, 0.0, _FIVE_DAY_YEAR, None, 1),
        "HOSE 1-minute, 10% of bars missing": (hose_days, 0.9, 0.0, _FIVE_DAY_YEAR, None, 1),
        "HOSE 1-minute, 50% of bars missing": (hose_days, 0.5, 0.0, _FIVE_DAY_YEAR, None, 1),
        "HOSE 1-minute, 85% of bars missing": (
            _slots([(d, hose) for d in long_run[:500]], 60),
            0.15,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "thin stock, uneven days (log-sd 1.0, 30% of minutes)": (
            hose_days,
            0.3,
            1.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "HOSE 5-minute, 50% of the days": (
            _slots([(d, hose5) for d in year], 300),
            1.0,
            0.0,
            _FIVE_DAY_YEAR,
            _share_of_days(0.5),
            4,
        ),
        "HOSE 5-minute, 80% of the days": (
            _slots([(d, hose5) for d in year], 300),
            1.0,
            0.0,
            _FIVE_DAY_YEAR,
            _share_of_days(0.8),
            4,
        ),
        "hourly bars of the monthly expiry days only, 20 years": (
            expiry,
            1.0,
            0.0,
            _FIVE_DAY_YEAR,
            lambda d, r: d.weekday() == 3 and 15 <= d.day <= 21,
            3,
        ),
        "HOSE 5-minute, Mondays and Fridays only, 70% of bars": (
            _slots([(d, hose5) for d in _weekdays(date(2022, 1, 3), 522)], 300),
            0.7,
            0.0,
            _FIVE_DAY_YEAR,
            lambda d, r: d.weekday() in (0, 4),
            3,
        ),
        "two bars a session (4 hours)": (
            _slots([(d, [(14, 30, 2)]) for d in long_run[:1500]], 4 * 3600),
            1.0,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "two bars a session, 20% missing": (
            _slots([(d, [(14, 30, 2)]) for d in long_run[:1500]], 4 * 3600),
            0.8,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "US 5-minute, a half day every fifth session": (
            _slots(us_half, 300),
            1.0,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "24/7 hourly, 20% of the days lost": (
            _slots([(d, [(0, 0, 24)]) for d in every_day], 3600),
            1.0,
            0.0,
            365.25,
            _share_of_days(0.8),
            4,
        ),
        "24/7 5-minute, 30% of bars missing": (
            _slots([(d, [(0, 0, 288)]) for d in every_day[:60]], 300),
            0.7,
            0.0,
            365.25,
            None,
            1,
        ),
        "FX 24x5 hourly from mid-session, a year (one entry a week)": (
            fx,
            1.0,
            0.0,
            365.25 / 7,
            None,
            1,
        ),
        # the ETF's 30-minute bars fall on the future's stamps: the panel's timeline is the future's
        "US ETF and CME future in one 30-minute panel over both DST changes": (
            _slots([cme(d) for d in year], 1800),
            1.0,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "futures 5-minute over midnight UTC, 50% missing": (
            _slots(_futures(12), 300),
            0.5,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "one day of 10-second bars": (
            _slots([(date(2024, 1, 4), [(14, 30, 2340)])], 10),
            1.0,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "daily, complete": (
            _slots([(d, [(8, 0, 1)]) for d in long_run], 86_400),
            1.0,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "daily, a stock that trades on 70% of the days": (
            _slots([(d, [(8, 0, 1)]) for d in long_run], 86_400),
            0.7,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            1,
        ),
        "daily, a stock that trades on 15% of the days, 20 years": (
            _slots([(d, [(8, 0, 1)]) for d in _weekdays(date(2004, 1, 5), 5218)], 86_400),
            0.15,
            0.0,
            _FIVE_DAY_YEAR,
            None,
            2,
        ),
    }
    off = {}
    for k, (name, (days, present, spread, per_year, keep, seeds)) in enumerate(cases.items()):
        slots = sum(len(s) for _, s in days) / len(days)
        true = 0.001 * math.sqrt(slots * per_year)
        squares = []
        for seed in range(seeds):
            stamps, equity = _seen_path(days, present, spread, 100 * k + seed, keep)
            squares.append(va.performance_summary(stamps, equity)["volatility"] ** 2)
        ratio = math.sqrt(math.fsum(squares) / seeds) / true
        if abs(ratio - 1) > _VOL_BAND:
            off[name] = round(ratio, 3)
    assert off == {}


@pytest.mark.parametrize(
    ("minutes", "first_hour", "hours", "bars"),
    [
        (1, 14, 25, 1440),  # two UTC days that share one hour of the day
        (5, 14, 30, 288),
        (60, 10, 26, 24),
        (1, 20, 10, 600),  # one session over midnight: the two days share nothing
        (60, 20, 40, 24),  # only the middle day of three spans the afternoon
        (720, 0, 120, 2),
    ],
)
def test_a_short_sample_with_partial_days_counts_whole_sessions(
    minutes: int, first_hour: int, hours: int, bars: int
) -> None:
    start = _utc(date(2024, 1, 2), first_hour, 0)  # a Tuesday: no weekend in the sample
    stamps = range(start, start + 60 * hours * MINUTE, minutes * MINUTE)
    assert va.infer_periods_per_year(stamps) == bars * 252


def test_the_clock_is_never_zero() -> None:
    rng = random.Random(3)
    start = _utc(date(2024, 1, 2), 0, 0)
    for _ in range(300):  # a few hourly bars scattered over a week
        hours = sorted(rng.sample(range(24 * 7), 8))
        assert va.infer_periods_per_year([start + 60 * h * MINUTE for h in hours]) >= 1


_SECOND = 10**9


@pytest.mark.parametrize(
    "stamps",
    [
        list(range(500)),  # row numbers
        list(range(5, 2500, 5)),  # every fifth row number
        list(range(10, 60)) + list(range(70, 400)),  # row numbers with a hole
        list(range(738_000, 738_300)),  # day ordinals
        [1_600_000_000 + 86_400 * i for i in range(300)],  # epoch seconds, daily
        [1_600_000_000_000 + 86_400_000 * i for i in range(300)],  # epoch milliseconds
        [1_600_000_000_000_000 + 86_400_000_000 * i for i in range(300)],  # epoch microseconds
        [20240102, 20240103, 20240104, 20240105, 20240108, 20240109],  # yyyymmdd
        [_utc(date(2015 + k // 12, k % 12 + 1, 1), 0, 0) // 10**6 for k in range(100)],  # ms
        [_utc(date(2015 + k // 4, 3 * (k % 4) + 1, 1), 0, 0) // 10**6 for k in range(34)],
    ],
)
def test_stamps_that_cannot_be_nanoseconds_get_252_and_a_warning(stamps: list[int]) -> None:
    # read as nanoseconds, these all fall before 1973 and are bars a few nanoseconds or seconds
    # apart (row numbers would be 31.5e15 bars a year), a few days of 1970 at a minute or more
    # apart, or 2.4 to 7.9 "seconds" apart (monthly and quarterly epoch milliseconds)
    with pytest.warns(UserWarning, match="do not look like nanoseconds"):
        assert va.infer_periods_per_year(stamps) == 252
    clock = va.resolve_periods_per_year(stamps)
    assert clock == va.Annualization(252, True, va.NOT_NANOSECONDS_WARNING)


def test_hourly_bars_of_early_1970_and_sub_second_bars_of_today_are_times() -> None:
    hourly = [3600 * _SECOND * i for i in range(48)]  # 1970-01-01 00:00 onwards (a Thursday)
    start = _utc(date(2024, 1, 3), 2, 0)
    half_seconds = [start + _SECOND // 2 * k for k in range(7200)]  # one hour of 500 ms bars
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert va.infer_periods_per_year(hourly) == 24 * 252
        assert va.infer_periods_per_year([30 * DAY * i for i in range(25)]) == 12
        assert va.infer_periods_per_year(half_seconds) == 7200 * 252  # one day: its bars


def test_a_short_sample_uses_its_most_common_spacing() -> None:
    # Friday, Monday, Tuesday: gaps of 3 days and 1 day; the smaller of the tied gaps is daily
    friday, monday, tuesday = (MONDAY + 4) * DAY, (MONDAY + 7) * DAY, (MONDAY + 8) * DAY
    assert va.infer_periods_per_year([friday, monday, tuesday]) == 252
    assert va.infer_periods_per_year([friday - DAY, friday, monday, tuesday]) == 252


def test_bars_on_every_second_weekday_count_the_returns_a_year_holds() -> None:
    weekdays = [(MONDAY + i // 5 * 7 + i % 5) * DAY for i in range(520)]
    every_second = weekdays[::2]  # 260 bars from day 4 to day 728: 259 returns in 724 days
    assert va.infer_periods_per_year(every_second) == round(259 * 365.25 / 724)  # 131


def test_a_few_weekend_sessions_do_not_make_a_market_trade_every_day() -> None:
    weekdays = [(MONDAY + i // 5 * 7 + i % 5) * DAY for i in range(250)]
    one_saturday_one_sunday = [(MONDAY + 5) * DAY, (MONDAY + 13) * DAY]
    assert va.infer_periods_per_year(sorted(weekdays + one_saturday_one_sunday)) == 252
    special = [(MONDAY + 7 * w + 5) * DAY for w in (3, 20)] + [
        (MONDAY + 7 * w + 6) * DAY for w in (10, 30)
    ]  # two Saturday and two Sunday sessions in a year, as on India's exchanges
    assert va.infer_periods_per_year(sorted(weekdays + special)) == 252
    # a 7-day market: a week of daily bars, or of hourly bars, is enough to tell
    assert va.infer_periods_per_year([(MONDAY + i) * DAY for i in range(8)]) == 365
    hourly = [MONDAY * DAY + 3600 * _SECOND * h for h in range(24 * 7)]
    assert va.infer_periods_per_year(hourly) == 24 * 365


def test_seven_day_daily_bars_are_365_if_real_252_if_synthetic_or_unknown() -> None:
    # unknown (a bare series): 252 with the warning
    weekdays = [(MONDAY + i // 5 * 7 + i % 5) * DAY for i in range(60)]
    every_day = [(MONDAY + i) * DAY for i in range(60)]
    for synthetic in (None, False, True):
        weekday = va.resolve_periods_per_year(weekdays, synthetic=synthetic)
        assert weekday == va.Annualization(252, True, None)
    assert va.resolve_periods_per_year(every_day, synthetic=False) == va.Annualization(365, True)
    assert va.resolve_periods_per_year(every_day, synthetic=True) == va.Annualization(252, True)
    unknown = va.resolve_periods_per_year(every_day)
    assert unknown == va.Annualization(252, True, va.SEVEN_DAY_WARNING)
    assert "needs periods_per_year=365" in va.SEVEN_DAY_WARNING
    assert "pass periods_per_year=252" in va.SEVEN_DAY_WARNING


def test_an_explicit_value_always_wins() -> None:
    weekly = [i * 7 * DAY for i in range(30)]
    assert va.resolve_periods_per_year(weekly, 252) == va.Annualization(252, False, None)
    every_day = [i * DAY for i in range(60)]
    assert va.resolve_periods_per_year(every_day, 365) == va.Annualization(365, False, None)
    with pytest.raises(ValueError, match="positive"):
        va.resolve_periods_per_year(weekly, 0)


# ------------------------------------------------------------------ lab


def _run(tmp_path: Path, step: timedelta, n: int, **extra: Any) -> lab.BacktestRun:
    path = tmp_path / "bars.csv"
    _write(path, step, n, weekdays=extra.pop("weekdays", False))
    return lab.run_backtest_config(
        {"data": {"csv": str(path)}, "strategy": {"name": "buy_and_hold"}, **extra}
    )


@pytest.mark.parametrize(("step", "ppy"), [(timedelta(days=7), 52), (timedelta(days=30), 12)])
def test_lab_infers_weekly_and_monthly_bars(tmp_path: Path, step: timedelta, ppy: int) -> None:
    run = _run(tmp_path, step, 120)
    sig, perf = run.summary["significance"], run.summary["performance"]
    assert (sig["periods_per_year"], sig["periods_per_year_inferred"]) == (ppy, True)
    equity = [float(v) for v in run.result.equity]
    assert perf["cagr"] == pytest.approx(_cagr(equity, ppy), rel=1e-12)
    returns = va.simple_returns(equity)
    mean = math.fsum(returns) / len(returns)
    std = math.sqrt(math.fsum((r - mean) ** 2 for r in returns) / (len(returns) - 1))
    assert perf["sharpe"] == pytest.approx(mean / std * math.sqrt(ppy), rel=1e-12)
    assert run.payload["periods_per_year"] == ppy
    assert va.SEVEN_DAY_WARNING not in run.summary["warnings"]


def test_lab_keeps_an_explicit_periods_per_year(tmp_path: Path) -> None:
    run = _run(tmp_path, timedelta(days=7), 120, analysis={"periods_per_year": 252})
    sig = run.summary["significance"]
    assert (sig["periods_per_year"], sig["periods_per_year_inferred"]) == (252, False)
    equity = [float(v) for v in run.result.equity]
    assert run.summary["performance"]["cagr"] == pytest.approx(_cagr(equity, 252), rel=1e-12)


def test_lab_real_daily_bars_are_252_on_weekdays_and_365_on_every_day(tmp_path: Path) -> None:
    weekday = _run(tmp_path, timedelta(days=1), 200, weekdays=True).summary
    assert weekday["significance"]["periods_per_year"] == 252
    seven = _run(tmp_path, timedelta(days=1), 200)
    sig = seven.summary["significance"]
    assert (sig["periods_per_year"], sig["periods_per_year_inferred"]) == (365, True)
    equity = [float(v) for v in seven.result.equity]
    assert seven.summary["performance"]["cagr"] == pytest.approx(_cagr(equity, 365), rel=1e-12)
    for summary in (weekday, seven.summary):
        assert va.SEVEN_DAY_WARNING not in summary["warnings"]


def _around_the_clock(tmp_path: Path, days: int) -> None:
    """``hourly.csv`` and ``daily.csv``: one real 24/7 random walk (BTC, 0.6% a bar hourly)
    with a bar every hour, and the same path's 00:00 UTC closes as daily bars."""
    rng, price = random.Random(11), 100.0
    start = datetime(2021, 1, 1, tzinfo=UTC)
    header = "symbol,timestamp,open,high,low,close,volume"
    hourly, daily = [header], [header]
    day_open = price
    for k in range(days * 24 + 1):
        last, price = price, price * math.exp(rng.gauss(0.0, 0.006))
        stamp = (start + timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M:%SZ")
        row = f"{max(last, price) * 1.001:.6f},{min(last, price) * 0.999:.6f},{price:.6f},10"
        hourly.append(f"BTC,{stamp},{last:.6f},{row}")
        if k % 24 == 0:
            high, low = max(day_open, price) * 1.01, min(day_open, price) * 0.99
            daily.append(f"BTC,{stamp},{day_open:.6f},{high:.6f},{low:.6f},{price:.6f},240")
            day_open = price
    for name, rows in (("hourly.csv", hourly), ("daily.csv", daily)):
        (tmp_path / name).write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_real_24_7_bars_give_one_volatility_hourly_or_daily(tmp_path: Path) -> None:
    import http.client
    import json

    from vietquant.app.server import AppServer

    # hourly bars count 24 * 365 a year and daily ones 365; 252 a year would report the daily
    # volatility sqrt(252 / 365) = 0.83 times the hourly one
    days = 365
    _around_the_clock(tmp_path, days)
    tolerance = 3 / math.sqrt(2 * (days - 1))  # three standard errors of a daily volatility
    hold = {"name": "buy_and_hold"}
    lab_vol = {}
    for name, ppy in (("hourly.csv", 24 * 365), ("daily.csv", 365)):
        run = lab.run_backtest_config({"data": {"csv": str(tmp_path / name)}, "strategy": hold})
        lab_vol[name] = run.summary["performance"]["volatility"]
        assert run.summary["significance"]["periods_per_year"] == ppy
    assert lab_vol["daily.csv"] / lab_vol["hourly.csv"] == pytest.approx(1, abs=tolerance)

    session = ResearchSession(Study.open("btc", path=tmp_path / "s.db"), roots=[tmp_path])
    mcp_vol = {}
    for name in ("hourly.csv", "daily.csv"):
        handle = _tool(session, "dataset_load_csv", {"path": str(tmp_path / name)})["dataset"]
        stats = _tool(session, "dataset_stats", {"dataset": handle})
        mcp_vol[name] = stats["symbols"][0]["annualised_volatility"]
    assert mcp_vol["daily.csv"] / mcp_vol["hourly.csv"] == pytest.approx(1, abs=tolerance)

    app = AppServer(port=0, workspace=tmp_path).start()

    def app_summary(data: dict[str, Any]) -> dict[str, Any]:
        host, port = app._httpd.server_address[:2]
        conn = http.client.HTTPConnection(host, port, timeout=120)
        body = json.dumps({"data": data, "strategy": hold})
        headers = {"Content-Type": "application/json", "X-VietQuant": "1"}
        try:
            conn.request("POST", "/api/backtest", body=body, headers=headers)
            response = conn.getresponse()
            assert response.status == 200
            return dict(json.loads(response.read())["summary"])
        finally:
            conn.close()

    try:
        app_vol = {
            name: app_summary({"csv": name})["performance"]["volatility"]
            for name in ("hourly.csv", "daily.csv")
        }
        # the built-in generator's calendar-day bars keep their 252-bar year
        synthetic = app_summary({"synthetic": {"symbols": ["AAA"], "periods": 120, "seed": 3}})
    finally:
        app.shutdown()
    assert app_vol == pytest.approx(lab_vol, rel=1e-12)
    assert synthetic["significance"]["periods_per_year"] == 252


def test_real_seven_day_daily_bars_share_one_clock_in_lab_and_optimizer(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "bars.csv", timedelta(days=1), 200)  # every calendar day
    config = {"data": {"csv": str(tmp_path / "bars.csv")}, "strategy": {"name": "buy_and_hold"}}
    run = lab.run_backtest_config(config)
    assert run.summary["significance"]["periods_per_year"] == 365
    study = Study.open("seven", path=tmp_path / "s.db")
    with pytest.warns(UserWarning, match="needs periods_per_year=365"):
        study.record_backtest(run.result, config=config)  # a bare result cannot tell
    study.record_backtest(run.result, config=config, periods_per_year=365)
    assert [t.periods_per_year for t in study.trials()] == [252, 365]
    trial = LabEvaluator(config)({"gross": 0.95})
    assert trial.error is None and trial.periods_per_year == 365
    assert trial.metrics["sharpe"] == pytest.approx(run.summary["performance"]["sharpe"], rel=1e-12)


def test_lab_synthetic_daily_bars_are_252_without_a_warning() -> None:
    run = lab.run_backtest_config(
        {
            "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 3}},
            "strategy": {"name": "buy_and_hold"},
        }
    )
    assert run.summary["significance"]["periods_per_year"] == 252
    assert va.SEVEN_DAY_WARNING not in run.summary["warnings"]


def test_lab_sweep_and_study_use_the_inferred_clock(tmp_path: Path) -> None:
    study = Study.open("weekly", path=tmp_path / "s.db")
    run = _run(
        tmp_path,
        timedelta(days=7),
        120,
        sweep={"x": {"param": "gross", "values": [0.5, 0.9]}},
    )
    assert run.summary["sweep"]["periods_per_year"] == 52
    path = tmp_path / "bars.csv"
    lab.run_backtest_config(
        {"data": {"csv": str(path)}, "strategy": {"name": "buy_and_hold"}}, study=study
    )
    assert [t.periods_per_year for t in study.trials()] == [52]


def _price_rows(symbol: str, stamps: list[int], seed: int) -> list[str]:
    rng, price = random.Random(seed), 100.0
    rows: list[str] = []
    for ts in stamps:
        last, price = price, price * math.exp(rng.gauss(0.00005, 0.002))
        hi, lo = max(last, price) * 1.0001, min(last, price) * 0.9999
        stamp = datetime.fromtimestamp(ts // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append(f"{symbol},{stamp},{last:.4f},{hi:.4f},{lo:.4f},{price:.4f},100000")
    return rows


def test_lab_scores_a_position_alike_when_another_venue_shares_the_timeline(
    tmp_path: Path,
) -> None:
    # HPG trades 02:15-07:45 UTC and SPY 14:30-21:00 UTC, so the merged timeline has 46 + 78
    # bars a session and a curve holding HPG only is flat at SPY's bars.  Counting every mark
    # (124 * 252 a year) keeps that curve's annual mean and variance, so the run scores as on
    # HPG's bars alone (up to the squared mean of a bar).
    days = _weekdays(date(2024, 1, 1), 40)
    hpg = _price_rows("HPG", _five_minute_bars(_hose(days), 0.0, 0), 1)
    spy = _price_rows("SPY", _five_minute_bars(_us(days), 0.0, 0), 2)
    header = "symbol,timestamp,open,high,low,close,volume"
    (tmp_path / "alone.csv").write_text("\n".join([header, *hpg]) + "\n", encoding="utf-8")
    (tmp_path / "both.csv").write_text("\n".join([header, *hpg, *spy]) + "\n", encoding="utf-8")
    strategy = {"name": "buy_and_hold", "params": {"weights": {"HPG": 1.0}}}
    alone, both = (
        lab.run_backtest_config({"data": {"csv": str(tmp_path / f)}, "strategy": strategy})
        for f in ("alone.csv", "both.csv")
    )
    assert alone.summary["significance"]["periods_per_year"] == 46 * 252
    assert both.summary["significance"]["periods_per_year"] == 124 * 252
    one, two = alone.summary["performance"], both.summary["performance"]
    assert two["total_return"] == pytest.approx(one["total_return"], rel=1e-12)
    assert two["volatility"] == pytest.approx(one["volatility"], rel=1e-3)
    assert two["sharpe"] == pytest.approx(one["sharpe"], rel=2e-3)


def test_optimizer_lab_evaluator_shares_one_inferred_clock(tmp_path: Path) -> None:
    path = tmp_path / "bars.csv"
    _write(path, timedelta(days=7), 120)
    evaluator = LabEvaluator({"data": {"csv": str(path)}, "strategy": {"name": "buy_and_hold"}})
    whole = evaluator({"gross": 0.9})
    window = evaluator({"gross": 0.9}, window=(0, 40))
    assert whole.error is None and window.error is None
    assert whole.periods_per_year == window.periods_per_year == 52


# ------------------------------------------------------------------ MCP


def _tool(session: ResearchSession, name: str, args: dict[str, Any]) -> dict[str, Any]:
    out = session.tools[name].handler(args)
    return dict(getattr(out, "payload", out))


def test_mcp_backtest_lockbox_and_optimize_infer_weekly_bars(tmp_path: Path) -> None:
    _write(tmp_path / "bars.csv", timedelta(days=7), 160)
    study = Study.open("mcp", path=tmp_path / "s.db")
    study.seal("2012-06-01")
    session = ResearchSession(study, roots=[tmp_path])
    handle = _tool(session, "dataset_load_csv", {"path": str(tmp_path / "bars.csv")})["dataset"]
    run = {"dataset": handle, "strategy": "buy_and_hold"}
    sig = _tool(session, "backtest", run)["metrics"]["significance"]
    assert (sig["periods_per_year"], sig["periods_per_year_inferred"]) == (52, True)
    explicit = _tool(session, "backtest", {**run, "periods_per_year": 252})["metrics"]
    assert explicit["significance"]["periods_per_year"] == 252
    search = _tool(
        session,
        "optimize",
        {**run, "space": {"gross": [0.5, 0.9]}, "n_trials": 2, "sampler": "grid"},
    )
    assert (search["periods_per_year"], search["periods_per_year_inferred"]) == (52, True)
    assert [t.periods_per_year for t in study.trials()] == [52, 252, 52, 52]
    opened = _tool(session, "lockbox_open", run)["lockbox"]
    assert opened["periods_per_year"] == 52


def test_mcp_dataset_stats_infer_hourly_bars_unless_ppy_is_given(tmp_path: Path) -> None:
    # hourly bars around the clock on 15 weekdays: 24 bars a session, 252 sessions a year
    _write(tmp_path / "bars.csv", timedelta(hours=1), 24 * 15, weekdays=True)
    session = ResearchSession(Study.open("stats", path=tmp_path / "s.db"), roots=[tmp_path])
    handle = _tool(session, "dataset_load_csv", {"path": str(tmp_path / "bars.csv")})["dataset"]
    inferred = _tool(session, "dataset_stats", {"dataset": handle})
    assert (inferred["periods_per_year"], inferred["periods_per_year_inferred"]) == (6048, True)
    explicit = _tool(session, "dataset_stats", {"dataset": handle, "ppy": 252})
    assert (explicit["periods_per_year"], explicit["periods_per_year_inferred"]) == (252, False)
    ratio = (
        inferred["symbols"][0]["annualised_volatility"]
        / explicit["symbols"][0]["annualised_volatility"]
    )
    assert ratio == pytest.approx(math.sqrt(24), rel=1e-12)
    daily = _tool(session, "dataset_synthetic", {"seed": 1, "symbols": ["AAA"], "days": 120})
    stats = _tool(session, "dataset_stats", {"dataset": daily["dataset"]})
    assert stats["periods_per_year"] == 252 and "warnings" not in stats


def _venue_rows(
    symbol: str, first: datetime, step: timedelta, n: int
) -> tuple[list[str], list[float]]:
    """``n`` weekday bars of a random walk from ``first``, ``step`` apart, and their closes."""
    rng, t, price = random.Random(symbol), first, 100.0
    rows: list[str] = []
    closes: list[float] = []
    while len(rows) < n:
        if t.weekday() < 5:
            last, price = price, price * (1 + rng.gauss(0.0005, 0.02))
            hi, lo = max(last, price) * 1.001, min(last, price) * 0.999
            stamp = t.strftime("%Y-%m-%dT%H:%M:%SZ")
            rows.append(f"{symbol},{stamp},{last:.4f},{hi:.4f},{lo:.4f},{price:.4f},1000")
            closes.append(float(f"{price:.4f}"))
        t += step
    return rows, closes


def _two_venues(path: Path, n: int) -> list[float]:
    """HPG daily at 07:45 UTC (Hanoi close) and SPY daily at 21:00 UTC (New York close) on the
    same weekdays; returns HPG's closes."""
    hpg, closes = _venue_rows("HPG", datetime(2023, 1, 2, 7, 45, tzinfo=UTC), timedelta(1), n)
    spy, _ = _venue_rows("SPY", datetime(2023, 1, 2, 21, 0, tzinfo=UTC), timedelta(1), n)
    header = "symbol,timestamp,open,high,low,close,volume"
    path.write_text("\n".join([header, *hpg, *spy]) + "\n", encoding="utf-8")
    return closes


def test_mcp_dataset_stats_give_each_symbol_the_clock_of_its_own_bars(tmp_path: Path) -> None:
    # the merged timeline of two venues has two stamps a day (504 a year); each symbol has one
    closes = _two_venues(tmp_path / "two.csv", 120)
    session = ResearchSession(Study.open("venues", path=tmp_path / "s.db"), roots=[tmp_path])
    handle = _tool(session, "dataset_load_csv", {"path": str(tmp_path / "two.csv")})["dataset"]
    stats = _tool(session, "dataset_stats", {"dataset": handle})
    by_symbol = {row["symbol"]: row for row in stats["symbols"]}
    assert stats["periods_per_year"] == 252
    assert by_symbol["HPG"]["periods_per_year"] == by_symbol["SPY"]["periods_per_year"] == 252
    returns = [b / a - 1 for a, b in zip(closes, closes[1:], strict=False)]
    mean = math.fsum(returns) / len(returns)
    std = math.sqrt(math.fsum((r - mean) ** 2 for r in returns) / (len(returns) - 1))
    assert by_symbol["HPG"]["annualised_volatility"] == pytest.approx(std * math.sqrt(252))
    # an hourly symbol beside a daily one: each keeps its own clock and none is shared
    hourly, _ = _venue_rows("BTC", datetime(2023, 1, 2, tzinfo=UTC), timedelta(hours=1), 24 * 15)
    daily, _ = _venue_rows("HPG", datetime(2023, 1, 2, 7, 45, tzinfo=UTC), timedelta(1), 60)
    mixed = "\n".join(["symbol,timestamp,open,high,low,close,volume", *hourly, *daily])
    (tmp_path / "mixed.csv").write_text(mixed + "\n", encoding="utf-8")
    handle = _tool(session, "dataset_load_csv", {"path": str(tmp_path / "mixed.csv")})["dataset"]
    stats = _tool(session, "dataset_stats", {"dataset": handle})
    clocks = {row["symbol"]: row["periods_per_year"] for row in stats["symbols"]}
    assert clocks == {"BTC": 24 * 252, "HPG": 252} and stats["periods_per_year"] is None


def test_mcp_synthetic_dataset_is_252_without_a_warning(tmp_path: Path) -> None:
    session = ResearchSession(Study.open("syn", path=tmp_path / "s.db"))
    handle = _tool(session, "dataset_synthetic", {"seed": 1, "symbols": ["AAA"], "days": 120})[
        "dataset"
    ]
    out = _tool(session, "backtest", {"dataset": handle, "strategy": "buy_and_hold"})
    assert out["metrics"]["significance"]["periods_per_year"] == 252
    assert va.SEVEN_DAY_WARNING not in out["warnings"]


# ------------------------------------------------------------------ regime study and app


def _write_symbols(path: Path, symbols: list[str], step: timedelta, n: int) -> None:
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for k, symbol in enumerate(symbols):
        rng, t, price = random.Random(k), datetime(2010, 1, 4, tzinfo=UTC), 50.0 + 10 * k
        for _ in range(n):
            last, price = price, price * (1 + rng.gauss(0.002, 0.03))
            hi, lo = max(last, price) * 1.001, min(last, price) * 0.999
            rows.append(
                f"{symbol},{t.isoformat()},{last:.4f},{hi:.4f},{lo:.4f},{price:.4f},1000000"
            )
            t += step
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_regime_study_infers_weekly_bars_unless_given(tmp_path: Path) -> None:
    from vietquant.regimes.study import run_regime_study

    _write_symbols(tmp_path / "idx.csv", ["IDX"], timedelta(days=7), 300)
    spec = {"vol_window": 10, "dir_window": 10, "percentile_window": 80, "min_duration": 3}
    config = {"data": {"csv": "idx.csv"}, "spec": spec, "acf": None}
    summary = run_regime_study(config, base_dir=tmp_path).summary
    assert (summary["periods_per_year"], summary["periods_per_year_inferred"]) == (52, True)
    fixed = run_regime_study({**config, "periods_per_year": 252}, base_dir=tmp_path).summary
    assert (fixed["periods_per_year"], fixed["periods_per_year_inferred"]) == (252, False)


def test_app_portfolio_dashboard_infers_weekly_bars_unless_given(tmp_path: Path) -> None:
    import http.client
    import json

    from vietquant.app.server import AppServer

    # three weekly symbols and one daily: the portfolio's returns are on the dates every symbol
    # has a bar, which are weekly, though the merged timeline is daily
    _write_symbols(tmp_path / "w.csv", ["AAA", "BBB", "CCC"], timedelta(days=7), 140)
    _write_symbols(tmp_path / "d.csv", ["DDD"], timedelta(days=1), 140 * 7)
    daily = (tmp_path / "d.csv").read_text(encoding="utf-8").splitlines()[1:]
    weekly = (tmp_path / "w.csv").read_text(encoding="utf-8").splitlines()
    (tmp_path / "weekly.csv").write_text("\n".join(weekly + daily) + "\n", encoding="utf-8")
    app = AppServer(port=0, workspace=tmp_path).start()

    def payload(body: dict[str, Any]) -> dict[str, Any]:
        host, port = app._httpd.server_address[:2]
        conn = http.client.HTTPConnection(host, port, timeout=120)
        headers = {"Content-Type": "application/json", "X-VietQuant": "1"}
        try:
            conn.request("POST", "/api/portfolio", body=json.dumps(body), headers=headers)
            response = conn.getresponse()
            assert response.status == 200
            return json.loads(response.read())["payload"]
        finally:
            conn.close()

    try:
        body = {"data": {"csv": "weekly.csv"}, "lookback": 100}
        assert payload(body)["periods_per_year"] == 52
        assert payload({**body, "periods_per_year": 252})["periods_per_year"] == 252
    finally:
        app.shutdown()


def test_factor_mining_records_trials_on_the_inferred_clock(tmp_path: Path) -> None:
    from vietquant.data.spec import load_data
    from vietquant.research.mining import mine

    class _One:
        def propose(self, history: Any) -> list[str]:
            return [] if history else ["Div(Mean($close,5),Mean($close,20))"]

    _write_symbols(tmp_path / "w.csv", [f"S{k}" for k in range(6)], timedelta(days=7), 200)
    data = load_data({"csv": str(tmp_path / "w.csv")}).data
    study = Study.open("mine", path=tmp_path / "s.db")
    assert mine(study, data, _One(), rounds=1, min_names=3).n_recorded == 1
    assert [t.periods_per_year for t in study.trials()] == [52]


def test_macro_quadrant_performance_infers_monthly_returns() -> None:
    from vietquant.macro.regime import QuadrantRegimes

    quads = QuadrantRegimes(
        (datetime(2000, 1, 1, tzinfo=UTC),), ("goldilocks",), (1.0,), (1.0,), "median", 12
    )
    stamps = [i * 30 * DAY + 946_684_800 * 10**9 for i in range(13)]  # from 2000-01-01
    returns = [0.01, 0.03] * 6
    row = next(quads.performance(returns, stamps).rows())
    assert row["ann_return"] == pytest.approx(0.02 * 12)  # mean 2% a month, 12 months
    fixed = next(quads.performance(returns, stamps, periods_per_year=252).rows())
    assert fixed["ann_return"] == pytest.approx(0.02 * 252)


def test_composed_strategy_stats_infer_weekly_bars(tmp_path: Path) -> None:
    from vietquant.backtest.compose import apply_weights, stack

    path = tmp_path / "bars.csv"
    _write(path, timedelta(days=7), 120)
    runs = {
        name: lab.run_backtest_config(
            {"data": {"csv": str(path)}, "strategy": {"name": "buy_and_hold", "params": params}}
        ).result
        for name, params in (("half", {"gross": 0.5}), ("full", {"gross": 0.9}))
    }
    composed = apply_weights(stack(runs), "equal")
    assert composed.stats["cagr"] == pytest.approx(_cagr(list(composed.equity), 52), rel=1e-12)
    fixed = apply_weights(stack(runs), "equal", periods_per_year=252)
    assert fixed.stats["cagr"] == pytest.approx(_cagr(list(fixed.equity), 252), rel=1e-12)


# ------------------------------------------------------------------ ask


def test_ask_kelly_growth_on_synthetic_bars_uses_252_periods() -> None:
    card = ask("What is the Kelly fraction of the market?", seed=3).card
    assert card.evidence["periods_per_year"] == 252
    assert not any("every day of the week" in limit for limit in card.limits)


def test_ask_kelly_on_seven_day_csv_bars_uses_365(tmp_path: Path) -> None:
    # the same generator's calendar-day bars, but read from a CSV: real bars on every day
    _, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=300, seed=5
    )
    lines = ["symbol,timestamp,open,high,low,close,volume"]
    for b in bars:
        stamp = datetime.fromtimestamp(b.ts_ns / 1e9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        lines.append(f"{b.symbol},{stamp},{b.open},{b.high},{b.low},{b.close},{b.volume}")
    (tmp_path / "bars.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    card = ask("What is the Kelly fraction of the market?", csv="bars.csv", roots=[tmp_path]).card
    assert card.evidence["periods_per_year"] == 365
    assert not any("every day of the week" in limit for limit in card.limits)


def test_ask_kelly_refuses_symbols_on_two_clocks(tmp_path: Path) -> None:
    # HPG closes at 07:45 UTC and SPY at 21:00 UTC: the equal-weight series would hold one
    # symbol at each stamp, 504 stamps a year, and report twice the growth of either clock
    _two_venues(tmp_path / "two.csv", 300)
    result = ask("What is the Kelly fraction of the market?", csv="two.csv", roots=[tmp_path])
    evidence = result.card.evidence
    assert evidence["findings"][0]["id"] == "mixed_calendars"
    assert "periods_per_year" not in evidence and "f_star" not in evidence
    assert {row[0] for row in evidence["mixed_calendars"]} == {"HPG", "SPY"}


# ------------------------------------------------------------------ fast engine


def _weekly_panel(n: int = 160) -> Any:
    from vietquant.fast import Panel

    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(7)
    close = 100 * np.cumprod(1 + rng.normal(0.002, 0.03, (n, 3)), axis=0)
    stamps = [(MONDAY + 7 * i) * DAY for i in range(n)]
    return Panel.from_arrays(close, close, ["AAA", "BBB", "CCC"], ts_ns=stamps)


def _sharpe(equity: Any, ppy: int) -> float:
    returns = va.simple_returns([float(v) for v in equity])
    mean = math.fsum(returns) / len(returns)
    std = math.sqrt(math.fsum((r - mean) ** 2 for r in returns) / (len(returns) - 1))
    return mean / std * math.sqrt(ppy)


def test_fast_backtest_and_sweep_infer_weekly_bars_like_the_optimizer() -> None:
    np = pytest.importorskip("numpy")
    from vietquant.fast import backtest, from_signals, sweep
    from vietquant.research.optimize import FastEvaluator

    panel = _weekly_panel()
    assert panel.periods_per_year() == 52
    weights = np.full(panel.shape, 0.3)
    result = backtest(panel, weights)
    assert result.stats["sharpe"] == pytest.approx(_sharpe(result.equity, 52), rel=1e-12)
    fixed = backtest(panel, weights, periods_per_year=252)
    assert fixed.stats["sharpe"] == pytest.approx(_sharpe(result.equity, 252), rel=1e-12)
    grid = {"fast": [3, 5], "slow": [10, 20]}
    swept = sweep(panel, "sma_crossover", grid)
    evaluator = FastEvaluator(panel, "sma_crossover")
    for row, params in zip(swept.table.rows(), swept.sets, strict=True):
        assert row["sharpe"] == pytest.approx(evaluator(params).metrics["sharpe"], rel=1e-9)
    entries = np.zeros(panel.shape, dtype=bool)
    entries[0] = True
    assert from_signals(panel, entries, None).periods_per_year == 52
    assert from_signals(panel, entries, None, freq="D").periods_per_year == 252


def test_fast_panel_without_timestamps_keeps_252() -> None:
    np = pytest.importorskip("numpy")
    from vietquant.fast import Panel

    close = 100 * np.cumprod(np.full((40, 2), 1.01), axis=0)
    panel = Panel.from_arrays(close, close)
    assert panel.periods_per_year() == 252 and panel.periods_per_year(52) == 52
    with pytest.raises(ValueError, match="positive"):
        panel.periods_per_year(0)


# ------------------------------------------------------------------ filter validation


def test_filter_walk_forward_and_holdout_infer_weekly_bars() -> None:
    from vietquant.research.validation import Holdout, walk_forward_filter

    rng = random.Random(3)
    returns = [rng.gauss(0.002, 0.02) for _ in range(300)]
    score = [rng.random() for _ in range(300)]
    ts = [datetime(2015, 1, 5, tzinfo=UTC) + timedelta(weeks=k) for k in range(300)]
    args = {"first_is_end": 120, "step": 60, "qs": [0.3, 0.5]}
    weekly = walk_forward_filter(returns, score, ts, **args)
    oos = list(weekly.oos_returns)
    mean = math.fsum(oos) / len(oos)
    std = math.sqrt(math.fsum((r - mean) ** 2 for r in oos) / (len(oos) - 1))
    assert weekly.stitched_sharpe == pytest.approx(mean / std * math.sqrt(52), rel=1e-12)
    numbered = walk_forward_filter(returns, score, list(range(300)), **args)
    assert numbered.stitched_sharpe == pytest.approx(mean / std * math.sqrt(252), rel=1e-12)
    held = Holdout(returns, score, ts, start=250).evaluate(sign=1, q=0.5)
    assert held["periods_per_year"] == 52


# ------------------------------------------------------------------ callers without a report


@pytest.fixture(scope="module")
def every_day() -> dict[str, Any]:
    """Synthetic bars on every calendar day, and runs on them: nothing in the data says that
    they are synthetic once they leave the lab."""
    pytest.importorskip("numpy")
    from decimal import Decimal

    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.strategy import BuyAndHold, SmaCrossover
    from vietquant.data.bars import MarketData
    from vietquant.fast import Panel

    symbols = [f"S{k}" for k in range(6)]
    start = datetime(2020, 1, 6, tzinfo=UTC)
    instruments, bars = synthetic_universe(symbols, start=start, periods=160, seed=4)
    data = MarketData.from_bars(bars)
    config = BacktestConfig(initial_cash=Decimal(1_000_000))
    runs = {
        "hold": run_backtest(data, instruments, BuyAndHold(), config),
        "sma": run_backtest(data, instruments, SmaCrossover(fast=5, slow=20), config),
    }
    rng = random.Random(5)
    return {
        "data": data,
        "instruments": instruments,
        "runs": runs,
        "panel": Panel.from_market_data(data),
        "returns": list(runs["hold"].returns()),
        "score": [rng.random() for _ in runs["hold"].returns()],
        "times": [datetime.fromtimestamp(t / 1e9, UTC) for t in runs["hold"].timestamps[1:]],
    }


class _OneExpression:
    def propose(self, history: Any) -> list[str]:
        return [] if history else ["Div(Mean($close,5),Mean($close,20))"]


def _callers(tmp_path: Path) -> dict[str, Callable[[dict[str, Any], int | None], Any]]:
    from vietquant.backtest.compose import apply_weights, stack
    from vietquant.fast import backtest, from_signals, sweep
    from vietquant.macro.regime import QuadrantRegimes
    from vietquant.research.diagnostics import diagnose
    from vietquant.research.mining import mine
    from vietquant.research.optimize import FastEvaluator
    from vietquant.research.validation import Holdout, walk_forward_filter

    np = pytest.importorskip("numpy")
    quads = QuadrantRegimes(
        (datetime(2000, 1, 1, tzinfo=UTC),), ("goldilocks",), (1.0,), (1.0,), "median", 12
    )

    def entries(panel: Any) -> Any:
        out = np.zeros(panel.shape, dtype=bool)
        out[0] = True
        return out

    def study(ppy: int | None) -> Study:
        return Study.open(f"mine-{ppy}", path=tmp_path / "s.db")

    return {
        "performance_summary": lambda d, ppy: va.performance_summary(
            list(d["runs"]["hold"].timestamps),
            [float(v) for v in d["runs"]["hold"].equity],
            periods_per_year=ppy,
        ),
        "fast.backtest": lambda d, ppy: backtest(
            d["panel"], np.full(d["panel"].shape, 0.1), periods_per_year=ppy
        ),
        "fast.sweep": lambda d, ppy: sweep(
            d["panel"], "sma_crossover", {"fast": [5, 8], "slow": [20]}, periods_per_year=ppy
        ),
        "fast.from_signals": lambda d, ppy: from_signals(
            d["panel"], entries(d["panel"]), None, freq=ppy
        ),
        "FastEvaluator": lambda d, ppy: FastEvaluator(
            d["panel"], "sma_crossover", periods_per_year=ppy
        ),
        "mine": lambda d, ppy: mine(
            study(ppy), d["data"], _OneExpression(), rounds=1, min_names=3, periods_per_year=ppy
        ),
        "walk_forward_filter": lambda d, ppy: walk_forward_filter(
            d["returns"],
            d["score"],
            d["times"],
            first_is_end=80,
            step=40,
            qs=[0.5],
            periods_per_year=ppy,
        ),
        # a holdout is spent once evaluated: the second call holds out other bars
        "Holdout": lambda d, ppy: Holdout(
            d["returns"], d["score"], d["times"], start=120 if ppy is None else 125
        ).evaluate(sign=1, q=0.5, periods_per_year=ppy),
        "apply_weights": lambda d, ppy: apply_weights(
            stack(d["runs"]), "equal", periods_per_year=ppy
        ),
        "QuadrantRegimes.performance": lambda d, ppy: quads.performance(
            d["returns"], list(d["runs"]["hold"].timestamps), periods_per_year=ppy
        ),
        "diagnose": lambda d, ppy: diagnose(
            d["runs"]["sma"], d["instruments"], periods_per_year=ppy
        ),
    }


_CALLERS = (
    "performance_summary",
    "fast.backtest",
    "fast.sweep",
    "fast.from_signals",
    "FastEvaluator",
    "mine",
    "walk_forward_filter",
    "Holdout",
    "apply_weights",
    "QuadrantRegimes.performance",
    "diagnose",
)


@pytest.mark.parametrize("caller", _CALLERS)
def test_seven_day_bars_without_a_clock_warn_where_the_caller_called(
    every_day: dict[str, Any], tmp_path: Path, caller: str
) -> None:
    call = _callers(tmp_path)[caller]
    with pytest.warns(UserWarning, match="needs periods_per_year=365") as seen:
        call(every_day, None)
    ours = [w for w in seen if "every day of the week" in str(w.message)]
    assert {w.filename for w in ours} == {__file__}  # the line of the call, not the package
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Daily bars fall on every day")
        call(every_day, 252)


# ------------------------------------------------------------------ result cache


def test_result_cache_ignores_scores_of_an_older_scoring_version() -> None:
    from vietquant.experiments import config_hash
    from vietquant.research.optimize import (
        SCORING_VERSION,
        CallableEvaluator,
        Evaluation,
        ResultCache,
        optimize,
    )
    from vietquant.research.search import Float, Space

    def score(params: dict[str, float]) -> float:
        return -((params["x"] - 0.3) ** 2)

    space = Space({"x": Float(-1, 1)})
    fresh = optimize(score, space, n_trials=4, seed=1, cache=ResultCache(), fingerprint="d")
    evaluator = CallableEvaluator(score, fingerprint="d")

    def seeded(version: int) -> ResultCache:
        cache = ResultCache()
        for trial in fresh.trials:
            identity = {
                "id": evaluator.cache_key(trial.params, trial.budget, None),
                "data": "d",
                "scoring_version": version,
            }
            cache.put(config_hash(identity), Evaluation({"value": 99.0}))
        return cache

    stale = optimize(score, space, n_trials=4, seed=1, cache=seeded(2), fingerprint="d")
    assert stale.n_cached == 0
    assert [t.score for t in stale.trials] == [t.score for t in fresh.trials]
    current = optimize(
        score, space, n_trials=4, seed=1, cache=seeded(SCORING_VERSION), fingerprint="d"
    )
    assert SCORING_VERSION == 3 and current.n_cached == 4
    assert {t.score for t in current.trials} == {99.0}
