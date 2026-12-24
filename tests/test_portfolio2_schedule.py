"""Calendar rules on the Vietnamese calendar, bar-time schedules and weight transforms."""

from __future__ import annotations

import math
import random
from datetime import UTC, date, datetime, time, timedelta

import pytest

from vietquant.core.domain import to_ns
from vietquant.core.schedule import (
    Schedule,
    after_open,
    at,
    before_close,
    date_rule_from,
    day_of_month,
    every,
    every_day,
    month_end,
    month_start,
    on,
    quarter_end,
    quarter_start,
    resolve_calendar,
    week_end,
    week_start,
    weekdays,
    year_end,
    year_start,
)
from vietquant.markets import get_market
from vietquant.markets.vn_calendar import vn_holidays
from vietquant.portfolio.schedule import (
    DriftTrigger,
    RebalanceOver,
    drift,
    drift_rebalance_bars,
    drifted_weights,
    limit_deltas,
    limit_weights,
    rebalance_over,
    scale_to_vol,
)

HOSE = get_market("vn.hose").calendar


def _closed(day: date) -> bool:
    """Independent definition of a closure: weekend or an official/lunar-baseline holiday."""
    return day.weekday() >= 5 or day in vn_holidays(day.year)


def _calendar_days(start: date, end: date) -> list[date]:
    out, day = [], start
    while day <= end:
        out.append(day)
        day += timedelta(days=1)
    return out


def _brute_period_dates(start: date, end: date, key, anchor: str, n: int) -> list[date]:
    groups: dict[object, list[date]] = {}
    for d in _calendar_days(start, end):
        if not _closed(d):
            groups.setdefault(key(d), []).append(d)
    out = []
    for days in groups.values():
        if len(days) > n:
            out.append(days[n] if anchor == "start" else days[-1 - n])
    return sorted(out)


WINDOW = (date(2022, 12, 1), date(2026, 12, 31))


@pytest.mark.parametrize("n", [0, 1, 3])
def test_month_rules_match_brute_force_over_vn_calendar(n: int) -> None:
    key = lambda d: (d.year, d.month)  # noqa: E731
    lo, hi = date(2023, 1, 1), date(2026, 12, 31)
    assert month_end(n).dates(lo, hi, HOSE) == _brute_period_dates(lo, hi, key, "end", n)
    assert month_start(n).dates(lo, hi, HOSE) == _brute_period_dates(lo, hi, key, "start", n)


def test_other_periods_match_brute_force() -> None:
    lo, hi = date(2023, 1, 1), date(2026, 12, 31)
    cases = [
        (week_start, lambda d: d.isocalendar()[:2], "start"),
        (week_end, lambda d: d.isocalendar()[:2], "end"),
        (quarter_start, lambda d: (d.year, (d.month - 1) // 3), "start"),
        (quarter_end, lambda d: (d.year, (d.month - 1) // 3), "end"),
        (year_start, lambda d: d.year, "start"),
        (year_end, lambda d: d.year, "end"),
    ]
    for maker, key, anchor in cases:
        for n in (0, 2):
            # the brute force groups the whole window; a range that starts mid-period must agree
            want = _brute_period_dates(date(2022, 12, 26), date(2027, 1, 3), key, anchor, n)
            want = [d for d in want if lo <= d <= hi]
            assert maker(n).dates(lo, hi, HOSE) == want, (maker.__name__, n)


def test_tet_and_national_holidays_are_skipped() -> None:
    ends = month_end().dates(date(2023, 1, 1), date(2026, 12, 31), HOSE)
    assert len(ends) == 48
    assert not any(_closed(d) for d in ends)
    # Tet 2025: the market is shut 27-31 January, so January's last trading day is Friday the 24th
    assert date(2025, 1, 24) in ends and date(2025, 1, 31) not in ends
    # Tet 2024 (10 February, closed 8-14 February); January 2024 ends on the 31st
    assert date(2024, 1, 31) in ends
    # the week of 28 April 2025 ends on the 29th: 30 April, 1 and 2 May are closed
    assert week_end().dates(date(2025, 4, 28), date(2025, 5, 4), HOSE) == [date(2025, 4, 29)]
    # a range starting mid-month still reports the month's true last day
    assert month_end().dates(date(2025, 1, 20), date(2025, 1, 31), HOSE) == [date(2025, 1, 24)]
    assert month_end().dates(date(2025, 1, 25), date(2025, 1, 31), HOSE) == []


def test_carry_policies_for_explicit_dates() -> None:
    closed = date(2025, 4, 30)  # Wednesday, Reunification Day
    assert not HOSE.is_trading_day(closed)
    assert on(closed).dates(date(2025, 4, 1), date(2025, 5, 31), HOSE) == [date(2025, 5, 5)]
    assert on(closed, carry="previous").dates(date(2025, 4, 1), date(2025, 5, 31), HOSE) == [
        date(2025, 4, 29)
    ]
    assert on(closed, carry="skip").dates(date(2025, 4, 1), date(2025, 5, 31), HOSE) == []
    wed = weekdays("wed", carry="skip").dates(date(2025, 4, 21), date(2025, 5, 14), HOSE)
    assert wed == [date(2025, 4, 23), date(2025, 5, 7), date(2025, 5, 14)]
    wed_next = weekdays(2, carry="next").dates(date(2025, 4, 21), date(2025, 5, 14), HOSE)
    assert date(2025, 5, 5) in wed_next and closed not in wed_next
    assert day_of_month(31).dates(date(2025, 2, 1), date(2025, 2, 28), HOSE) == [
        date(2025, 2, 3),  # 31 January falls in the Tet closure and carries forward
        date(2025, 2, 28),
    ]
    assert date(2025, 6, 15).weekday() == 6  # a Sunday: skipped, or carried to Monday
    assert day_of_month(15, "skip").dates(date(2025, 6, 1), date(2025, 6, 30), HOSE) == []
    assert day_of_month(15).dates(date(2025, 6, 1), date(2025, 6, 30), HOSE) == [date(2025, 6, 16)]
    with pytest.raises(ValueError):
        on(closed, carry="sideways")
    with pytest.raises(ValueError):
        weekdays("funday")


def test_combinators_and_every_day() -> None:
    lo, hi = date(2025, 3, 1), date(2025, 3, 31)
    ends, starts = month_end(), month_start()
    both = (ends | starts).dates(lo, hi, HOSE)
    assert both == sorted({*ends.dates(lo, hi, HOSE), *starts.dates(lo, hi, HOSE)})
    assert (ends & starts).dates(lo, hi, HOSE) == []
    days = every_day().dates(lo, hi, HOSE)
    assert (~ends).dates(lo, hi, HOSE) == [d for d in days if d not in ends.dates(lo, hi, HOSE)]


def test_date_rule_specs() -> None:
    cal = resolve_calendar("vn.hose")
    lo, hi = date(2025, 1, 1), date(2025, 12, 31)
    assert date_rule_from("M").dates(lo, hi, cal) == month_end().dates(lo, hi, cal)
    assert date_rule_from({"every": "M", "anchor": "first", "offset": 1}).dates(lo, hi, cal) == (
        month_start(1).dates(lo, hi, cal)
    )
    assert date_rule_from("quarter_end").dates(lo, hi, cal) == quarter_end().dates(lo, hi, cal)
    assert date_rule_from({"on": ["2025-01-31"], "carry": "previous"}).dates(lo, hi, cal) == [
        date(2025, 1, 24)
    ]
    with pytest.raises(ValueError):
        date_rule_from("fortnight")
    with pytest.raises(ValueError):
        date_rule_from({"anchor": "first"})
    with pytest.raises(ValueError):
        resolve_calendar("mars.exchange")


def test_date_rules_follow_trade_dates_and_accept_plain_calendar_objects() -> None:
    # CME books the Sunday evening on the next business day: April 2023 ends on Friday the 28th
    # for daily bars, though Globex trades on Sunday the 30th.
    cme = resolve_calendar("futures.cme")
    assert month_end().dates(date(2023, 4, 1), date(2023, 4, 30), cme) == [date(2023, 4, 28)]

    class Weekdays:  # a calendar object with trading days only
        tz = UTC

        def is_trading_day(self, day: date) -> bool:
            return day.weekday() < 5

        def trading_days(self, start: date, end: date) -> list[date]:
            days = (start + timedelta(days=k) for k in range((end - start).days + 1))
            return [d for d in days if self.is_trading_day(d)]

    plain = Schedule(month_end(), calendar=Weekdays())
    assert len(plain.dates(date(2023, 1, 1), date(2023, 12, 31))) == 12


def test_time_rules_fire_once_per_instant_across_clock_changes() -> None:
    """CME crypto trades through the Sunday clock changes (from 2026-05-29, SER-9740R).  Events
    are instants: 01:30 on the autumn day is the first 01:30 (CDT) only, minutes are elapsed
    time, and a time the spring change skips falls on the jump (03:00 CDT)."""
    from zoneinfo import ZoneInfo

    from vietquant.core.domain import from_ns
    from vietquant.markets import futures

    btc, ct = futures.calendar("crypto"), ZoneInfo("America/Chicago")
    # half-hour bars from 00:30 CDT to 03:30 CST on 1 November 2026
    start = datetime(2026, 11, 1, 5, 30, tzinfo=UTC)
    stamps = [to_ns(start + timedelta(minutes=30 * i)) for i in range(9)]
    fired = Schedule(every_day(), at("01:30"), calendar=btc).bar_indices(stamps)
    assert [from_ns(stamps[i]).astimezone(ct) for i in fired] == [
        datetime(2026, 11, 1, 1, 30, tzinfo=ct)
    ]
    assert Schedule(every_day(), every(30), calendar=btc).bar_indices(stamps) == list(range(9))
    # every 60 minutes from the Friday 16:02 open: one event an hour, the repeated hour included
    monday = date(2026, 11, 2)
    hourly = Schedule(every_day(), every(60), calendar=btc).events(monday, monday)
    utc = [t.astimezone(UTC) for t in hourly]  # same-zone datetimes subtract by wall clock
    steps = {b - a for a, b in zip(utc, utc[1:], strict=False)}
    assert steps == {timedelta(hours=1), timedelta(hours=3)}  # 3 h over the Saturday maintenance
    # spring: 35 hours after the Friday 16:02 CST open is Sunday 04:02 CDT; 02:30 does not exist
    spring = date(2027, 3, 15)
    opened = Schedule(every_day(), after_open(35 * 60), calendar=btc).events(spring, spring)
    assert opened == [datetime(2027, 3, 14, 4, 2, tzinfo=ct)]
    skipped = Schedule(every_day(), at("02:30"), calendar=btc).events(spring, spring)
    assert datetime(2027, 3, 14, 3, tzinfo=ct) in skipped
    assert all(t.astimezone(UTC) != datetime(2027, 3, 14, 8, 30, tzinfo=UTC) for t in skipped)


def test_time_rules_cover_the_sessions_of_a_trade_date() -> None:
    """Globex books the Sunday evening on Monday: Monday's events start on Sunday at 17:00, end
    with Monday's 16:00 close, and fire on Sunday evening bars."""
    from zoneinfo import ZoneInfo

    from vietquant.markets import futures

    ct, ny = ZoneInfo("America/Chicago"), ZoneInfo("America/New_York")
    monday = date(2026, 6, 29)
    hourly = Schedule(every_day(), every(60), calendar="futures.cme").events(monday, monday)
    assert hourly[0] == datetime(2026, 6, 28, 17, tzinfo=ct) and len(hourly) == 7 + 16
    assert hourly[-1] == datetime(2026, 6, 29, 15, tzinfo=ct)
    fx = Schedule(every_day(), every(60), calendar="fx.spot").events(monday, monday)
    assert fx[0] == datetime(2026, 6, 28, 17, tzinfo=ny) and len(fx) == 24
    sunday_bar = Schedule(every_day(), every(60), calendar="futures.cme")
    sunday = to_ns(datetime(2026, 6, 28, 18, tzinfo=ct))
    assert sunday_bar.fires(sunday, sunday + 3600 * 10**9)
    # CME crypto trades around the clock from 2026-05-29 (SER-9740R): Saturday has events
    # outside its 02:00-04:00 maintenance, and they belong to Monday's trade date.
    btc = Schedule(every_day(), every(60), calendar=futures.calendar("crypto"))
    saturday = [t for t in btc.events(monday, monday) if t.date() == date(2026, 6, 27)]
    assert len(saturday) == 22 and not any(2 <= t.hour < 4 for t in saturday)
    month_end_close = Schedule(month_end(), before_close(60), calendar="futures.cme")
    assert month_end_close.events(date(2026, 4, 1), date(2026, 4, 30)) == [
        datetime(2026, 4, 30, 15, tzinfo=ct)
    ]
    evening = Schedule(every_day(), at("18:00"), calendar="futures.cme")
    assert evening.events(monday, monday) == [datetime(2026, 6, 28, 18, tzinfo=ct)]


def test_time_rules_on_hose_sessions() -> None:
    day = date(2025, 3, 3)

    def hm(rule) -> list[str]:
        return [t.strftime("%H:%M") for t in rule.times(day, HOSE)]

    assert hm(after_open(30)) == ["09:45"]  # continuous trading opens at 09:15
    assert hm(before_close(15)) == ["14:15"]  # continuous trading ends at 14:30
    assert hm(at("14:00")) == ["14:00"]
    assert hm(at("09:05", phases=None)) == ["09:05"]
    assert at("09:05", phases=[HOSE.sessions(day)[1].phase]).times(day, HOSE) == []
    assert hm(every(60)) == ["09:15", "10:15", "11:15", "13:15", "14:15"]  # none in the lunch break
    assert after_open(0).times(date(2025, 3, 1), HOSE) == []  # Saturday
    with pytest.raises(ValueError):
        every(0)


def _daily_bars(start: date, end: date, cal=HOSE) -> list[int]:
    """Bar closes at 15:00 local on every trading day of ``cal`` (UTC+7)."""
    return [
        to_ns(datetime.combine(d, time(15, 0), tzinfo=cal.tz))
        for d in _calendar_days(start, end)
        if cal.is_trading_day(d)
    ]


def test_schedule_fires_on_the_month_end_bars() -> None:
    stamps = _daily_bars(date(2024, 12, 2), date(2025, 6, 30))
    sched = Schedule(month_end(), calendar="vn.hose")
    idx = sched.bar_indices(stamps)
    local = [datetime.fromtimestamp(stamps[i] / 1e9, UTC).astimezone(HOSE.tz).date() for i in idx]
    assert local == month_end().dates(date(2024, 12, 2), date(2025, 6, 30), HOSE)
    # first bar fires only for its own date; a rule date absent from the data fires on the next bar
    assert Schedule(month_start(), calendar="vn.hose").bar_indices(stamps)[0] == 0
    gappy = [t for k, t in enumerate(stamps) if k != idx[2]]
    again = Schedule(month_end(), calendar="vn.hose").bar_indices(gappy)
    assert len(again) == len(idx) - 0 and again[2] == idx[2]  # carried to the following bar


def test_schedule_with_time_rule_and_events() -> None:
    sched = Schedule(week_end(), after_open(30), "vn.hose")
    events = sched.events(date(2025, 3, 3), date(2025, 3, 16))
    assert [e.strftime("%Y-%m-%d %H:%M") for e in events] == [
        "2025-03-07 09:45",
        "2025-03-14 09:45",
    ]
    assert [e.tzinfo is not None for e in events] == [True, True]
    stamps = [
        to_ns(datetime.combine(date(2025, 3, 7), time(h, m), tzinfo=HOSE.tz))
        for h, m in ((9, 30), (9, 45), (10, 0))
    ]
    assert sched.bar_indices(stamps) == [1]


def test_schedule_year_boundary_cache_is_consistent() -> None:
    sched = Schedule(quarter_end(), calendar="vn.hose")
    assert sched.dates(date(2024, 12, 20), date(2025, 1, 10)) == [date(2024, 12, 31)]
    assert sched.dates(date(2024, 1, 1), date(2025, 12, 31)) == quarter_end().dates(
        date(2024, 1, 1), date(2025, 12, 31), HOSE
    )


# ----------------------------------------------------------------------------------------
# Weight transforms
# ----------------------------------------------------------------------------------------


def test_limit_weights_properties() -> None:
    rng = random.Random(4)
    for _ in range(200):
        n = rng.randint(2, 9)
        raw = [rng.random() ** 3 for _ in range(n)]
        w = [v / sum(raw) for v in raw]
        cap = rng.uniform(1 / n + 0.02, 0.9)
        out = limit_weights(w, cap)
        assert sum(out) == pytest.approx(sum(w), abs=1e-12)
        assert max(out) <= cap + 1e-12 and min(out) >= -1e-15
        order = sorted(range(n), key=lambda i: w[i])
        assert all(out[a] <= out[b] + 1e-12 for a, b in zip(order, order[1:], strict=False))
        assert all(
            o >= v - 1e-15 or v > cap for o, v in zip(out, w, strict=True)
        )  # only the capped lose
    out = limit_weights({"a": 0.7, "b": 0.2, "c": 0.1}, 0.4)
    assert (
        out["a"] == pytest.approx(0.4)
        and out["b"] == pytest.approx(0.4)
        and out["c"] == pytest.approx(0.2)
    )
    long_short = limit_weights([0.8, 0.2, -0.6, -0.1], 0.5)
    assert long_short[0] == pytest.approx(0.5) and sum(long_short) == pytest.approx(0.3)
    assert min(long_short) >= -0.5 - 1e-12
    with pytest.raises(ValueError, match="cannot cap"):
        limit_weights([0.5, 0.5, 0.5], 0.2)
    with pytest.raises(ValueError):
        limit_weights([0.5, 0.5], -0.1)


def test_limit_deltas_per_name_and_total() -> None:
    cur = {"a": 0.5, "b": 0.5}
    tgt = {"a": 0.1, "b": 0.9, "c": 0.2}
    out = limit_deltas(tgt, cur, 0.15)
    assert out == pytest.approx({"a": 0.35, "b": 0.65, "c": 0.15})
    capped = limit_deltas(tgt, cur, max_turnover=0.4)  # raw L1 move is 1.0
    assert capped == pytest.approx({"a": 0.5 - 0.16, "b": 0.5 + 0.16, "c": 0.08})
    assert limit_deltas(tgt, cur, 10.0) == pytest.approx(tgt)
    with pytest.raises(ValueError):
        limit_deltas(tgt, cur)


def test_scale_to_vol_hits_the_target_exactly_in_sample() -> None:
    rng = random.Random(8)
    rows = [[rng.gauss(0.0004, 0.01), rng.gauss(0.0002, 0.02)] for _ in range(120)]
    scaled, factor = scale_to_vol({"a": 0.6, "b": 0.4}, rows, 0.10, names=["a", "b"])
    series = [scaled["a"] * r[0] + scaled["b"] * r[1] for r in rows]
    mean = sum(series) / len(series)
    vol = math.sqrt(sum((v - mean) ** 2 for v in series) / (len(series) - 1) * 252)
    assert vol == pytest.approx(0.10, abs=1e-12)
    assert scaled["a"] / scaled["b"] == pytest.approx(1.5)
    capped, f2 = scale_to_vol([0.6, 0.4], rows, 0.10, max_leverage=1.0)
    assert sum(abs(v) for v in capped) <= 1.0 + 1e-12 and f2 <= factor
    with pytest.raises(ValueError, match="zero volatility"):
        scale_to_vol([1.0], [[0.0], [0.0], [0.0]], 0.1)


def test_scale_to_vol_reads_a_mapping_in_its_own_order() -> None:
    # column 0 is volatile, column 1 quiet; the mapping lists them in that order but its keys
    # sort the other way, so a sorted reading would put 0.9 on the quiet column
    rows = [[0.03 * math.sin(t), 0.001 * math.cos(t)] for t in range(50)]
    weights = {"b": 0.9, "a": 0.1}
    _, factor = scale_to_vol(weights, rows, 0.10)
    series = [0.9 * r[0] + 0.1 * r[1] for r in rows]
    mean = sum(series) / len(series)
    vol = math.sqrt(sum((v - mean) ** 2 for v in series) / (len(series) - 1) * 252)
    assert factor == pytest.approx(0.10 / vol, rel=1e-12)
    assert scale_to_vol(weights, rows, 0.10, names=["b", "a"])[1] == pytest.approx(factor)
    with pytest.raises(ValueError, match="names"):
        scale_to_vol({"b": 1.0}, rows, 0.10)


def test_rebalance_over_glide() -> None:
    path = rebalance_over({"a": 1.0}, {"a": 0.0, "b": 1.0}, 4)
    assert [p["a"] for p in path] == pytest.approx([0.75, 0.5, 0.25, 0.0])
    assert path[-1] == {"a": 0.0, "b": 1.0}
    glide = RebalanceOver(3)
    assert glide.next() is None and not glide.active
    glide.start({"a": 0.0}, {"a": 0.9})
    assert [glide.next()["a"] for _ in range(3)] == pytest.approx([0.3, 0.6, 0.9])
    assert glide.next() is None
    with pytest.raises(ValueError):
        rebalance_over({}, {}, 0)


def test_drift_metrics_and_trigger_count_on_a_deterministic_path() -> None:
    target = {"a": 0.5, "b": 0.5}
    assert drift({"a": 0.6, "b": 0.3}, target) == pytest.approx(0.2)
    assert drift({"a": 0.6, "b": 0.3}, target, "l1") == pytest.approx(0.3)
    step = {"a": 0.02, "b": 0.0}
    held = dict(target)
    brute = []
    for i in range(40):  # brute force: simulate holdings by hand
        va, vb = held["a"] * 1.02, held["b"]
        total = va + vb
        held = {"a": va / total, "b": vb / total}
        if abs(held["a"] - 0.5) > 0.05:
            brute.append(i)
            held = dict(target)
    assert brute  # the path does trigger
    got = drift_rebalance_bars(target, [step] * 40, DriftTrigger(0.05))
    assert got == brute
    assert (
        drift_rebalance_bars(target, [step] * 40, DriftTrigger(0.10, "l1")) == brute
    )  # l1 = 2 x max_abs
    assert drifted_weights({"a": 0.5}, {"a": 1.0}) == pytest.approx({"a": 1.0 / 1.5})
    with pytest.raises(ValueError):
        DriftTrigger(0.1, "l2")
    with pytest.raises(ValueError):
        drift(target, target, "l2")
