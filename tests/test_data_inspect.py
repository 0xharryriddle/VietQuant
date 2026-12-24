from __future__ import annotations

import json
import random
import sys
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.frames import DataError, bars_table
from vietquant.data.inspect import KINDS, inspect_bars
from vietquant.markets import get_market, list_markets
from vietquant.markets.base import Phase
from vietquant.tables import Table


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def weekdays(start: datetime, n: int) -> list[datetime]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def rows(symbol: str, stamps: list[datetime], *, base: float = 100.0) -> dict[str, list[object]]:
    """Valid raw rows: a seeded random walk with ~0.4% daily moves and positive volume."""
    rng = random.Random(sum(map(ord, symbol)))
    closes, price = [], base
    for _ in stamps:
        price *= 1 + rng.gauss(0.0, 0.004)
        closes.append(round(price, 4))
    opens = [base, *closes[:-1]]
    return {
        "symbol": [symbol] * len(stamps),
        "ts": list(stamps),
        "open": opens,
        "high": [max(o, c) * 1.001 for o, c in zip(opens, closes, strict=True)],
        "low": [min(o, c) * 0.999 for o, c in zip(opens, closes, strict=True)],
        "close": closes,
        "volume": [1000.0 + i for i in range(len(stamps))],
    }


def table(*parts: dict[str, list[object]]) -> Table:
    return Table({k: [v for part in parts for v in part[k]] for k in parts[0]})


def kinds(report) -> list[str]:
    return list(report.issues["kind"])


DAYS = weekdays(utc(2024, 1, 1, 21), 40)


def test_clean_daily_data_scores_100() -> None:
    report = inspect_bars(table(rows("AAA", DAYS), rows("BBB", DAYS)))
    assert report.ok and report.summary["score"] == 100
    assert report.summary["frequency"] == "1d"
    assert report.summary["symbols"] == ["AAA", "BBB"] and report.summary["rows"] == 80
    assert len(report.issues) == 0
    assert report.symbols.columns == (
        "symbol", "rows", "first", "last", "missing", "duplicates", "invalid_ohlc",
        "zero_volume", "outliers", "stale", "coverage",
    )  # fmt: skip
    assert list(report.symbols["coverage"]) == [1.0, 1.0]
    assert report.summary["issues"] == dict.fromkeys(KINDS, 0)
    assert sum(report.coverage["present"]) == 80 and report.coverage.columns == (
        "symbol", "period", "expected", "present",
    )  # fmt: skip


def test_weekends_are_not_gaps_but_missing_weekdays_are() -> None:
    data = rows("AAA", DAYS)
    keep = [i for i, ts in enumerate(DAYS) if ts != utc(2024, 1, 10, 21)]  # Wednesday removed
    cut = {k: [v[i] for i in keep] for k, v in data.items()}
    report = inspect_bars(Table(cut))
    assert kinds(report) == ["gap"]
    assert report.issues["ts"][0] == utc(2024, 1, 11, 21)
    assert "1 missing" in report.issues["detail"][0]
    assert report.symbols["missing"] == (1,)
    assert report.symbols["coverage"][0] == pytest.approx(39 / 40)
    january = [r for r in report.coverage.rows() if r["period"] == "2024-01"][0]
    assert january["expected"] - january["present"] == 1
    assert report.ok  # gaps are warnings
    assert 90 < report.summary["score"] < 100


def test_seven_day_calendars_expect_weekend_bars() -> None:
    days = [utc(2024, 1, 1, 21) + timedelta(days=i) for i in range(30)]
    clean = inspect_bars(Table(rows("BTC", days)))
    assert clean.symbols["missing"] == (0,) and kinds(clean) == []
    keep = [i for i in range(30) if i != 5]  # a Saturday is missing
    gappy = inspect_bars(Table({k: [v[i] for i in keep] for k, v in rows("BTC", days).items()}))
    assert kinds(gappy) == ["gap"]


def test_midnight_close_bars_use_their_session_day() -> None:
    # a bar closing Saturday 00:00 UTC covers Friday; Monday's closes Tuesday 00:00
    closes = [d.replace(hour=0) + timedelta(days=1) for d in weekdays(utc(2024, 1, 1), 15)]
    assert kinds(inspect_bars(Table(rows("X", closes)))) == []


def test_intraday_gaps_ignore_overnight_breaks() -> None:
    day1 = [utc(2024, 1, 2, 14, 30) + timedelta(minutes=5 * i) for i in range(12)]
    day2 = [utc(2024, 1, 3, 14, 30) + timedelta(minutes=5 * i) for i in range(12)]
    clean = inspect_bars(Table(rows("X", day1 + day2)))
    assert clean.summary["frequency"] == "5min" and kinds(clean) == []
    broken = day1[:5] + day1[8:] + day2  # three bars missing inside day 1
    report = inspect_bars(Table(rows("X", broken)))
    assert kinds(report) == ["gap"] and report.symbols["missing"] == (3,)
    assert "3 missing" in report.issues["detail"][0]


def test_frequency_override_and_validation() -> None:
    hourly = [utc(2024, 1, 2, 9) + timedelta(hours=i) for i in range(6)]
    report = inspect_bars(Table(rows("X", hourly)), frequency="30min")
    assert report.summary["frequency"] == "30min" and report.symbols["missing"] == (5,)
    for bad in ("1mo", "soon", "0h"):
        with pytest.raises(DataError):
            inspect_bars(Table(rows("X", hourly)), frequency=bad)


def test_duplicates_unsorted_and_scoring() -> None:
    data = rows("AAA", DAYS[:10])
    order = [0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 9]  # 4/3 swapped (unsorted) and a repeated last row
    report = inspect_bars(Table({k: [v[i] for i in order] for k, v in data.items()}))
    assert sorted(kinds(report)) == ["duplicate", "unsorted"]
    assert report.symbols["duplicates"] == (1,)
    assert not report.ok  # duplicates are errors
    assert report.summary["severities"] == {"error": 1, "warning": 1, "info": 0}
    assert report.summary["score"] == pytest.approx(100 - 100 * (2 + 1) / 11, abs=0.01)


def test_invalid_rows_are_reported_not_raised() -> None:
    data = rows("AAA", DAYS[:12])
    data["high"][1] = data["low"][1] - 1.0  # high below low
    data["open"][2] = 0.0  # non-positive
    data["close"][3] = None  # missing
    data["volume"][4] = -5.0  # negative
    data["volume"][5] = 0.0  # zero (informational)
    data["close"][6] = "n/a"  # text in a price cell
    data["low"][7] = data["open"][7] + 1.0  # low above open
    report = inspect_bars(Table(data))
    by_kind = {k: kinds(report).count(k) for k in set(kinds(report))}
    assert by_kind["invalid_ohlc"] == 2
    assert by_kind["nonpositive_price"] == 2  # the text cell is not reported as a missing price
    assert by_kind["non_numeric_price"] == 1
    assert "not a number: close 'n/a'" in report.issues["detail"]
    assert by_kind["negative_volume"] == 1 and by_kind["zero_volume"] == 1
    assert not report.ok
    assert report.symbols["invalid_ohlc"] == (5,)  # invalid_ohlc + both price kinds
    severities = dict(zip(report.issues["kind"], report.issues["severity"], strict=True))
    assert severities["zero_volume"] == "info" and severities["invalid_ohlc"] == "error"
    assert 0 <= report.summary["score"] < 100


def test_string_cells_from_csv_style_tables_are_coerced() -> None:
    data = rows("AAA", DAYS[:5])
    text = {k: [None if v is None else str(v) for v in col] for k, col in data.items()}
    text["ts"] = [ts.isoformat() for ts in data["ts"]]  # type: ignore[attr-defined]
    assert inspect_bars(Table(text)).summary["score"] == 100


def test_naive_timestamps_are_flagged_or_localized_and_bad_ones_raise() -> None:
    data = rows("AAA", DAYS[:5])
    naive = dict(data, ts=[d.replace(tzinfo=None).isoformat() for d in DAYS[:5]])
    report = inspect_bars(Table(naive))
    assert report.summary["start"] == "2024-01-01T21:00:00Z"  # read as UTC ...
    assert kinds(report) == ["naive_timestamp"] * 5 and not report.ok  # ... as the loader won't
    localized = inspect_bars(Table(naive), tz="America/New_York")
    assert localized.summary["start"] == "2024-01-02T02:00:00Z" and localized.ok  # 21:00 EST
    with pytest.raises(DataError, match=r"row 0: column 'ts' is not an ISO-8601"):
        inspect_bars(Table(dict(data, ts=["x"] + data["ts"][1:])))
    with pytest.raises(DataError, match="missing column 'close'"):
        inspect_bars(Table({k: v for k, v in data.items() if k != "close"}))
    with pytest.raises(DataError, match="no rows"):
        inspect_bars(Table({k: [] for k in data}))
    with pytest.raises(TypeError):
        inspect_bars(42)


def test_a_venue_dates_00z_and_local_midnight_vietnamese_bars_without_false_gaps() -> None:
    days = weekdays(utc(2026, 3, 2), 20)  # 00:00 UTC = 07:00 in Vietnam, same date
    midnight = [d - timedelta(hours=7) for d in days]  # 00:00 in Vietnam: 17:00 UTC the day before
    for stamps in (days, midnight):
        report = inspect_bars(Table(rows("AAA", stamps)), market="vn.hose")
        assert report.ok and report.summary["score"] == 100
        assert report.summary["missing_bars"] == 0 and kinds(report) == []


def test_a_venue_flags_17z_bars_the_engine_dates_on_saturday() -> None:
    days = weekdays(utc(2026, 3, 2, 17), 10)  # 00:00 of the next day in Vietnam
    report = inspect_bars(Table(rows("AAA", days)), market="vn.hose")
    found = zip(report.issues["ts"], report.issues["kind"], strict=True)
    off = [t for t, k in found if k == "off_calendar"]
    assert off == [utc(2026, 3, 6, 17), utc(2026, 3, 13, 17)] and not report.ok  # the Fridays
    declared = inspect_bars(Table(rows("AAA", days)), market="vn.hose", session="end")
    assert declared.ok and kinds(declared) == []
    unreadable = inspect_bars(Table(rows("AAA", days)), market="vn.hose", session="close")
    assert set(kinds(unreadable)) == {"ambiguous_session"} and not unreadable.ok
    with pytest.raises(DataError, match="needs market"):
        inspect_bars(Table(rows("AAA", days)), session="end")


def test_intraday_gaps_follow_the_venue_sessions() -> None:
    ict = timezone(timedelta(hours=7))
    stamps: list[datetime] = []
    for day in weekdays(utc(2026, 3, 2), 5):  # 2-6 March 2026, all HOSE sessions
        for (h, m), n in (((9, 20), 27), ((13, 5), 21)):  # 09:20-11:30 and 13:05-14:45
            first = datetime(day.year, day.month, day.day, h, m, tzinfo=ict)
            stamps += [first + timedelta(minutes=5 * k) for k in range(n)]
    complete = inspect_bars(Table(rows("AAA", stamps)), market="vn.hose")
    assert complete.summary["missing_bars"] == 0 and "gap" not in kinds(complete)
    # without a venue the lunch break reads as 18 missing bars a day
    assert inspect_bars(Table(rows("AAA", stamps))).summary["missing_bars"] == 90
    # bars stamped at their open fill the same sessions
    opened = [t - timedelta(minutes=5) for t in stamps]
    assert inspect_bars(Table(rows("AAA", opened)), market="vn.hose").summary["missing_bars"] == 0
    # Tuesday's 10:00 bar and the whole of Wednesday are missing: 1 + 27 + 18 continuous bars
    lost = datetime(2026, 3, 3, 10, tzinfo=ict)
    holed = [t for t in stamps if t != lost and t.astimezone(ict).day != 4]
    report = inspect_bars(Table(rows("AAA", holed)), market="vn.hose")
    assert report.summary["missing_bars"] == 46
    found = zip(report.issues["kind"], report.issues["detail"], strict=True)
    gaps = [detail for kind, detail in found if kind == "gap"]
    assert gaps == [
        "1 missing bar(s) in the 2026-03-03 09:15-11:30 session of vn.hose (27 expected)",
        "27 missing bar(s) in the 2026-03-04 09:15-11:30 session of vn.hose (27 expected)",
        "18 missing bar(s) in the 2026-03-04 13:00-14:30 session of vn.hose (18 expected)",
    ]


# 2-6 March 2026: five HOSE sessions; Wednesday 4 March loses four bars, named by their open:
# the first and last slots of the morning (09:15, and the one before the lunch break) and of
# the afternoon (the one after the lunch break, and the one before the closing auction).
def _hose_bars(minutes: int, *, closed: bool, auctions: bool) -> list[datetime]:
    ict, step = timezone(timedelta(hours=7)), timedelta(minutes=minutes)
    windows = [((9, 15), (11, 30)), ((13, 0), (14, 30))]
    if auctions:  # opening auction 09:00-09:15, closing auction 14:30-14:45
        windows += [((9, 0), (9, 15)), ((14, 30), (14, 45))]
    wednesday = datetime(2026, 3, 4, tzinfo=ict)
    lost = {wednesday.replace(hour=h, minute=m) for h, m in ((9, 15), (13, 0))}
    lost |= {wednesday.replace(hour=h, minute=m) - step for h, m in ((11, 30), (14, 30))}
    opens: list[datetime] = []
    for day in range(2, 7):
        for (h0, m0), (h1, m1) in windows:
            t = datetime(2026, 3, day, h0, m0, tzinfo=ict)
            while t < datetime(2026, 3, day, h1, m1, tzinfo=ict):
                opens.append(t)
                t += step
    return sorted(t + step if closed else t for t in opens if t not in lost)


@pytest.mark.parametrize("minutes", [5, 15])
@pytest.mark.parametrize("closed", [False, True], ids=["open-stamped", "close-stamped"])
@pytest.mark.parametrize("auctions", [False, True], ids=["continuous", "with-auctions"])
def test_every_missing_slot_of_a_hose_session_is_found(
    minutes: int, closed: bool, auctions: bool
) -> None:
    stamps = _hose_bars(minutes, closed=closed, auctions=auctions)
    report = inspect_bars(Table(rows("AAA", stamps)), market="vn.hose")
    assert report.summary["missing_bars"] == 4
    found = zip(report.issues["kind"], report.issues["detail"], strict=True)
    morning, afternoon = 135 // minutes, 90 // minutes  # 09:15-11:30 and 13:00-14:30
    assert [detail for kind, detail in found if kind == "gap"] == [
        f"2 missing bar(s) in the 2026-03-04 09:15-11:30 session of vn.hose ({morning} expected)",
        f"2 missing bar(s) in the 2026-03-04 13:00-14:30 session of vn.hose ({afternoon} expected)",
    ]


@pytest.mark.parametrize("closed", [False, True], ids=["open-stamped", "close-stamped"])
def test_round_the_clock_hourly_bars_lose_no_slot(closed: bool) -> None:
    hours = [utc(2026, 3, 2) + timedelta(hours=k + closed) for k in range(240)]  # 10 days

    def missing(removed: list[int], market: str | None) -> int:
        """Missing bars after removing the bar opening at hour ``removed[k]`` of day k."""
        lost = {utc(2026, 3, 2 + k, h) + timedelta(hours=closed) for k, h in enumerate(removed)}
        stamps = [t for t in hours if t not in lost]
        report = inspect_bars(Table(rows("AAA", stamps)), frequency="1h", market=market)
        return report.summary["missing_bars"]

    midday = [12, 5, 17, 9, 12, 20, 3, 14, 8, 11]
    assert missing(midday, None) == missing(midday, "crypto.spot") == 10
    # the venue's day runs to midnight, so the slots either side of it count too (without a
    # venue, a step across a UTC day change is not judged)
    assert missing([23, 0, 12, 5, 23, 17, 1, 22, 8, 22], "crypto.spot") == 10


@pytest.mark.parametrize("market", list_markets())
@pytest.mark.parametrize("minutes", [5, 15, 60])
@pytest.mark.parametrize("closed", [False, True], ids=["open-stamped", "close-stamped"])
def test_a_complete_intraday_series_has_no_gap_on_any_venue(
    market: str, minutes: int, closed: bool
) -> None:
    calendar, step = get_market(market).calendar, timedelta(minutes=minutes)
    stamps: set[datetime] = set()
    for k in range(14):  # 2-15 March 2026: weekends, and the US switch to summer time
        day = date(2026, 3, 2) + timedelta(days=k)
        for session in calendar.sessions(day):
            if session.phase is not Phase.CONTINUOUS:
                continue
            t = datetime.combine(day, session.start, tzinfo=calendar.tz)
            end = datetime.combine(day, session.end, tzinfo=calendar.tz)
            if session.end == time.max:
                end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=calendar.tz)
            while t < end:  # bars from the session start; the last one may be short
                stamps.add(min(t + step, end) if closed else t)
                t += step
    report = inspect_bars(Table(rows("AAA", sorted(stamps))), frequency=f"{minutes}min",
                          market=market)  # fmt: skip
    assert report.summary["missing_bars"] == 0 and "gap" not in kinds(report)


def test_two_bars_of_one_session_and_a_second_clock_are_errors() -> None:
    days = weekdays(utc(2026, 3, 2, 8), 20)  # 15:00 in Vietnam
    twice = sorted([*days, utc(2026, 3, 6, 17)])  # Friday again from a 17:00 UTC source
    report = inspect_bars(Table(rows("AAA", twice)))
    assert kinds(report) == ["multiple_bars_per_session"] and not report.ok
    swapped = [*days[:3], utc(2026, 3, 5, 17), *days[4:]]  # Thursday from the other source
    report = inspect_bars(Table(rows("AAA", swapped)))
    assert kinds(report) == ["mixed_clock"] and report.issues["ts"] == (utc(2026, 3, 6, 8),)
    two = inspect_bars(
        table(rows("AAA", days[:10]), rows("BBB", weekdays(utc(2026, 3, 2, 17), 10)))
    )
    assert set(kinds(two)) == {"mixed_clock"} and set(two.issues["symbol"]) == {"AAA", "BBB"}
    assert not two.ok


def test_new_york_closes_pass_both_dst_changes_and_a_mixed_clock_does_not() -> None:
    spring = [utc(2026, 3, d, h) for d, h in ((5, 21), (6, 21), (9, 20), (10, 20))]
    fall = [utc(2026, *mdh) for mdh in ((10, 29, 20), (10, 30, 20), (11, 2, 21), (11, 3, 21))]
    for stamps in (spring, fall):  # 16:00 New York on each side of the change
        for session in (None, "close"):
            report = inspect_bars(Table(rows("SPY", stamps)), market="us.equity", session=session)
            assert kinds(report) == [] and report.ok
    # 16:00 EST until Friday 6 March, then 17:00 EDT on Monday 9 and 16:00 EDT on Tuesday 10
    mixed = [utc(2026, 3, d, 21) for d in (3, 4, 5, 6, 9)] + [utc(2026, 3, 10, 20)]
    report = inspect_bars(Table(rows("SPY", mixed)), market="us.equity", session="close")
    assert kinds(report) == ["mixed_clock"] and report.issues["ts"] == (utc(2026, 3, 9, 21),)


def test_fx_bars_at_the_new_york_roll_are_on_one_clock_across_a_clock_change() -> None:
    """17:00 New York ends the week on Friday but not the other days; it is one clock all week."""
    spring = [utc(2026, 3, d, h) for d, h in ((5, 22), (6, 22), (9, 21), (10, 21), (13, 21))]
    report = inspect_bars(Table(rows("EURUSD", spring)), market="fx.spot")
    assert "mixed_clock" not in kinds(report) and report.ok
    late = inspect_bars(Table(rows("EURUSD", [*spring[:3], utc(2026, 3, 10, 22)])),
                        market="fx.spot")  # fmt: skip
    assert "mixed_clock" in kinds(late)


def _cme_closes(first: date, last: date, holidays: set[date]) -> list[datetime]:
    """16:00 Chicago on each weekday of ``[first, last]`` but ``holidays``."""
    chicago, out, day = ZoneInfo("America/Chicago"), [], first
    while day <= last:
        if day.weekday() < 5 and day not in holidays:
            out.append(datetime.combine(day, time(16), tzinfo=chicago))
        day += timedelta(days=1)
    return out


def test_daily_cme_bars_dated_by_trade_date_have_no_false_gap() -> None:
    """CME books the Sunday evening and every holiday session on the next business day, so a
    daily series has a bar per weekday but the holidays; the equity jobs-report Good Fridays of
    2021 and 2023 and December 24 keep their own bar."""
    stretches = {
        "MLK": _cme_closes(date(2025, 1, 13), date(2025, 1, 24), {date(2025, 1, 20)}),
        "GF21": _cme_closes(date(2021, 3, 29), date(2021, 4, 9), set()),
        "GF23": _cme_closes(date(2023, 4, 3), date(2023, 4, 14), set()),
        "XMAS": _cme_closes(
            date(2024, 12, 19), date(2025, 1, 3), {date(2024, 12, 25), date(2025, 1, 1)}
        ),
    }
    data = table(*(rows(symbol, stamps) for symbol, stamps in stretches.items()))
    report = inspect_bars(data, market="futures.cme")
    assert kinds(report) == [] and report.summary["missing_bars"] == 0
    lost = [t for t in stretches["MLK"] if t.date() != date(2025, 1, 22)]
    report = inspect_bars(Table(rows("MLK", lost)), market="futures.cme")
    assert list(report.issues["detail"]) == [
        "1 missing session(s) between 2025-01-21 and 2025-01-23"
    ]
    sunday = datetime(2025, 1, 19, 16, tzinfo=ZoneInfo("America/Chicago"))
    report = inspect_bars(
        Table(rows("MLK", sorted([*stretches["MLK"], sunday]))), market="futures.cme"
    )
    assert "off_calendar" in kinds(report)


def test_outlier_returns_by_robust_z_and_large_moves() -> None:
    data = rows("AAA", DAYS)
    for k in ("open", "high", "low", "close"):
        data[k][20] = float(data[k][20]) * 1.2  # +20%: far above typical moves of ~0.3%
        data[k][21] = float(data[k][21]) * 1.2
    report = inspect_bars(Table(data))
    flagged = [r for r in report.issues.rows() if r["kind"] == "outlier_return"]
    # the jump in (bar 20) and the reversal out (bar 22); staying elevated on bar 21 is not a move
    assert [r["ts"] for r in flagged] == [DAYS[20], DAYS[22]]
    assert "robust z" in flagged[0]["detail"]
    assert report.symbols["outliers"] == (2,)
    # a halving trips the 50% rule even without enough history for a z-score
    short = rows("BBB", DAYS[:4])
    for k in ("open", "high", "low", "close"):
        short[k][3] = float(short[k][3]) * 0.4
    assert kinds(inspect_bars(Table(short))) == ["outlier_return"]


def test_stale_runs_need_five_identical_flat_or_zero_volume_bars() -> None:
    data = rows("AAA", DAYS[:20])
    for i in range(5, 10):  # five bars: same close, zero volume
        data["close"][i] = 105.0
        data["open"][i] = data["high"][i] = data["low"][i] = 105.0
        data["volume"][i] = 0.0
    for i in range(12, 16):  # only four: not stale
        data["open"][i] = data["high"][i] = data["low"][i] = data["close"][i] = 107.0
    report = inspect_bars(Table(data))
    stale = [r for r in report.issues.rows() if r["kind"] == "stale_price"]
    assert [r["ts"] for r in stale] == [DAYS[5]] and "5 consecutive" in stale[0]["detail"]
    assert report.symbols["stale"] == (1,) and report.symbols["zero_volume"] == (5,)
    # identical closes with real volume and a real range are just a flat market
    flat = rows("BBB", DAYS[:20])
    for i in range(5, 12):
        flat["close"][i] = 100.0
    assert "stale_price" not in kinds(inspect_bars(Table(flat)))


def test_accepts_market_data_and_bar_sequences() -> None:
    bars = [
        Bar(
            "AAA",
            to_ns(ts),
            Decimal("10"),
            Decimal("11"),
            Decimal("9"),
            Decimal("10.5"),
            Decimal(5),
        )
        for ts in DAYS[:10]
    ]
    from_data = inspect_bars(MarketData.from_bars(bars))
    from_list = inspect_bars(bars)
    from_table = inspect_bars(bars_table(MarketData.from_bars(bars)))
    assert from_data.summary == from_list.summary == from_table.summary
    assert from_data.summary["frequency"] == "1d" and from_data.ok
    with pytest.raises(DataError, match="no rows"):
        inspect_bars([])


def test_report_to_dict_is_json_safe_and_complete() -> None:
    data = rows("AAA", DAYS[:12])
    data["volume"][3] = 0.0
    report = inspect_bars(Table(data))
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert set(payload) == {"summary", "symbols", "issues", "coverage", "ok"}
    assert payload["issues"]["ts"][0].endswith("Z") and payload["issues"]["kind"] == ["zero_volume"]
    assert payload["symbols"]["first"] == ["2024-01-01T21:00:00Z"]
    assert payload["ok"] is True and payload["summary"]["issues"]["zero_volume"] == 1


def test_inspection_works_without_optional_packages(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("pandas", "polars", "pyarrow", "duckdb"):
        monkeypatch.setitem(sys.modules, name, None)
    assert inspect_bars(Table(rows("AAA", DAYS))).ok


def test_pandas_frame_input() -> None:
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    data = rows("AAA", DAYS[:10])
    data["high"][2] = float(data["low"][2]) - 1.0
    report = inspect_bars(pd.DataFrame(data))
    assert "invalid_ohlc" in kinds(report) and not report.ok
