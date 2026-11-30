"""Audit regressions: venue calendars and rules, release instants, same-day corporate actions,
DST-ambiguous naive timestamps.  Expected values come from the cited public documents, not from
the code under test."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

import pytest

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.corporate import ActionType, CorporateAction, adjust_bars
from vietquant.data.frames import DataError, market_data_from_frame
from vietquant.macro.vn_calendar import release_instant
from vietquant.markets import get_market
from vietquant.markets.us import is_nyse_holiday, nyse_early_closes
from vietquant.markets.vn_calendar import vn_holidays, vn_is_holiday


def test_nyse_unscheduled_closures_of_state_mourning() -> None:
    # exchange_calendars XNYS lists both as closed: President Reagan (2004-06-11 Friday) and
    # President Ford (2007-01-02 Tuesday) days of mourning
    assert is_nyse_holiday(date(2004, 6, 11))
    assert is_nyse_holiday(date(2007, 1, 2))
    assert not is_nyse_holiday(date(2004, 6, 10))


def test_nyse_irregular_early_closes_2002_2003() -> None:
    assert date(2002, 7, 5) in nyse_early_closes(2002)  # Friday after July 4th, 1 pm close
    assert date(2002, 7, 3) not in nyse_early_closes(2002)  # full day that year
    assert date(2003, 12, 26) in nyse_early_closes(2003)
    assert date(2024, 7, 3) in nyse_early_closes(2024)  # the rule still applies later


def test_vietnam_2027_holidays_follow_government_schedule() -> None:
    """Government schedule (chinhphu.vn, 2026-11-15): Tet 4-10 Feb, Hung Kings 16 Apr, 30 Apr-3
    May, National Day 2-5 Sep (so 2 and 3 Sep are weekdays off), Culture Day 24 Nov."""
    want = {
        date(2027, 1, 1),
        date(2027, 2, 4),
        date(2027, 2, 5),
        date(2027, 2, 8),
        date(2027, 2, 9),
        date(2027, 2, 10),
        date(2027, 4, 16),
        date(2027, 4, 30),
        date(2027, 5, 3),
        date(2027, 9, 2),
        date(2027, 9, 3),
        date(2027, 11, 24),
    }
    assert vn_holidays(2027) == want
    assert not vn_is_holiday(date(2027, 9, 1))


@pytest.mark.parametrize(
    ("reference", "floor", "ceiling"),
    [
        # HOSE regulation Annex III worked in HODL.VN's DIG example (published 2026-10-29)
        (D(9950), D(9260), D(10600)),
        (D(9580), D(8910), D(10250)),
    ],
)
def test_hose_band_rounds_each_side_with_its_own_tick(reference: D, floor: D, ceiling: D) -> None:
    got = get_market("vn.hose").limits(reference)
    assert got == (floor, ceiling)


def test_release_instant_skips_holidays_and_weekends() -> None:
    ict = timedelta(hours=7)
    # NSO calendar 802/QD-CTK schedules 3 May and 3 Sep 2027, both days off
    assert release_instant("cpi", "2027-04") == datetime(2027, 5, 4, 23, 59, 59, tzinfo=UTC) - ict
    assert release_instant("cpi", "2027-08") == datetime(2027, 9, 6, 23, 59, 59, tzinfo=UTC) - ict
    # a plain weekday is unchanged
    assert release_instant("cpi", "2027-02") == datetime(2027, 3, 3, 23, 59, 59, tzinfo=UTC) - ict


def _flat(closes: list[int]) -> MarketData:
    return MarketData.from_bars(
        Bar("A", to_ns(datetime(2024, 1, 1 + i, 8, tzinfo=UTC)), D(c), D(c), D(c), D(c), D(100))
        for i, c in enumerate(closes)
    )


@pytest.mark.parametrize("cash_first", [True, False])
def test_cash_dividend_and_bonus_on_one_day_do_not_depend_on_input_order(cash_first: bool) -> None:
    """HOSE reference price after cash D and bonus ratio r: (P - D) / (1 + r) (cash is per share
    held before the ex-date).  P = 100, D = 10, r = 0.1 -> factor 0.9 / 1.1."""
    ex = date(2024, 1, 3)
    cash = CorporateAction("A", ex, ActionType.CASH_DIVIDEND, D(10))
    bonus = CorporateAction("A", ex, ActionType.STOCK_DIVIDEND, D("0.1"))
    _, factors = adjust_bars(
        _flat([100, 100, 82, 82]), [cash, bonus] if cash_first else [bonus, cash]
    )
    assert abs(factors["A"][0] - D(9) / D(11)) < D("1e-25")
    assert factors["A"][2] == 1


def test_dst_ambiguous_and_nonexistent_naive_times_are_rejected() -> None:
    def frame(stamp: str) -> dict[str, list[object]]:
        return {
            k: [v] for k, v in dict(symbol="A", ts=stamp, open=1, high=1, low=1, close=1).items()
        }

    ny = "America/New_York"
    with pytest.raises(DataError, match="ambiguous"):
        market_data_from_frame(frame("2024-11-03 01:30:00"), tz=ny)
    with pytest.raises(DataError, match="nonexistent"):
        market_data_from_frame(frame("2024-03-10 02:30:00"), tz=ny)
    ok = market_data_from_frame(frame("2024-03-10 03:30:00"), tz=ny)  # EDT, UTC-4
    assert ok.timeline == (to_ns(datetime(2024, 3, 10, 7, 30, tzinfo=UTC)),)
    # a fixed-offset zone has no such ambiguity
    assert market_data_from_frame(frame("2024-11-03 01:30:00"), tz="Asia/Ho_Chi_Minh").timeline
