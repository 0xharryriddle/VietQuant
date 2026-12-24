"""Audit regressions: venue calendars and rules, release instants, same-day corporate actions,
DST-ambiguous naive timestamps.  Expected values come from the cited public documents, not from
the code under test."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.corporate import ActionType, CorporateAction, adjust_bars
from vietquant.data.frames import DataError, market_data_from_frame
from vietquant.lab.config import with_market_instruments
from vietquant.macro.vn_calendar import release_instant
from vietquant.markets import get_market, get_rulebook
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
    """HOSE notice 2356/TB-SGDHCM (2026-12-11) and HNX notice 5288/TB (2026-12-15): Tet 4-10 Feb,
    Hung Kings 16 Apr, 30 Apr and 3 May, War Invalids and Martyrs Day 27 Jul, National Day 2-3
    Sep, Culture Day 24 Nov."""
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
        date(2027, 7, 27),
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


class _LimitBuy(Strategy):
    """Buys 100 shares at ``limit`` while flat and nothing is open."""

    name = "limit_buy"

    def __init__(self, symbol: str, limit: D) -> None:
        super().__init__()
        self.symbol, self.limit = symbol, limit

    def on_bar(self, ctx) -> None:
        if not ctx.open_orders(self.symbol) and ctx.position(self.symbol).quantity == 0:
            ctx.order(self.symbol, D(100), limit=self.limit)


def _two_days(symbol: str, market_id: str) -> tuple[MarketData, dict]:
    t0 = datetime(2026, 3, 2, 8, tzinfo=UTC)
    data = MarketData.from_bars(
        [
            Bar(symbol, to_ns(t0), D(11000), D(11500), D(10000), D(10000), D(10**6)),
            Bar(symbol, to_ns(t0 + timedelta(days=1)), *[D(12000)] * 4, D(10**6)),
        ]
    )
    markets = {symbol: get_rulebook(market_id)}
    return data, markets


def test_upcom_reference_price_is_the_average_and_runs_say_so() -> None:
    """UPCoM's band is centred on the previous session's volume-weighted average price (SSI and
    ACBS UPCoM rules); bars carry no such price, so the engine keeps the previous close."""
    assert get_market("vn.upcom").reference_price == "average"
    assert get_market("vn.hose").reference_price == "close"
    version = get_rulebook("vn.upcom").at(date(2026, 3, 2))
    assert any("average matched price" in rule for rule in version.unsupported)
    assert not version.certified
    # close 10,000 on day 1: the engine's ceiling is 11,500, so a 12,000 bid is refused; with
    # the exchange's average of 10,800 the ceiling would be 12,400
    data, markets = _two_days("UPS", "vn.upcom")
    instruments = with_market_instruments({"UPS": Instrument("UPS")}, markets)
    config = BacktestConfig(initial_cash=D(10**8), base_currency="VND", markets=markets)
    result = run_backtest(data, instruments, _LimitBuy("UPS", D(12000)), config)
    notes = [w for w in result.warnings if "average matched price" in w]
    assert len(notes) == 1 and notes[0].startswith("UPS: price limits were taken from the last")


def test_hose_run_has_no_average_reference_warning() -> None:
    data, markets = _two_days("AAA", "vn.hose")
    instruments = with_market_instruments({"AAA": Instrument("AAA")}, markets)
    config = BacktestConfig(initial_cash=D(10**8), base_currency="VND", markets=markets)
    result = run_backtest(data, instruments, _LimitBuy("AAA", D(10500)), config)
    assert result.orders and not any("average matched price" in w for w in result.warnings)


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
