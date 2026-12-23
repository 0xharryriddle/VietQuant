"""Trades across position changes without a fill.

Splits, bonus issues, rights subscribed, reinvested dividends and ticker changes change a
position without a fill.  ``BacktestResult.position_events`` records them and ``round_trips``,
the trade table, the summary, the dashboard and trade analysis follow them, so the trades add up
to the account."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from typing import Any

import pytest

from vietquant import analytics as va
from vietquant import lab, markets
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import (
    BpsCommission,
    CompositeCost,
    FixedBpsSlippage,
    NoSlippage,
    SellTax,
    ZeroCost,
)
from vietquant.backtest.futures_lifecycle import FuturesConfig
from vietquant.backtest.margin import MarginPolicy
from vietquant.backtest.result import BacktestResult, PositionEvent
from vietquant.backtest.strategy import Context, Strategy
from vietquant.backtest.tables import result_tables
from vietquant.core.domain import Bar, Instrument, Side, from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.corporate import ActionType, CorporateAction
from vietquant.data.universe import Listing, Universe
from vietquant.lab.config import with_market_instruments
from vietquant.lab.summary import summarize
from vietquant.research.trades import trade_analysis
from vietquant.viz import insights

HOSE = markets.get_market("vn.hose")
VN30F = markets.get_market("vn.vn30f")
LONG_AGO = date(2020, 1, 1)


def weekdays(start: date, n: int) -> list[date]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


DAYS = weekdays(date(2026, 4, 1), 40)


def bar(symbol: str, day: date, o: float, h: float, low: float, c: float) -> Bar:
    """A daily bar stamped 08:00 UTC (15:00 in Vietnam, the same date everywhere)."""
    stamp = to_ns(datetime.combine(day, time(8), tzinfo=UTC))
    prices = (D(str(o)), D(str(h)), D(str(low)), D(str(c)))
    return Bar(symbol, stamp, *prices, D(10**6))


def flat(symbol: str, day: date, price: float) -> Bar:
    return bar(symbol, day, price, price, price, price)


class Plan(Strategy):
    """Run ``steps[i](ctx)`` on the i-th bar."""

    name = "plan"

    def __init__(self, steps: dict[int, object]) -> None:
        super().__init__()
        self._steps = steps
        self._i = -1

    def on_start(self, ctx: Context) -> None:
        self._i = -1

    def on_bar(self, ctx: Context) -> None:
        self._i += 1
        step = self._steps.get(self._i)
        if step is not None:
            step(ctx)  # type: ignore[operator]


def run(bars: list[Bar], steps: dict[int, object], **config: object) -> BacktestResult:
    data = MarketData.from_bars(bars)
    instruments = {s: Instrument(s) for s in data.symbols}
    cfg = BacktestConfig(initial_cash=D(100_000), **config)  # type: ignore[arg-type]
    return run_backtest(data, instruments, Plan(steps), cfg)


def trips_of(result: BacktestResult) -> list[dict[str, object]]:
    instruments = {s: Instrument(s) for s in _symbols(result)}
    return list(result_tables(result, instruments)["trades"].rows())


def _symbols(result: BacktestResult) -> set[str]:
    return {f.symbol for f in result.fills} | {
        s for e in result.position_events for s in (e.symbol, e.successor)
    }


def fill(ts: int, symbol: str, side: str, qty: float, price: float, fee: float = 0.0) -> dict:
    return {
        "ts_ns": ts,
        "symbol": symbol,
        "side": side,
        "quantity": qty,
        "price": price,
        "fee": fee,
    }


def event(
    ts: int,
    symbol: str,
    before: float,
    after: float,
    *,
    successor: str | None = None,
    price: float = 0.0,
    cash: float = 0.0,
) -> dict:
    return {
        "ts_ns": ts,
        "symbol": symbol,
        "successor": successor or symbol,
        "before": before,
        "after": after,
        "price": price,
        "cash": cash,
    }


# ------------------------------------------------------------------ round_trips


def test_a_split_rescales_the_open_lot_into_one_trade() -> None:
    fills = [fill(1, "X", "buy", 100, 100.0, 10.0), fill(3, "X", "sell", 200, 55.0, 11.0)]
    (trip,) = va.round_trips(fills, [event(2, "X", 100, 200, price=50.0)])
    # 100 at 100 become 200 at 50 with the same cost (10,000) and entry fee (10)
    assert (trip["quantity"], trip["entry_price"], trip["exit_price"]) == (200, 50.0, 55.0)
    assert trip["fees"] == pytest.approx(21.0)
    assert trip["pnl"] == pytest.approx(200 * 5 - 21.0)
    assert trip["return"] == pytest.approx(979 / 10_000)
    # fills alone pair 100 of the 200 sold against the buy: a loss of 4,500 plus fees
    (wrong,) = va.round_trips(fills)
    assert wrong["pnl"] == pytest.approx(-4_500 - 10.0 - 5.5)


def test_a_ticker_change_moves_the_lots_and_the_cash_in_lieu_counts_in_the_trade() -> None:
    fills = [fill(1, "OLD", "buy", 101, 30.0), fill(3, "NEW", "sell", 50, 66.0)]
    # 101 OLD at 30 -> 50.5 NEW: 50 kept, half a share paid at 60 (30 in cash)
    change = event(2, "OLD", 101, 50, successor="NEW", price=60.0, cash=30.0)
    (trip,) = va.round_trips(fills, [change])
    assert (trip["symbol"], trip["entry_symbol"], trip["quantity"]) == ("NEW", "OLD", 50)
    assert trip["entry_price"] == pytest.approx(101 * 30 / 50)  # the whole cost per NEW share
    assert trip["pnl"] == pytest.approx(-3_030 + 30 + 3_300)  # the account's cash flows
    assert trip["return"] == pytest.approx(300 / 3_030)


def test_a_holding_paid_entirely_in_cash_closes_at_that_cash() -> None:
    # 3 shares at 10; a 1-for-10 reverse split leaves 0.3 of a share, paid at 50 (15 in cash)
    (trip,) = va.round_trips(
        [fill(1, "X", "buy", 3, 10.0)], [event(2, "X", 3, 0, price=50.0, cash=15.0)]
    )
    assert (trip["exit_ts_ns"], trip["exit_price"]) == (2, 5.0)
    assert trip["pnl"] == pytest.approx(15.0 - 30.0)
    # a short owes the fraction: sold for 30, pays 15
    (trip,) = va.round_trips(
        [fill(1, "X", "sell", 3, 10.0)], [event(2, "X", -3, 0, price=50.0, cash=-15.0)]
    )
    assert (trip["direction"], trip["exit_price"]) == ("short", 5.0)
    assert trip["pnl"] == pytest.approx(30.0 - 15.0)


def test_shares_bought_without_a_fill_open_a_lot_at_their_price() -> None:
    fills = [fill(1, "X", "buy", 100, 20.0), fill(4, "X", "sell", 150, 18.0)]
    rights = event(2, "X", 0, 50, price=10.0, cash=-500.0)  # 50 subscribed at 10
    first, second = va.round_trips(fills, [rights])
    assert (first["quantity"], first["pnl"]) == (100, pytest.approx(-200.0))
    assert (second["quantity"], second["entry_price"], second["entry_ts_ns"]) == (50, 10.0, 2)
    assert second["pnl"] == pytest.approx(400.0)


def test_moved_lots_close_an_opposite_holding_at_their_cost_and_queue_by_entry_time() -> None:
    fills = [
        fill(1, "NEW", "sell", 40, 70.0),
        fill(2, "OLD", "buy", 100, 50.0),
        fill(4, "NEW", "sell", 60, 55.0),
    ]
    closed, rest = va.round_trips(fills, [event(3, "OLD", 100, 100, successor="NEW", price=52.0)])
    # the engine nets the 100 moved at a cost of 50 against the short 40 at 70: +800, at the
    # change (3), not when the moved shares were bought (2)
    assert (closed["symbol"], closed["direction"], closed["exit_price"]) == ("NEW", "short", 50.0)
    assert closed["exit_ts_ns"] == 3
    assert closed["pnl"] == pytest.approx(40 * 20)
    assert (rest["entry_symbol"], rest["quantity"], rest["pnl"]) == ("OLD", 60, pytest.approx(300))
    fills = [
        fill(1, "OLD", "buy", 10, 50.0),
        fill(2, "NEW", "buy", 10, 80.0),
        fill(4, "NEW", "sell", 10, 60.0),
    ]
    (oldest,) = va.round_trips(fills, [event(3, "OLD", 10, 10, successor="NEW", price=55.0)])
    assert (oldest["entry_symbol"], oldest["entry_ts_ns"]) == ("OLD", 1)  # first in, first out
    assert oldest["pnl"] == pytest.approx(100.0)


def test_lots_rescaled_by_an_uneven_ratio_leave_no_dust_trade() -> None:
    # lots of 1 and 2 at 3; a 1-for-3 reverse split leaves one share at 9.  In floats the
    # rescaled lots (1/3 and 2/3) do not add up to 1 exactly.
    fills = [
        fill(1, "X", "buy", 1, 3.0),
        fill(2, "X", "buy", 2, 3.0),
        fill(4, "X", "sell", 1, 9.5),
        fill(5, "X", "buy", 1, 9.0),
        fill(6, "X", "sell", 1, 10.0),
    ]
    trips = va.round_trips(fills, [event(3, "X", 3, 1, price=9.0)])
    assert [t["exit_ts_ns"] for t in trips] == [4, 4, 6]
    assert sum(t["quantity"] for t in trips[:2]) == pytest.approx(1.0)
    assert sum(t["pnl"] for t in trips) == pytest.approx(9.5 - 9.0 + 1.0)


# ------------------------------------------------------------------ the engine and its callers


def _round_trip_plan(early: str, late: str) -> dict[int, object]:
    """Buy at 50, sell at 56, buy at 58, sell at 60; ``late`` names the shares from bar 10."""
    return {
        0: lambda ctx: ctx.order(early, D(100)),
        11: lambda ctx: ctx.order(late, D(-100)),
        13: lambda ctx: ctx.order(late, D(100)),
        16: lambda ctx: ctx.order(late, D(-100)),
    }


def test_a_ticker_change_keeps_the_trades_of_the_same_run_under_one_ticker() -> None:
    closes = [50] * 10 + [56] * 3 + [58] * 3 + [60] * 4
    renamed = [flat("OLD" if i < 10 else "NEW", DAYS[i], c) for i, c in enumerate(closes)]
    universe = Universe(
        [Listing("OLD", "x", LONG_AGO, DAYS[10], successor="NEW"), Listing("NEW", "x", DAYS[10])]
    )
    result = run(renamed, _round_trip_plan("OLD", "NEW"), universe=universe)
    instruments = {s: Instrument(s) for s in ("OLD", "NEW")}
    trading = summarize(result, instruments)["trading"]
    # +600 and +200: the account made 800, as the same trades under one ticker do
    assert (trading["trades"], trading["win_rate"], trading["total_pnl"]) == (2, 1.0, 800.0)
    assert result.equity[-1] == D(100_800)
    one = [flat("OLD", DAYS[i], c) for i, c in enumerate(closes)]
    control = run(one, _round_trip_plan("OLD", "OLD"))
    assert summarize(control, {"OLD": Instrument("OLD")})["trading"] == trading


def test_the_trade_tables_and_the_dashboard_follow_a_split() -> None:
    bars = [flat("X", d, 100) for d in DAYS[:5]] + [flat("X", d, 55) for d in DAYS[5:9]]
    split = CorporateAction("X", DAYS[5], ActionType.SPLIT, D(2))
    steps = {0: lambda ctx: ctx.order("X", D(100)), 6: lambda ctx: ctx.order("X", D(-200))}
    result = run(bars, steps, corporate_actions=(split,))
    (split_event,) = result.position_events
    shown = (split_event.kind, split_event.before, split_event.after, split_event.price)
    assert shown == ("split", D(100), D(200), D(50))  # fractions would be paid at 50
    assert (split_event.ts_ns, split_event.cash) == (result.timestamps[5], D(0))
    assert result.to_dict()["position_events"] == [split_event.to_dict()]
    (trade,) = trips_of(result)
    assert (trade["quantity"], trade["entry_price"], trade["exit_price"]) == (200, 50.0, 55.0)
    assert trade["pnl"] == pytest.approx(1_000.0) == float(result.equity[-1] - D(100_000))
    rows = [
        {"ts_ns": f.ts_ns, "symbol": f.symbol, "side": f.side, "quantity": f.quantity,
         "price": f.price, "fee": f.fee}
        for f in result.fills
    ]  # fmt: skip
    events = result.event_rows({"X": Instrument("X")})
    assert insights.trade_table(rows, events=events)["pnl"] == [pytest.approx(1_000.0)]
    assert insights.symbol_contribution(rows, {"X": 55.0}, events)["pnl"] == [
        pytest.approx(1_000.0)
    ]


def test_symbol_contribution_splits_a_renamed_holding_at_the_change() -> None:
    fills = [fill(1, "OLD", "buy", 100, 50.0), fill(3, "NEW", "sell", 100, 60.0)]
    change = event(2, "OLD", 100, 100, successor="NEW", price=54.0)  # OLD's last close
    out = insights.symbol_contribution(fills, {}, [change])
    # OLD earned 50 -> 54 while held (400), NEW 54 -> 60 (600)
    assert dict(zip(out["symbols"], out["pnl"], strict=True)) == {
        "NEW": pytest.approx(600.0),
        "OLD": pytest.approx(400.0),
    }


class _Run:
    """What :func:`trade_analysis` reads from a ``lab.BacktestRun``."""

    def __init__(
        self,
        result: BacktestResult,
        data: MarketData,
        instruments: dict[str, Instrument] | None = None,
    ) -> None:
        self.result = result
        self.data = data
        self.instruments = instruments or {s: Instrument(s) for s in data.symbols}


def test_trade_analysis_measures_a_split_trade_in_post_split_shares() -> None:
    ohlc = [
        (100, 100, 100, 100),
        (100, 101, 99, 100),  # entry fills at this open
        (100, 104, 99, 102),
        (102, 103, 96, 98),
        (98, 101, 97, 100),
        (50, 53, 49, 52),  # ex-date of the 2-for-1 split
        (52, 56, 51, 55),
        (55, 55, 52, 54),
        (55, 56, 54, 55),  # exit fills at this open
        (55, 55, 55, 55),
    ]
    bars = [bar("X", DAYS[i], *row) for i, row in enumerate(ohlc)]
    split = CorporateAction("X", DAYS[5], ActionType.SPLIT, D(2))
    steps = {0: lambda ctx: ctx.order("X", D(10)), 7: lambda ctx: ctx.order("X", D(-20))}
    result = run(bars, steps, corporate_actions=(split,))
    (row,) = trade_analysis(_Run(result, MarketData.from_bars(bars)), risk="pct:0.02").rows()
    assert (row["entry_price"], row["exit_price"], row["quantity"]) == (50.0, 55.0, 20)
    # bars 1..7: before the split halved (highest 104 -> 52, lowest 96 -> 48), after it up to 56
    assert row["mfe"] == pytest.approx(56 / 50 - 1)
    assert row["mae"] == pytest.approx(1 - 48 / 50)
    assert row["holding_bars"] == 7
    # risk 2% of the close before entry (100) = 2 per old share = 1 per share held at the exit
    assert row["risk"] == pytest.approx(1.0)
    assert row["r_multiple"] == pytest.approx(100 / (1.0 * 20))


def test_trade_analysis_follows_a_ticker_change() -> None:
    bars = [flat("OLD", d, 50) for d in DAYS[:5]] + [flat("NEW", d, 30) for d in DAYS[5:9]]
    universe = Universe(
        [
            Listing("OLD", "x", LONG_AGO, DAYS[5], successor="NEW", ratio=D(2)),
            Listing("NEW", "x", DAYS[5]),
        ]
    )
    steps = {0: lambda ctx: ctx.order("OLD", D(10)), 6: lambda ctx: ctx.order("NEW", D(-20))}
    result = run(bars, steps, universe=universe)
    (row,) = trade_analysis(_Run(result, MarketData.from_bars(bars)), risk="pct:0.02").rows()
    assert (row["symbol"], row["entry_price"], row["pnl"]) == ("NEW", 25.0, pytest.approx(100.0))
    assert row["holding_bars"] == 6  # 4 bars of OLD, 2 of NEW
    assert row["mfe"] == pytest.approx(30 / 25 - 1) and row["mae"] == pytest.approx(0.0)


def test_a_holding_closed_by_shares_moved_into_it_exits_at_the_change() -> None:
    bars = [flat("OLD", d, 100) for d in DAYS[:8]] + [flat("NEW", d, 100) for d in DAYS[:12]]
    universe = Universe(
        [Listing("OLD", "x", LONG_AGO, DAYS[8], successor="NEW"), Listing("NEW", "x", LONG_AGO)]
    )
    steps = {0: lambda ctx: ctx.order("OLD", D(100)), 3: lambda ctx: ctx.order("NEW", D(-100))}
    result = run(bars, steps, universe=universe)
    assert not [p for p in result.final_positions if p.quantity]
    (row,) = trade_analysis(_Run(result, MarketData.from_bars(bars)), risk="pct:0.02").rows()
    # short 100 NEW sold on DAYS[4]; the 100 OLD bought on DAYS[1] close it at the change
    assert (row["side"], row["entry_ts"].date(), row["exit_ts"].date()) == (
        "short",
        DAYS[4],
        DAYS[8],
    )
    assert row["holding_bars"] == 4


def test_trade_analysis_counts_the_cash_paid_for_a_fraction_in_the_path() -> None:
    bars = [flat("X", d, 100) for d in DAYS[:5]] + [flat("X", d, 200) for d in DAYS[5:9]]
    reverse = CorporateAction("X", DAYS[5], ActionType.SPLIT, D("0.5"))
    steps = {0: lambda ctx: ctx.order("X", D(3)), 6: lambda ctx: ctx.order("X", D(-1))}
    result = run(bars, steps, corporate_actions=(reverse,))
    (row,) = trade_analysis(_Run(result, MarketData.from_bars(bars)), risk="pct:0.02").rows()
    # 3 shares at 100 became 1 share at 200 and half a share paid in cash (100): worth 300
    # per share kept on every bar, so the trade never moved
    assert (row["quantity"], row["entry_price"], row["exit_price"]) == (1, 300.0, 200.0)
    assert row["pnl"] == pytest.approx(0.0, abs=1e-9)
    assert row["mae"] == pytest.approx(0.0, abs=1e-12)
    assert row["mfe"] == pytest.approx(0.0, abs=1e-12)
    assert row["holding_bars"] == 6  # bought on DAYS[1], sold on DAYS[7]


def test_trade_analysis_holds_the_last_bar_before_a_payoff_on_a_day_without_one() -> None:
    ohlc = [(100, 100, 100, 100)] * 5 + [(100, 100, 20, 60)]
    bars = [bar("X", DAYS[i], *row) for i, row in enumerate(ohlc)]
    bars += [flat("ETF", d, 10) for d in DAYS[:10]]
    universe = Universe(
        [Listing("X", "x", LONG_AGO, DAYS[8], D(50)), Listing("ETF", "x", LONG_AGO)]
    )
    result = run(bars, {0: lambda ctx: ctx.order("X", D(100))}, universe=universe)
    (row,) = trade_analysis(_Run(result, MarketData.from_bars(bars)), risk="pct:0.02").rows()
    # bought on DAYS[1], held through X's last bar (DAYS[5], low 20), paid 50 on DAYS[8]
    assert (row["exit_price"], row["exit_ts"].date(), row["holding_bars"]) == (50.0, DAYS[8], 5)
    assert row["mae"] == pytest.approx(1 - 20 / 100)


def test_trade_analysis_measures_a_seed_from_its_symbols_first_bar() -> None:
    bars = [flat("ETF", d, 10) for d in DAYS[:8]]
    bars += [bar("X", DAYS[i], 95, 104, 90, 100) for i in range(2, 8)]
    result = run(
        bars, {4: lambda ctx: ctx.order("X", D(-100))}, initial_positions={"X": (D(100), D(90))}
    )
    (row,) = trade_analysis(_Run(result, MarketData.from_bars(bars)), risk="pct:0.02").rows()
    # seeded at 90 before X's first bar (DAYS[2]); sold at the open of DAYS[5] (95)
    assert (row["entry_price"], row["exit_price"], row["holding_bars"]) == (90.0, 95.0, 3)
    assert row["mfe"] == pytest.approx(104 / 90 - 1)
    assert row["mae"] == pytest.approx(0.0)
    assert (row["risk"], row["r_multiple"]) == (None, None)  # no bar before the entry


def test_bonus_shares_delivered_after_the_ex_date_close_in_their_own_trade() -> None:
    days = HOSE.calendar.trading_days(date(2026, 4, 1), date(2026, 5, 15))[:14]
    bars = [flat("AAA", d, 30_000) for d in days[:4]] + [flat("AAA", d, 15_000) for d in days[4:]]
    bonus = CorporateAction("AAA", days[4], ActionType.STOCK_DIVIDEND, D(1), listing_date=days[9])
    steps = {
        0: lambda ctx: ctx.order("AAA", D(100)),  # bought on days[1]
        5: lambda ctx: ctx.order("AAA", D(-100)),  # the old shares, sold on days[6]
        6: lambda ctx: ctx.order("AAA", D(-100)),  # the bonus shares are not listed yet: refused
        10: lambda ctx: ctx.order("AAA", D(-100)),  # sold on days[11], after their listing
    }
    instruments = with_market_instruments({"AAA": Instrument("AAA")}, {"AAA": HOSE})
    config = BacktestConfig(
        initial_cash=D(100_000_000),
        base_currency="VND",
        markets={"AAA": HOSE},
        corporate_actions=(bonus,),
    )
    result = run_backtest(MarketData.from_bars(bars), instruments, Plan(steps), config)
    assert [f.quantity for f in result.fills] == [D(100), D(100), D(100)]
    assert "bonus shares list on" in result.orders[2].reason
    trips = list(result_tables(result, instruments)["trades"].rows())
    assert [t["quantity"] for t in trips] == [100, 100]
    assert all(t["entry_price"] == pytest.approx(15_000) for t in trips)  # 30,000 / 2
    assert sum(t["pnl"] for t in trips) == pytest.approx(float(result.equity[-1] - D(10**8)))


def test_hedge_legs_through_a_split_add_up_to_the_account() -> None:
    bars = [flat("X", d, 100) for d in DAYS[:4]] + [flat("X", d, 52) for d in DAYS[4:9]]
    split = CorporateAction("X", DAYS[4], ActionType.SPLIT, D(2))
    steps = {
        0: lambda ctx: (ctx.order("X", D(100)), ctx.order("X", D(-40))),
        5: lambda ctx: ctx.order("X", D(-200), reduce_only=True),
        6: lambda ctx: ctx.order("X", D(80), reduce_only=True),
    }
    result = run(bars, steps, corporate_actions=(split,), oms="hedging")
    assert all(long == short == 0 for _, long, short in result.hedge_legs)
    assert not [p for p in result.final_positions if p.quantity]
    trips = trips_of(result)
    # long 100 at 100 -> 200 at 50 sold at 52 (+400); short 40 at 100 -> 80 at 50 bought at 52
    assert sum(t["pnl"] for t in trips) == pytest.approx(400.0 - 160.0)
    assert float(result.equity[-1] - D(100_000)) == pytest.approx(240.0)


def test_venue_imposed_closes_are_closing_trades() -> None:
    # a delisting payoff
    bars = [flat("AAA", d, 100) for d in DAYS[:6]] + [flat("BBB", d, 10) for d in DAYS[:8]]
    universe = Universe(
        [Listing("AAA", "x", LONG_AGO, DAYS[6], D(40), "bankrupt"), Listing("BBB", "x", LONG_AGO)]
    )
    result = run(bars, {0: lambda ctx: ctx.order("AAA", D(100))}, universe=universe)
    (trip,) = trips_of(result)
    assert (trip["exit_price"], trip["pnl"]) == (40.0, pytest.approx(-6_000.0))
    # a margin liquidation: 2,000 bought at 100 on 100,000, forced out at 40
    crash = [flat("Y", d, c) for d, c in zip(DAYS, [100, 100, 40, 40, 40, 40], strict=False)]
    policy = MarginPolicy(initial=D("0.5"), maintenance=D("0.3"), warn=D("0.1"), buffer=D("0.1"))
    result = run(crash, {0: lambda ctx: ctx.order("Y", D(2000))}, margin=policy)
    (trip,) = trips_of(result)
    assert (trip["exit_price"], trip["pnl"]) == (40.0, pytest.approx(-120_000.0))
    assert trip["pnl"] == pytest.approx(float(result.equity[-1] - D(100_000)))
    # a futures expiry: closed at the final settlement price (1,800), paying the income tax
    contract = "VN30F2603"  # last trading day Thursday 2026-03-19
    days = VN30F.calendar.trading_days(date(2026, 3, 9), date(2026, 3, 20))
    instrument = Instrument(contract, currency="VND", tick_size=D("0.1"), multiplier=D(100_000))
    config = BacktestConfig(
        initial_cash=D(10**10),
        base_currency="VND",
        markets={contract: VN30F},
        futures=FuturesConfig(final_prices={contract: D(1_800)}),
    )
    result = run_backtest(
        MarketData.from_bars([flat(contract, d, 1_800) for d in days]),
        {contract: instrument},
        Plan({0: lambda ctx: ctx.order(contract, D(1))}),
        config,
    )
    (trip,) = result_tables(result, {contract: instrument})["trades"].rows()
    expiry = result.orders[-1].order
    assert expiry.tag == "expiry"
    assert (trip["exit_price"], to_ns(trip["exit_ts"])) == (1_800.0, expiry.ts_ns)
    assert trip["pnl"] == pytest.approx(float(result.equity[-1] - D(10**10)))
    assert trip["fees"] == pytest.approx(float(sum(f.fee for f in result.fills)))


def test_a_reinvested_dividend_is_a_lot_of_its_own() -> None:
    bars = [flat("X", d, 100) for d in DAYS[:4]] + [flat("X", d, 90) for d in DAYS[4:6]]
    bars += [flat("X", d, 95) for d in DAYS[6:9]]
    dividend = CorporateAction("X", DAYS[4], ActionType.CASH_DIVIDEND, D(10))
    steps = {0: lambda ctx: ctx.order("X", D(90)), 5: lambda ctx: ctx.order("X", D(-100))}
    result = run(bars, steps, corporate_actions=(dividend,), reinvest_dividends=True)
    # 900 of dividends buy 10 shares at the ex-date reference 100 - 10 = 90
    ((kind, after, price),) = [(e.kind, e.after, e.price) for e in result.position_events]
    assert (kind, after, price) == ("reinvest", D(10), D(90))
    first, second = trips_of(result)
    assert (first["quantity"], first["pnl"]) == (90, pytest.approx(90 * (95 - 100)))
    assert (second["quantity"], second["pnl"]) == (10, pytest.approx(10 * (95 - 90)))
    # the account made the trades' -400 plus the 900 of dividends
    assert result.equity[-1] == D(100_000) - D(400) + D(900)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_seeded_position_opens_the_trade_its_sale_closes(sign: int) -> None:
    # 100 shares seeded long at a cost of 50 and sold at 60, or seeded short and bought at 40
    exit_price = 50 + 10 * sign
    bars = [flat("X", d, exit_price) for d in DAYS[:3]]
    seeded = {"X": (D(100 * sign), D(50))}
    result = run(bars, {0: lambda ctx: ctx.order("X", D(-100 * sign))}, initial_positions=seeded)
    ((kind, ts, after, price),) = [
        (e.kind, e.ts_ns, e.after, e.price) for e in result.position_events
    ]
    assert (kind, ts, after, price) == ("seed", result.timestamps[0], D(100 * sign), D(50))
    (trade,) = trips_of(result)
    assert (trade["direction"], trade["entry_price"], trade["exit_price"]) == (
        "long" if sign > 0 else "short",
        50.0,
        float(exit_price),
    )
    assert to_ns(trade["entry_ts"]) == result.timestamps[0]
    assert trade["pnl"] == pytest.approx(1_000.0)
    # the account's P&L is measured from the initial equity, cash plus the seeded cost
    assert result.equity[-1] - (D(100_000) + D(100 * sign) * D(50)) == D(1_000)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_seed_and_the_opposite_hedge_leg_add_up_to_the_account(sign: int) -> None:
    bars = [flat("X", d, p) for d, p in zip(DAYS, (50, 55, 60, 58, 58), strict=False)]
    steps = {
        0: lambda ctx: ctx.order("X", D(-40 * sign)),  # opens the other leg at 55
        1: lambda ctx: ctx.order("X", D(-100 * sign), reduce_only=True),  # the seed's leg, at 60
        2: lambda ctx: ctx.order("X", D(40 * sign), reduce_only=True),  # the other leg, at 58
    }
    seeded = {"X": (D(100 * sign), D(50))}
    result = run(bars, steps, initial_positions=seeded, oms="hedging")
    assert not [p for p in result.final_positions if p.quantity]
    # seed leg 100 x (60 - 50) and other leg 40 x (55 - 58), signed by the seed's side
    expected = sign * (100 * 10 - 40 * 3)
    assert sum(t["pnl"] for t in trips_of(result)) == pytest.approx(expected)
    assert result.equity[-1] - (D(100_000) + D(100 * sign) * D(50)) == D(expected)


def test_a_seed_split_before_its_sale_is_one_trade() -> None:
    bars = [flat("X", d, 50) for d in DAYS[:3]] + [flat("X", d, 27) for d in DAYS[3:7]]
    split = CorporateAction("X", DAYS[3], ActionType.SPLIT, D(2))
    result = run(
        bars,
        {4: lambda ctx: ctx.order("X", D(-200))},
        corporate_actions=(split,),
        initial_positions={"X": (D(100), D(50))},
    )
    assert [e.kind for e in result.position_events] == ["seed", "split"]
    (trade,) = trips_of(result)
    # 100 at 50 seeded, 200 at 25 after the split, sold at 27
    assert (trade["quantity"], trade["entry_price"], trade["pnl"]) == (200, 25.0, 400.0)
    assert result.equity[-1] == D(100_000) + D(5_400)


def test_a_lab_config_with_a_seed_trades_the_seed_first() -> None:
    spec = {
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 5}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        "account": {"initial_cash": "1000000"},
        "initial_positions": {"AAA": {"quantity": "100", "cost": "50"}},
    }
    run_ = lab.run_backtest_config(spec)
    trades = list(run_.tables()["trades"].rows())
    sale = next(f for f in run_.result.fills if f.symbol == "AAA" and f.side is Side.SELL)
    first = next(t for t in trades if t["symbol"] == "AAA")
    assert to_ns(first["entry_ts"]) == run_.result.timestamps[0]
    assert (first["quantity"], first["entry_price"]) == (100, 50.0)
    assert first["pnl"] == pytest.approx(100 * (float(sale.price) - 50))
    assert {t["direction"] for t in trades} == {"long"}  # the strategy never sells short
    assert run_.summary["trading"]["trades"] == len(trades)


# ------------------------------------------------------------------ random books


SIZES = (1, 3, 7, 10, 25, 50, 101)
N_BARS = 34


class RandomBook(Strategy):
    """Random orders, shorts and partial closes included, in each company: ``companies`` maps a
    company to its tickers in listing order, and its order goes to whichever of them has a bar
    now and is listed, except on the bar ``quiet`` names for the company.  The draws do not
    depend on the ticker, so runs that name a company differently place the same orders.
    Records the account's income that is no trade (dividends, rights sold, interest, flows, the
    value of rights not paid yet) and its last marks."""

    name = "random_book"

    def __init__(
        self,
        seed: int,
        companies: dict[str, tuple[str, ...]],
        quiet: dict[str, int],
        hedging: bool,
    ) -> None:
        super().__init__()
        self.seed, self.companies, self.quiet, self.hedging = seed, companies, quiet, hedging
        self.income = D(0)
        self.marks: dict[str, D | None] = {}

    def on_start(self, ctx: Context) -> None:
        self.rng = random.Random(self.seed)
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        rng = self.rng
        for company, tickers in self.companies.items():
            go, size, side = rng.random() < 0.45, rng.choice(SIZES), rng.choice((-1, 1))
            reduce = self.hedging and rng.random() < 0.4
            ticker = next((t for t in tickers if _trades_now(ctx, t)), None)
            if go and ticker is not None and self.quiet.get(company) != self.i:
                ctx.order(ticker, D(side * size), reduce_only=reduce)

    def on_end(self, ctx: Context) -> None:
        book = ctx.portfolio
        self.income = (
            book.dividends + book.rights_income + book.financing + book.flows + book.receivable
        )
        self.marks = {s: book.mark_of(s) for s in ctx.symbols}


def _trades_now(ctx: Context, symbol: str) -> bool:
    if symbol not in ctx.symbols:  # NEW, in a run whose data end before its first bar
        return False
    now = ctx.bar(symbol)
    return now is not None and now.ts_ns == ctx.ts_ns and ctx.is_listed(symbol)


def _walk_bars(rng: random.Random, path: list[tuple[str, int]]) -> list[Bar]:
    """One company's bars on ``(ticker, day index)`` in order: a random walk, the high and the
    low half a unit beyond the open and the close."""
    out, close = [], float(rng.randint(20, 80))
    for symbol, i in path:
        open_, close = close, max(2.0, round(close * (1 + rng.gauss(0, 0.03)), 2))
        high, low = max(open_, close) + 0.5, max(0.01, min(open_, close) - 0.5)
        out.append(bar(symbol, DAYS[i], open_, round(high, 2), round(low, 2), close))
    return out


def _random_actions(
    rng: random.Random, days: range, halted: range, hedging: bool
) -> list[tuple[int, ActionType, D, dict[str, Any]]]:
    """Up to three actions of one company on distinct days of ``days``, and with odds 0.6 one
    on a day of ``halted`` (no bar): ``(day index, type, value, keywords)``.  Under hedging only
    whole-share ratios, which both legs can take."""
    picked = set(rng.sample(days, rng.randint(0, 3)))
    if halted and rng.random() < 0.6:
        picked.add(rng.choice(halted))
    kinds = (
        ActionType.SPLIT,
        ActionType.STOCK_DIVIDEND,
        ActionType.CASH_DIVIDEND,
        ActionType.RIGHTS,
    )
    out = []
    for i in sorted(picked):
        kind = rng.choice(kinds)
        extra: dict[str, Any] = {}
        if kind is ActionType.SPLIT:
            value = rng.choice(("2", "3") if hedging else ("2", "0.5", "1.5", "3", "0.1"))
        elif kind is ActionType.STOCK_DIVIDEND:
            value = rng.choice(("1",) if hedging else ("0.1", "0.15", "1"))
        elif kind is ActionType.CASH_DIVIDEND:
            value = rng.choice(("0.3", "0.7"))
            extra["payment_date"] = rng.choice((None, DAYS[i] + timedelta(days=5)))
        else:
            value = rng.choice(("0.2", "0.5"))
            extra["price"] = D("1.5")
            extra["policy"] = rng.choice(("subscribe", "sell"))
            extra["payment_date"] = rng.choice((None, DAYS[i] + timedelta(days=6)))
        out.append((i, kind, D(value), extra))
    return out


def _world(
    seed: int, *, hedging: bool, renamed: bool
) -> tuple[list[Bar], BacktestConfig, RandomBook, date]:
    """A random history of five companies and NEW's first date.  A, without bars for up to two
    days before Z merges into it; B, first traded on day 0 or 2; Z, merged into A at a random
    ratio; D, ended with or without a payoff after a halt of up to two days, or after the data;
    R, the ticker change OLD -> NEW after a halt of up to two days, NEW's first bar up to two
    days after the change.  With ``renamed`` False R is OLD
    throughout: the same company, bars, actions and orders under one ticker.  R's actions are
    filed under the ticker of their date or, at random, under both tickers as vendors do; NEW
    also carries a split of the company's older history."""
    rng = random.Random(seed)
    change, halt, gap = rng.randint(10, 24), rng.randint(0, 2), rng.randint(0, 2)
    merged, halt_a = rng.randint(8, 28), rng.randint(0, 2)
    ratio = D(rng.choice(("1", "2") if hedging else ("1", "0.5", "2", "1.5", "0.3")))
    ended, halt_d = rng.randint(10, N_BARS + 3), rng.randint(0, 2)
    payoff = rng.choice((None, D(0), D(12), D(77)))
    first_b = rng.choice((0, 0, 2))
    last_d = min(ended, N_BARS) - halt_d
    new = "NEW" if renamed else "OLD"
    paths = {
        "A": [("A", i) for i in range(N_BARS) if not merged - halt_a <= i < merged],
        "B": [("B", i) for i in range(first_b, N_BARS)],
        "Z": [("Z", i) for i in range(merged)],
        "D": [("D", i) for i in range(last_d)],
        "R": [("OLD", i) for i in range(change - halt)]
        + [(new, i) for i in range(change + gap, N_BARS)],
    }
    bars = [b for path in paths.values() for b in _walk_bars(rng, path)]
    halted = {
        "A": range(merged - halt_a, merged),
        "R": range(change - halt, change + gap),
        "D": range(last_d, min(ended, N_BARS)),
    }
    actions = []
    for company, path in paths.items():
        days = range(path[0][1] + 1, N_BARS)
        for i, kind, value, extra in _random_actions(
            rng, days, halted.get(company, range(0)), hedging
        ):
            both = rng.random() < 0.5 and renamed
            own = company if company != "R" else "OLD" if i < change else new
            for symbol in ("OLD", "NEW") if both and company == "R" else (own,):
                actions.append(CorporateAction(symbol, DAYS[i], kind, value, **extra))
    listings = [
        Listing("A", "x", LONG_AGO),
        Listing("B", "x", LONG_AGO),
        Listing("Z", "x", LONG_AGO, DAYS[merged], successor="A", ratio=ratio),
        Listing("D", "x", LONG_AGO, DAYS[ended], payoff),
    ]
    if renamed:
        actions.append(CorporateAction("NEW", date(2019, 6, 3), ActionType.SPLIT, D(2)))
        listings.append(Listing("OLD", "x", LONG_AGO, DAYS[change], successor="NEW"))
        listings.append(Listing("NEW", "x", DAYS[change]))
    else:
        listings.append(Listing("OLD", "x", LONG_AGO))
    seeds = {}
    if rng.random() < 0.6:
        for company in rng.sample(sorted(paths), 2):
            quantity, cost = D(rng.choice((100, -40, 33))), D(rng.choice((30, 50)))
            seeds["OLD" if company == "R" else company] = (quantity, cost)
    config = BacktestConfig(
        initial_cash=D(1_000_000),
        cost=rng.choice((ZeroCost(), CompositeCost(BpsCommission(D(15)), SellTax(D(10))))),
        slippage=rng.choice((NoSlippage(), FixedBpsSlippage(D(5)))),
        universe=Universe(listings),
        corporate_actions=tuple(actions),
        initial_positions=seeds,
        oms="hedging" if hedging else "netting",
        max_leverage=D(20),
    )
    companies = {
        c: ("OLD", "NEW") if c == "R" and renamed else (path[0][0],) for c, path in paths.items()
    }
    # no order on OLD's last bar: it rests into the change and is cancelled there, but fills
    # under one ticker
    book = RandomBook(seed + 1, companies, {"R": change - halt - 1}, hedging)
    return bars, config, book, DAYS[change + gap]


def _one_share(
    trade: dict[str, Any], events: tuple[PositionEvent, ...], data: MarketData, multiplier: float
) -> tuple[float, float, int]:
    """MAE, MFE and bars held of ``trade`` (a row of the trades table), following one share of
    its entry ticker through the events of the ticker holding it: worth a bar's high or low
    times the shares it became, plus the cash paid for fractions (owed, for a short)."""
    sign = 1.0 if trade["direction"] == "long" else -1.0
    entry_ns, exit_ns = to_ns(trade["entry_ts"]), to_ns(trade["exit_ts"])
    symbol, shares, cash = str(trade["entry_symbol"]), 1.0, 0.0
    todo = [e for e in events if entry_ns < e.ts_ns <= exit_ns and e.before and e.after]
    values, held = [], 0
    for ts in [*(t for t in data.timeline if entry_ns <= t < exit_ns), exit_ns]:
        while todo and todo[0].ts_ns <= ts:
            e = todo.pop(0)
            if e.symbol == symbol:
                cash += shares * float(e.cash) / abs(float(e.before)) / multiplier
                shares *= abs(float(e.after / e.before))
                symbol = e.successor
        now = data.bar(symbol, ts) if ts < exit_ns else None
        if now is not None:
            values += [
                float(now.high) * shares + sign * cash,
                float(now.low) * shares + sign * cash,
            ]
            held += 1
    entry = float(trade["entry_price"]) * shares
    values += [entry, float(trade["exit_price"]) * shares + sign * cash]
    up, down = max(values) / entry - 1, 1 - min(values) / entry
    return (down, up, held) if sign > 0 else (up, down, held)


def _checked_run(
    seed: int, *, hedging: bool, multiplier: int, renamed: bool, cut: bool = False
) -> BacktestResult:
    """Run a random world (``cut``: only the bars before NEW's first, as a research view that
    ends there) and check what holds in any run: the fills and the position events give the
    final positions; the trades, with what is still open closed at the last marks, add up to
    the account's P&L less its income that is no trade, to the cent; ended securities hold
    nothing; shares converted into a ticker that trades receive none of its splits or bonus
    issues dated before the change; no trade exits before it entered; and ``trade_analysis``
    follows one share of each trade where no position event shares the entry's or the exit's
    time."""
    bars, config, book, first_new = _world(seed, hedging=hedging, renamed=renamed)
    if cut:
        bars = [b for b in bars if b.ts_ns < to_ns(datetime.combine(first_new, time(0), UTC))]
        kept = tuple(a for a in config.corporate_actions if a.symbol != "NEW")
        config = replace(config, corporate_actions=kept)  # NEW is not in the data
    data = MarketData.from_bars(bars)
    m = D(multiplier)
    instruments = {s: Instrument(s, multiplier=m) for s in data.symbols}
    result = run_backtest(data, instruments, book, config)
    held: dict[str, D] = {}
    for f in result.fills:
        held[f.symbol] = held.get(f.symbol, D(0)) + f.signed_quantity
    for e in result.position_events:
        held[e.symbol] = held.get(e.symbol, D(0)) - e.before
        held[e.successor] = held.get(e.successor, D(0)) + e.after
    final = {p.symbol: p.quantity for p in result.final_positions if p.quantity}
    assert {s: q for s, q in held.items() if q} == final
    ended = {"D"} if cut else {"D", "Z", "OLD"} if renamed else {"D", "Z"}
    assert not ended & set(final)
    scaling = (ActionType.SPLIT, ActionType.STOCK_DIVIDEND)
    assert config.universe is not None
    (merger,) = [s.end for s in config.universe.listings("Z") if s.successor == "A"]
    assert merger is not None
    events = result.position_events
    for k, moved in enumerate(events):
        if moved.kind != "successor" or moved.successor != "A":
            continue
        day = from_ns(moved.ts_ns).date()  # the merger's bar, on or after its date
        later = [
            e
            for e in events[k + 1 :]
            if e.ts_ns == moved.ts_ns and e.symbol == "A" and e.kind in ("split", "stock_dividend")
        ]
        due = [
            a
            for a in config.corporate_actions
            if a.symbol == "A" and a.type in scaling and merger <= a.ex_date <= day
        ]
        assert len(later) <= len(due)  # only A's actions dated on or after the change follow

    def row(ts: int, symbol: str, side: object, quantity: D, price: D, fee: D) -> dict:
        return {"ts_ns": ts, "symbol": symbol, "side": side, "quantity": quantity,
                "price": price, "fee": fee, "multiplier": m}  # fmt: skip

    rows = [row(f.ts_ns, f.symbol, f.side, f.quantity, f.price, f.fee) for f in result.fills]
    end = data.timeline[-1] + 1
    for symbol, quantity in final.items():
        mark = book.marks[symbol]
        assert mark is not None
        rows.append(row(end, symbol, "sell" if quantity > 0 else "buy", abs(quantity), mark, D(0)))
    trips = va.round_trips(rows, result.event_rows(instruments))
    seeded = sum((q * cost * m for q, cost in config.initial_positions.values()), D(0))
    account = result.equity[-1] - config.initial_cash - seeded - book.income
    assert math.fsum(float(t["pnl"]) for t in trips) == pytest.approx(float(account), abs=0.01)
    trades = list(result_tables(result, instruments)["trades"].rows())
    assert summarize(result, instruments)["trading"]["trades"] == len(trades)
    analysis = trade_analysis(_Run(result, data, instruments), risk="pct:0.05").rows()
    stamps = {e.ts_ns for e in result.position_events if e.before}
    for trade, measured in zip(trades, analysis, strict=True):
        assert trade["exit_ts"] >= trade["entry_ts"]
        if not {to_ns(trade["entry_ts"]), to_ns(trade["exit_ts"])} & stamps:
            mae, mfe, bars_held = _one_share(trade, result.position_events, data, float(m))
            assert measured["mae"] == pytest.approx(mae, abs=1e-9)
            assert measured["mfe"] == pytest.approx(mfe, abs=1e-9)
            assert measured["holding_bars"] == bars_held
    return result


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize(("hedging", "multiplier"), [(False, 1), (False, 10), (True, 1)])
def test_random_books_add_up_through_every_lifecycle_event(
    seed: int, hedging: bool, multiplier: int
) -> None:
    renamed = _checked_run(seed, hedging=hedging, multiplier=multiplier, renamed=True)
    control = _checked_run(seed, hedging=hedging, multiplier=multiplier, renamed=False)
    _checked_run(seed, hedging=hedging, multiplier=multiplier, renamed=True, cut=True)

    def positions(result: BacktestResult) -> dict[str, D]:
        return {
            "OLD" if p.symbol == "NEW" else p.symbol: p.quantity
            for p in result.final_positions
            if p.quantity
        }

    # the ticker change is neutral: the company under one ticker ends in the same account
    assert positions(renamed) == positions(control)
    assert renamed.equity[-1] == control.equity[-1]
