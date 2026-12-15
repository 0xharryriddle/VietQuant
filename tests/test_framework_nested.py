"""Qlib-style nested execution: outer daily decisions, inner executor on finer bars."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.algos import Pov, Twap
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.framework import EqualWeighting, FrameworkStrategy, MomentumAlpha
from vietquant.backtest.nested import NestedStrategy, algo_from_spec
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument
from vietquant.data.bars import MarketData, synthetic_universe

D = Decimal
Q = NS_PER_DAY // 4  # four finer bars a day, closing at 6h, 12h, 18h and 24h


def fine_day(day, closes, symbol="A", volume=10_000):
    """Finer bars of ``day`` (0-based): bar ``i`` closes at ``day * NS + (i + 1) * Q - 1000`` and
    opens at the previous close inside the day (the first opens at its own close)."""
    out, prev = [], None
    for i, c in enumerate(closes):
        c = D(str(c))
        o = c if prev is None else prev
        out.append(
            Bar(
                symbol, day * NS_PER_DAY + (i + 1) * Q - 1000, o, max(o, c), min(o, c), c, D(volume)
            )
        )
        prev = c
    return out


def market(days, symbol="A"):
    return MarketData.from_bars(
        [b for d, closes in enumerate(days) for b in fine_day(d, closes, symbol)]
    )


class Outer(Strategy):
    """Daily strategy: on its ``at``-th call order ``quantity`` shares (signed)."""

    name = "outer"

    def __init__(self, quantity, at=2):
        super().__init__()
        self.quantity, self.at = quantity, at
        self.calls = []

    def on_bar(self, ctx):
        self.calls.append((ctx.ts_ns, ctx.price("A"), ctx.history("A", 10)))
        if len(self.calls) == self.at:
            ctx.order("A", D(self.quantity))


INST = {"A": Instrument("A", lot_size=D(100))}


def run(days, strategy, cash=1_000_000, **config):
    return run_backtest(
        market(days), INST, strategy, BacktestConfig(initial_cash=D(cash), **config)
    )


FLAT = [100, 100, 100, 100]


def test_constant_price_day_executes_at_the_outer_price():
    outer = Outer(400)
    nested = NestedStrategy(outer, {"name": "twap", "slices": 3})
    result = run([FLAT] * 4, nested)
    # the outer decision is on day 2's first bar; TWAP of 4 lots over 3 slices: 2, 1, 1
    assert [(f.quantity, f.price) for f in result.fills] == [
        (D(200), D(100)),
        (D(100), D(100)),
        (D(100), D(100)),
    ]
    (report,) = nested.nested_reports()
    assert (report.decision_price, report.avg_price) == (D(100), D(100))
    assert report.shortfall == 0 and report.shortfall_bps == 0 and report.status == "done"
    # the same outer decision on plain daily bars fills at the same price, same position and cash
    daily = MarketData.from_bars(
        [
            Bar("A", (d + 1) * NS_PER_DAY, D(100), D(100), D(100), D(100), D(40_000))
            for d in range(4)
        ]
    )
    plain = run_backtest(daily, INST, Outer(400), BacktestConfig(initial_cash=D(1_000_000)))
    assert [f.price for f in plain.fills] == [report.avg_price]
    assert plain.final_positions == result.final_positions
    assert plain.cash[-1] == result.cash[-1]
    assert plain.equity[-1] == result.equity[-1]


def test_trending_day_buy_pays_more_than_the_decision_price():
    rising = [100, 102, 104, 106]
    nested = NestedStrategy(Outer(400), Twap(slices=3))
    result = run([FLAT, rising, rising], nested)
    # children sent at bar closes 100, 102, 104 fill at the next bar's open = that close
    assert [(f.quantity, f.price) for f in result.fills] == [
        (D(200), D(100)),
        (D(100), D(102)),
        (D(100), D(104)),
    ]
    (report,) = nested.nested_reports()
    avg = (200 * 100 + 100 * 102 + 100 * 104) / 400  # 101.5
    assert report.avg_price == D("101.5") and float(report.avg_price) == avg
    assert report.decision_price == D(100)  # last completed daily close
    assert report.shortfall == D("600")  # (101.5 - 100) * 400
    assert report.shortfall_bps == D("150")
    (day,) = nested.daily_shortfall()
    assert (day.shortfall, day.notional, day.shortfall_bps) == (D(600), D(40_000), D(150))
    assert day.orders == 1 and day.unfilled_orders == 0


def test_trending_day_sell_gains_against_the_decision_price():
    rising = [100, 102, 104, 106]
    nested = NestedStrategy(Outer(-400), Twap(slices=3))
    result = run([FLAT, rising, rising], nested)
    assert all(f.side.value == "sell" for f in result.fills)
    (report,) = nested.nested_reports()
    assert report.shortfall == D(-600) and report.shortfall_bps == D(-150)


def test_unfinished_parent_is_cancelled_at_the_end_of_the_day():
    nested = NestedStrategy(Outer(800), Twap(slices=8))
    result = run([FLAT] * 5, nested)
    # 8 lots in 8 slices: one lot per bar; the day has bars 2-4 to work in, the child sent on the
    # last bar fills on the next day's first bar, then the parent is cancelled
    (report,) = nested.nested_reports()
    assert report.filled == D(400) and report.status == "cancelled"
    assert sum(f.quantity for f in result.fills) == 400
    assert report.opportunity == 0  # the price never moved
    assert nested.daily_shortfall()[0].unfilled_orders == 1


def test_carry_keeps_the_parent_working_across_days():
    nested = NestedStrategy(Outer(800), Twap(slices=8), carry=True)
    result = run([FLAT] * 5, nested)
    (report,) = nested.nested_reports()
    assert report.filled == D(800) and report.status == "done"
    assert sum(f.quantity for f in result.fills) == 800


def test_unfilled_remainder_is_marked_to_the_last_close():
    # the decision is made at 100; the day then runs 100, 105, 108, 110.  Children of 100 shares
    # fill at the next bar's open (100, 105, 108) and at the next day's first bar (110); the
    # parent is then cancelled with 400 of 800 done and its remainder marked at the last close
    # the executor saw (110)
    nested = NestedStrategy(Outer(800), Twap(slices=8))
    run([FLAT, [100, 105, 108, 110], [110] * 4], nested)
    (report,) = nested.nested_reports()
    assert (report.filled, report.status) == (D(400), "cancelled")
    assert report.avg_price == D("105.75")  # (100 + 105 + 108 + 110) / 4
    assert report.shortfall == D("2300")  # (105.75 - 100) * 400
    assert report.opportunity == D(4000)  # (110 - 100) * 400


def test_outer_sees_only_completed_daily_bars():
    outer = Outer(0)
    days = [[100, 101, 102, 103], [110, 111, 112, 113], [120, 121, 122, 123]]
    run(days, NestedStrategy(outer, Twap(slices=2)))
    assert len(outer.calls) == 3  # once per day, on the first finer bar
    # decision times: the first finer bar of each day
    assert [ts for ts, _, _ in outer.calls] == [d * NS_PER_DAY + Q - 1000 for d in range(3)]
    # the daily price is the close of the previous day (nothing from today), none on day 0
    assert [px for _, px, _ in outer.calls] == [None, D(103), D(113)]
    assert outer.calls[2][2] == [D(103), D(113)]


def test_framework_strategy_works_as_the_outer_strategy():
    start = datetime(2025, 1, 1, tzinfo=UTC)
    instruments, bars = synthetic_universe(
        ["AAA", "BBB"], start=start, periods=4 * 40, seed=11, period_ns=Q
    )
    outer = FrameworkStrategy(MomentumAlpha(lookback=3, period=2), EqualWeighting(gross=0.8))
    nested = NestedStrategy(outer, Twap(slices=2))
    result = run_backtest(
        MarketData.from_bars(bars), instruments, nested, BacktestConfig(initial_cash=D(1_000_000))
    )
    assert result.fills
    # insights were scored on daily prices: periods count days
    assert outer.scores() and outer.summary()["generated"] > 0
    assert nested.daily_shortfall()
    # inner children only trade after the decision bar: never at the day's first finer bar
    assert all((f.ts_ns % NS_PER_DAY) != 0 for f in result.fills)


def test_spec_forms_and_json_params():
    nested = NestedStrategy(
        {"name": "buy_and_hold", "params": {"gross": 0.5}},
        {"name": "spread_gated", "max_spread_bps": 20, "inner": {"name": "pov", "rate": "0.2"}},
        tz="Asia/Ho_Chi_Minh",
    )
    params = json.loads(json.dumps(nested.params))
    assert params["outer"]["name"] == "buy_and_hold" and params["tz"] == "Asia/Ho_Chi_Minh"
    assert params["algo"]["inner"]["rate"] == "0.2"
    assert isinstance(algo_from_spec({"name": "pov", "rate": 0.25}), Pov)
    assert algo_from_spec("twap") == Twap()


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: NestedStrategy(Outer(1), "nope"), "unknown algo"),
        (lambda: NestedStrategy(Outer(1), {"name": "twap", "bogus": 1}), "invalid parameters"),
        (lambda: NestedStrategy(Outer(1), Twap(), tz="Mars/Base"), "time zone"),
        (lambda: NestedStrategy(Outer(1), Twap(), carry="yes"), "carry"),
        (lambda: NestedStrategy(object(), Twap()), "outer"),
        (lambda: NestedStrategy({"params": {}}, Twap()), "name"),
        (lambda: NestedStrategy(Outer(1), 3), "algo"),
    ],
)
def test_bad_configuration_is_rejected(build, message):
    with pytest.raises(ValueError, match=message):
        build()
