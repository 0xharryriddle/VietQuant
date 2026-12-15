"""FrameworkStrategy through the bar engine: hand-computed fills for risk and execution models."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.framework import (
    AlphaModel,
    Direction,
    EqualWeighting,
    FrameworkStrategy,
    Insight,
    MaxDrawdownPerSecurity,
    PovExecution,
    SectorExposureCap,
    SpreadGatedExecution,
    TrailingStop,
    VwapExecution,
    spec_of,
)
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument
from vietquant.data.bars import MarketData

D = Decimal
UP, FLAT = Direction.UP, Direction.FLAT


def flat_bars(closes, symbol="A", volume=1_000_000):
    return [
        Bar(symbol, (i + 1) * NS_PER_DAY, D(str(c)), D(str(c)), D(str(c)), D(str(c)), D(volume))
        for i, c in enumerate(closes)
    ]


class Script(AlphaModel):
    """Insights by step (1-based call count)."""

    name = "script"

    def __init__(self, plan):
        self.plan, self.calls = plan, 0

    def update(self, ctx, symbols):
        self.calls += 1
        return list(self.plan.get(self.calls, []))


def run(bars, strategy, symbols=("A",), cash=1_000_000):
    return run_backtest(
        MarketData.from_bars(bars),
        {s: Instrument(s) for s in symbols},
        strategy,
        BacktestConfig(initial_cash=D(cash)),
    )


def fills(result):
    return [(f.ts_ns // NS_PER_DAY, f.side.value, f.quantity, f.price) for f in result.fills]


def hold_up(**kwargs):
    return Script({1: [Insight("A", UP, period=100)]}), kwargs


def test_equal_weight_order_is_sized_from_equity_and_fills_next_bar():
    alpha, _ = hold_up()
    strategy = FrameworkStrategy(alpha, EqualWeighting(gross=0.5))
    result = run(flat_bars([100, 101, 101, 101]), strategy)
    # equity 1,000,000 * 0.5 / 100 = 5000 shares, decided on bar 1, filled at bar 2's open
    assert fills(result) == [(2, "buy", D(5000), D(101))]
    assert strategy.targets_log() == [(NS_PER_DAY, {"A": 0.5})]


def test_max_drawdown_liquidates_and_stays_out_for_the_cooldown():
    alpha, _ = hold_up()
    strategy = FrameworkStrategy(
        alpha,
        EqualWeighting(gross=0.5),
        risk=MaxDrawdownPerSecurity(max_drawdown=0.1, cooldown=1000),
    )
    closes = [100, 100, 100, 100, 95, 89, 88, 88, 88, 100]
    result = run(flat_bars(closes), strategy)
    # bought 5000 at 100; at bar 6 the close 89 is 11% below the entry: sell, fill at bar 7's 88
    assert fills(result) == [(2, "buy", D(5000), D(100)), (7, "sell", D(5000), D(88))]
    assert result.final_positions == ()
    assert result.cash[-1] == D(1_000_000) - D(5000) * 12


def test_trailing_stop_exits_below_the_high_water_mark():
    alpha, _ = hold_up()
    strategy = FrameworkStrategy(
        alpha, EqualWeighting(gross=0.5), risk=TrailingStop(trail=0.1, cooldown=1000)
    )
    closes = [100, 110, 120, 100, 100, 100]
    result = run(flat_bars(closes), strategy)
    # sized on bar 1 (500,000 / 100 = 5000), bought at bar 2's open 110; the highest close 120
    # gives a stop at 108; bar 4 closes at 100, so the sale fills at bar 5
    assert fills(result) == [(2, "buy", D(5000), D(110)), (5, "sell", D(5000), D(100))]


def test_sector_cap_limits_the_combined_weight():
    plan = {1: [Insight("A", UP, period=100), Insight("B", UP, period=100)]}
    strategy = FrameworkStrategy(
        Script(plan),
        EqualWeighting(gross=1.0),
        risk=SectorExposureCap({"fin": ["A", "B"]}, max_exposure=0.5),
    )
    result = run(flat_bars([100] * 4) + flat_bars([100] * 4, "B"), strategy, ("A", "B"))
    assert sorted((f.symbol, f.quantity) for f in result.fills) == [("A", D(2500)), ("B", D(2500))]


def test_vwap_execution_splits_the_order_over_the_profile():
    alpha, _ = hold_up()
    strategy = FrameworkStrategy(
        alpha, EqualWeighting(gross=0.5), execution=VwapExecution(profile=[1, 1])
    )
    result = run(flat_bars([100] * 6), strategy)
    assert fills(result) == [(2, "buy", D(2500), D(100)), (3, "buy", D(2500), D(100))]


def test_new_target_replaces_the_order_being_worked():
    # step 1: UP -> buy 5000 in two halves; step 2: the same source flips to FLAT, so the working
    # parent is cancelled after its first half and the 2500 held are sold in halves
    plan = {1: [Insight("A", UP, period=100)], 2: [Insight("A", FLAT, period=100)]}
    strategy = FrameworkStrategy(
        Script(plan), EqualWeighting(gross=0.5), execution=VwapExecution(profile=[1, 1])
    )
    result = run(flat_bars([100] * 8), strategy)
    assert fills(result) == [
        (2, "buy", D(2500), D(100)),
        (3, "sell", D(1250), D(100)),
        (4, "sell", D(1250), D(100)),
    ]
    assert result.final_positions == ()


def test_pov_and_spread_gated_execution_trade_through_algos():
    alpha, _ = hold_up()
    pov = FrameworkStrategy(alpha, EqualWeighting(gross=0.5), execution=PovExecution(rate=0.01))
    result = run(flat_bars([100] * 12, volume=100_000), pov)
    # 1% of the 100,000 volume of the bar that just closed: 1000 shares per bar, 5 bars
    assert [(q) for _, _, q, _ in fills(result)] == [D(1000)] * 5
    alpha, _ = hold_up()
    gated = FrameworkStrategy(
        alpha,
        EqualWeighting(gross=0.5),
        execution=SpreadGatedExecution(max_spread_bps=10.0, inner="pov"),
    )
    result = run(flat_bars([100] * 8), gated)  # zero high-low range: the gate is open
    assert sum(f.quantity for f in result.fills) > 0


def test_json_spec_round_trips_and_builds_the_same_strategy():
    strategy = FrameworkStrategy(
        {"name": "momentum", "lookback": 10, "period": 3},
        {"name": "mean_variance", "risk_aversion": 5.0, "covariance": "sample"},
        risk=[{"name": "max_drawdown", "max_drawdown": 0.2}, "trailing_stop"],
        execution={
            "name": "spread_gated",
            "max_spread_bps": 25.0,
            "inner": {"name": "vwap", "horizon": 4},
        },
        symbols=["A", "B"],
        rebalance_every=3,
        algo_options={"max_child_qty": "500"},
    )
    params = json.loads(json.dumps(strategy.params))
    rebuilt = FrameworkStrategy(**params)
    assert rebuilt.params == strategy.params
    assert params["portfolio"]["name"] == "mean_variance" and params["alpha"]["lookback"] == 10
    assert [r["name"] for r in params["risk"]] == ["max_drawdown", "trailing_stop"]
    assert spec_of(rebuilt.execution) == params["execution"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"alpha": "zzz"}, "unknown alpha 'zzz'"),
        ({"alpha": {"name": "momentum", "lookback": 0}}, "lookback"),
        ({"alpha": {"name": "momentum", "bogus": 1}}, "invalid parameters for alpha momentum"),
        ({"alpha": "momentum", "portfolio": "nope"}, "unknown portfolio"),
        ({"alpha": "momentum", "risk": "nope"}, "unknown risk"),
        ({"alpha": "momentum", "execution": 3}, "execution"),
        ({"alpha": "momentum", "alpha_every": 0}, "alpha_every"),
        ({"alpha": "momentum", "rebalance_every": 0}, "rebalance_every"),
        ({"alpha": "momentum", "algo_options": {"x": 1}}, "algo_options"),
        ({"alpha": 5}, "alpha"),
    ],
)
def test_bad_configuration_names_the_key(kwargs, message):
    with pytest.raises(ValueError, match=message):
        FrameworkStrategy(**kwargs)


def test_state_is_reset_between_runs():
    alpha = Script({1: [Insight("A", UP, 0.01, period=2)]})
    strategy = FrameworkStrategy(alpha, EqualWeighting(gross=0.5))
    bars = flat_bars([100, 101, 102, 103, 104])
    first = run(bars, strategy)
    alpha.calls = 0
    second = run(bars, strategy)
    assert fills(first) == fills(second)
    assert len(strategy.scores()) == 1 and strategy.summary()["generated"] == 1
