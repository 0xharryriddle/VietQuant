"""Multi-strategy composition: static-weight identity, rebalancing and cost closed forms."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.compose import apply_weights, stack, strategy_correlation
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import BuyAndHold, InverseVolatility, SmaCrossover
from vietquant.core.schedule import Schedule, month_end
from vietquant.data.bars import MarketData, synthetic_universe


@pytest.fixture(scope="module")
def multi():
    instruments, bars = synthetic_universe(
        [f"S{i}" for i in range(4)],
        start=datetime(2020, 1, 1, tzinfo=UTC),
        periods=260,
        seed=5,
    )
    config = BacktestConfig(initial_cash=Decimal(1_000_000))
    results = {
        "hold": run_backtest(MarketData.from_bars(bars), instruments, BuyAndHold(), config),
        "ivol": run_backtest(
            MarketData.from_bars(bars), instruments, InverseVolatility(window=20), config
        ),
        "sma": run_backtest(
            MarketData.from_bars(bars), instruments, SmaCrossover(fast=5, slow=20), config
        ),
    }
    return stack(results)


def test_stack_aligns_and_labels_trades(multi) -> None:
    assert multi.names == ("hold", "ivol", "sma")
    assert all(len(multi.equity[n]) == len(multi.timestamps) for n in multi.names)
    assert all(len(multi.returns[n]) == len(multi.timestamps) - 1 for n in multi.names)
    assert {t["strategy"] for t in multi.trades} == {"hold", "ivol", "sma"}
    assert [t["ts_ns"] for t in multi.trades] == sorted(t["ts_ns"] for t in multi.trades)
    table = multi.trades_table()
    assert len(table) == len(multi.trades) if hasattr(table, "__len__") else True
    assert multi.to_table() is not None
    first = multi.results["hold"]
    assert multi.equity["hold"][0] == float(first.equity[0])


def test_stack_rejects_disjoint_timelines(multi) -> None:
    a = multi.results["hold"]
    shifted = type(a)(**{**{f: getattr(a, f) for f in a.__slots__},
                         "timestamps": tuple(t + 10**15 for t in a.timestamps)})  # fmt: skip
    with pytest.raises(ValueError, match="fewer than two"):
        stack({"a": a, "b": shifted})
    outer = stack({"a": a, "b": shifted}, align="outer")
    assert len(outer.timestamps) == 2 * len(a.timestamps)
    with pytest.raises(ValueError):
        stack({})
    with pytest.raises(ValueError):
        stack({"a": a}, align="left")


def test_static_buy_and_hold_weights_identity(multi) -> None:
    w = {"hold": 0.5, "ivol": 0.3, "sma": 0.2}
    out = apply_weights(multi, w, initial_cash=1000.0)
    for t in range(len(multi.timestamps)):
        want = 1000.0 * sum(w[n] * multi.equity[n][t] / multi.equity[n][0] for n in multi.names)
        assert out.equity[t] == pytest.approx(want, rel=1e-12)
    assert out.rebalances == (0,) and sum(out.fees) == 0.0
    # a cash reserve: weights summing to 0.7 leave 30% idle
    part = apply_weights(multi, {"hold": 0.7})
    assert part.equity[-1] == pytest.approx(
        0.3 + 0.7 * multi.equity["hold"][-1] / multi.equity["hold"][0]
    )


def test_daily_rebalance_return_is_the_weighted_sum_of_returns(multi) -> None:
    w = {"hold": 0.5, "ivol": 0.3, "sma": 0.2}
    out = apply_weights(multi, w, schedule=1)
    for t, r in enumerate(out.returns):
        want = sum(w[n] * multi.returns[n][t] for n in multi.names)
        assert r == pytest.approx(want, abs=1e-13)
    assert len(out.rebalances) == len(multi.timestamps)


def test_monthly_rebalance_matches_a_units_simulation(multi) -> None:
    w = {"hold": 0.5, "ivol": 0.3, "sma": 0.2}
    sched = Schedule(month_end(), calendar="weekdays")
    out = apply_weights(multi, w, schedule=sched)
    fire = set(sched.bar_indices(multi.timestamps)) | {0}
    assert set(out.rebalances) == fire
    # independent brute force: units of each strategy held between rebalance bars
    names = multi.names
    units = [0.0] * 3
    for t in range(len(multi.timestamps)):
        prices = [multi.equity[n][t] for n in names]
        if t in fire:
            value = 1.0 if t == 0 else sum(u * p for u, p in zip(units, prices, strict=True))
            units = [w[n] * value / p for n, p in zip(names, prices, strict=True)]
        total = sum(u * p for u, p in zip(units, prices, strict=True))
        assert out.equity[t] == pytest.approx(total, rel=1e-12)


def test_costs_equal_turnover_times_bps_and_initial_allocation_closed_form(multi) -> None:
    bps = 25.0
    c = bps / 1e4
    w = {"hold": 0.6, "ivol": 0.4}
    one = apply_weights(multi, w, costs_bps=bps)
    assert one.equity[0] == pytest.approx(1.0 / (1.0 + c * 1.0), rel=1e-14)
    assert one.fees[0] == pytest.approx(1.0 - one.equity[0])
    daily = apply_weights(multi, w, schedule=1, costs_bps=bps)
    for t in range(len(multi.timestamps)):
        pre = daily.equity[t] + daily.fees[t]
        assert daily.fees[t] == pytest.approx(c * daily.turnover[t] * pre, rel=1e-9, abs=1e-15)
    assert daily.stats["total_fees"] == pytest.approx(sum(daily.fees))
    free = apply_weights(multi, w, schedule=1)
    assert daily.equity[-1] < free.equity[-1]
    # drag of the second period onward is below the first-day charge plus turnover costs
    assert sum(daily.fees) > one.fees[0]


def test_dynamic_rules_use_only_past_returns(multi) -> None:
    look = 30
    out = apply_weights(multi, "inverse_vol", schedule=40, lookback=look)
    assert out.rebalances[0] == look  # first bar with enough history
    t = out.rebalances[0]
    sds = []
    for n in multi.names:
        r = multi.returns[n][t - look : t]
        m = sum(r) / look
        sds.append(math.sqrt(sum((v - m) ** 2 for v in r) / (look - 1)))
    inv = [1 / s for s in sds]
    want = [v / sum(inv) for v in inv]
    assert [out.weights[t][n] for n in multi.names] == pytest.approx(want, abs=1e-12)
    assert out.equity[0] == 1.0  # nothing is bought before the first allocation
    opt = apply_weights(multi, "min_variance", schedule={"every": "M"}, lookback=40)
    assert opt.rebalances and all(
        sum(w.values()) == pytest.approx(1.0) for w in opt.weights[opt.rebalances[0] :]
    )
    for rule in ("risk_parity", "hrp", "herc", "schur"):
        res = apply_weights(multi, rule, schedule=60, lookback=40)
        assert res.rebalances and res.equity[-1] > 0
    fn = apply_weights(multi, lambda rows, names: {names[0]: 1.0}, schedule=50, lookback=20)
    assert fn.weights[-1]["hold"] == pytest.approx(1.0)


def test_next_close_execution_and_drift_trigger(multi) -> None:
    w = {"hold": 1.0}
    out = apply_weights(multi, w, execution="next_close")
    assert out.rebalances == (1,) and out.equity[0] == 1.0
    assert out.equity[-1] == pytest.approx(multi.equity["hold"][-1] / multi.equity["hold"][1])
    from vietquant.portfolio.schedule import DriftTrigger

    drifted = apply_weights(multi, {"hold": 0.5, "sma": 0.5}, drift=DriftTrigger(0.01))
    assert len(drifted.rebalances) > 1
    for t in drifted.rebalances[1:]:
        prev = drifted.weights[t - 1]
        # held weights before the trade stray from the 50/50 target by more than the trigger
        value = [multi.equity[n][t] / multi.equity[n][t - 1] * prev[n] for n in ("hold", "sma")]
        assert abs(value[0] / sum(value) - 0.5) > 0.01 - 1e-9


def test_strategy_correlation(multi) -> None:
    names, matrix = strategy_correlation(multi)
    assert names == list(multi.names)
    assert matrix[0][0] == pytest.approx(1.0) and matrix[0][1] == matrix[1][0]
    a, b = multi.returns["hold"], multi.returns["ivol"]
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    want = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / math.sqrt(
        sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)
    )
    assert matrix[0][1] == pytest.approx(want)
    assert strategy_correlation(multi, "equity")[1][0][1] is not None
    with pytest.raises(ValueError):
        strategy_correlation(multi, "volume")


def test_apply_weights_rejections(multi) -> None:
    for kw in (
        {"weights": {"nope": 1.0}},
        {"weights": "magic"},
        {"costs_bps": -1.0},
        {"initial_cash": 0.0},
        {"lookback": 1},
        {"execution": "later"},
        {"covariance": "nope"},
        {"schedule": 0},
    ):
        with pytest.raises(ValueError):
            apply_weights(multi, **({"weights": "equal"} | kw))


def test_plugged_and_switched_off_components_in_apply_weights(multi, monkeypatch) -> None:
    from vietquant import layers
    from vietquant.portfolio.optimize import Allocation

    monkeypatch.setattr(layers, "_session", {})
    seen = []

    def last_strategy(cov, *, mu=None, constraints=None, names=None, returns=None, **options):
        seen.append(len(returns))
        return Allocation((0.0,) * (len(cov) - 1) + (1.0,), tuple(names), "last_test")

    def identity(returns, **options):
        return [[float(i == j) for j in range(len(returns[0]))] for i in range(len(returns[0]))]

    layers.plug("optimizers", "last_test", last_strategy)
    layers.plug("covariance_estimators", "identity_test", identity)
    try:
        out = apply_weights(multi, "last_test", schedule=60, lookback=40)
        assert seen and set(seen) == {40}
        assert out.weights[out.rebalances[0]][multi.names[-1]] == pytest.approx(1.0)
        flat = apply_weights(
            multi, "min_variance", schedule=60, lookback=40, covariance="identity_test"
        )
        first = flat.weights[flat.rebalances[0]]
        assert [first[n] for n in multi.names] == pytest.approx([1 / 3] * 3, abs=1e-8)
    finally:
        layers.unplug("optimizers", "last_test")
        layers.unplug("covariance_estimators", "identity_test")
    with pytest.raises(ValueError, match="weights must be a mapping"):
        apply_weights(multi, "last_test", lookback=40)
    layers.disable("optimizers", "hrp")
    layers.disable("covariance_estimators", "oas")
    try:
        with pytest.raises(ValueError, match="optimizer 'hrp' is switched off"):
            apply_weights(multi, "hrp", lookback=40)
        with pytest.raises(ValueError, match="covariance estimator 'oas' is switched off"):
            apply_weights(multi, "min_variance", lookback=40, covariance="oas")
    finally:
        layers.enable("optimizers", "hrp")
        layers.enable("covariance_estimators", "oas")
    assert apply_weights(multi, "hrp", schedule=60, lookback=40).rebalances
