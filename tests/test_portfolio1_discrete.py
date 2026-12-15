"""Lot-aware allocation, enhanced indexing and the discrete / scenario strategy options."""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.portfolio.discrete import discrete_allocation
from vietquant.portfolio.enhanced import enhanced_index
from vietquant.portfolio.strategy import OptimizedPortfolio


def exhaustive(weights, prices, cash, lots, fee):
    """Global optimum of (gap, leftover) by full enumeration of lot counts."""
    syms = sorted(weights)
    tg = {s: D(repr(weights[s])) * cash for s in syms}
    ranges = [range(int(tg[s] / (prices[s] * lots[s])) + 2) for s in syms]
    best = None
    for ks in itertools.product(*ranges):
        notional = [k * lots[s] * prices[s] for k, s in zip(ks, syms, strict=True)]
        spent = sum(notional) * (1 + (fee or 0))
        if spent > cash:
            continue
        gap = sum(abs(tg[s] - n) for s, n in zip(syms, notional, strict=True))
        key = (gap, cash - spent)
        best = key if best is None or key < best else best
    return best


def test_exact_matches_enumeration_and_cash_identity_holds_for_every_method():
    rng = random.Random(8)
    for _ in range(40):
        n = rng.randint(2, 4)
        syms = [f"S{i}" for i in range(n)]
        raw = [rng.random() for _ in range(n)]
        total = sum(raw) * rng.choice([1.0, 1.1, 1.4])
        weights = {s: r / total for s, r in zip(syms, raw, strict=True)}
        prices = {s: D(rng.randint(20, 90)) * D("1.1") for s in syms}
        lots = {s: rng.choice([10, 50, 100]) for s in syms}
        cash = D(rng.randint(2000, 30000))
        fee = rng.choice([None, D("0.003")])
        oracle = exhaustive(weights, prices, cash, lots, fee)
        exact = discrete_allocation(weights, prices, cash, lots, "exact", fee)
        assert exact.optimal and (exact.gap, exact.leftover) == oracle
        for method in ("greedy", "lp", "exact"):
            res = discrete_allocation(weights, prices, cash, lots, method, fee)
            assert res.spent + res.leftover == res.cash  # exact Decimal identity
            assert res.leftover >= 0
            assert res.gap >= exact.gap
            assert all(res.shares[s] == res.lots[s] * lots[s] for s in syms)
            assert res.notional == {s: res.lots[s] * lots[s] * prices[s] for s in syms}


def test_vietnam_style_example_with_callable_fees_and_board_lots():
    prices = {"AAA": "25400", "BBB": "90100", "CCC": "12000"}
    weights = {"AAA": 0.5, "BBB": 0.3, "CCC": 0.2}

    def fee(symbol, notional):  # 0.15% commission, 10k VND floor
        return max(notional * D("0.0015"), D(10000))

    res = discrete_allocation(weights, prices, "100000000", 100, "exact", fee)
    assert res.spent + res.leftover == D(100000000)
    assert all(v % 100 == 0 for v in res.shares.values())
    assert res.fees["AAA"] == max(res.notional["AAA"] * D("0.0015"), D(10000))
    assert res.tracking_gap < 0.05 and sum(res.weights.values()) <= 1.0
    assert "proven optimal" in res.notes[0]


def test_lots_of_one_share_and_zero_weights_and_cash_target():
    res = discrete_allocation({"A": 0.0, "B": 0.5}, {"A": 10, "B": 7}, 100, 1, "greedy")
    assert res.shares == {"A": 0, "B": 7}  # 7 x 7 = 49 is the closest to the 50 target
    assert res.notional["B"] == D(7) * res.shares["B"]
    assert res.weights["B"] == pytest.approx(0.5, abs=0.07)
    empty = discrete_allocation({"A": 1.0}, {"A": 10}, 0, 100)
    assert empty.shares["A"] == 0 and empty.leftover == 0 and empty.tracking_gap == 0.0


def test_discrete_rejects_bad_inputs():
    with pytest.raises(ValueError, match="long-only"):
        discrete_allocation({"A": -0.1}, {"A": 1}, 10)
    with pytest.raises(ValueError, match="sum above 1"):
        discrete_allocation({"A": 0.8, "B": 0.8}, {"A": 1, "B": 1}, 10)
    with pytest.raises(ValueError, match="no price"):
        discrete_allocation({"A": 1.0}, {}, 10)
    with pytest.raises(ValueError, match="method"):
        discrete_allocation({"A": 1.0}, {"A": 1}, 10, method="magic")
    with pytest.raises(ValueError, match="lot size"):
        discrete_allocation({"A": 1.0}, {"A": 1}, 10, lots=0)
    with pytest.raises(ValueError, match="non-negative"):
        discrete_allocation({"A": 1.0}, {"A": 1}, 10, 1, "greedy", lambda s, n: D(-1))


def test_node_limit_flags_non_optimal_result():
    weights = {f"S{i}": 0.1 for i in range(10)}
    prices = {f"S{i}": D(17 + i) for i in range(10)}
    res = discrete_allocation(weights, prices, 100000, 1, "exact", node_limit=50)
    assert not res.optimal and "node limit" in res.notes[0]
    assert res.spent + res.leftover == res.cash


# --- enhanced indexing -----------------------------------------------------------------


def cov3():
    return [[0.04, 0.012, 0.006], [0.012, 0.09, 0.02], [0.006, 0.02, 0.16]]


def te_of(w, b, cov):
    d = [x - y for x, y in zip(w, b, strict=True)]
    return math.sqrt(sum(d[i] * cov[i][j] * d[j] for i in range(3) for j in range(3)))


def test_enhanced_index_zero_budget_returns_benchmark_and_budget_binds():
    bench = [0.5, 0.3, 0.2]
    signal = [0.01, 0.03, -0.02]
    zero = enhanced_index(signal, bench, cov3(), 0.0)
    assert list(zero.weights) == bench and zero.info["tracking_error"] == 0.0
    for budget in (0.02, 0.05, 0.1):
        out = enhanced_index(signal, bench, cov3(), budget)
        te = te_of(out.weights, bench, cov3())
        assert te <= budget * (1 + 1e-7)
        assert te == pytest.approx(budget, rel=1e-6)  # binding
        assert sum(out.weights) == pytest.approx(1.0, abs=1e-9) and min(out.weights) >= -1e-12
        assert out.objective == pytest.approx(
            sum(s * (w - b) for s, w, b in zip(signal, out.weights, bench, strict=True))
        )
    # more budget, more active return
    returns = [enhanced_index(signal, bench, cov3(), b).objective for b in (0.02, 0.05, 0.1)]
    assert returns == sorted(returns)


def test_enhanced_index_beats_grid_search_oracle():
    bench = [0.5, 0.3, 0.2]
    signal = [0.01, 0.03, -0.02]
    budget = 0.05
    best = -math.inf
    step = 200
    for a in range(step + 1):
        for b in range(step + 1 - a):
            w = (a / step, b / step, 1 - a / step - b / step)
            if te_of(w, bench, cov3()) <= budget:
                best = max(best, sum(s * (x - y) for s, x, y in zip(signal, w, bench, strict=True)))
    got = enhanced_index(signal, bench, cov3(), budget).objective
    assert got >= best - 1e-12 and got <= best + 2e-4


def test_enhanced_index_max_active_turnover_and_rejections():
    bench = [0.5, 0.3, 0.2]
    signal = [0.01, 0.03, -0.02]
    capped = enhanced_index(signal, bench, cov3(), 0.5, max_active=0.05)
    assert all(abs(w - b) <= 0.05 + 1e-12 for w, b in zip(capped.weights, bench, strict=True))
    assert "not binding" in capped.notes[0]
    cur = [0.4, 0.4, 0.2]
    free = enhanced_index(signal, bench, cov3(), 0.05, current=cur)
    sticky = enhanced_index(signal, bench, cov3(), 0.05, turnover_penalty=1.0, current=cur)
    assert sum(abs(w - c) for w, c in zip(sticky.weights, cur, strict=True)) < sum(
        abs(w - c) for w, c in zip(free.weights, cur, strict=True)
    )
    with pytest.raises(ValueError, match="te_budget"):
        enhanced_index(signal, bench, cov3(), -1.0)
    with pytest.raises(ValueError, match="one finite value per asset"):
        enhanced_index([1.0], bench, cov3(), 0.1)


# --- strategy options ------------------------------------------------------------------


def lot_universe(lot=10, periods=150, symbols=4):
    instruments, bars = synthetic_universe(
        [f"S{i}" for i in range(symbols)],
        start=datetime(2020, 1, 1, tzinfo=UTC), periods=periods, seed=5,
    )  # fmt: skip
    return {k: replace(v, lot_size=D(lot)) for k, v in instruments.items()}, bars


def test_discrete_rebalance_trades_whole_lots_only():
    instruments, bars = lot_universe(lot=10)
    strat = OptimizedPortfolio(optimizer="min_variance", lookback=40, rebalance_every=15,
                               gross=0.9, discrete=True, discrete_method="exact")  # fmt: skip
    res = run_backtest(MarketData.from_bars(bars), instruments, strat,
                       BacktestConfig(initial_cash=D(1_000_000)))  # fmt: skip
    assert res.fills and all(f.quantity % 10 == 0 for f in res.fills)


def test_scenario_optimizer_in_strategy_with_constraints_runs_and_is_deterministic():
    instruments, bars = lot_universe(lot=1)
    params = dict(optimizer="min_cvar", lookback=60, rebalance_every=20, confidence=0.9,
                  scenario_window=50, gross=0.9, max_assets=2, max_weight=0.7)  # fmt: skip
    config = BacktestConfig(initial_cash=D(1_000_000))
    a = run_backtest(MarketData.from_bars(bars), instruments, OptimizedPortfolio(**params), config)
    b = run_backtest(MarketData.from_bars(bars), instruments, OptimizedPortfolio(**params), config)
    assert a.fills and a.equity == b.equity
    held = {f.symbol for f in a.fills if f.ts_ns <= MarketData.from_bars(bars).timeline[75]}
    assert 1 <= len(held) <= 2


def test_strategy_parameter_validation():
    with pytest.raises(ValueError, match="fixes the risk measure"):
        OptimizedPortfolio(optimizer="min_cvar", risk_measure="mad")
    with pytest.raises(ValueError, match="mean_risk"):
        OptimizedPortfolio(optimizer="min_cvar", objective="ratio")
    with pytest.raises(ValueError, match="scenario_window"):
        OptimizedPortfolio(optimizer="mean_risk", lookback=40, scenario_window=100)
    with pytest.raises(ValueError, match="does not support"):
        OptimizedPortfolio(optimizer="hrp", max_assets=2)
    with pytest.raises(ValueError, match="together"):
        OptimizedPortfolio(groups={"g": ["S0"]})
    with pytest.raises(ValueError, match="long-only"):
        OptimizedPortfolio(discrete=True, long_only=False)
    ok = OptimizedPortfolio(optimizer="mean_risk", risk_measure="cdar", objective="utility",
                            groups={"g": ["S0", "S1"]}, group_bounds={"g": [0.0, 0.5]})  # fmt: skip
    assert ok.params["groups"] == {"g": ["S0", "S1"]}
