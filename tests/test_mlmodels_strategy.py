"""MLSignalStrategy: topk_drop turnover/hold oracles, tradability, probability sizing, online."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import pytest
from mlmodels_support import START, H

from vietquant.backtest.engine import BacktestConfig, run_backtest
from vietquant.core.domain import Side, from_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features import compute_features
from vietquant.ml import MLSignalStrategy, OnlineManager, RollingPlan, model_factory
from vietquant.tables import Table

N, PERIODS = 8, 60
CONFIG = BacktestConfig(initial_cash=Decimal(50_000_000))


def _universe(n: int = N, periods: int = PERIODS) -> tuple[MarketData, dict]:  # type: ignore[type-arg]
    instruments, bars = synthetic_universe(
        [f"S{i}" for i in range(n)], start=START, periods=periods, seed=5
    )
    return MarketData.from_bars(bars), instruments


def _table(data: MarketData, score: Any) -> Table:
    rows: dict[str, list[object]] = {"symbol": [], "ts": [], "prediction": []}
    for j, symbol in enumerate(data.symbols):
        for t, ts_ns in enumerate(data.series(symbol, "close")[0]):
            rows["symbol"].append(symbol)
            rows["ts"].append(from_ns(ts_ns))
            rows["prediction"].append(score(j, t))
    return Table(rows)


def _fills_by_bar(result: Any, data: MarketData) -> dict[int, list[Any]]:
    index = {ts: i for i, ts in enumerate(data.timeline)}
    out: dict[int, list[Any]] = {}
    for fill in result.fills:
        out.setdefault(index[fill.ts_ns], []).append(fill)
    return out


@pytest.mark.parametrize(("top", "n_drop", "n"), [(4, 1, 8), (4, 2, 10), (5, 1, 9)])
def test_rotating_scores_give_turnover_two_n_drop_over_k(top: int, n_drop: int, n: int) -> None:
    data, instruments = _universe(n)
    # the best `top` window slides by n_drop names per bar around a ring of n names, after a
    # static warm-up so that every initial position has already passed its hold period
    preds = _table(data, lambda j, t: -float((j - max(t - 3, 0) * n_drop) % n))
    strategy = MLSignalStrategy(preds, mode="topk_drop", top=top, n_drop=n_drop, hold_bars=1)
    result = run_backtest(data, instruments, strategy, CONFIG)
    by_bar = _fills_by_bar(result, data)
    steady = [by_bar.get(b, []) for b in range(top + 6, PERIODS - 2)]
    for fills in steady:
        assert sum(f.side is Side.BUY for f in fills) == n_drop
        assert sum(f.side is Side.SELL for f in fills) == n_drop
        assert len(fills) / top == pytest.approx(2 * n_drop / top)  # one-way count / K


def test_static_scores_never_trade_after_the_initial_buys() -> None:
    data, instruments = _universe()
    preds = _table(data, lambda j, t: float(j))
    result = run_backtest(
        data, instruments, MLSignalStrategy(preds, mode="topk_drop", top=3, n_drop=2), CONFIG
    )
    assert len(result.fills) == 3 and all(f.side is Side.BUY for f in result.fills)
    assert {f.symbol for f in result.fills} == {"S7", "S6", "S5"}
    assert len({f.ts_ns for f in result.fills}) == 1  # all on the first eligible bar


@pytest.mark.parametrize("hold", [1, 4, 9])
def test_never_sells_before_hold_bars_after_the_buy_filled(hold: int) -> None:
    data, instruments = _universe()
    preds = _table(data, lambda j, t: -float((j - t) % N))
    result = run_backtest(
        data, instruments,
        MLSignalStrategy(preds, mode="topk_drop", top=4, n_drop=1, hold_bars=hold), CONFIG,
    )  # fmt: skip
    index = {ts: i for i, ts in enumerate(data.timeline)}
    bought: dict[str, int] = {}
    gaps = []
    for fill in result.fills:
        bar = index[fill.ts_ns]
        if fill.side is Side.BUY:
            bought[fill.symbol] = bar
        else:
            gaps.append(bar - bought.pop(fill.symbol))
    assert gaps, "the scenario must contain sells for the check to mean anything"
    assert min(gaps) >= hold  # decision >= hold bars after the fill, executed one bar later
    if (
        hold > 1
    ):  # holding longer than the natural 3-bar rotation delays sells, never skips the rule
        assert min(gaps) >= hold


class _Ctx:
    """Minimal context for selection logic: scripted prices and bar locks."""

    def __init__(self, symbols: list[str], locks: dict[str, str]) -> None:
        self.symbols, self.ts_ns, self.locks, self.orders = tuple(symbols), 1, locks, []

    def history(self, symbol: str, n: int, field: str = "close") -> list[Decimal]:
        lock = self.locks.get(symbol)
        if lock is None:
            return [Decimal(10), Decimal(12 if field == "high" else 11)][-n:]
        prev, cur = (
            (Decimal(10), Decimal("10.7")) if lock == "up" else (Decimal(10), Decimal("9.3"))
        )
        return [prev, cur][-n:]  # locked: open = high = low = close = cur

    def price(self, symbol: str) -> Decimal:
        return Decimal(10)

    def order_target_percent(self, symbol: str, percent: float) -> int:
        self.orders.append((symbol, percent))
        return 1


def _step(strategy: MLSignalStrategy, ctx: _Ctx, scores: dict[str, float], ts: int) -> None:
    ctx.ts_ns = ts
    strategy._by_ts[ts] = scores  # noqa: SLF001
    strategy.on_bar(ctx)  # type: ignore[arg-type]


def test_only_tradable_skips_locked_names() -> None:
    symbols = ["A", "B", "C", "D"]
    base = Table({"symbol": ["A"], "ts": [START], "prediction": [0.0]})
    strategy = MLSignalStrategy(base, mode="topk_drop", top=2, n_drop=1, hold_bars=1)
    ctx = _Ctx(symbols, {"A": "up"})  # A ranks first but is locked at the ceiling
    strategy.on_start(ctx)  # type: ignore[arg-type]
    _step(strategy, ctx, {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}, 1)
    assert sorted(s for s, _ in ctx.orders) == ["B", "C"]  # A skipped, next best bought
    assert all(p == pytest.approx(0.95 / 2) for _, p in ctx.orders)
    # a held name locked down cannot be sold: the swap is postponed, not forced
    strategy.on_fill(ctx, _Fill("B"))  # type: ignore[arg-type]
    strategy.on_fill(ctx, _Fill("C"))  # type: ignore[arg-type]
    ctx2 = _Ctx(symbols, {"C": "down"})
    ctx2.orders.clear()
    _step(strategy, ctx2, {"A": 0.0, "B": 3.0, "C": -9.0, "D": 8.0}, 2)
    assert ctx2.orders == []
    ctx3 = _Ctx(symbols, {})
    _step(strategy, ctx3, {"A": 0.0, "B": 3.0, "C": -9.0, "D": 8.0}, 3)
    assert ctx3.orders == [("C", 0.0), ("D", 0.95 / 2)]
    free = MLSignalStrategy(base, mode="topk_drop", top=2, only_tradable=False)
    ctx4 = _Ctx(symbols, {"A": "up"})
    free.on_start(ctx4)  # type: ignore[arg-type]
    _step(free, ctx4, {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}, 1)
    assert sorted(s for s, _ in ctx4.orders) == ["A", "B"]


class _Fill:
    side = Side.BUY

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol


def test_random_methods_are_seeded_and_rebalance_every_throttles() -> None:
    data, instruments = _universe()
    preds = _table(data, lambda j, t: math.sin(j * 12.9898 + t * 78.233))

    def run(**kw: Any) -> Any:
        return run_backtest(
            data, instruments,
            MLSignalStrategy(preds, mode="topk_drop", top=3, n_drop=1, **kw), CONFIG,
        )  # fmt: skip

    a = run(method_buy="random", method_sell="random", seed=3)
    b = run(method_buy="random", method_sell="random", seed=3)
    c = run(method_buy="random", method_sell="random", seed=4)
    key = lambda r: [(f.symbol, f.ts_ns, f.side) for f in r.fills]  # noqa: E731
    assert key(a) == key(b) and key(a) != key(c)
    slow = run(rebalance_every=10)
    assert len(slow.fills) < len(run().fills)
    with pytest.raises(ValueError, match="n_drop"):
        MLSignalStrategy(preds, mode="topk_drop", top=2, n_drop=3)
    with pytest.raises(ValueError, match="method_buy"):
        MLSignalStrategy(preds, mode="topk_drop", method_buy="best")


def test_probability_sizing_follows_the_bet_size_formula() -> None:
    from statistics import NormalDist

    base = Table({"symbol": ["A"], "ts": [START], "prediction": [0.5]})
    strategy = MLSignalStrategy(base, prediction="probability", size_step=0.01, long_only=False)
    for p in (0.55, 0.7, 0.9, 0.3):
        z = (p - 0.5) / math.sqrt(p * (1 - p))
        assert strategy._bet(p) == pytest.approx(2 * NormalDist().cdf(z) - 1)  # noqa: SLF001
    assert strategy._bet(0.5) == pytest.approx(0.0)  # noqa: SLF001
    from vietquant.ml.sizing import bet_size_probability, discretize_signal

    for p in (0.0, 0.2, 0.55, 0.93, 1.0):  # the strategy delegates to the sizing module
        assert strategy._bet(p) == bet_size_probability(p)  # noqa: SLF001
    assert strategy._discrete(0.337) == discretize_signal(0.337, 0.01)  # noqa: SLF001
    ctx = _Ctx(["A", "B"], {})
    strategy.on_start(ctx)  # type: ignore[arg-type]
    _step(strategy, ctx, {"A": 0.9, "B": 0.3}, 1)
    m_a, m_b = strategy._bet(0.9), strategy._bet(0.3)  # noqa: SLF001
    assert dict(ctx.orders) == pytest.approx(
        {"A": round(m_a, 2) * 0.95 / 2, "B": round(m_b, 2) * 0.95 / 2}
    )
    assert m_b < 0
    # top-k mode only buys names above 0.5
    topk = MLSignalStrategy(base, mode="topk_drop", top=2, prediction="probability")
    ctx = _Ctx(["A", "B", "C"], {})
    topk.on_start(ctx)  # type: ignore[arg-type]
    _step(topk, ctx, {"A": 0.9, "B": 0.4, "C": 0.6}, 1)
    assert sorted(s for s, _ in ctx.orders) == ["A", "C"]
    with pytest.raises(ValueError, match="prediction"):
        MLSignalStrategy(base, prediction="odds")


def test_online_signal_source_equals_precomputed_simulation() -> None:
    pytest.importorskip("sklearn")
    data, instruments = _universe(4, 220)
    panel = compute_features(data, ["returns:1", "rsi:14"], horizons=[H])
    features = ["returns_1", "rsi_14"]
    plan = RollingPlan(train_window=100, step=20, horizon=H, embargo=1)

    def manager() -> OnlineManager:
        return OnlineManager(
            plan, panel, features, f"fwd_ret_{H}", model_factory("ridge"), min_rows=50
        )

    preds = manager().simulate().predictions
    kw: dict[str, Any] = {"mode": "rank", "top": 1, "bottom": 1, "long_only": False}
    table_run = run_backtest(data, instruments, MLSignalStrategy(preds, **kw), CONFIG)
    online_run = run_backtest(
        data, instruments,
        MLSignalStrategy(signal_source="online", online=manager(), **kw), CONFIG,
    )  # fmt: skip
    assert table_run.fills and online_run.equity == table_run.equity
    assert online_run.fills == table_run.fills
    with pytest.raises(ValueError, match="online"):
        MLSignalStrategy(signal_source="online")
    with pytest.raises(ValueError, match="exactly one"):
        MLSignalStrategy(preds, online=manager())
