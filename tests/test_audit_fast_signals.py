"""Audit regressions for the vectorised engine (references: vectorbt 1.2.2 for the signal
resolution table, an exact integer-tick SMA for crossovers, the event engine for sizing)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy", reason="install the optional fast extra")

from vietquant.fast import Panel, StopSpec, from_orders, from_signals  # noqa: E402
from vietquant.fast.signals import sma_crossover, sma_crossover_batch  # noqa: E402


def _flat_panel(columns: int, bars: int = 6) -> Panel:
    close = np.tile(50.0 + np.arange(bars)[:, None], (1, columns))
    return Panel.from_arrays(close + 0.3, close, high=close + 1.3, low=close - 0.7)


# (pre-position, (long_in, long_out, short_in, short_out)) -> shares after the decision, as
# computed by vectorbt 1.2.2 ``Portfolio.from_signals(direction="both", ...)`` (size 10 shares).
VBT_TABLE = [
    (0, (1, 0, 1, 1), 10.0),  # the short pair cancels, the long entry stands
    (0, (1, 1, 1, 0), -10.0),  # the long pair cancels, the short entry stands
    (1, (1, 1, 1, 0), -10.0),
    (2, (1, 0, 1, 1), 10.0),
    (0, (1, 0, 1, 0), 0.0),  # long and short entry cancel
    (0, (1, 1, 1, 1), 0.0),
    (1, (0, 1, 0, 0), 0.0),
    (2, (0, 0, 0, 1), 0.0),
]


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_same_direction_ties_cancel_before_cross_direction_conflicts(engine: str) -> None:
    if engine == "numba":
        pytest.importorskip("numba")
    n = len(VBT_TABLE)
    z = np.zeros((6, n), dtype=bool)
    long_in, long_out, short_in, short_out = z.copy(), z.copy(), z.copy(), z.copy()
    for j, (pre, sig, _) in enumerate(VBT_TABLE):
        long_in[0, j], short_in[0, j] = pre == 1, pre == 2
        long_in[2, j], long_out[2, j], short_in[2, j], short_out[2, j] = map(bool, sig)
    panel = _flat_panel(n)
    result = from_signals(
        panel,
        long_in,
        long_out,
        short_entries=short_in,
        short_exits=short_out,
        direction="both",
        size=10.0,
        size_type="amount",
        init_cash=1e7,
        leverage=None,
        keep_weights=True,
        engine=engine,
    )
    fast = result.fast(0)
    shares = fast.weights * fast.equity[:, None] / panel.close
    assert np.allclose(shares[-1], [row[2] for row in VBT_TABLE], atol=1e-9)


def test_sma_crossover_treats_exact_ties_as_not_above() -> None:
    """Flat / tick-quantised prices make fast == slow exactly; a running-sum mean must not turn
    its rounding noise into crossovers (the event engine compares exact decimal sums)."""
    for seed in range(8):
        rng = np.random.default_rng(seed)
        ticks = 2500 + np.cumsum(rng.choice([-10, 0, 0, 0, 0, 10], size=400))
        close = (ticks / 100.0)[:, None]
        panel = Panel.from_arrays(close, close)
        weights = sma_crossover(panel, fast=5, slow=20, gross=1.0)
        fast_sum = np.convolve(ticks, np.ones(5, dtype=np.int64), mode="full")[: len(ticks)]
        slow_sum = np.convolve(ticks, np.ones(20, dtype=np.int64), mode="full")[: len(ticks)]
        state = (fast_sum * 4 > slow_sum) & (np.arange(len(ticks)) >= 19)  # sum5/5 > sum20/20
        previous = np.concatenate([[False], state[:-1]])
        changed = (state != previous) & (np.arange(len(ticks)) >= 19)
        assert np.array_equal(~np.isnan(weights[:, 0]), changed), seed
        batch = sma_crossover_batch(panel, np.array([5]), np.array([20]), None, 1.0)[0]
        assert np.array_equal(np.isnan(batch), np.isnan(weights))


def _random_panel(seed: int, bars: int = 70, n: int = 3) -> tuple[Panel, np.random.Generator]:
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.03, (bars, n)), axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.015, (bars, n)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.01, (bars, n))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.01, (bars, n))))
    return Panel.from_arrays(open_, close, high=high, low=low), rng


@pytest.mark.parametrize("seed", range(12))
def test_numba_equals_numpy_on_random_configurations(seed: int) -> None:
    pytest.importorskip("numba")
    panel, rng = _random_panel(seed)
    t, n = panel.shape
    kw = {
        "fees": float(rng.choice([0, 1e-3])),
        "slippage": float(rng.choice([0, 3e-3])),
        "sell_tax": float(rng.choice([0, 1e-3])),
        "leverage": rng.choice([None, 1.0, 2.0]),
        "tradable": (rng.random((t, n)) > 0.15, rng.random((t, n)) > 0.15),
        "cash_flows": rng.normal(0, 2e4, t) * (rng.random(t) < 0.2),
        "stops": StopSpec(sl=0.04, tp=0.06, tsl=0.05, tsl_activation=0.02, time_bars=7),
    }
    if seed % 2:
        entries, exits = rng.random((t, n)) < 0.1, rng.random((t, n)) < 0.08
        run = lambda engine: from_signals(  # noqa: E731
            panel, entries, exits, direction="both", size=0.3, accumulate=bool(seed % 4 == 1),
            engine=engine, **kw,
        )  # fmt: skip
    else:
        size = rng.normal(0, 1, (t, n)) * 0.2 * (rng.random((t, n)) < 0.15)
        size = np.where(size == 0, np.nan, size)
        run = lambda engine: from_orders(  # noqa: E731
            panel, size, size_type="percent", engine=engine, **kw
        )
    a, b = run("numpy"), run("numba")
    assert np.allclose(a.equity, b.equity, rtol=1e-11, atol=1e-8)
    assert np.allclose(a.turnover, b.turnover, atol=1e-11)
    assert len(a.trades) == len(b.trades)
    for name in ("set", "symbol", "entry_idx", "exit_idx", "reason"):
        assert np.array_equal(a.trades[name], b.trades[name])
