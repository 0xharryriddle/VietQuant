"""engine="numba" equals engine="numpy" (needs numba; run with ``uv run --with numba``)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy", reason="install the optional fast extra")
pytest.importorskip("numba", reason="numba is an optional accelerator")

from vietquant.fast import Panel, StopSpec, backtest, from_orders, from_signals  # noqa: E402


def make(seed: int = 3, length: int = 220, n: int = 3):
    rng = np.random.default_rng(seed)
    close = 60 * np.exp(np.cumsum(rng.normal(0, 0.018, (length, n)), axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.008, (length, n)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, (length, n))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, (length, n))))
    panel = Panel.from_arrays(open_, close, high=high, low=low)
    entries = rng.random((length, n)) < 0.07
    exits = rng.random((length, n)) < 0.05
    return panel, entries, exits, rng


def same(a, b) -> None:
    assert a.equity.shape == b.equity.shape
    assert np.abs(a.equity / b.equity - 1).max() < 1e-12
    assert np.abs(a.turnover - b.turnover).max() < 1e-12
    if a.weights is not None:
        assert np.abs(a.weights - b.weights).max() < 1e-12
    assert len(a.trades) == len(b.trades)
    for name in ("set", "symbol", "direction", "entry_idx", "exit_idx", "reason"):
        assert np.array_equal(a.trades[name], b.trades[name]), name
    for name in ("size", "entry_price", "exit_price", "pnl", "ret", "fees"):
        x, y = a.trades[name], b.trades[name]
        assert np.allclose(x, y, rtol=1e-12, atol=1e-9), name
    assert np.array_equal(a.init_cash, b.init_cash)


def both(fn, **kwargs):
    a, b = fn(engine="numpy", **kwargs), fn(engine="numba", **kwargs)
    same(a, b)
    return a


STOPS = [
    StopSpec(sl=0.03),
    StopSpec(tp=0.04),
    StopSpec(tsl=0.04),
    StopSpec(sl=0.05, tp=0.05),
    StopSpec(sl=0.02, tsl=0.03, tsl_activation=0.02),
    StopSpec(sl=0.04, tp=0.08, tsl=0.05, time_bars=9),
    StopSpec(time_bars=4),
    StopSpec(sl=2.0, tp=3.0, tsl=1.5, tsl_activation=1.0, delta="absolute"),
]


@pytest.mark.parametrize("direction", ["long", "short", "both"])
@pytest.mark.parametrize("stops", STOPS, ids=lambda s: repr([s.sl, s.tp, s.tsl, s.time_bars]))
def test_signals_with_stops(direction: str, stops: StopSpec) -> None:
    panel, entries, exits, _ = make()
    result = both(
        lambda **kw: from_signals(
            panel,
            entries,
            exits,
            direction=direction,
            size=0.2,
            stops=stops,
            fees=7e-4,
            slippage=2e-3,
            sell_tax=1e-3,
            **kw,
        )
    )
    assert len(result.trades) > 5


@pytest.mark.parametrize("size_type", ["percent", "value", "amount", "target_percent"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_signal_sizes_and_accumulation(size_type: str, accumulate: bool) -> None:
    panel, entries, exits, _ = make(seed=5)
    size = {"percent": 0.15, "value": 9_000.0, "amount": 100.0, "target_percent": 0.3}[size_type]
    both(
        lambda **kw: from_signals(
            panel,
            entries,
            exits,
            direction="both",
            size=size,
            size_type=size_type,
            accumulate=accumulate,
            fees=5e-4,
            slippage=1e-3,
            **kw,
        )
    )


def test_batched_grids_masks_flows_and_leverage() -> None:
    panel, entries, exits, rng = make(seed=7)
    can_buy = rng.random(panel.shape) > 0.1
    can_sell = rng.random(panel.shape) > 0.1
    flows = np.zeros(panel.shape[0])
    flows[::30] = 20_000.0
    stacked = np.stack([entries, np.roll(entries, 5, axis=0), np.roll(entries, 9, axis=0)])
    result = both(
        lambda **kw: from_signals(
            panel,
            stacked,
            exits,
            size=0.3,
            stops=StopSpec(sl=[0.02, 0.04, 0.08], tsl=0.06, tsl_activation=0.01),
            fees=[0.0, 5e-4, 1e-3],
            slippage=1e-3,
            tradable=(can_buy, can_sell),
            cash_flows=flows,
            leverage=0.8,
            keep_weights=True,
            **kw,
        )
    )
    assert result.n_sets == 3


@pytest.mark.parametrize("price", ["open", "close", "array"])
@pytest.mark.parametrize(
    "size_type",
    ["amount", "value", "percent", "target_amount", "target_value", "target_percent"],
)
def test_orders(price: str, size_type: str) -> None:
    panel, _, _, rng = make(seed=11)
    scale = {
        "amount": 50.0,
        "value": 5_000.0,
        "percent": 0.1,
        "target_amount": 80.0,
        "target_value": 8_000.0,
        "target_percent": 0.25,
    }[size_type]
    size = np.where(rng.random(panel.shape) < 0.1, rng.normal(0, scale, panel.shape), np.nan)
    if size_type.startswith("target"):
        size = np.abs(size)
    if price == "array":
        price_arg = panel.close * (1 + rng.normal(0, 0.002, panel.shape))
        price_arg[rng.random(panel.shape) < 0.05] = np.nan
    else:
        price_arg = price
    both(
        lambda **kw: from_orders(
            panel, size, price=price_arg, size_type=size_type, fees=5e-4, slippage=1e-3, **kw
        ),
        leverage=2.0,
    )


def test_auto_cash_and_weights_engine() -> None:
    panel, _, _, rng = make(seed=13)
    size = np.where(rng.random(panel.shape) < 0.08, rng.normal(0, 40, panel.shape), np.nan)
    both(lambda **kw: from_orders(panel, size, init_cash="auto", **kw))
    weights = np.where(rng.random(panel.shape) < 0.2, rng.normal(0, 0.3, panel.shape), np.nan)
    a = backtest(panel, weights, stops=StopSpec(sl=0.03, tp=0.05), costs_bps=5, slippage_bps=3)
    from vietquant.fast.portfolio import run_weights

    kwargs = {"initial_cash": 1e6, "costs_bps": 5, "slippage_bps": 3, "sell_tax_bps": 10}
    kwargs.update(periods_per_year=252, stops=StopSpec(sl=0.03, tp=0.05))
    same(
        run_weights(panel, weights, **kwargs), run_weights(panel, weights, engine="numba", **kwargs)
    )
    assert len(a.trades) > 0


def test_unknown_engine_and_auto() -> None:
    panel, entries, exits, _ = make()
    with pytest.raises(ValueError, match="engine"):
        from_signals(panel, entries, exits, engine="cuda")
    same(
        from_signals(panel, entries, exits, size=0.2, engine="numpy"),
        from_signals(panel, entries, exits, size=0.2, engine="auto"),
    )
