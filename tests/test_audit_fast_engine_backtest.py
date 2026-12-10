"""Audit regressions for the vectorised engine: flat-window z-scores, sweep masks, array-price
fills with missing prices, the factory cache key and the slippage bound."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy", reason="install the optional fast extra")

from vietquant.fast import INDICATORS, Panel, StopSpec, backtest, from_orders, sweep  # noqa: E402
from vietquant.fast import signals as _signals  # noqa: E402, F401  (registers the indicators)
from vietquant.fast.panel import rolling_var, zscore  # noqa: E402
from vietquant.fast.signals import zscore_reversion  # noqa: E402


def _engines() -> list[str]:
    engines = ["numpy"]
    try:
        import numba  # noqa: F401
    except ModuleNotFoundError:
        return engines
    return [*engines, "numba"]


def _walk(bars: int = 120, symbols: int = 2, seed: int = 4) -> Panel:
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.015, (bars, symbols)), axis=0))
    return Panel.from_arrays(close, close, high=close * 1.01, low=close * 0.99)


@pytest.mark.parametrize("level", [0.1, 12.3, 25.35, 1 / 3])
def test_a_flat_price_window_has_zero_variance_and_no_zscore_signal(level: float) -> None:
    """A halted stock: 60 identical closes.  ``np.var`` of such a window is rounding noise of
    ~1e-34 (the float mean of 20 copies of 0.1 is not 0.1), which used to give ``|z|`` up to
    25 and trigger entries; the event strategy sees an exact zero variance and stays out."""
    close = np.full((60, 1), level)
    assert not rolling_var(close, 20)[19:].any()
    assert np.isnan(zscore(close, 20)).all()
    panel = Panel.from_arrays(close, close)
    weights = zscore_reversion(panel, window=20, entry=0.5, exit=0.1)
    assert np.isnan(weights).all()


def test_a_flat_stretch_inside_a_moving_series_stays_flat() -> None:
    rng = np.random.default_rng(0)
    close = 20 + np.cumsum(rng.choice([-0.05, 0.0, 0.05], size=(80, 1)), axis=0)
    close[30:60] = close[30, 0]  # a halt: windows ending in 49..59 are entirely flat
    var = rolling_var(close, 15)
    assert (var[44:60] == 0.0).all()
    assert np.isnan(zscore(close, 15)[44:60]).all()


def test_sweep_honours_the_tradable_mask_without_stops() -> None:
    """``tradable`` used to be dropped unless stops or a non-default sim engine were set."""
    panel = _walk()
    blocked = np.zeros(panel.shape, dtype=bool)
    grid = {"fast": [3, 5], "slow": [10, 20]}
    result = sweep(panel, "sma_crossover", grid, tradable=blocked)
    assert list(result.table["final_equity"]) == [1_000_000.0] * 4
    open_ = sweep(panel, "sma_crossover", grid, tradable=~blocked)
    plain = sweep(panel, "sma_crossover", grid)
    assert open_.table["final_equity"] == pytest.approx(plain.table["final_equity"], rel=1e-9)
    assert list(plain.table["final_equity"]) != [1_000_000.0] * 4


def test_sweep_tradable_matches_backtest_per_set() -> None:
    panel = _walk(bars=150)
    rng = np.random.default_rng(1)
    can_buy = rng.random(panel.shape) < 0.7
    can_sell = rng.random(panel.shape) < 0.7
    grid = {"fast": [3, 5], "slow": [12, 24]}
    result = sweep(panel, "sma_crossover", grid, costs_bps=5, tradable=(can_buy, can_sell))
    for i, params in enumerate(result.sets):
        weights = _signals.sma_crossover(panel, **params)
        single = backtest(panel, weights, costs_bps=5, tradable=(can_buy, can_sell))
        assert result.table["final_equity"][i] == pytest.approx(single.equity[-1], rel=1e-9)


@pytest.mark.parametrize("engine", _engines())
def test_leverage_cap_survives_a_missing_price_on_another_symbol(engine: str) -> None:
    """A NaN array price ('no order') on a symbol without an order must not switch the gross cap
    off for the symbol that does trade (the compiled kernel multiplied 0 * NaN)."""
    close = np.full((6, 2), 100.0)
    panel = Panel.from_arrays(close, close)
    size = np.full((6, 2), np.nan)
    size[1, 0] = 30_000.0  # three times the equity in symbol 0
    price = close.copy()
    price[1, 1] = np.nan
    result = from_orders(
        panel, size, price=price, init_cash=1e6, leverage=1.0, engine=engine, keep_weights=True
    )
    assert np.abs(result.weights[0, 2]).sum() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("engine", _engines())
def test_a_due_exit_waits_for_a_priced_bar(engine: str) -> None:
    """A time stop that falls due on a bar whose array price is NaN used to fill at NaN and
    poison the equity curve; the exit now stays pending until a bar has a price."""
    bars = 8
    close = np.linspace(100.0, 107.0, bars)[:, None]
    panel = Panel.from_arrays(close, close, high=close * 1.01, low=close * 0.99)
    size = np.full((bars, 1), np.nan)
    size[2] = 10.0
    price = close.copy()
    price[4] = np.nan  # the bar on which time_bars=3 falls due
    result = from_orders(
        panel, size, price=price, stops=StopSpec(time_bars=3), init_cash=1e6, engine=engine
    )
    assert np.isfinite(result.equity).all()
    assert result.trades["exit_idx"].tolist() == [5]
    assert result.trades["exit_price"][0] == pytest.approx(close[5, 0])
    assert result.equity[0, -1] == pytest.approx(1e6 + 10.0 * (close[5, 0] - close[2, 0]))


def test_indicator_cache_is_keyed_by_symbol_names() -> None:
    """Same price matrix, other column names: ``symbols=["A"]`` selects a different column."""
    rng = np.random.default_rng(0)
    one = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (80, 1)), axis=0))
    close = np.hstack([one, one])
    first = Panel.from_arrays(close, close, symbols=["A", "B"])
    second = Panel.from_arrays(close, close, symbols=["B", "A"])
    sma = INDICATORS["sma_crossover"]
    sma.cache_clear()
    w_first = sma.run(first, fast=3, slow=10, symbols=["A"]).weights[0]
    w_second = sma.run(second, fast=3, slow=10, symbols=["A"]).weights[0]
    assert np.isfinite(w_first[:, 0]).any() and not np.isfinite(w_first[:, 1]).any()
    assert np.isfinite(w_second[:, 1]).any() and not np.isfinite(w_second[:, 0]).any()


@pytest.mark.parametrize("bps", [10_000.0, 25_000.0])
def test_slippage_of_a_hundred_percent_or_more_is_rejected(bps: float) -> None:
    panel = _walk(bars=40, symbols=1)
    weights = np.full((40, 1), np.nan)
    weights[5] = 0.5
    with pytest.raises(ValueError, match="slippage_bps"):
        backtest(panel, weights, slippage_bps=bps)
    with pytest.raises(ValueError, match="slippage_bps"):
        sweep(panel, "sma_crossover", {"fast": [3, 5], "slow": [10, 20]}, slippage_bps=bps)
