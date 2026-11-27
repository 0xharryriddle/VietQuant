"""Indicator factory: grid evaluation, caching, registry and the ported built-in signals."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy", reason="install the optional fast extra")

from vietquant.fast import (  # noqa: E402
    INDICATORS,
    IndicatorFactory,
    Panel,
    crossed_above,
    crossed_below,
    indicator,
    signal,
)
from vietquant.fast.signals import SIGNALS, sma_crossover  # noqa: E402


@pytest.fixture(scope="module")
def panel() -> Panel:
    rng = np.random.default_rng(2)
    close = 40 * np.exp(np.cumsum(rng.normal(0, 0.012, (160, 4)), axis=0))
    open_ = np.vstack([close[:1], close[:-1]])
    return Panel.from_arrays(open_, close, high=close * 1.01, low=close * 0.99)


CALLS: list[int] = []


@indicator("test_ma", inputs=("close",), params={"window": 5}, outputs=("ma",), replace=True)
def test_ma(close, window):
    CALLS.append(window)
    out = np.full(close.shape, np.nan)
    for t in range(window - 1, close.shape[0]):
        out[t] = close[t - window + 1 : t + 1].mean(axis=0)
    return out


test_ma.__test__ = False  # an indicator named like a test must not be collected


def test_grid_equals_the_function_per_set(panel: Panel) -> None:
    result = test_ma.run(panel, window=[3, 7, 12])
    assert result.ma.shape == (3, 160, 4) and result.n_sets == 3
    assert [p["window"] for p in result.params] == [3, 7, 12]
    for i, w in enumerate([3, 7, 12]):
        expected = test_ma(panel.close, w)
        assert np.array_equal(result.ma[i], expected, equal_nan=True)
    assert not result.ma.flags.writeable
    assert result.sole() is result.ma


def test_cache_hits_return_identical_arrays_without_recomputing(panel: Panel) -> None:
    test_ma.cache_clear()
    CALLS.clear()
    first = test_ma.run(panel, window=[4, 6])
    assert CALLS == [4, 6]
    again = test_ma.run(panel, window=[6, 4, 9])  # overlapping grid: only 9 is new
    assert CALLS == [4, 6, 9]
    assert np.array_equal(again.ma[0], first.ma[1], equal_nan=True)
    assert np.array_equal(again.ma[1], first.ma[0], equal_nan=True)
    info = test_ma.cache_info()
    assert info["hits"] == 2 and info["misses"] == 3 and info["entries"] == 3
    # different data is a different fingerprint
    shifted = Panel.from_arrays(panel.open, panel.close * 1.5)
    CALLS.clear()
    test_ma.run(shifted, window=4)
    assert CALLS == [4]


def test_product_grid_and_multiple_outputs(panel: Panel) -> None:
    @IndicatorFactory(
        "test_band", inputs=("close", "high"), params={"w": 3, "k": 1.0}, outputs=("up", "dn")
    ).from_function
    def band(close, high, w, k):
        base = test_ma(close, w)
        return base + k, base - k

    result = band.run(panel, w=[3, 5], k=[1.0, 2.0, 3.0], product=True)
    assert result.up.shape == (6, 160, 4)
    assert [(p["w"], p["k"]) for p in result.params][:3] == [(3, 1.0), (3, 2.0), (3, 3.0)]
    assert np.allclose(
        result.up[:, 10] - result.dn[:, 10], 2 * np.array([1, 2, 3, 1, 2, 3])[:, None]
    )
    with pytest.raises(ValueError, match="equal lengths"):
        band.run(panel, w=[3, 5], k=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="no parameters"):
        band.run(panel, nope=1)


def test_mapping_source_and_registry_lookup(panel: Panel) -> None:
    result = INDICATORS["test_ma"].run({"close": panel.close}, window=3)
    assert np.array_equal(result.ma[0], test_ma(panel.close, 3), equal_nan=True)
    out = signal("test_ma", panel, window=[3, 4])
    assert out.ma.shape == (2, 160, 4)
    with pytest.raises(ValueError, match="unknown signal"):
        signal("nope", panel)
    with pytest.raises(ValueError, match="already registered"):

        @indicator("test_ma")
        def again(close):
            return close


def test_weights_indicator_through_signal(panel: Panel) -> None:
    @indicator(
        "test_equal_weight",
        inputs=("panel",),
        params={"gross": 0.9},
        outputs=("weights",),
        replace=True,
    )
    def equal(p, gross):
        w = np.full(p.shape, np.nan)
        w[0] = gross / p.shape[1]
        return w

    single = signal("test_equal_weight", panel)
    assert single.shape == panel.shape and single[0, 0] == pytest.approx(0.225)
    grid = signal("test_equal_weight", panel, gross=[0.5, 1.0])
    assert grid.shape == (2, 160, 4) and grid[1, 0, 0] == pytest.approx(0.25)
    assert "test_equal_weight" not in SIGNALS  # the built-in table stays the event strategies


def test_bad_outputs_and_declarations(panel: Panel) -> None:
    @indicator("test_bad_shape", params={"x": 1}, replace=True)
    def bad(close, x):
        return close[:5]

    with pytest.raises(ValueError, match="shape"):
        bad.run(panel, x=1)
    with pytest.raises(ValueError, match="required"):
        IndicatorFactory("t", params=("needed",)).from_function(
            lambda close, needed: close, register=False
        ).run(panel)
    with pytest.raises(ValueError, match="static"):
        IndicatorFactory("t", params={"a": 1}, static=("b",))
    with pytest.raises(ValueError, match="unique"):
        IndicatorFactory("t", outputs=("a", "a"))
    with pytest.raises(ValueError, match="no input 'volume'"):
        IndicatorFactory("t", inputs=("volume",)).from_function(lambda v: v, register=False).run(
            panel
        )


def test_crossings_against_a_loop() -> None:
    a = np.array([[1.0], [2.0], [3.0], [2.0], [1.0], [np.nan], [2.0]])
    b = np.full_like(a, 1.5)
    up, down = crossed_above(a, b), crossed_below(a, b)
    expected_up, expected_down = [], []
    for t in range(len(a)):
        prev, now = a[t - 1, 0] if t else np.nan, a[t, 0]
        expected_up.append(bool(t and now > 1.5 and prev <= 1.5))
        expected_down.append(bool(t and now < 1.5 and prev >= 1.5))
    assert up[:, 0].tolist() == expected_up and down[:, 0].tolist() == expected_down
    assert crossed_above(np.stack([a, a]), 1.5).shape == (2, 7, 1)
    with pytest.raises(ValueError, match="time"):
        crossed_above(np.arange(3.0), 1.0)


# ---------------------------------------------------------------- ported built-ins


def test_ported_signals_equal_their_plain_calls(panel: Panel) -> None:
    sets = {"fast": [3, 5, 8], "slow": [10, 20, 25]}
    run = INDICATORS["sma_crossover"].run(panel, **sets)
    for i in range(3):
        plain = sma_crossover(panel, sets["fast"][i], sets["slow"][i])
        assert np.array_equal(run.weights[i], plain, equal_nan=True)
    z = INDICATORS["zscore_reversion"].run(panel, window=[10, 20], entry=[1.5, 2.0], long_only=True)
    for i, (w, e) in enumerate([(10, 1.5), (20, 2.0)]):
        plain = SIGNALS["zscore_reversion"](panel, window=w, entry=e, long_only=True)
        assert np.array_equal(z.weights[i], plain, equal_nan=True)
    for name, params in (
        ("xs_momentum", {"lookback": 30, "skip": 5, "top": 2, "rebalance_every": 7}),
        ("inverse_volatility", {"window": 20, "rebalance_every": 9}),
    ):
        assert np.array_equal(
            signal(name, panel, **params), SIGNALS[name](panel, **params), equal_nan=True
        )
    assert np.array_equal(
        signal("sma_crossover", panel, fast=5, slow=20),
        sma_crossover(panel, 5, 20),
        equal_nan=True,
    )
    with pytest.raises(ValueError, match="smaller than slow"):
        INDICATORS["sma_crossover"].run(panel, fast=[30], slow=[10])
