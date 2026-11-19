from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant.features import indicators as ind


def approx_list(actual, expected):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        if e is None:
            assert a is None
        else:
            assert a is not None and a == pytest.approx(e, rel=1e-12, abs=1e-12)


def random_ohlcv(n=80, seed=7):
    rng = random.Random(seed)
    o, h, low, c, v = [], [], [], [], []
    price = 100.0
    for _ in range(n):
        op = price
        price *= math.exp(rng.gauss(0.0, 0.02))
        o.append(op)
        c.append(price)
        h.append(max(op, price) * (1 + rng.random() * 0.01))
        low.append(min(op, price) * (1 - rng.random() * 0.01))
        v.append(rng.randint(0, 1000) * 1.0)
    return o, h, low, c, v


# ------------------------------------------------------------------ hand-computed values


def test_returns_and_log_returns():
    assert ind.returns([100.0, 110.0, 99.0]) == [None, pytest.approx(0.1), pytest.approx(-0.1)]
    approx_list(ind.returns([1.0, 2.0, 4.0], periods=2), [None, None, 3.0])
    approx_list(ind.log_returns([1.0, math.e, math.e**3]), [None, 1.0, 2.0])


def test_sma_wma_hand_values():
    approx_list(ind.sma([1.0, 2.0, 3.0, 4.0], 2), [None, 1.5, 2.5, 3.5])
    approx_list(ind.wma([1.0, 2.0, 3.0], 3), [None, None, 14.0 / 6.0])


def test_ema_matches_recurrence_with_sma_seed():
    values = [1.0, 2.0, 3.0, 4.0, 6.0]
    approx_list(ind.ema(values, 3), [None, None, 2.0, 3.0, 4.5])
    rng = random.Random(1)
    xs = [rng.uniform(10, 20) for _ in range(40)]
    span, alpha = 5, 2 / 6
    expected = [None] * 4 + [sum(xs[:5]) / 5]
    for x in xs[5:]:
        expected.append(alpha * x + (1 - alpha) * expected[-1])
    approx_list(ind.ema(xs, span), expected)


def test_rolling_std_and_zscore():
    approx_list(ind.rolling_std([1.0, 2.0, 3.0, 4.0], 3), [None, None, 1.0, 1.0])
    approx_list(ind.rolling_std([1.0, 2.0, 3.0], 3, ddof=0), [None, None, math.sqrt(2 / 3)])
    approx_list(ind.rolling_zscore([1.0, 2.0, 3.0], 3), [None, None, 1.0])
    assert ind.rolling_zscore([5.0, 5.0, 5.0], 3) == [None, None, None]


def test_rsi_hand_values_and_extremes():
    # window 2: changes +1,-1 -> 50; then +1 -> gain=(0.5+1)/2, loss=(0.5+0)/2 -> RS=3 -> 75
    approx_list(ind.rsi([1.0, 2.0, 1.0, 2.0], 2), [None, None, 50.0, 75.0])
    assert ind.rsi([1.0, 2.0, 3.0, 4.0], 2)[2:] == [100.0, 100.0]
    assert ind.rsi([5.0, 4.0, 3.0], 2)[2] == 0.0
    assert ind.rsi([5.0, 5.0, 5.0], 2)[2] == 50.0
    assert ind.rsi([1.0, 2.0], 2) == [None, None]


def test_rsi_matches_naive_wilder_formula():
    xs = random_ohlcv()[3]
    w = 14
    deltas = [b - a for a, b in zip(xs, xs[1:], strict=False)]
    avg_gain = sum(max(d, 0) for d in deltas[:w]) / w
    avg_loss = sum(max(-d, 0) for d in deltas[:w]) / w
    expected = [None] * w + [100 - 100 / (1 + avg_gain / avg_loss)]
    for d in deltas[w:]:
        avg_gain = (avg_gain * (w - 1) + max(d, 0)) / w
        avg_loss = (avg_loss * (w - 1) + max(-d, 0)) / w
        expected.append(100 - 100 / (1 + avg_gain / avg_loss))
    approx_list(ind.rsi(xs, w), expected)


def test_macd_components():
    xs = random_ohlcv()[3]
    line, signal, hist = ind.macd(xs, 3, 6, 4)
    fast, slow = ind.ema(xs, 3), ind.ema(xs, 6)
    assert line[:5] == [None] * 5
    approx_list(line[5:], [f - s for f, s in zip(fast[5:], slow[5:], strict=True)])
    # signal = EMA(4) of the defined MACD line, first defined 3 bars after the line starts
    approx_list(signal[:8], [None] * 8)
    approx_list(signal[8:9], [sum(line[5:9]) / 4])
    alpha = 2 / 5
    approx_list(signal[9:10], [alpha * line[9] + (1 - alpha) * signal[8]])
    approx_list(hist[8:], [m - s for m, s in zip(line[8:], signal[8:], strict=True)])
    assert hist[:8] == [None] * 8


def test_bollinger_bands_and_percent_b():
    mid, upper, lower, pct_b = ind.bollinger([1.0, 2.0, 3.0], window=3, num_std=2.0)
    sd = math.sqrt(2 / 3)
    approx_list(mid, [None, None, 2.0])
    approx_list(upper, [None, None, 2.0 + 2 * sd])
    approx_list(lower, [None, None, 2.0 - 2 * sd])
    approx_list(pct_b, [None, None, (3.0 - (2.0 - 2 * sd)) / (4 * sd)])
    assert ind.bollinger([4.0, 4.0, 4.0], window=3)[3] == [None, None, None]


def test_true_range_and_atr():
    high, low, close = [10.0, 12.0, 11.0], [8.0, 9.0, 9.0], [9.0, 11.0, 10.0]
    assert ind.true_range(high, low, close) == [2.0, 3.0, 2.0]
    approx_list(ind.atr(high, low, close, window=2), [None, 2.5, 2.25])
    assert ind.atr(high, low, close, window=5) == [None] * 3


def test_stochastic():
    high, low, close = [5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0], [3.0, 5.0, 6.0, 8.0]
    k, d = ind.stochastic(high, low, close, k_window=2, d_window=2)
    approx_list(k, [None, 80.0, 80.0, 100.0])
    approx_list(d, [None, None, 80.0, 90.0])
    flat_k, flat_d = ind.stochastic([1.0] * 3, [1.0] * 3, [1.0] * 3, 2, 2)
    assert flat_k == [None] * 3 and flat_d == [None] * 3


def test_obv_and_vwap():
    assert ind.obv([1.0, 2.0, 2.0, 1.0], [10.0, 20.0, 30.0, 40.0]) == [0.0, 20.0, 20.0, -20.0]
    approx_list(ind.vwap_rolling([10.0, 20.0], [1.0, 3.0], 2), [None, 17.5])
    assert ind.vwap_rolling([10.0, 20.0], [0.0, 0.0], 2) == [None, None]


def test_momentum_with_skip():
    xs = [100.0, 110.0, 121.0, 133.1]
    approx_list(ind.momentum(xs, 2), [None, None, 0.21, 0.21])
    approx_list(ind.momentum(xs, 2, skip=1), [None, None, 0.1, 0.1])


def test_realized_volatility_matches_statistics_stdev():
    prices = [100.0, 110.0, 100.0, 105.0, 103.0]
    logs = [math.log(b / a) for a, b in zip(prices, prices[1:], strict=False)]
    expected = [None, None, None] + [
        statistics.stdev(logs[j - 2 : j + 1]) * math.sqrt(252) for j in (2, 3)
    ]
    approx_list(ind.realized_volatility(prices, 3), expected)
    approx_list(
        ind.realized_volatility(prices, 3, periods_per_year=1),
        [None, None, None] + [statistics.stdev(logs[j - 2 : j + 1]) for j in (2, 3)],
    )


def test_range_volatility_estimators_on_constant_bars():
    lg = math.log(1.1)
    high, low = [110.0] * 4, [100.0] * 4
    approx_list(
        ind.parkinson_volatility(high, low, 3, 252),
        [None, None] + [math.sqrt(252 * lg**2 / (4 * math.log(2)))] * 2,
    )
    flat_open = [100.0] * 4  # close == open -> only the range term remains
    approx_list(
        ind.garman_klass_volatility(flat_open, high, low, flat_open, 3, 252),
        [None, None] + [math.sqrt(252 * 0.5 * lg**2)] * 2,
    )


def test_drawdown():
    approx_list(ind.drawdown([100.0, 120.0, 90.0, 120.0, 60.0]), [0.0, 0.0, -0.25, 0.0, -0.5])


def test_rolling_beta_and_correlation():
    bench = [0.01, -0.02, 0.03, 0.0, 0.015, -0.01]
    asset = [2 * b + 0.001 for b in bench]
    inverse = [-b for b in bench]
    approx_list(ind.rolling_beta(asset, bench, 4)[3:], [2.0] * 3)
    approx_list(ind.rolling_correlation(asset, bench, 4)[3:], [1.0] * 3)
    approx_list(ind.rolling_correlation(inverse, bench, 4)[3:], [-1.0] * 3)
    assert ind.rolling_beta(asset[:3], bench[:3], 4) == [None] * 3
    assert ind.rolling_beta(asset, [0.0] * 6, 3) == [None] * 6


def test_rolling_beta_matches_cov_over_var_and_handles_none_head():
    rng = random.Random(3)
    b = [rng.gauss(0, 0.01) for _ in range(30)]
    r = [0.5 * x + rng.gauss(0, 0.005) for x in b]
    window = 10
    got = ind.rolling_beta([None, *r[1:]], [None, *b[1:]], window)
    assert got[:window] == [None] * window  # window containing the None head
    xs, ys = b[1 : window + 1], r[1 : window + 1]
    expected = statistics.covariance(xs, ys) / statistics.variance(xs)
    assert got[window] == pytest.approx(expected)


def test_amihud_illiquidity():
    got = ind.amihud_illiquidity([None, 0.02, -0.04], [100.0, 200.0, 400.0], 2)
    approx_list(got, [None, None, (0.02 / 200 + 0.04 / 400) / 2])
    # zero-volume bars are skipped; all-zero windows are undefined
    approx_list(ind.amihud_illiquidity([0.01, 0.02], [0.0, 100.0], 2), [None, 0.0002])
    assert ind.amihud_illiquidity([0.01, 0.02], [0.0, 0.0], 2) == [None, None]


# ------------------------------------------------------------------ causality


def _all_indicators(o, h, low, c, v):
    rets = ind.returns(c)
    bench = ind.returns(o)
    dollar = [p * q for p, q in zip(c, v, strict=True)]
    return {
        "returns": lambda: ind.returns(c, 2),
        "log_returns": lambda: ind.log_returns(c),
        "sma": lambda: ind.sma(c, 5),
        "ema": lambda: ind.ema(c, 5),
        "wma": lambda: ind.wma(c, 5),
        "std": lambda: ind.rolling_std(c, 5),
        "z": lambda: ind.rolling_zscore(c, 5),
        "rsi": lambda: ind.rsi(c, 5),
        "macd": lambda: ind.macd(c, 3, 6, 3),
        "boll": lambda: ind.bollinger(c, 5),
        "atr": lambda: ind.atr(h, low, c, 5),
        "tr": lambda: ind.true_range(h, low, c),
        "stoch": lambda: ind.stochastic(h, low, c, 5, 3),
        "obv": lambda: ind.obv(c, v),
        "vwap": lambda: ind.vwap_rolling(c, v, 5),
        "mom": lambda: ind.momentum(c, 6, 2),
        "rv": lambda: ind.realized_volatility(c, 5),
        "pk": lambda: ind.parkinson_volatility(h, low, 5),
        "gk": lambda: ind.garman_klass_volatility(o, h, low, c, 5),
        "dd": lambda: ind.drawdown(c),
        "beta": lambda: ind.rolling_beta(rets, bench, 5),
        "corr": lambda: ind.rolling_correlation(rets, bench, 5),
        "amihud": lambda: ind.amihud_illiquidity(rets, dollar, 5),
    }


@pytest.mark.parametrize("cut", [20, 41])
def test_no_look_ahead_changing_future_never_changes_past(cut):
    base = random_ohlcv()
    o, h, low, c, v = base
    # mutate everything strictly after `cut` (keeping OHLC consistent by scaling the future)
    scaled = [
        [x * 1.7 for x in series[cut:]] if i < 4 else [x + 123.0 for x in series[cut:]]
        for i, series in enumerate(base)
    ]
    o2, h2, l2, c2, v2 = (series[:cut] + tail for series, tail in zip(base, scaled, strict=True))
    before = _all_indicators(o, h, low, c, v)
    after = _all_indicators(o2, h2, l2, c2, v2)
    for name in before:
        a, b = before[name](), after[name]()
        parts_a = a if isinstance(a, tuple) else (a,)
        parts_b = b if isinstance(b, tuple) else (b,)
        for xa, xb in zip(parts_a, parts_b, strict=True):
            assert len(xa) == len(xb) == len(c)
            assert xa[:cut] == xb[:cut], name


def test_outputs_are_aligned_with_inputs():
    o, h, low, c, v = random_ohlcv(30)
    for name, fn in _all_indicators(o, h, low, c, v).items():
        out = fn()
        parts = out if isinstance(out, tuple) else (out,)
        assert all(len(p) == 30 for p in parts), name


# ------------------------------------------------------------------ rejection


@pytest.mark.parametrize(
    "call",
    [
        lambda: ind.sma([1.0, 2.0], 0),
        lambda: ind.sma([1.0, 2.0], -3),
        lambda: ind.sma([1.0, 2.0], 2.5),
        lambda: ind.sma([1.0, 2.0], True),
        lambda: ind.sma([1.0, float("nan")], 2),
        lambda: ind.ema([1.0, 2.0], 0),
        lambda: ind.rolling_std([1.0, 2.0], 1),
        lambda: ind.rolling_std([1.0, 2.0, 3.0], 3, ddof=3),
        lambda: ind.rsi([1.0, 2.0], 0),
        lambda: ind.macd([1.0] * 40, fast=26, slow=12),
        lambda: ind.bollinger([1.0] * 5, 3, num_std=0.0),
        lambda: ind.atr([1.0, 2.0], [1.0], [1.0, 2.0]),
        lambda: ind.stochastic([2.0], [1.0, 1.0], [1.0], 1, 1),
        lambda: ind.obv([1.0, 2.0], [1.0]),
        lambda: ind.obv([1.0, 2.0], [1.0, -1.0]),
        lambda: ind.momentum([1.0, 2.0, 3.0], 2, skip=2),
        lambda: ind.momentum([1.0, 2.0, 3.0], 0),
        lambda: ind.returns([1.0, 0.0, 2.0]),
        lambda: ind.log_returns([1.0, -1.0]),
        lambda: ind.realized_volatility([1.0, 2.0, 3.0], window=1),
        lambda: ind.realized_volatility([1.0, 2.0, 3.0], 2, periods_per_year=0),
        lambda: ind.parkinson_volatility([2.0], [1.0, 1.0]),
        lambda: ind.garman_klass_volatility([1.0], [1.0], [0.0], [1.0]),
        lambda: ind.rolling_beta([0.1, 0.2], [0.1], 2),
        lambda: ind.rolling_correlation([0.1, 0.2], [0.1, 0.2], 1),
        lambda: ind.amihud_illiquidity([0.1], [1.0, 2.0]),
        lambda: ind.amihud_illiquidity([0.1], [-1.0]),
        lambda: ind.vwap_rolling([1.0], [1.0], 0),
    ],
)
def test_bad_arguments_raise_value_error(call):
    with pytest.raises(ValueError):
        call()
