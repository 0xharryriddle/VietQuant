from __future__ import annotations

import math
import random

import pytest

from vietquant.stats import (
    adx,
    efficiency_ratio,
    hurst_exponent,
    rolling_hurst,
    rolling_regression,
    variance_ratio,
    variance_ratio_test,
)


def iid(n, seed=1):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 0.01) for _ in range(n)]


def ar1(phi, n, seed=2):
    rng = random.Random(seed)
    x, out = 0.0, []
    for _ in range(n):
        x = phi * x + rng.gauss(0.0, 0.01)
        out.append(x)
    return out


# ------------------------------------------------------------------ efficiency ratio


def test_efficiency_ratio_hand_values():
    assert efficiency_ratio([1, 2, 3, 4], 3) == [None, None, None, 1.0]
    out = efficiency_ratio([1, 3, 1, 3, 1], 4)
    assert out[:4] == [None] * 4 and out[4] == 0.0
    out = efficiency_ratio([1, 2, 1, 2, 4], 3)
    assert out[3] == pytest.approx(1 / 3)  # |2-1| / (1 + 1 + 1)
    assert out[4] == pytest.approx(0.5)  # |4-2| / (1 + 1 + 2)
    assert efficiency_ratio([5.0] * 6, 3) == [None] * 6


def test_efficiency_ratio_is_causal_and_orders_trend_vs_noise():
    rng = random.Random(4)
    walk = [100.0]
    for _ in range(200):
        walk.append(walk[-1] * (1 + rng.gauss(0, 0.01)))
    trend = [100.0 * 1.001**i * (1 + 0.0005 * (-1) ** i) for i in range(201)]
    mean_rev = [100.0 + 0.5 * (-1) ** i for i in range(201)]
    er = lambda s: [v for v in efficiency_ratio(s, 20) if v is not None]  # noqa: E731
    assert min(er(trend)) > 0.5 > max(er(mean_rev)) + 0.4
    assert max(er(mean_rev)) < sum(er(walk)) / len(er(walk))
    changed = efficiency_ratio(walk[:150] + [v * 2 for v in walk[150:]], 20)
    assert changed[:150] == efficiency_ratio(walk, 20)[:150]


def test_efficiency_ratio_rejects_bad_input():
    for call in (
        lambda: efficiency_ratio([1.0, 2.0], 0),
        lambda: efficiency_ratio([1.0, float("nan")], 1),
        lambda: efficiency_ratio([1.0, None], 1),
    ):
        with pytest.raises(ValueError):
            call()


# ------------------------------------------------------------------ ADX


def test_adx_monotonic_trend_is_exactly_one_hundred():
    n, w = 40, 5
    low = [float(i) for i in range(n)]
    high = [v + 1 for v in low]
    close = [v + 0.5 for v in low]
    a, plus, minus = adx(high, low, close, w)
    assert a[: 2 * w - 1] == [None] * (2 * w - 1) and plus[:w] == [None] * w
    assert a[2 * w - 1 :] == pytest.approx([100.0] * (n - 2 * w + 1))
    assert plus[w] == pytest.approx(100.0 / 1.5) and minus[w] == 0.0


def test_adx_trend_beats_chop_and_is_causal():
    rng = random.Random(8)

    def ohlc(drift, n=300):
        c, hi, lo, p = [], [], [], 100.0
        for _ in range(n):
            p *= 1 + drift + rng.gauss(0, 0.005)
            c.append(p)
            hi.append(p * 1.003)
            lo.append(p * 0.997)
        return hi, lo, c

    trend = adx(*ohlc(0.01), 14)
    chop = adx(*ohlc(0.0), 14)
    tail = lambda s: sum(v for v in s[0][100:]) / 200  # noqa: E731
    assert tail(trend) > tail(chop) + 10
    assert trend[1][-1] > trend[2][-1]  # +DI above -DI in an uptrend
    h, lo, c = ohlc(0.0, 120)
    base = adx(h, lo, c, 14)[0]
    h2 = h[:80] + [v * 1.5 for v in h[80:]]
    assert adx(h2, lo, c, 14)[0][:80] == base[:80]


def flat_then_trend(flat=30, trend=60):
    """``flat`` bars with zero range at 100, then a steady climb of one point per bar."""
    high = [100.0] * flat + [100.0 + i for i in range(1, trend + 1)]
    low = [100.0] * flat + [99.0 + i for i in range(1, trend + 1)]
    close = [100.0] * flat + [99.5 + i for i in range(1, trend + 1)]
    return high, low, close


def test_adx_starts_after_a_flat_start_as_talib_does():
    # The first 2 * 14 bars have no true range, so no DX: the TA-Lib seed counts them as 0, the
    # flat bars 28-29 keep it, and every trend bar from 30 on has DX = 100 (+DI > 0, -DI = 0).
    # Wilder smoothing from 0 then gives ADX[30 + j] = 100 (1 - (13/14)^(j + 1)); TA-Lib 0.8.4
    # ADX(14) prints 98.82802324567461 at the last bar (j = 59).
    high, low, close = flat_then_trend()
    a = adx(high, low, close, 14)[0]
    assert a[:27] == [None] * 27 and a[27:30] == [0.0, 0.0, 0.0]
    expected = [100.0 * (1.0 - (13 / 14) ** (j + 1)) for j in range(60)]
    assert a[30:] == pytest.approx(expected, rel=1e-12)
    assert a[-1] == pytest.approx(98.82802324567461, rel=1e-12)


def test_adx_short_input_and_rejections():
    assert adx([1, 2], [0, 1], [0.5, 1.5], 14)[0] == [None, None]
    with pytest.raises(ValueError):
        adx([1, 2, 3], [0, 1], [0.5, 1.5, 2.5])
    with pytest.raises(ValueError):
        adx([1, 2, 3], [0, 1, 2], [0.5, 1.5, 2.5], 0)


# ------------------------------------------------------------------ variance ratio


def test_variance_ratio_hand_value():
    res = variance_ratio_test([1.0, 2.0, 3.0, 4.0], 2)
    assert res["vr"] == pytest.approx(1.6)
    assert set(res) == {"vr", "z", "z_robust", "p_value", "p_value_robust"}


def test_variance_ratio_of_iid_is_near_one_and_autocorrelation_moves_it():
    res = variance_ratio_test(iid(5000), 5)
    assert res["vr"] == pytest.approx(1.0, abs=0.1)
    assert res["p_value"] > 0.01 and res["p_value_robust"] > 0.01
    pos = variance_ratio_test(ar1(0.4, 5000), 5)
    assert 1.6 < pos["vr"] < 2.1  # theory: 1 + 2 * sum (1 - k/5) 0.4^k = 1.894
    assert pos["z"] > 5 and pos["p_value"] < 1e-6 and pos["p_value_robust"] < 1e-3
    neg = variance_ratio_test(ar1(-0.4, 5000), 5)
    assert neg["vr"] < 0.6 and neg["z"] < -5


def test_variance_ratio_robust_statistic_handles_heteroskedasticity():
    rng = random.Random(6)
    s2, rets = 1e-4, []
    for _ in range(5000):  # no autocorrelation, but strong vol clustering
        e = math.sqrt(s2) * rng.gauss(0, 1)
        rets.append(e)
        s2 = 1e-6 + 0.15 * e * e + 0.83 * s2
    res = variance_ratio_test(rets, 5)
    assert abs(res["z_robust"]) < abs(res["z"]) or abs(res["z_robust"]) < 2.5


def test_rolling_variance_ratio_matches_test_and_is_causal():
    r = ar1(0.4, 400)
    rolling = variance_ratio([None] + r, 5, 120)
    assert rolling[:120] == [None] * 120  # first return is None -> first full window at 120
    assert rolling[120] == pytest.approx(variance_ratio_test(r[:120], 5)["vr"])
    assert rolling[-1] == pytest.approx(variance_ratio_test(r[-120:], 5)["vr"])
    changed = variance_ratio(r[:300] + [v * 3 for v in r[300:]], 5, 120)
    assert changed[:300] == variance_ratio(r, 5, 120)[:300]
    valid = [v for v in rolling if v is not None]
    assert sum(valid) / len(valid) > 1.3


@pytest.mark.parametrize(
    "call",
    [
        lambda: variance_ratio_test([0.1] * 10, 2),
        lambda: variance_ratio_test([0.1, 0.2, 0.1], 5),
        lambda: variance_ratio_test([0.1, 0.2, 0.3, 0.4], 1),
        lambda: variance_ratio_test([0.1, 0.2, float("inf"), 0.4], 2),
        lambda: variance_ratio([0.1] * 20, 1, 10),
        lambda: variance_ratio([0.1] * 20, 5, 6),
    ],
)
def test_variance_ratio_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------ Hurst


def test_hurst_of_random_walk_increments_is_half_for_both_methods():
    x = iid(4000, 11)
    assert hurst_exponent(x) == pytest.approx(0.5, abs=0.08)
    assert hurst_exponent(x, method="dfa") == pytest.approx(0.5, abs=0.08)


def test_hurst_orders_antipersistent_random_persistent():
    for method in ("rs", "dfa"):
        low = hurst_exponent(ar1(-0.6, 4000), method=method)
        mid = hurst_exponent(iid(4000, 12), method=method)
        high = hurst_exponent(ar1(0.8, 4000), method=method)
        assert low < mid - 0.05 and high > mid + 0.1, (method, low, mid, high)


def test_uncorrected_rs_is_biased_upwards_for_noise():
    x = iid(1000, 13)
    assert hurst_exponent(x, correct=False) > hurst_exponent(x) + 0.03


def test_rolling_hurst_is_causal_and_warms_up():
    x = iid(300, 14)
    out = rolling_hurst(x, 100)
    assert out[:99] == [None] * 99 and out[99] is not None
    assert out[150] == pytest.approx(hurst_exponent(x[51:151]))
    changed = rolling_hurst(x[:200] + [v * 5 for v in x[200:]], 100)
    assert changed[:200] == out[:200]
    assert rolling_hurst([None] + x[1:], 100)[99] is None  # window holds a None


@pytest.mark.parametrize(
    "call",
    [
        lambda: hurst_exponent([0.1] * 100),
        lambda: hurst_exponent(iid(100), method="wavelet"),
        lambda: hurst_exponent(iid(10)),
        lambda: hurst_exponent(iid(100), min_window=2),
        lambda: rolling_hurst(iid(100), 10),
        lambda: rolling_hurst(iid(100), 50, method="x"),
    ],
)
def test_hurst_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()


# ------------------------------------------------------------------ rolling regression


def test_rolling_regression_hand_values():
    slope, r2, t = rolling_regression([1.0, 3.0, 2.0], 3)
    assert slope[:2] == [None, None] and slope[2] == pytest.approx(0.5)
    assert r2[2] == pytest.approx(0.25)
    assert t[2] == pytest.approx(math.sqrt(0.25 / 0.75))


def test_rolling_regression_perfect_line_flat_and_none_windows():
    y = [2.0 + 0.5 * i for i in range(10)]
    slope, r2, t = rolling_regression(y, 4)
    assert slope[3:] == pytest.approx([0.5] * 7) and r2[3:] == pytest.approx([1.0] * 7)
    assert t[3:] == [None] * 7  # perfect fit: t-stat undefined
    flat_slope, flat_r2, _ = rolling_regression([3.0] * 6, 3)
    assert flat_slope[2:] == [0.0] * 4 and flat_r2[2:] == [None] * 4
    s, _, _ = rolling_regression([None, 1.0, 2.0, 3.0, 4.0], 3)
    assert s[2] is None and s[3] == pytest.approx(1.0)


def test_rolling_regression_is_causal_and_signs_t_stat():
    rng = random.Random(3)
    y = [-0.3 * i + rng.gauss(0, 1) for i in range(60)]
    a = rolling_regression(y, 20)
    b = rolling_regression(y[:40] + [v + 100 for v in y[40:]], 20)
    assert a[0][:40] == b[0][:40] and a[2][:40] == b[2][:40]
    assert a[0][-1] < 0 and a[2][-1] < -3


def test_rolling_regression_rejects_small_window():
    with pytest.raises(ValueError):
        rolling_regression([1.0, 2.0, 3.0], 2)
