from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant.features import indicators as ind
from vietquant.features import ta


def approx_list(actual, expected, tol=1e-9):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        if e is None:
            assert a is None
        else:
            assert a is not None and a == pytest.approx(e, rel=tol, abs=tol)


def random_ohlcv(n=140, seed=3):
    rng = random.Random(seed)
    o, h, low, c, v = [], [], [], [], []
    price = 100.0
    for _ in range(n):
        op = price
        price *= math.exp(rng.gauss(0.0005, 0.02))
        o.append(op)
        c.append(price)
        h.append(max(op, price) * (1 + rng.random() * 0.01))
        low.append(min(op, price) * (1 - rng.random() * 0.01))
        v.append(float(rng.randint(100, 1000)))
    return o, h, low, c, v


_, H, L, C, V = random_ohlcv()

# name -> callable(h, l, c, v) -> output(s); every one must be causal
CASES = {
    "roc": lambda h, low, c, v: ta.roc(c, 7),
    "rocp": lambda h, low, c, v: ta.rocp(c, 7),
    "williams_r": lambda h, low, c, v: ta.williams_r(h, low, c, 10),
    "cci": lambda h, low, c, v: ta.cci(h, low, c, 14),
    "aroon": lambda h, low, c, v: ta.aroon(h, low, 14),
    "aroon_osc": lambda h, low, c, v: ta.aroon_osc(h, low, 14),
    "stoch_rsi": lambda h, low, c, v: ta.stoch_rsi(c, 10, 10, 3),
    "ultimate": lambda h, low, c, v: ta.ultimate_oscillator(h, low, c),
    "trix": lambda h, low, c, v: ta.trix(c, 5),
    "kst": lambda h, low, c, v: ta.kst(c),
    "coppock": lambda h, low, c, v: ta.coppock(c),
    "fisher": lambda h, low, c, v: ta.fisher(h, low, 9),
    "dpo": lambda h, low, c, v: ta.dpo(c, 12),
    "dema": lambda h, low, c, v: ta.dema(c, 8),
    "tema": lambda h, low, c, v: ta.tema(c, 6),
    "t3": lambda h, low, c, v: ta.t3(c, 4),
    "kama": lambda h, low, c, v: ta.kama(c),
    "hma": lambda h, low, c, v: ta.hma(c, 9),
    "zlema": lambda h, low, c, v: ta.zlema(c, 9),
    "vwma": lambda h, low, c, v: ta.vwma(c, v, 9),
    "alma": lambda h, low, c, v: ta.alma(c),
    "linreg": lambda h, low, c, v: (
        ta.linreg(c, 10),
        ta.linreg_slope(c, 10),
        ta.linreg_intercept(c, 10),
        ta.linreg_angle(c, 10),
    ),
    "seb": lambda h, low, c, v: ta.standard_error_bands(c, 10),
    "ad": lambda h, low, c, v: ta.ad_line(h, low, c, v),
    "chaikin": lambda h, low, c, v: ta.chaikin_osc(h, low, c, v),
    "cmf": lambda h, low, c, v: ta.cmf(h, low, c, v, 10),
    "mfi": lambda h, low, c, v: ta.mfi(h, low, c, v, 10),
    "pvt": lambda h, low, c, v: ta.pvt(c, v),
    "force": lambda h, low, c, v: ta.force_index(c, v, 5),
    "eom": lambda h, low, c, v: ta.ease_of_movement(h, low, v, 8),
    "vortex": lambda h, low, c, v: ta.vortex(h, low, c, 10),
    "mass": lambda h, low, c, v: ta.mass_index(h, low),
    "donchian": lambda h, low, c, v: ta.donchian(h, low, 10),
    "keltner": lambda h, low, c, v: ta.keltner(h, low, c, 10, 5),
    "choppiness": lambda h, low, c, v: ta.choppiness(h, low, c, 10),
    "elder": lambda h, low, c, v: ta.elder_ray(h, low, c, 8),
    "supertrend": lambda h, low, c, v: ta.supertrend(h, low, c, 7),
    "psar": lambda h, low, c, v: ta.psar(h, low),
    "ichimoku": lambda h, low, c, v: ta.ichimoku(h, low, c, 5, 9, 18, 9),
    "pivot_classic": lambda h, low, c, v: ta.pivot_points(h, low, c),
    "pivot_fib": lambda h, low, c, v: ta.pivot_points(h, low, c, "fibonacci"),
    "pivot_cam": lambda h, low, c, v: ta.pivot_points(h, low, c, "camarilla"),
    "ht_dcperiod": lambda h, low, c, v: ta.ht_dcperiod(c),
    "ht_trendline": lambda h, low, c, v: ta.ht_trendline(c),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_indicator_is_causal_and_aligned(name):
    fn = CASES[name]
    full = fn(H, L, C, V)
    cut = 97
    part = fn(H[:cut], L[:cut], C[:cut], V[:cut])
    full = full if isinstance(full, tuple) else (full,)
    part = part if isinstance(part, tuple) else (part,)
    assert len(full) == len(part)
    for f, p in zip(full, part, strict=True):
        assert len(f) == len(C) and len(p) == cut
        assert f[:cut] == p  # truncating the future leaves the past identical
        assert any(x is not None for x in f)


# ------------------------------------------------------------------ momentum


def test_roc_and_rocp_closed_form():
    close = [100.0 * 1.1**i for i in range(8)]
    assert ta.roc(close, 2)[:2] == [None, None]
    assert ta.roc(close, 2)[2] == pytest.approx(21.0)
    assert ta.rocp(close, 3)[5] == pytest.approx(1.1**3 - 1.0)


def test_williams_r_hand_values_and_flat_range():
    high, low, close = [10, 12, 11], [8, 9, 7], [9, 11, 8]
    # window 3: HH=12, LL=7 -> -100 * (12 - 8) / 5
    assert ta.williams_r(high, low, close, 3)[2] == pytest.approx(-80.0)
    assert ta.williams_r([5, 5], [5, 5], [5, 5], 2) == [None, None]


def test_cci_hand_value():
    tp = [1.0, 2.0, 3.0]  # mean 2, mean deviation 2/3 -> (3 - 2) / (0.015 * 2/3) = 100
    assert ta.cci(tp, tp, tp, 3)[2] == pytest.approx(100.0)
    assert ta.cci([4, 4, 4], [4, 4, 4], [4, 4, 4], 3)[2] is None


def test_aroon_extremes_and_ties():
    up, down = ta.aroon([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], 4)
    assert up[4] == 100.0 and down[4] == 0.0
    # high 5 occurred 3 bars ago in the 5-bar look-back: up = 100 * (4 - 3) / 4
    up, down = ta.aroon([1, 5, 4, 3, 2], [9, 9, 9, 9, 0], 4)
    assert up[4] == 25.0 and down[4] == 100.0
    # ties pick the most recent extreme
    up, _ = ta.aroon([3, 3, 3], [0, 0, 0], 2)
    assert up[2] == 100.0
    assert ta.aroon_osc([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], 4)[4] == 100.0


def test_stoch_rsi_matches_manual_rescaling_of_rsi():
    r = ind.rsi(C, 8)
    k, d = ta.stoch_rsi(C, 8, 6, 3)
    for i in range(len(C)):
        chunk = r[i - 5 : i + 1] if i >= 5 else [None]
        if None in chunk or max(chunk) == min(chunk):
            assert k[i] is None
        else:
            assert k[i] == pytest.approx(100 * (r[i] - min(chunk)) / (max(chunk) - min(chunk)))
    assert d[20] == pytest.approx(sum(k[18:21]) / 3)
    assert all(v is None or 0.0 <= v <= 100.0 for v in k)


def test_ultimate_oscillator_saturates_in_a_clean_trend():
    close = [float(i) for i in range(40)]
    values = ta.ultimate_oscillator(close, close, close)
    assert values[27] is None and values[28] == pytest.approx(100.0)
    with pytest.raises(ValueError):
        ta.ultimate_oscillator(close, close, close, 14, 7, 28)


def test_trix_converges_to_the_growth_rate():
    g = 0.01
    close = [100.0 * (1 + g) ** i for i in range(400)]
    assert ta.trix(close, 5)[-1] == pytest.approx(100 * g, rel=1e-6)


def test_kst_closed_form_on_geometric_growth():
    g = 0.01
    close = [100.0 * (1 + g) ** i for i in range(120)]
    line, signal = ta.kst(close)
    expected = sum(
        k * 100 * ((1 + g) ** r - 1) for k, r in zip((1, 2, 3, 4), (10, 15, 20, 30), strict=True)
    )
    assert line[-1] == pytest.approx(expected)
    assert signal[-1] == pytest.approx(expected)
    assert line[40] is None  # needs roc4 (30) + sma4 (15) - 1 = 44 bars


def test_coppock_hand_value():
    close = [100.0 * 1.02**i for i in range(40)]
    expected = 100 * (1.02**14 - 1) + 100 * (1.02**11 - 1)
    assert ta.coppock(close)[-1] == pytest.approx(expected)


def test_fisher_first_value_and_flat_series():
    mid = [1.0, 2.0]
    f, trig = ta.fisher(mid, mid, 2)
    v = 0.66 * 0.5
    assert f[1] == pytest.approx(0.5 * math.log((1 + v) / (1 - v)))
    assert trig[1] is None
    flat = [5.0] * 6
    assert ta.fisher(flat, flat, 3)[0][2:] == [0.0] * 4
    f, trig = ta.fisher(H, L, 9)
    assert trig[12] == f[11]


def test_dpo_is_the_causal_shifted_difference():
    close = [float(i) for i in range(60)]
    # SMA_20[i] = i - 9.5; close[i - 11] = i - 11
    assert ta.dpo(close, 20)[-1] == pytest.approx(-1.5)
    sma = ind.sma(C, 12)
    assert ta.dpo(C, 12)[30] == pytest.approx(C[30 - 7] - sma[30])
    # windows 1 and 2 shift by 1 and 2 bars: undefined before that, not the last bar wrapped round
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert ta.dpo(x, 1) == [None, -1.0, -1.0, -1.0, -1.0]  # x[i-1] - x[i]
    assert ta.dpo(x, 2) == [None, None, -1.5, -1.5, -1.5]  # x[i-2] - (x[i-1] + x[i]) / 2


# ------------------------------------------------------------------ moving averages


def test_dema_tema_reproduce_linear_trends_and_constants():
    line = [3.0 + 2.0 * i for i in range(300)]
    assert ta.dema(line, 5)[-1] == pytest.approx(line[-1])
    assert ta.tema(line, 5)[-1] == pytest.approx(line[-1])
    assert ta.dema([7.0] * 20, 4)[-1] == 7.0
    assert next(i for i, v in enumerate(ta.dema(line, 5)) if v is not None) == 8
    assert next(i for i, v in enumerate(ta.tema(line, 5)) if v is not None) == 12


def test_t3_equals_nested_generalised_dema():
    window, v = 4, 0.7

    def gd(x):
        e1 = ind._ema(x, window)
        e2 = ind._ema(e1, window)
        return [None if b is None else (1 + v) * a - v * b for a, b in zip(e1, e2, strict=True)]

    expected = gd(gd(gd(C)))
    # the SMA seeds differ between the two constructions; the transient dies out geometrically
    approx_list(ta.t3(C, window, v)[100:], expected[100:], 1e-9)
    assert ta.t3([5.0] * 60, 4)[-1] == pytest.approx(5.0)
    with pytest.raises(ValueError):
        ta.t3(C, 4, 1.5)


def test_kama_hand_example_and_flat_series():
    out = ta.kama([1.0, 2.0, 3.0, 4.0], 2)
    # seed = close[1] = 2; ER = 1 so sc = (2/3)^2
    assert out[:2] == [None, None]
    assert out[2] == pytest.approx(2.0 + (2 / 3) ** 2 * 1.0)
    assert ta.kama([4.0] * 10, 3)[-1] == 4.0
    with pytest.raises(ValueError):
        ta.kama(C, 10, 30, 2)


def test_hma_matches_explicit_weights():
    close = [1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0]

    # window 4: WMA(2) and WMA(4), then WMA(2) of 2*WMA(2) - WMA(4)
    def w2(i):
        return (close[i - 1] + 2 * close[i]) / 3

    def w4(i):
        return (close[i - 3] + 2 * close[i - 2] + 3 * close[i - 1] + 4 * close[i]) / 10

    raw = {i: 2 * w2(i) - w4(i) for i in range(3, 7)}
    out = ta.hma(close, 4)
    assert out[3] is None and out[4] == pytest.approx((raw[3] + 2 * raw[4]) / 3)
    assert out[6] == pytest.approx((raw[5] + 2 * raw[6]) / 3)


def test_zlema_hand_value():
    close = [1.0, 2.0, 4.0, 8.0, 16.0]
    out = ta.zlema(close, 3)  # lag 1: adjusted = 2c[i] - c[i-1] -> [-, 3, 6, 12, 24]
    assert out[:3] == [None, None, None]
    assert out[3] == pytest.approx((3 + 6 + 12) / 3)
    assert out[4] == pytest.approx(0.5 * 24 + 0.5 * 7.0)


def test_vwma_and_alma():
    assert ta.vwma([10.0, 20.0], [1.0, 3.0], 2)[1] == pytest.approx(17.5)
    w, off, sig = 5, 0.85, 6.0
    m, s = off * (w - 1), w / sig
    weights = [math.exp(-((k - m) ** 2) / (2 * s * s)) for k in range(w)]
    expected = sum(wk * x for wk, x in zip(weights, C[10:15], strict=True)) / sum(weights)
    assert ta.alma(C, w, off, sig)[14] == pytest.approx(expected)
    # symmetric weights (offset 0.5) return the centre of a straight line
    line = [float(i) for i in range(20)]
    assert ta.alma(line, 9, 0.5)[15] == pytest.approx(11.0)
    assert ta.alma([3.0] * 12, 5)[-1] == pytest.approx(3.0)


def test_linear_regression_family_against_stdlib_ols():
    window = 10
    slope = ta.linreg_slope(C, window)
    intercept = ta.linreg_intercept(C, window)
    end = ta.linreg(C, window)
    angle = ta.linreg_angle(C, window)
    for i in (9, 40, 120):
        fit = statistics.linear_regression(list(range(window)), C[i - window + 1 : i + 1])
        assert slope[i] == pytest.approx(fit.slope, rel=1e-9)
        assert intercept[i] == pytest.approx(fit.intercept, rel=1e-9)
        assert end[i] == pytest.approx(fit.intercept + fit.slope * (window - 1), rel=1e-9)
        assert angle[i] == pytest.approx(math.degrees(math.atan(fit.slope)))
    assert slope[8] is None


def test_standard_error_bands_collapse_on_a_line_and_match_sse():
    line = [10.0 + 0.5 * i for i in range(40)]
    _, up, lo = ta.standard_error_bands(line, 8, 2.0, 1)
    assert up[-1] == pytest.approx(line[-1]) and lo[-1] == pytest.approx(line[-1])
    window = 10
    _, upper, lower = ta.standard_error_bands(C, window, 2.0, 1)
    i = 60
    chunk = C[i - window + 1 : i + 1]
    fit = statistics.linear_regression(list(range(window)), chunk)
    sse = sum((y - (fit.intercept + fit.slope * k)) ** 2 for k, y in enumerate(chunk))
    se = math.sqrt(sse / (window - 2))
    centre = fit.intercept + fit.slope * (window - 1)
    assert upper[i] == pytest.approx(centre + 2 * se)
    assert lower[i] == pytest.approx(centre - 2 * se)


# ------------------------------------------------------------------ volume


def test_ad_line_and_cmf_hand_values():
    high, low, close, vol = [10, 10, 10], [0, 0, 5], [10, 0, 7.5], [100, 50, 20]
    assert ta.ad_line(high, low, close, vol) == [100.0, 50.0, 50.0]  # CLV 1, -1, 0
    assert ta.cmf([10, 10], [0, 0], [10, 0], [100, 50], 2)[1] == pytest.approx(50 / 150)
    assert ta.cmf([10, 10], [0, 0], [10, 10], [0, 0], 2)[1] is None
    # CLV is 0 on flat bars
    assert ta.ad_line([5], [5], [5], [10]) == [0.0]


def test_chaikin_oscillator_is_ema_difference_of_ad():
    ad = ta.ad_line(H, L, C, V)
    ef, es = ad[0], ad[0]
    expected = [None] * len(ad)
    for i in range(1, len(ad)):
        ef = ef * (1 - 2 / 4) + ad[i] * (2 / 4)
        es = es * (1 - 2 / 11) + ad[i] * (2 / 11)
        if i >= 9:
            expected[i] = ef - es
    approx_list(ta.chaikin_osc(H, L, C, V), expected)
    with pytest.raises(ValueError):
        ta.chaikin_osc(H, L, C, V, 10, 3)


def test_mfi_hand_values():
    # TP = [10, 11, 10.5, 12]; flows on up-bars: 11*2 and 12*4; down: 10.5*3
    tp = [10.0, 11.0, 10.5, 12.0]
    vol = [5.0, 2.0, 3.0, 4.0]
    out = ta.mfi(tp, tp, tp, vol, 3)
    pos, neg = 22.0 + 48.0, 31.5
    assert out[:3] == [None] * 3
    assert out[3] == pytest.approx(100 * pos / (pos + neg))
    assert ta.mfi([5] * 4, [5] * 4, [5] * 4, [1] * 4, 2)[3] == 0.0


def test_pvt_and_force_index():
    close, vol = [10.0, 11.0, 9.9], [5.0, 100.0, 200.0]
    assert ta.pvt(close, vol) == [
        0.0,
        pytest.approx(10.0),
        pytest.approx(10.0 + 200 * (9.9 / 11 - 1)),
    ]
    raw = ta.force_index(close, vol, 1)
    assert raw[0] is None and raw[1] == pytest.approx(100.0) and raw[2] == pytest.approx(-220.0)
    assert ta.force_index(C, V, 4)[10] is not None


def test_ease_of_movement_hand_value():
    high, low, vol = [10.0, 12.0], [8.0, 10.0], [1e8, 1e8]
    # midpoints 9 -> 11 (move 2); box = 1 / 2 = 0.5; emv = 4
    assert ta.ease_of_movement(high, low, vol, 1)[1] == pytest.approx(4.0)
    assert ta.ease_of_movement(high, low, [1e8, 0.0], 1)[1] is None


# ------------------------------------------------------------------ trend / range


def test_vortex_hand_values():
    high, low, close = [10.0, 12.0, 13.0], [8.0, 9.0, 11.0], [9.0, 11.0, 12.0]
    plus, minus = ta.vortex(high, low, close, 2)
    # bar1: VM+=|12-8|=4 VM-=|9-10|=1 TR=3 ; bar2: VM+=|13-9|=4 VM-=|11-12|=1 TR=max(2,2,0)=2
    assert plus[2] == pytest.approx(8 / 5) and minus[2] == pytest.approx(2 / 5)
    assert plus[1] is None


def test_mass_index_constant_ratio():
    high, low = [11.0] * 60, [10.0] * 60
    out = ta.mass_index(high, low)
    assert out[39] is None and out[40] == pytest.approx(25.0)


def test_donchian_and_keltner():
    up, mid, lo = ta.donchian([1, 5, 3, 2], [0, 2, 1, 1], 3)
    assert up[2:] == [5, 5] and lo[2:] == [0, 1] and mid[2] == 2.5
    m, u, d = ta.keltner(H, L, C, 10, 5, 1.5)
    a = ind.atr(H, L, C, 5)
    e = ind.ema(C, 10)
    assert u[30] == pytest.approx(e[30] + 1.5 * a[30])
    assert d[30] == pytest.approx(e[30] - 1.5 * a[30])
    assert m[8] is None and m[9] == e[9]


def test_choppiness_bounds():
    n = 30
    low = [float(i) for i in range(n)]
    trend = ta.choppiness([x + 1 for x in low], low, [x + 1 for x in low], 10)
    assert trend[-1] == pytest.approx(0.0, abs=1e-9)
    choppy = ta.choppiness([1.0] * n, [0.0] * n, [0.5] * n, 10)
    assert choppy[-1] == pytest.approx(100.0)


def test_elder_ray_definition():
    e = ind.ema(C, 8)
    bull, bear = ta.elder_ray(H, L, C, 8)
    assert bull[20] == pytest.approx(H[20] - e[20]) and bear[20] == pytest.approx(L[20] - e[20])
    assert bull[6] is None


def test_supertrend_follows_clear_trends():
    up = [100.0 + i for i in range(40)]
    line, direction = ta.supertrend([x + 0.5 for x in up], [x - 0.5 for x in up], up, 5, 2.0)
    assert direction[3] is None and set(direction[4:]) == {1.0}
    assert all(line[i] < up[i] for i in range(4, 40))
    assert all(line[i] >= line[i - 1] for i in range(5, 40))
    down = [200.0 - i for i in range(40)]
    line, direction = ta.supertrend([x + 0.5 for x in down], [x - 0.5 for x in down], down, 5, 2.0)
    assert direction[-1] == -1.0 and line[-1] > down[-1]
    # a crash through the lower band flips the trend
    prices = up + [60.0] * 5
    _, direction = ta.supertrend(
        [x + 0.5 for x in prices], [x - 0.5 for x in prices], prices, 5, 2.0
    )
    assert direction[39] == 1.0 and direction[40] == -1.0


def test_psar_hand_derived_path():
    high = [11.0, 12.0, 13.0, 14.0, 13.5, 13.0]
    low = [10.0, 11.0, 12.0, 13.0, 9.0, 8.0]
    sar, direction = ta.psar(high, low)
    # long, SAR starts at low[0] and accelerates by 0.02, 0.04, ...
    assert sar[0] is None
    # the first step is unclamped (as in TA-Lib): 10 + 0.02 * (12 - 10), then af 0.04 on ep 13
    assert sar[1] == pytest.approx(10.0) and sar[2] == pytest.approx(10.04)
    assert sar[3] == pytest.approx(10.04 + 0.04 * (13.0 - 10.04))
    # bar 4 breaks the SAR: reverse to the extreme point 14 (clamped to the 14 high)
    assert sar[4] == pytest.approx(14.0) and direction[4] == -1.0
    assert direction[1:4] == [1.0] * 3
    with pytest.raises(ValueError):
        ta.psar(high, low, 0.3, 0.02, 0.2)


def test_psar_stays_outside_price_in_a_trend():
    rise_h = [100.0 + i + 0.5 for i in range(30)]
    rise_l = [100.0 + i - 0.5 for i in range(30)]
    sar, direction = ta.psar(rise_h, rise_l)
    assert set(direction[1:]) == {1.0}
    assert all(sar[i] <= rise_l[i] for i in range(1, 30))
    assert all(sar[i] >= sar[i - 1] for i in range(2, 30))


def test_ichimoku_values_and_displacement():
    high = [10, 12, 11, 13, 15, 14, 16, 18]
    low = [8, 9, 9, 10, 12, 12, 13, 15]
    close = [9, 11, 10, 12, 14, 13, 15, 17]
    t, k, a, b = ta.ichimoku(high, low, close, 2, 3, 4, 2)
    assert t[1] == (12 + 8) / 2 and k[2] == (12 + 8) / 2
    raw_a = [None, None] + [(t[i] + k[i]) / 2 for i in range(2, 8)]
    raw_b = [None] * 3 + [
        (max(high[i - 3 : i + 1]) + min(low[i - 3 : i + 1])) / 2 for i in range(3, 8)
    ]
    assert a == [None, None, *raw_a[:6]]
    assert b == [None, None, *raw_b[:6]]
    assert a[4] == raw_a[2]  # the cloud over bar 4 was computed at bar 2
    assert ta.ichimoku(high, low, close, 2, 3, 4, 0)[2][2] == raw_a[2]


def test_pivot_points_classic_fibonacci_camarilla():
    h, low, c = [110.0, 0.0], [90.0, 0.0], [100.0, 0.0]
    classic = ta.pivot_points(h, low, c)
    assert [col[0] for col in classic] == [None] * 7
    assert [col[1] for col in classic] == pytest.approx(
        [100.0, 110.0, 120.0, 130.0, 90.0, 80.0, 70.0]
    )
    fib = ta.pivot_points(h, low, c, "fibonacci")
    assert [col[1] for col in fib] == pytest.approx(
        [100.0, 107.64, 112.36, 120.0, 92.36, 87.64, 80.0]
    )
    cam = ta.pivot_points(h, low, c, "camarilla")
    k = 20 * 1.1
    assert [col[1] for col in cam] == pytest.approx(
        [100.0, 100 + k / 12, 100 + k / 6, 100 + k / 4, 100 - k / 12, 100 - k / 6, 100 - k / 4]
    )
    with pytest.raises(ValueError):
        ta.pivot_points(h, low, c, "woodie")


def test_pivot_points_use_only_the_finished_previous_session():
    high = [10.0, 12.0, 11.0, 20.0, 30.0]
    low = [8.0, 9.0, 7.0, 15.0, 25.0]
    close = [9.0, 10.0, 8.0, 18.0, 28.0]
    pp = ta.pivot_points(high, low, close, session=["a", "a", "a", "b", "b"])[0]
    assert pp[:3] == [None] * 3
    assert pp[3] == pp[4] == pytest.approx((12.0 + 7.0 + 8.0) / 3)  # session a H/L/last close
    with pytest.raises(ValueError):
        ta.pivot_points(high, low, close, session=["a"])


# ------------------------------------------------------------------ Hilbert transform


def test_hilbert_dominant_cycle_locks_onto_a_sine_wave():
    period = 20
    close = [100.0 + 5.0 * math.sin(2 * math.pi * i / period) for i in range(400)]
    dcp = ta.ht_dcperiod(close)
    assert dcp[31] is None and dcp[32] is not None
    assert all(18.0 <= v <= 22.0 for v in dcp[-100:])
    trend = ta.ht_trendline(close)
    assert trend[62] is None and trend[63] is not None
    assert all(abs(v - 100.0) < 1.0 for v in trend[-100:])


def test_hilbert_constant_series_is_flat():
    assert ta.ht_trendline([50.0] * 120)[-1] == pytest.approx(50.0)


# ------------------------------------------------------------------ validation


def test_inputs_are_validated():
    with pytest.raises(ValueError):
        ta.cci([1.0], [1.0, 2.0], [1.0], 2)
    with pytest.raises(ValueError):
        ta.roc([1.0, float("nan")], 1)
    with pytest.raises(ValueError):
        ta.roc(C, 0)
    with pytest.raises(ValueError):
        ta.mfi(H, L, C, [-1.0] * len(C))
    with pytest.raises(ValueError):
        ta.alma(C, 9, 1.5)
    with pytest.raises(ValueError):
        ta.supertrend(H, L, C, 7, 0.0)
    assert ta.roc([], 3) == []
