"""Parity with TA-Lib on random samples; skipped when ``talib`` is not importable.

Verified against TA-Lib 0.8.3 (C library 0.6.x).  Every indicator and every candlestick pattern
that has a TA-Lib equivalent is compared; run with
``uv run --no-sync --with "TA-Lib>=0.6" pytest tests/test_indicators_talib.py``.
"""

from __future__ import annotations

import math
import random

import pytest

from vietquant.features import patterns, ta

talib = pytest.importorskip("talib")
np = pytest.importorskip("numpy")


def sample(n=300, seed=13):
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
        v.append(float(rng.randint(100, 1000)))
    return (np.array(x) for x in (o, h, low, c, v))


_, H, L, C, V = sample()
lh, ll, lc, lv = (list(x) for x in (H, L, C, V))


def close_enough(mine, ref, tol=1e-9, minimum=50, early_ok=False):
    """Equal wherever both are defined; ``mine`` may start later than TA-Lib, never earlier."""
    ref = list(ref)
    assert len(mine) == len(ref)
    checked = 0
    for i, expected in enumerate(ref):
        if math.isnan(expected):
            assert early_ok or mine[i] is None, f"defined before TA-Lib at {i}"
            continue
        if mine[i] is None:
            continue
        assert mine[i] == pytest.approx(expected, rel=tol, abs=tol), i
        checked += 1
    assert checked >= minimum


def test_oscillators_match_talib():
    close_enough(ta.roc(lc, 10), talib.ROC(C, 10))
    close_enough(ta.rocp(lc, 10), talib.ROCP(C, 10))
    close_enough(ta.williams_r(lh, ll, lc, 14), talib.WILLR(H, L, C, 14))
    close_enough(ta.cci(lh, ll, lc, 20), talib.CCI(H, L, C, 20))
    up, down = ta.aroon(lh, ll, 25)
    ref_down, ref_up = talib.AROON(H, L, 25)
    close_enough(up, ref_up)
    close_enough(down, ref_down)
    close_enough(ta.aroon_osc(lh, ll, 25), talib.AROONOSC(H, L, 25))
    close_enough(ta.mfi(lh, ll, lc, lv, 14), talib.MFI(H, L, C, V, 14))
    close_enough(ta.ultimate_oscillator(lh, ll, lc), talib.ULTOSC(H, L, C, 7, 14, 28))
    close_enough(ta.trix(lc, 15), talib.TRIX(C, 15))
    k, _ = ta.stoch_rsi(lc, 14, 14, 3)
    # TA-Lib withholds fast %K until fast %D exists (two bars later); the values agree
    close_enough(k, talib.STOCHRSI(C, 14, 14, 3, 0)[0], early_ok=True)


def test_moving_averages_and_regression_match_talib():
    close_enough(ta.dema(lc, 30), talib.DEMA(C, 30))
    close_enough(ta.tema(lc, 30), talib.TEMA(C, 30))
    close_enough(ta.t3(lc, 5, 0.7), talib.T3(C, 5, 0.7))
    close_enough(ta.kama(lc, 10), talib.KAMA(C, 10))
    close_enough(ta.linreg(lc, 14), talib.LINEARREG(C, 14))
    close_enough(ta.linreg_slope(lc, 14), talib.LINEARREG_SLOPE(C, 14))
    close_enough(ta.linreg_intercept(lc, 14), talib.LINEARREG_INTERCEPT(C, 14))
    close_enough(ta.linreg_angle(lc, 14), talib.LINEARREG_ANGLE(C, 14))
    upper, _, lower = ta.donchian(lh, ll, 20)
    close_enough(upper, talib.MAX(H, 20))
    close_enough(lower, talib.MIN(L, 20))


def test_volume_and_trend_match_talib():
    close_enough(ta.ad_line(lh, ll, lc, lv), talib.AD(H, L, C, V))
    close_enough(ta.chaikin_osc(lh, ll, lc, lv, 3, 10), talib.ADOSC(H, L, C, V, 3, 10))
    sar, _ = ta.psar(lh, ll)
    close_enough(sar, talib.SAR(H, L, 0.02, 0.2))


def test_hilbert_transform_matches_talib():
    rng = random.Random(2)
    trend = [100 + 8 * math.sin(i / 3.0) + rng.gauss(0, 0.5) + i * 0.05 for i in range(400)]
    for series in (lc, trend):
        arr = np.array(series)
        close_enough(ta.ht_dcperiod(series), talib.HT_DCPERIOD(arr), tol=1e-9)
        close_enough(ta.ht_trendline(series), talib.HT_TRENDLINE(arr), tol=1e-9)


# TA-Lib function for each of our patterns
CDL = {
    "doji": "CDLDOJI",
    "dragonfly_doji": "CDLDRAGONFLYDOJI",
    "gravestone_doji": "CDLGRAVESTONEDOJI",
    "long_legged_doji": "CDLLONGLEGGEDDOJI",
    "rickshaw_man": "CDLRICKSHAWMAN",
    "takuri": "CDLTAKURI",
    "marubozu": "CDLMARUBOZU",
    "closing_marubozu": "CDLCLOSINGMARUBOZU",
    "belt_hold": "CDLBELTHOLD",
    "spinning_top": "CDLSPINNINGTOP",
    "high_wave": "CDLHIGHWAVE",
    "long_line": "CDLLONGLINE",
    "short_line": "CDLSHORTLINE",
    "hammer": "CDLHAMMER",
    "hanging_man": "CDLHANGINGMAN",
    "inverted_hammer": "CDLINVERTEDHAMMER",
    "shooting_star": "CDLSHOOTINGSTAR",
    "engulfing": "CDLENGULFING",
    "harami": "CDLHARAMI",
    "harami_cross": "CDLHARAMICROSS",
    "piercing": "CDLPIERCING",
    "dark_cloud_cover": "CDLDARKCLOUDCOVER",
    "doji_star": "CDLDOJISTAR",
    "kicking": "CDLKICKING",
    "kicking_by_length": "CDLKICKINGBYLENGTH",
    "matching_low": "CDLMATCHINGLOW",
    "homing_pigeon": "CDLHOMINGPIGEON",
    "morning_star": "CDLMORNINGSTAR",
    "evening_star": "CDLEVENINGSTAR",
    "morning_doji_star": "CDLMORNINGDOJISTAR",
    "evening_doji_star": "CDLEVENINGDOJISTAR",
    "three_white_soldiers": "CDL3WHITESOLDIERS",
    "three_black_crows": "CDL3BLACKCROWS",
    "three_inside": "CDL3INSIDE",
    "three_outside": "CDL3OUTSIDE",
    "abandoned_baby": "CDLABANDONEDBABY",
    "three_line_strike": "CDL3LINESTRIKE",
    "tristar": "CDLTRISTAR",
}


def candle_sample(n=8000, seed=5):
    """Gappy candles with frequent dojis and marubozu so rare patterns occur."""
    rng = random.Random(seed)
    o, h, low, c = [], [], [], []
    p = 100.0
    for _ in range(n):
        op = p * (1 + rng.gauss(0, 0.008))
        cl = op * (1 + rng.gauss(0, 0.012))
        if rng.random() < 0.1:
            cl = op * (1 + rng.gauss(0, 0.0005))
        if rng.random() < 0.08:
            hi, lo = max(op, cl), min(op, cl)
        else:
            hi = max(op, cl) * (1 + rng.expovariate(1 / 0.004))
            lo = min(op, cl) * (1 - rng.expovariate(1 / 0.004))
        o.append(op)
        h.append(hi)
        low.append(lo)
        c.append(cl)
        p = cl
    return o, h, low, c


def test_every_pattern_has_a_talib_equivalent_and_matches_its_signs():
    assert set(CDL) == set(patterns.PATTERNS)
    o, h, low, c = candle_sample()
    arrays = [np.array(x) for x in (o, h, low, c)]
    mine = patterns.detect_all(o, h, low, c)
    fired = 0
    for name, function in CDL.items():
        reference = np.sign(getattr(talib, function)(*arrays)).astype(int)
        ours = np.array(mine[name])
        ours = np.sign(ours)
        assert (reference[40:] == ours[40:]).all(), name
        fired += int((reference != 0).sum())
    assert fired > 10000  # the sample exercises the family, not only empty signals
