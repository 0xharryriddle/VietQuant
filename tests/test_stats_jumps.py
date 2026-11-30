"""Tests for vietquant.stats.jumps (BNS/HT ratio, Lee-Mykland, Ait-Sahalia-Jacod, ABD)."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.stats.jumps import (
    THETA_BNS,
    ABDResult,
    LeeMyklandResult,
    PowerVariationRatioResult,
    RatioJumpTestResult,
    abd_intraday_test,
    aj_power_variation_test,
    aj_variance_constant,
    bns_ratio_test,
    lee_mykland_beta_star,
    lee_mykland_constants,
    lee_mykland_test,
    lee_mykland_window,
)
from vietquant.stats.realized import bipower_variation, segment_returns

# Same literal 41-price path as tests/test_stats_realized.py (jump +0.006 at step 23);
# R highfrequency 1.0.3 values: BNSjumpTest(type="ratio") z = 1.98970265942 with BV
# uncorrected (rBPCov), RV = 6.1231054e-05, BV = 4.57528877742e-05, TPQ = 2.21923531912e-09;
# AJjumpTest(p=4, k=2) z = -0.284939884494 (R truncates returns above 4 sqrt(RV) N^-0.47 when
# estimating the variance, hence the looser tolerance).
LIT = [
    0.0, -0.000144, -0.000317, -0.000428, 0.000274, 0.000146, -0.001351, -0.001019,
    -0.001286, -0.001503, -0.001387, -0.001155, 8e-06, 0.000665, 0.000776, 3.7e-05,
    -0.000977, -0.000731, 0.00058, 0.000622, 0.000515, 0.001047, -0.000406, 0.005281,
    0.005772, 0.006645, 0.006405, 0.006781, 0.007029, 0.007812, 0.006698, 0.007267,
    0.005752, 0.003132, 0.002525, 0.00161, 0.002486, 0.00315, 0.001931, 0.002778, 0.001776,
]  # fmt: skip


def _bm_returns(rng: random.Random, n: int, sigma_day: float = 0.01) -> list[float]:
    sd = sigma_day / math.sqrt(n)
    return [rng.gauss(0.0, sd) for _ in range(n)]


# --------------------------------------------------------------------------------------
# Oracles: constants
# --------------------------------------------------------------------------------------


def test_theta_constant() -> None:
    assert THETA_BNS == pytest.approx(math.pi**2 / 4 + math.pi - 5, abs=1e-15)
    assert THETA_BNS == pytest.approx(0.6090, abs=5e-5)


def test_lee_mykland_constants_and_tables() -> None:
    # Lee & Mykland (2008): beta* = -ln(-ln(1-alpha)); alpha = 1% -> 4.6001
    assert lee_mykland_beta_star(0.01) == pytest.approx(4.6001, abs=5e-5)
    assert lee_mykland_beta_star(0.05) == pytest.approx(
        2.9702, abs=5e-5
    )  # scipy-free: -ln(-ln .95)
    # K = ceil(sqrt(252 obs/day)): daily 16; 78 five-minute bars 141; hourly (24/day) 78,
    # 30-min (48/day) 110, 15-min (96/day) 156, 5-min (288/day) 270 (paper's table)
    assert lee_mykland_window(1) == 16
    assert lee_mykland_window(78) == 141
    assert [lee_mykland_window(v) for v in (24, 48, 96, 288)] == [78, 110, 156, 270]
    # n = 300: C_n = 3.698, S_n = 0.371 (hand arithmetic); threshold C_n + beta* S_n ~ 5.405
    c_n, s_n = lee_mykland_constants(300)
    assert c_n == pytest.approx(3.698, abs=1e-3)
    assert s_n == pytest.approx(0.371, abs=1e-3)
    assert c_n + 4.6001 * s_n == pytest.approx(5.405, abs=2e-3)
    # n = 1000 independent arithmetic: sqrt(2 ln n)=3.7169, c=0.79788
    ln = math.log(1000)
    c = math.sqrt(2 / math.pi)
    assert lee_mykland_constants(1000)[0] == pytest.approx(
        math.sqrt(2 * ln) / c - (math.log(math.pi) + math.log(ln)) / (2 * c * math.sqrt(2 * ln))
    )


def test_aj_variance_constant_closed_forms() -> None:
    # p = 4: E U^8 = 105, E U^4 = 3.  k = 2: E[U^4 (U+V)^4] = 105 + 6*15 + 9 = 204 ->
    # N = (4*3*105 + 4*1*9 - 2*2*204)/9 = 480/9 ; k = 3: 321 -> N = 2016/9 = 224
    assert aj_variance_constant(4, 2) == pytest.approx(480 / 9, rel=1e-12)
    assert aj_variance_constant(4, 3) == pytest.approx(224.0, rel=1e-12)
    # scipy 1.17.1 dblquad of E[|U|^p |U + sqrt(k-1) V|^p] through the same formula
    assert aj_variance_constant(3, 2) == pytest.approx(10.5792396959, rel=1e-9)
    assert aj_variance_constant(2.5, 4) == pytest.approx(19.4012678226, rel=1e-9)
    with pytest.raises(ValueError):
        aj_variance_constant(2.0, 2)
    with pytest.raises(ValueError):
        aj_variance_constant(4, 1)


# --------------------------------------------------------------------------------------
# R highfrequency on the literal path
# --------------------------------------------------------------------------------------


def test_bns_matches_r_ingredients_and_formula() -> None:
    r = segment_returns(LIT)
    res = bns_ratio_test(r)
    assert isinstance(res, RatioJumpTestResult) and res.test == "bns_ratio"
    assert res.rv == pytest.approx(6.1231054e-05, rel=1e-12)
    assert res.bv == pytest.approx(4.57528877742e-05 * 40 / 39, rel=1e-10)  # R BV is uncorrected
    assert res.quarticity == pytest.approx(2.21923531912e-09, rel=1e-10)
    n, rv, bv, tp = 40, res.rv, res.bv, res.quarticity
    z = math.sqrt(n) * (rv - bv) / rv / math.sqrt(THETA_BNS * max(1.0, tp / bv**2))
    assert res.statistic == pytest.approx(z, rel=1e-12)
    # R's statistic differs only through the n/(n-1) factor on BV: reproduce R's number
    bv_r = 4.57528877742e-05
    z_r = math.sqrt(n) * (rv - bv_r) / rv / math.sqrt(THETA_BNS * max(1.0, tp / bv_r**2))
    assert z_r == pytest.approx(1.98970265942, rel=1e-9)
    assert res.p_value == pytest.approx(0.5 * math.erfc(res.statistic / math.sqrt(2)), rel=1e-12)


def test_aj_close_to_r_on_literal_path() -> None:
    res = aj_power_variation_test(segment_returns(LIT), p=4, k=2)
    assert res.statistic == pytest.approx(-0.284939884494, abs=0.01)  # R truncated variant
    assert res.n == 40 and res.k == 2 and res.p == 4
    assert res.null_ratio == 2.0
    assert isinstance(res, PowerVariationRatioResult)


# --------------------------------------------------------------------------------------
# Size and power
# --------------------------------------------------------------------------------------


def test_bns_size_and_normality_under_brownian_motion() -> None:
    rng = random.Random(10)
    reps, zs, rej_tp, rej_qp = 300, [], 0, 0
    for _ in range(reps):
        r = _bm_returns(rng, 300)
        res = bns_ratio_test(r, alpha=0.05)
        zs.append(res.statistic)
        rej_tp += res.reject
        rej_qp += bns_ratio_test(r, alpha=0.05, quarticity="quadpower").reject
    m = sum(zs) / reps
    sd = math.sqrt(sum((z - m) ** 2 for z in zs) / (reps - 1))
    assert abs(m) < 0.25 and 0.8 < sd < 1.15
    # nominal 5% (binomial se 1.3%): the max-adjusted test is slightly conservative
    assert 0.01 <= rej_tp / reps <= 0.09
    assert 0.01 <= rej_qp / reps <= 0.09


def test_bns_detects_injected_jump_and_cannot_locate() -> None:
    rng = random.Random(11)
    n = 390
    r = _bm_returns(rng, n)
    r[200] += 8 * 0.01 / math.sqrt(n)
    for method in ("tripower", "quadpower"):
        res = bns_ratio_test(r, alpha=0.01, quarticity=method)  # type: ignore[arg-type]
        assert res.reject and res.p_value < 0.01 and res.statistic > 2.326
        assert res.flagged == ()
        assert res.quarticity_method == method
    assert not bns_ratio_test(_bm_returns(random.Random(12), n), alpha=0.01).reject


def test_lee_mykland_size_under_brownian_motion() -> None:
    rng = random.Random(20)
    reps, rejected = 300, 0
    for _ in range(reps):
        res = lee_mykland_test(_bm_returns(rng, 1000), alpha=0.01, window=100)
        rejected += res.reject
    # nominal 1% family-wise rate: expect ~3 of 300; allow up to 4%
    assert rejected / reps <= 0.04


def test_lee_mykland_detects_and_locates_8_sigma_jump() -> None:
    rng = random.Random(21)
    n = 1000
    r = _bm_returns(rng, n)
    r[500] += 8 * 0.01 / math.sqrt(n)
    res = lee_mykland_test(r, alpha=0.01, window=60)
    assert isinstance(res, LeeMyklandResult)
    assert res.flagged == (500,) and res.reject
    assert res.p_value < 0.01 and res.statistic > res.threshold == pytest.approx(4.6001, abs=5e-5)
    assert res.statistics[500] is not None and abs(res.statistics[500]) > 6.0
    assert all(v is None for v in res.statistics[:59]) and res.statistics[59] is not None
    # L has std 1/c = 1.2533 under H0 (bipower scale), checked on the untouched returns
    ls = [v for i, v in enumerate(res.statistics) if v is not None and i != 500]
    sd = math.sqrt(sum(v * v for v in ls) / len(ls))
    assert sd == pytest.approx(1 / math.sqrt(2 / math.pi), rel=0.1)
    # jump sign is preserved in L
    r2 = list(r)
    r2[500] = -r2[500]
    assert lee_mykland_test(r2, alpha=0.01, window=60).statistics[500] < -6.0


def test_lee_mykland_default_window_and_causality() -> None:
    rng = random.Random(22)
    r = _bm_returns(rng, 400)
    res = lee_mykland_test(r, window=30)
    assert res.window == 30
    # the scale uses only returns before i: changing r[i+1:] cannot alter L(i)
    r2 = r[:250] + [5.0 * v for v in r[250:]]
    res2 = lee_mykland_test(r2, window=30)
    assert res.statistics[:250] == res2.statistics[:250]
    assert res2.statistics[250] == pytest.approx(5.0 * res.statistics[250], rel=1e-12)
    # default window = ceil(sqrt(252 n))
    big = lee_mykland_test(_bm_returns(rng, 2000), alpha=0.01)
    assert big.window == lee_mykland_window(2000) == 710


def test_lee_mykland_respects_segments() -> None:
    rng = random.Random(23)
    calm = _bm_returns(rng, 400, 0.01)
    wild = [10.0 * v for v in _bm_returns(rng, 400, 0.01)]  # 10x volatility regime (e.g. PM)
    flat = lee_mykland_test(calm + wild, alpha=0.01, window=40)
    assert flat.reject and min(flat.flagged) >= 400  # regime switch looks like jumps
    seg = lee_mykland_test([calm, wild], alpha=0.01, window=40)
    assert not seg.reject  # windows restart: nothing is tested across the gap
    assert seg.statistics[400:439] == (None,) * 39 and seg.statistics[439] is not None
    # flagged indices refer to the concatenated series
    wild2 = list(wild)
    wild2[100] += 0.3
    res = lee_mykland_test([calm, wild2], alpha=0.01, window=40)
    assert res.flagged == (500,)


def test_lee_mykland_zero_volatility_window() -> None:
    # flat tape then a tick: sigma_hat = 0 -> infinite statistic, flagged; zero return -> 0
    r = [0.0] * 50 + [0.001] + [0.0] * 5
    res = lee_mykland_test(r, window=20)
    assert res.flagged == (50,) and math.isinf(res.statistic) and res.p_value == 0.0
    assert res.statistics[51] is not None and res.statistics[51] != math.inf


def test_aj_null_distribution_and_ratio() -> None:
    rng = random.Random(30)
    reps, zs, ratios, rej = 300, [], [], 0
    for _ in range(reps):
        res = aj_power_variation_test(_bm_returns(rng, 400), alpha=0.05)
        zs.append(res.statistic)
        ratios.append(res.ratio)
        rej += res.reject
    m = sum(zs) / reps
    sd = math.sqrt(sum((z - m) ** 2 for z in zs) / (reps - 1))
    assert abs(m) < 0.2 and 0.85 < sd < 1.2  # standard normal under no jumps
    assert sum(ratios) / reps == pytest.approx(2.0, abs=0.05)  # k^{p/2-1}
    assert rej / reps <= 0.09


def test_aj_detects_jump_dominated_path() -> None:
    # pure pulse train (finite-activity jumps only): S = 1 < 2, reject.  (With a single large
    # jump on top of diffusion the variance estimate B(2p) is dominated by the jump and the
    # test has little power; see the docstring.)
    r = [0.0] * 400
    for i in range(5, 400, 13):
        r[i] = 0.01
    res = aj_power_variation_test(r, alpha=0.05)
    assert res.ratio == pytest.approx(1.0) and res.reject and res.p_value < 0.05
    # p = 3, k = 3 reference ratio k^{p/2-1} = sqrt(3)
    res3 = aj_power_variation_test(_bm_returns(random.Random(31), 600), p=3.0, k=3)
    assert res3.null_ratio == pytest.approx(math.sqrt(3.0))
    assert res3.ratio == pytest.approx(math.sqrt(3.0), rel=0.25)


def test_aj_does_not_cross_segments() -> None:
    rng = random.Random(32)
    a = _bm_returns(rng, 200)
    b = _bm_returns(rng, 201)  # odd length: its trailing return is dropped, not paired with next
    res = aj_power_variation_test([a, b], k=2)
    assert res.n == 200 + 200


def test_abd_size_threshold_and_location() -> None:
    # Sidak threshold n = 390, alpha 5%: beta = 1 - 0.95^{1/390}; scipy 1.17.1
    # norm.isf(beta/2) = 3.8236086129735
    rng = random.Random(40)
    n = 390
    r = _bm_returns(rng, n)
    res = abd_intraday_test(r, alpha=0.05)
    assert isinstance(res, ABDResult)
    assert res.threshold == pytest.approx(3.8236086129735, abs=1e-6)
    assert len(res.z_scores) == n
    # size over BM
    rej = sum(abd_intraday_test(_bm_returns(rng, n), alpha=0.05).reject for _ in range(300))
    assert rej / 300 <= 0.10
    # detect and locate
    r[123] += 8 * 0.01 / math.sqrt(n)
    res = abd_intraday_test(r, alpha=0.05)
    assert res.flagged == (123,) and res.reject and res.p_value < 1e-6
    assert res.statistic == pytest.approx(abs(res.z_scores[123]))
    assert bipower_variation(r) > 0


def test_abd_periodicity_adjustment() -> None:
    rng = random.Random(41)
    n = 300
    f = [1.0 + 2.0 * (1 if i < 30 or i >= 270 else 0) for i in range(n)]  # U-shape: 3x at ends
    r = [rng.gauss(0, 0.01 / math.sqrt(n)) * fi for fi in f]
    plain = abd_intraday_test(r, alpha=0.05)
    adj = abd_intraday_test(r, alpha=0.05, periodicity=f)
    assert plain.reject  # seasonality looks like jumps at the open/close
    assert not adj.reject
    # scaling invariance of the periodicity vector (normalised to unit mean square)
    adj2 = abd_intraday_test(r, alpha=0.05, periodicity=[7.0 * v for v in f])
    assert adj2.z_scores == pytest.approx(adj.z_scores)


# --------------------------------------------------------------------------------------
# Rejected inputs
# --------------------------------------------------------------------------------------


def test_rejected_inputs() -> None:
    r = _bm_returns(random.Random(1), 200)
    for fn in (bns_ratio_test, lee_mykland_test, aj_power_variation_test, abd_intraday_test):
        with pytest.raises(ValueError):
            fn(r, alpha=0.0)  # type: ignore[operator]
        with pytest.raises(ValueError):
            fn(r, alpha=1.0)  # type: ignore[operator]
        with pytest.raises(ValueError):
            fn([], alpha=0.05)  # type: ignore[operator]
        with pytest.raises(ValueError):
            fn([0.1, float("inf")] * 50, alpha=0.05)  # type: ignore[operator]
    with pytest.raises(ValueError):
        bns_ratio_test(r, quarticity="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bns_ratio_test([0.0] * 20)  # zero variance
    with pytest.raises(ValueError):
        bns_ratio_test([0.1, 0.2])  # too short for tripower
    with pytest.raises(ValueError):
        lee_mykland_test(r, window=2)
    with pytest.raises(ValueError):
        lee_mykland_test(r, window=500)  # nothing testable
    with pytest.raises(ValueError):
        lee_mykland_constants(2)
    with pytest.raises(ValueError):
        lee_mykland_window(0)
    with pytest.raises(ValueError):
        lee_mykland_beta_star(1.5)
    with pytest.raises(ValueError):
        aj_power_variation_test(r, p=2.0)
    with pytest.raises(ValueError):
        aj_power_variation_test([0.0] * 50)
    with pytest.raises(ValueError):
        abd_intraday_test(r, periodicity=[1.0] * 10)
    with pytest.raises(ValueError):
        abd_intraday_test(r, periodicity=[0.0] * 200)
    with pytest.raises(ValueError):
        abd_intraday_test([0.0] * 20)


def test_lee_mykland_obs_per_day_window() -> None:
    rng = random.Random(50)
    # one year of 24h 5-minute returns as one series: window from obs_per_day, not from n
    year = _bm_returns(rng, 252 * 288)
    res = lee_mykland_test(year, alpha=0.01, obs_per_day=288)
    assert res.window == lee_mykland_window(288) == 270
    # 20 HOSE days of 225 one-minute returns (lunch bridged, overnight excluded by the caller)
    days = _bm_returns(rng, 20 * 225)
    res = lee_mykland_test(days, alpha=0.01, obs_per_day=225)
    assert res.window == lee_mykland_window(225) == 239
    # split at lunch the window (239) exceeds every session: clear error, not a silent change
    split = []
    for d in range(20):
        split += [days[d * 225 : d * 225 + 135], days[d * 225 + 135 : (d + 1) * 225]]
    with pytest.raises(ValueError, match="window 239"):
        lee_mykland_test(split, alpha=0.01, obs_per_day=225)
    res = lee_mykland_test(split, alpha=0.01, window=60)
    assert res.window == 60
    # default for segmented data = mean segment length, not the 4 500-return total
    res = lee_mykland_test(split, alpha=0.01, window=None, obs_per_day=40)
    assert res.window == lee_mykland_window(40) == 101
    with pytest.raises(ValueError, match="window"):
        lee_mykland_test(split, alpha=0.01)  # mean segment 112.5 -> K = 169 > 134
    with pytest.raises(ValueError):
        lee_mykland_test(year, window=100, obs_per_day=288)


def test_abd_standardises_before_bipower() -> None:
    rng = random.Random(51)
    n = 200
    f = [1.0 + (i % 7) for i in range(n)]
    r = [rng.gauss(0, 0.01 / math.sqrt(n)) * fi for fi in f]
    res = abd_intraday_test(r, periodicity=f)
    norm = math.sqrt(sum(v * v for v in f) / n)
    std = [a / (b / norm) for a, b in zip(r, f, strict=True)]
    sd = math.sqrt(bipower_variation(std) / n)
    assert res.z_scores == pytest.approx([v / sd for v in std], rel=1e-12)
