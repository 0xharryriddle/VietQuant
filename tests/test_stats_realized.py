"""Tests for vietquant.stats.realized (realized variance, noise-robust estimators, HY)."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.stats.realized import (
    MU1,
    MU_4_3,
    PARZEN_C_STAR,
    Segment,
    bipower_variation,
    hayashi_yoshida,
    hayashi_yoshida_correlation,
    med_rq,
    med_rv,
    min_rq,
    min_rv,
    msrv,
    msrv_weights,
    noise_variance,
    optimal_msrv_scales,
    optimal_tsrv_scale,
    parzen_kernel,
    preaveraging_variance,
    previous_tick_covariance,
    quad_power_quarticity,
    realized_correlation,
    realized_covariance,
    realized_kernel,
    realized_kernel_bandwidth,
    realized_quarticity,
    realized_semivariances,
    realized_variance,
    segment_returns,
    session_segments,
    signature_plot,
    tripower_quarticity,
    tsrv,
)

# --- literal log-price path (41 prices, a jump of +0.006 at step 23) -------------------------
# random.Random(42): 40 increments N(0, 0.001) rounded to 6 d.p.; R `highfrequency` 1.0.3
# reference values below were computed on exactly these prices (prices passed as exp(p)).
LIT = [
    0.0, -0.000144, -0.000317, -0.000428, 0.000274, 0.000146, -0.001351, -0.001019,
    -0.001286, -0.001503, -0.001387, -0.001155, 8e-06, 0.000665, 0.000776, 3.7e-05,
    -0.000977, -0.000731, 0.00058, 0.000622, 0.000515, 0.001047, -0.000406, 0.005281,
    0.005772, 0.006645, 0.006405, 0.006781, 0.007029, 0.007812, 0.006698, 0.007267,
    0.005752, 0.003132, 0.002525, 0.00161, 0.002486, 0.00315, 0.001931, 0.002778, 0.001776,
]  # fmt: skip


def _bm_prices(seed: int, n: int, iv: float, omega: float = 0.0, start: float = 0.0) -> list[float]:
    """Log prices of a constant-volatility BM (integrated variance ``iv`` over n returns)
    observed with i.i.d. N(0, omega^2) noise."""
    rng = random.Random(seed)
    sd = math.sqrt(iv / n)
    x = start
    out = []
    for _ in range(n + 1):
        out.append(x + (rng.gauss(0.0, omega) if omega else 0.0))
        x += rng.gauss(0.0, sd)
    return out


def _mean_se(values: list[float]) -> tuple[float, float]:
    m = sum(values) / len(values)
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return m, math.sqrt(var / len(values))


# --------------------------------------------------------------------------------------
# Oracles: constants
# --------------------------------------------------------------------------------------


def test_constants() -> None:
    assert MU1 == pytest.approx(math.sqrt(2 / math.pi), abs=1e-15)
    # mu_{4/3} = 2^{2/3} Gamma(7/6)/Gamma(1/2) = 0.8309 (Barndorff-Nielsen & Shephard 2004)
    assert MU_4_3 == pytest.approx(0.8308609250295591, abs=1e-14)  # scipy 1.17.1
    assert MU_4_3 == pytest.approx(0.8309, abs=5e-5)
    # BNHLS (2009): c* = (12^2/0.269)^{1/5} = 3.5134
    assert PARZEN_C_STAR == pytest.approx(3.5134, abs=5e-5)


def test_parzen_kernel_values() -> None:
    assert parzen_kernel(0.0) == 1.0
    assert parzen_kernel(0.5) == pytest.approx(0.25, abs=1e-15)  # 1-1.5+0.75 = 2*0.125
    assert parzen_kernel(1.0) == 0.0
    assert parzen_kernel(1.5) == 0.0
    assert parzen_kernel(-0.3) == parzen_kernel(0.3)
    # H+1 = 65 (hand arithmetic): lag 1 -> 0.9986, lag 32 -> 0.262
    assert parzen_kernel(1 / 65) == pytest.approx(0.9986, abs=5e-5)
    assert parzen_kernel(32 / 65) == pytest.approx(0.262, abs=5e-4)
    # continuity at 1/2 and non-negativity on [0, 1]
    assert parzen_kernel(0.5 - 1e-12) == pytest.approx(parzen_kernel(0.5 + 1e-12), abs=1e-9)
    assert all(parzen_kernel(i / 1000) >= 0.0 for i in range(1001))


def test_bandwidth_formula() -> None:
    # BNHLS: xi^2 = omega^2/sqrt(IQ) = 4e-4 (sigma_daily 1%, omega 2 bp), n = 23400 -> H* = 64.3
    xi2 = 4e-8 / math.sqrt(1e-8)
    assert xi2 == pytest.approx(4e-4)
    h_exact = PARZEN_C_STAR * xi2**0.4 * 23400**0.6
    assert h_exact == pytest.approx(64.3, abs=0.2)
    assert realized_kernel_bandwidth(23400, 4e-8, 1e-8) == math.ceil(h_exact) == 65
    with pytest.raises(ValueError):
        realized_kernel_bandwidth(100, 0.0, 1e-8)


def test_msrv_weights() -> None:
    # Zhang (2006): a_i = 6 i (2i - M - 1)/(M (M^2 - 1)); sum a = 1, sum a/i = 0
    for m in (2, 3, 10, 57):
        w = msrv_weights(m)
        assert sum(w) == pytest.approx(1.0, abs=1e-12)
        assert sum(a / i for i, a in enumerate(w, 1)) == pytest.approx(0.0, abs=1e-12)
    assert msrv_weights(2) == pytest.approx([-1.0, 2.0])  # TSRV with K = 2
    assert msrv_weights(3) == pytest.approx([-0.5, 0.0, 1.5])
    # M = 10 table printed by Risk Hub "Multi-Scale Realized Volatility Estimators" (3 d.p.)
    table = [-0.055, -0.085, -0.091, -0.073, -0.030, 0.036, 0.127, 0.242, 0.382, 0.545]
    assert msrv_weights(10) == pytest.approx(table, abs=6e-4)


def test_optimal_scale_oracles() -> None:
    # ZMA (2005): K* = (12 omega^4/IQ)^{1/3} n^{2/3}: sigma 1%/day, omega 2 bp, n = 23400 -> ~10
    prices = _bm_prices(1, 23400, 1e-4)
    k = optimal_tsrv_scale(prices, omega2=4e-8, iq=1e-8)
    assert k == round((12 * 1.6e-15 / 1e-8) ** (1 / 3) * 23400 ** (2 / 3)) == 10
    # MSRV rule reproduces the oracle-tuned M of the Risk Hub simulation (omega 2/4/8 bp,
    # IV = 1.587e-4, n = 23400): M = 8, 18, 38 (rule is a plug-in, accept +-3)
    iv = 0.2**2 / 252
    for om_bp, m_ref in ((2, 8), (4, 18), (8, 38)):
        m = optimal_msrv_scales(prices, omega2=(om_bp * 1e-4) ** 2, iq=iv * iv)
        assert abs(m - m_ref) <= 4


# --------------------------------------------------------------------------------------
# Oracles: R highfrequency 1.0.3 on the literal path
# --------------------------------------------------------------------------------------


def test_matches_r_highfrequency_return_based() -> None:
    r = segment_returns(LIT)
    assert len(r) == 1 and len(r[0]) == 40
    # R: rRVar, rMinRVar, rMedRVar, rTPQuar, rMedRQuar, rMinRQuar, rSVar (highfrequency 1.0.3)
    assert realized_variance(r) == pytest.approx(6.1231054e-05, rel=1e-12)
    assert min_rv(r) == pytest.approx(3.39186370474e-05, rel=1e-10)
    assert med_rv(r) == pytest.approx(3.32722820691e-05, rel=1e-10)
    assert tripower_quarticity(r) == pytest.approx(2.21923531912e-09, rel=1e-10)
    assert med_rq(r) == pytest.approx(1.12713336008e-09, rel=1e-10)
    assert min_rq(r) == pytest.approx(1.20458242017e-09, rel=1e-10)
    semi = realized_semivariances(r)
    assert semi.negative == pytest.approx(2.0289592e-05, rel=1e-12)  # rSVardownside
    assert semi.positive == pytest.approx(4.0941462e-05, rel=1e-12)  # rSVarupside
    # R's rBPCov has no n/(n-1) factor
    assert bipower_variation(r, small_sample=False) == pytest.approx(4.57528877742e-05, rel=1e-10)
    assert bipower_variation(r) == pytest.approx(4.57528877742e-05 * 40 / 39, rel=1e-10)


def test_matches_r_highfrequency_tsrv_and_kernel() -> None:
    # R rTSCov(K=3, J=1): uses n = number of prices (41) in nbar; paper convention here is
    # n = number of returns (40).  Relative difference 6e-6 comes from that and only that.
    ours = tsrv(LIT, 3, adjust="zma")
    assert ours == pytest.approx(6.18239764762e-05, rel=2e-5)
    nbar_prices = (41 - 3 + 1) / 3
    rv = sum(v * v for v in segment_returns(LIT)[0])
    sk = sum((b - a) ** 2 for a, b in zip(LIT, LIT[3:], strict=False))
    r_form = (sk / 3 - nbar_prices / 41 * rv) / (1 - nbar_prices / 41)
    assert r_form == pytest.approx(6.18239764762e-05, rel=1e-11)
    # Hand-computed oracle (H = 1, no jitter): RK = x1^2 + x2^2 + x3^2 + 2 k(1/2) (x1 x2 + x2 x3),
    # k(1/2) = 1/4, returns of prices (0, 1, 3, 2) are (1, 2, -1): 6 + 0.5 * (2 - 2) = 6
    assert realized_kernel([0.0, 1.0, 3.0, 2.0], 1, jitter=1) == pytest.approx(6.0, abs=1e-14)
    # H = 2: weights k(1/3) = 1 - 6/9 + 6/27 = 5/9, k(2/3) = 2/27; g1 = 0, g2 = -1
    # RK = 6 + 2*(5/9)*0 + 2*(2/27)*(-1) = 6 - 4/27
    assert realized_kernel([0.0, 1.0, 3.0, 2.0], 2, jitter=1) == pytest.approx(
        6 - 4 / 27, abs=1e-14
    )
    # R rKernelCov(Parzen, kernelParam=4, kernelDOFadj=FALSE) = 6.41874273125e-05 uses weights
    # k((h-1)/H) (R's flat-top-style convention), ours is k(h/(H+1)); the two must differ and
    # ours must equal an independent autocovariance sum with the documented weights.
    x = segment_returns(LIT)[0]
    ours = realized_kernel(LIT, 4, jitter=1)
    g = [sum(a * b for a, b in zip(x[h:], x, strict=False)) for h in range(5)]
    assert ours == pytest.approx(g[0] + 2 * sum(parzen_kernel(h / 5) * g[h] for h in range(1, 5)))
    r_value = 6.41874273125e-05
    r_form = g[0] + 2 * sum(parzen_kernel((h - 1) / 4) * g[h] for h in range(1, 5))
    assert r_form == pytest.approx(r_value, rel=1e-11)  # R's convention reproduced
    assert abs(ours - r_value) > 1e-7


def test_zma_vs_exact_adjustment_ratio() -> None:
    y = _bm_prices(3, 200, 1e-4, omega=1e-4)
    n, k = 200, 7
    ratio = tsrv(y, k, adjust="zma") / tsrv(y, k, adjust="exact")
    assert ratio == pytest.approx((n - k + 1) / (n + 1), rel=1e-12)


# --------------------------------------------------------------------------------------
# Return-based estimators
# --------------------------------------------------------------------------------------


def test_semivariance_identity_and_symmetry() -> None:
    rng = random.Random(1)
    r = [rng.gauss(0, 0.01) for _ in range(200)]
    s = realized_semivariances(r)
    assert s.total == pytest.approx(realized_variance(r), rel=1e-13)
    assert s.signed_jump_variation == pytest.approx(s.positive - s.negative)
    flipped = realized_semivariances([-v for v in r])
    assert (flipped.positive, flipped.negative) == pytest.approx((s.negative, s.positive))
    assert realized_semivariances([0.01, 0.01]).negative == 0.0


def test_jump_robust_measures_on_brownian_motion_and_with_jump() -> None:
    n, iv = 400, 1e-4
    est = {"rv": [], "bv": [], "min": [], "med": [], "tp": [], "qp": [], "minrq": [], "medrq": []}
    for seed in range(60):
        r = segment_returns(_bm_prices(seed, n, iv))
        est["rv"].append(realized_variance(r))
        est["bv"].append(bipower_variation(r))
        est["min"].append(min_rv(r))
        est["med"].append(med_rv(r))
        est["tp"].append(tripower_quarticity(r))
        est["qp"].append(quad_power_quarticity(r))
        est["minrq"].append(min_rq(r))
        est["medrq"].append(med_rq(r))
    for key in ("rv", "bv", "min", "med"):  # unbiased for IV
        m, se = _mean_se(est[key])
        assert abs(m - iv) < 4 * se, key
    for key in ("tp", "qp", "minrq", "medrq"):  # unbiased for IQ = iv^2
        m, se = _mean_se(est[key])
        assert abs(m - iv**2) < 4 * se, key
    # one 3-daily-sigma return: RV explodes, BV/MinRV/MedRV much less
    clean = segment_returns(_bm_prices(5, n, iv))[0]
    r = list(clean)
    r[200] += 3 * math.sqrt(iv)  # a jump of 3 daily sigmas
    assert realized_variance(r) > 5 * realized_variance(clean)
    assert bipower_variation(r) < 1.6 * bipower_variation(clean)  # two neighbours leak in
    assert bipower_variation(r) < 0.3 * realized_variance(r)
    assert min_rv(r) < 1.2 * min_rv(clean) and med_rv(r) < 1.2 * med_rv(clean)
    assert realized_quarticity(r) > 3 * realized_quarticity(clean)
    assert tripower_quarticity(r) < 3 * tripower_quarticity(clean)


def test_realized_covariance_and_correlation() -> None:
    rng = random.Random(2)
    x = [rng.gauss(0, 0.01) for _ in range(300)]
    assert realized_covariance(x, x) == pytest.approx(realized_variance(x))
    assert realized_correlation(x, [2 * v for v in x]) == pytest.approx(1.0, abs=1e-12)
    assert realized_correlation(x, [-3 * v for v in x]) == pytest.approx(-1.0, abs=1e-12)
    with pytest.raises(ValueError):
        realized_covariance(x, x[:-1])
    with pytest.raises(ValueError):
        realized_correlation(x, [0.0] * 300)


# --------------------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------------------


def test_session_segments_splits_on_gap() -> None:
    # HOSE: 09:15-11:30 then 13:00-14:30 (seconds after midnight), lunch gap 5400 s
    times = [33300 + 60 * i for i in range(10)] + [46800 + 60 * i for i in range(5)]
    prices = [100.0 + i for i in range(15)]
    segs = session_segments(times, prices, gap_seconds=600)
    assert [len(s.times) for s in segs] == [10, 5]
    assert segs[1].times[0] == 46800 and segs[0].prices[-1] == 109.0
    # a gap exactly equal to gap_seconds does not split
    assert len(session_segments(times, prices, gap_seconds=46800 - 33840)) == 1  # == gap
    segs = session_segments(times, prices, 600, log=True)
    assert segs[0].prices[0] == pytest.approx(math.log(100.0))
    # tiny segments are dropped explicitly
    t2 = times + [60000.0]
    p2 = prices + [99.0]
    assert len(session_segments(t2, p2, 600)) == 2
    assert len(session_segments(t2, p2, 600, min_points=1)) == 3
    with pytest.raises(ValueError):
        session_segments([0, 1], [1.0], 10)
    with pytest.raises(ValueError):
        session_segments([0, 0], [1.0, 2.0], 10)
    with pytest.raises(ValueError):
        session_segments([0, 1], [1.0, -2.0], 10, log=True)
    with pytest.raises(ValueError):
        session_segments([0, 1], [1.0, 2.0], 0)
    with pytest.raises(ValueError):
        session_segments([0.0], [1.0], 10)  # no segment with 2 points


def test_segment_returns_never_cross_gaps() -> None:
    a, b = _bm_prices(1, 50, 1e-4), _bm_prices(2, 60, 1e-4, start=7.0)
    r = segment_returns([a, b])
    assert [len(s) for s in r] == [50, 60]
    assert max(abs(v) for s in r for v in s) < 0.05  # the +7 level shift is not a return


def test_estimators_sum_segments_without_crossing_gaps() -> None:
    n1, n2, iv = 400, 300, 1e-4
    a = _bm_prices(11, n1, iv, omega=1e-4)
    b = _bm_prices(12, n2, iv, omega=1e-4, start=5.0)  # huge level shift across the gap
    seg = [a, b]
    ra, rb = segment_returns(a)[0], segment_returns(b)[0]
    rets = [ra, rb]
    both = lambda f, *args, **kw: f(rets, *args, **kw)  # noqa: E731
    assert both(realized_variance) == pytest.approx(realized_variance(ra) + realized_variance(rb))
    # bipower: pairs are within segments; unscaled sums add exactly, the n/pairs scaling is the
    # only difference between the default and small_sample=False
    raw = bipower_variation(rets, small_sample=False)
    assert raw == pytest.approx(
        bipower_variation(ra, small_sample=False) + bipower_variation(rb, small_sample=False)
    )
    assert bipower_variation(rets) == pytest.approx(raw * (n1 + n2) / (n1 + n2 - 2))
    # multi-scale / kernel / pre-averaging: exact additivity at fixed tuning constants
    k, m, h, w = 6, 9, 7, 12
    omega2 = 1e-8
    assert tsrv(seg, k) == pytest.approx(tsrv(a, k) + tsrv(b, k), rel=1e-12)
    assert msrv(seg, m) == pytest.approx(msrv(a, m) + msrv(b, m), rel=1e-12)
    assert realized_kernel(seg, h) == pytest.approx(
        realized_kernel(a, h) + realized_kernel(b, h), rel=1e-12
    )
    assert preaveraging_variance(seg, w, omega2=omega2) == pytest.approx(
        preaveraging_variance(a, w, omega2=omega2) + preaveraging_variance(b, w, omega2=omega2),
        rel=1e-12,
    )
    # and the concatenated series (which crosses the gap) is wildly different
    assert tsrv(a + b, k) > 100 * tsrv(seg, k)
    assert realized_kernel(a + b, h) > 100 * realized_kernel(seg, h)
    # Segment objects work as input
    s = session_segments(list(range(len(a))), a, 10)
    assert tsrv(s, k) == pytest.approx(tsrv(a, k), rel=1e-14)


# --------------------------------------------------------------------------------------
# Noise-free and noisy behaviour
# --------------------------------------------------------------------------------------


def test_noise_free_estimators_are_close_to_rv() -> None:
    n, iv = 300, 1e-4
    out: dict[str, list[float]] = {k: [] for k in ("rv", "tsrv", "msrv", "rk", "pav")}
    for seed in range(40):
        y = _bm_prices(100 + seed, n, iv)
        out["rv"].append(realized_variance(segment_returns(y)))
        out["tsrv"].append(tsrv(y, 4))
        out["msrv"].append(msrv(y, 6))
        out["rk"].append(realized_kernel(y, 3, jitter=1))
        out["pav"].append(preaveraging_variance(y, theta=0.5, omega2=0.0))
    for key, vals in out.items():
        m, se = _mean_se(vals)
        # unbiased for IV (rk with a short bandwidth: Parzen small-H bias is a few %)
        tol = 4 * se + (0.04 * iv if key == "rk" else 0.0)
        assert abs(m - iv) < tol, (key, m / iv, se / iv)
    # estimators are consistent with each other path by path to within their sampling error
    assert max(abs(a - b) for a, b in zip(out["tsrv"], out["rv"], strict=True)) < 0.8 * iv


def test_noise_biases_rv_but_not_robust_estimators() -> None:
    n, iv, om = 1000, 1e-4, 2e-4
    out: dict[str, list[float]] = {k: [] for k in ("rv", "tsrv", "msrv", "rk", "pav", "rv_sparse")}
    for seed in range(60):
        y = _bm_prices(200 + seed, n, iv, omega=om)
        out["rv"].append(realized_variance(segment_returns(y)))
        out["rv_sparse"].append(realized_variance(segment_returns(y[::50])))
        out["tsrv"].append(tsrv(y, 12))
        out["msrv"].append(msrv(y, 15))
        out["rk"].append(realized_kernel(y, 12))
        out["pav"].append(preaveraging_variance(y))
    # RV bias = 2 n omega^2 = 0.8 IV
    m, se = _mean_se(out["rv"])
    assert m == pytest.approx(iv + 2 * n * om**2, abs=4 * se)
    assert m / iv > 1.7
    # robust estimators: |bias| < 4 se (RK has a known positive O(n omega^2/H^2) bias: 5% slack)
    for key in ("tsrv", "msrv", "pav"):
        m, se = _mean_se(out[key])
        assert abs(m - iv) < 4 * se, (key, m / iv, se / iv)
    m, se = _mean_se(out["rk"])
    assert abs(m - iv) < 4 * se + 0.05 * iv
    assert out["rk"] and min(out["rk"]) > 0  # Parzen kernel is non-negative


def test_default_tuning_runs_and_is_noise_robust() -> None:
    n, iv, om = 1000, 1e-4, 4e-4
    rv, ts, ms, rk, pa = [], [], [], [], []
    for seed in range(25):
        y = _bm_prices(300 + seed, n, iv, omega=om)
        rv.append(realized_variance(segment_returns(y)))
        ts.append(tsrv(y))
        ms.append(msrv(y))
        rk.append(realized_kernel(y))
        pa.append(preaveraging_variance(y))
    assert _mean_se(rv)[0] > 4 * iv  # 1 + 2 n om^2/iv = 4.2
    for vals in (ts, ms, rk, pa):
        m, se = _mean_se(vals)
        assert abs(m - iv) < 4 * se + 0.08 * iv


def test_noise_variance_estimators() -> None:
    n, om = 3000, 3e-4
    rng = random.Random(7)
    eps = [rng.gauss(0, om) for _ in range(n + 1)]
    r = [b - a for a, b in zip(eps, eps[1:], strict=False)]  # pure noise: no efficient price
    assert noise_variance(r, "rv") == pytest.approx(om**2, rel=0.1)
    assert noise_variance(r, "autocov") == pytest.approx(om**2, rel=0.1)
    # with an efficient price added (IV = 1e-4): autocov stays ~unbiased, rv gains IV/(2n)
    y = _bm_prices(8, n, 1e-4, omega=om)
    rr = segment_returns(y)
    assert noise_variance(rr, "autocov") == pytest.approx(om**2, rel=0.15)
    assert noise_variance(rr, "rv") == pytest.approx(om**2 + 1e-4 / (2 * n), rel=0.15)
    # no noise: autocov ~ 0 (can be negative), rv = IV/(2n)
    clean = segment_returns(_bm_prices(9, n, 1e-4))
    assert abs(noise_variance(clean, "autocov")) < 5 * 1e-4 / n / math.sqrt(n) * 3
    assert noise_variance(clean, "rv") == pytest.approx(1e-4 / (2 * n), rel=0.1)
    with pytest.raises(ValueError):
        noise_variance(r, "other")  # type: ignore[arg-type]
    # pairs do not cross gaps: two constant segments -> zero autocovariance contribution
    assert noise_variance([[0.1, -0.1], [0.1, -0.1]], "autocov") == pytest.approx(0.01)


def test_signature_plot() -> None:
    n, iv, om = 2400, 1e-4, 2e-4
    y = _bm_prices(21, n, iv, omega=om)
    sp = signature_plot(y, 40)
    assert sp.steps == tuple(range(1, 41))
    assert sp.rv[0] == pytest.approx(realized_variance(segment_returns(y)), rel=1e-12)
    assert sp.n_returns[0] == n
    assert sp.n_returns[9] == pytest.approx(n / 10, rel=0.01)
    # E[RV_s] = IV + 2 n omega^2 / s: strongly decreasing then flat near IV
    assert sp.rv[0] > 1.6 * iv > 0
    assert sp.rv[0] > sp.rv[4] > sp.rv[39] * 0.8
    assert sp.rv[39] == pytest.approx(iv + 2 * n * om**2 / 40, rel=0.25)
    # the noise-free plot is flat at IV
    flat = signature_plot(_bm_prices(22, n, iv), 30)
    assert all(abs(v - iv) < 0.25 * iv for v in flat.rv)
    with pytest.raises(ValueError):
        signature_plot(y[:5], 10)


# --------------------------------------------------------------------------------------
# Hayashi-Yoshida
# --------------------------------------------------------------------------------------


def _async_pair(seed: int, n: int = 3000, rx: float = 1 / 20, ry: float = 1 / 30, rho: float = 0.6):
    rng = random.Random(seed)
    a = b = rc = 0.0
    pa, pb = [0.0], [0.0]
    sd = 0.01 / math.sqrt(n)
    for _ in range(n):
        z1 = rng.gauss(0, 1)
        z2 = rho * z1 + math.sqrt(1 - rho * rho) * rng.gauss(0, 1)
        da, db = z1 * sd, z2 * sd
        rc += da * db
        a += da
        b += db
        pa.append(a)
        pb.append(b)

    def sample(path: list[float], rate: float) -> Segment:
        t, ts, ps = 0.0, [0.0], [path[0]]
        while True:
            t += rng.expovariate(rate)
            if t >= n:
                break
            ts.append(t)
            ps.append(path[int(t)])
        ts.append(float(n))
        ps.append(path[n])
        return Segment(tuple(ts), tuple(ps))

    return sample(pa, rx), sample(pb, ry), rc


def test_hy_equals_realized_covariance_on_synchronous_grid() -> None:
    rng = random.Random(4)
    n = 120
    x, y = [0.0], [0.0]
    for _ in range(n):
        x.append(x[-1] + rng.gauss(0, 0.01))
        y.append(y[-1] + 0.5 * (x[-1] - x[-2]) + rng.gauss(0, 0.01))
    t = tuple(float(i) for i in range(n + 1))
    hy = hayashi_yoshida(Segment(t, tuple(x)), Segment(t, tuple(y)))
    assert hy == pytest.approx(realized_covariance(segment_returns(x), segment_returns(y)))
    assert hayashi_yoshida(Segment(t, tuple(x)), Segment(t, tuple(x))) == pytest.approx(
        realized_variance(segment_returns(x))
    )
    # time scaling of the grid is irrelevant
    t2 = tuple(10.0 * v for v in t)
    assert hayashi_yoshida(Segment(t2, tuple(x)), Segment(t2, tuple(y))) == pytest.approx(hy)
    corr = hayashi_yoshida_correlation(Segment(t, tuple(x)), Segment(t, tuple(y)))
    assert corr == pytest.approx(realized_correlation(segment_returns(x), segment_returns(y)))


def test_hy_hand_example() -> None:
    # x observed at 0,2,4 (returns 1, 3 on (0,2),(2,4)); y at 0,1,3,4 (returns 5, 7, 11)
    x = Segment((0.0, 2.0, 4.0), (0.0, 1.0, 4.0))
    y = Segment((0.0, 1.0, 3.0, 4.0), (0.0, 5.0, 12.0, 23.0))
    # overlaps: x1:(0,2) with y1,(1,3); x2:(2,4) with y2,(3,4)... -> 1*5 + 1*7 + 3*7 + 3*11
    assert hayashi_yoshida(x, y) == 1 * 5 + 1 * 7 + 3 * 7 + 3 * 11 == 66
    assert hayashi_yoshida(y, x) == 66  # symmetric
    # touching intervals (0,1) and (1,2) do not overlap
    assert hayashi_yoshida(Segment((0.0, 1.0), (0.0, 2.0)), Segment((1.0, 2.0), (0.0, 3.0))) == 0


def test_hy_unbiased_under_asynchrony_while_previous_tick_shows_epps() -> None:
    ratios_hy, ratios_fast, ratios_slow = [], [], []
    for seed in range(100):
        x, y, rc = _async_pair(seed)
        ratios_hy.append(hayashi_yoshida(x, y) / rc)
        ratios_fast.append(previous_tick_covariance(x, y, 5.0) / rc)
        ratios_slow.append(previous_tick_covariance(x, y, 300.0) / rc)
    m, se = _mean_se(ratios_hy)
    assert abs(m - 1.0) < 4 * se and se < 0.05  # unbiased for the realized covariance
    mf, sef = _mean_se(ratios_fast)
    assert mf < 0.2  # Epps: sampling much faster than trading intervals kills the covariance
    ms, _ = _mean_se(ratios_slow)
    assert ms > mf + 0.5  # decays back toward 1 at coarse sampling
    # HY correlation recovers rho = 0.6 on average
    corrs = []
    for seed in range(40):
        x, y, _ = _async_pair(1000 + seed)
        corrs.append(hayashi_yoshida_correlation(x, y))
    mc, sec = _mean_se(corrs)
    assert abs(mc - 0.6) < 4 * sec + 0.03


def test_hy_multi_segment_never_crosses_gaps() -> None:
    x1, y1, _ = _async_pair(1, n=800)
    x2, y2, _ = _async_pair(2, n=800)
    shift = 5000.0

    def moved(s: Segment) -> Segment:
        return Segment(tuple(t + shift for t in s.times), tuple(p + 50.0 for p in s.prices))

    both = hayashi_yoshida([x1, moved(x2)], [y1, moved(y2)])
    assert both == pytest.approx(hayashi_yoshida(x1, y1) + hayashi_yoshida(x2, y2), rel=1e-12)
    # different segmentation per asset is allowed
    assert hayashi_yoshida([x1, moved(x2)], y1) == pytest.approx(hayashi_yoshida(x1, y1))


def test_previous_tick_covariance_windows() -> None:
    x, y, _ = _async_pair(3, n=800)
    one = previous_tick_covariance(x, y, 40.0)
    assert one == pytest.approx(previous_tick_covariance(x, y, 40.0, windows=[(0.0, 800.0)]))
    with pytest.raises(ValueError):
        previous_tick_covariance([x, x], y, 40.0)
    with pytest.raises(ValueError):
        previous_tick_covariance(x, y, 0.0)


# --------------------------------------------------------------------------------------
# Rejected inputs
# --------------------------------------------------------------------------------------


def test_rejected_inputs() -> None:
    with pytest.raises(ValueError):
        realized_variance([])
    with pytest.raises(ValueError):
        realized_variance([0.1, float("nan")])
    with pytest.raises(ValueError):
        realized_variance([0.1, None])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        realized_variance(Segment((0.0, 1.0), (0.0, 1.0)))  # prices, not returns
    with pytest.raises(ValueError):
        bipower_variation([0.1])  # no pair
    with pytest.raises(ValueError):
        tripower_quarticity([0.1, 0.2])
    with pytest.raises(ValueError):
        quad_power_quarticity([0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        med_rv([0.1, 0.2])
    y = _bm_prices(1, 50, 1e-4)
    with pytest.raises(ValueError):
        tsrv(y, 1)
    with pytest.raises(ValueError):
        tsrv(y, 5, adjust="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        msrv(y, 1)
    with pytest.raises(ValueError):
        msrv_weights(1)
    with pytest.raises(ValueError):
        realized_kernel(y, 0)
    with pytest.raises(ValueError):
        realized_kernel(y, 5, jitter=0)
    with pytest.raises(ValueError):
        preaveraging_variance(y, theta=0.0)
    with pytest.raises(ValueError):
        preaveraging_variance(y, 5, omega2=-1.0)
    with pytest.raises(ValueError):
        tsrv([0.0, 1.0], 2)  # one return
    with pytest.raises(ValueError):
        hayashi_yoshida(Segment((1.0, 0.0), (0.0, 1.0)), Segment((0.0, 1.0), (0.0, 1.0)))
    with pytest.raises(ValueError):
        hayashi_yoshida([], Segment((0.0, 1.0), (0.0, 1.0)))
    with pytest.raises(ValueError):
        Segment((0.0, 1.0), (0.0,))
    with pytest.raises(ValueError):  # overlapping segments in time
        hayashi_yoshida(
            [Segment((0.0, 2.0), (0.0, 1.0)), Segment((1.0, 3.0), (0.0, 1.0))],
            Segment((0.0, 3.0), (0.0, 1.0)),
        )


def test_previous_tick_window_does_not_borrow_previous_segment_tick() -> None:
    # x is flat within each session (0.0 morning, 0.05 afternoon); y moves in both.
    mx = Segment(tuple(float(t) for t in range(11)), (0.0,) * 11)
    ax = Segment(tuple(100.0 + t for t in range(11)), (0.05,) * 11)
    my = Segment(mx.times, tuple(0.01 * t for t in range(11)))
    ay = Segment(ax.times, tuple(0.01 * t for t in range(11)))
    # windows start at the first tick of each session: covariance is exactly 0
    assert previous_tick_covariance([mx, ax], [my, ay], 1.0, [(0.0, 10.0), (100.0, 110.0)]) == 0.0
    # a window starting in the lunch gap must not read the morning's last tick (0.0) at 95..99:
    # those grid points are skipped, so no spurious 0.0 -> 0.05 return appears
    assert previous_tick_covariance([mx, ax], [my, ay], 1.0, [(0.0, 10.0), (95.0, 110.0)]) == 0.0
    # a window with no usable pair of grid points raises
    with pytest.raises(ValueError, match="fewer than two"):
        previous_tick_covariance([mx, ax], [my, ay], 1.0, [(0.0, 10.0), (95.0, 100.5)])


def test_previous_tick_window_between_ticks_and_default_window() -> None:
    # x ticks at 0.5, 2.5, 4.5, 6.5; y ticks at 1.0, 3.0, 5.0, 7.0
    x = Segment((0.5, 2.5, 4.5, 6.5), (0.0, 1.0, 3.0, 2.0))
    y = Segment((1.0, 3.0, 5.0, 7.0), (0.0, 2.0, 1.0, 4.0))
    # default window = (1.0, 6.5), step 1, grid 1..6.  x's only tick before 1.0 (0.5) is outside
    # the window, so x is usable from t=3 (tick 2.5); y from t=1.  Usable grid 3..6:
    # x = 1,1,3,3 ; y = 2,2,1,1 -> returns x: 0,2,0 ; y: 0,-1,0 -> cov = -2
    assert previous_tick_covariance(x, y, 1.0) == pytest.approx(-2.0)
    # window (2.0, 7.0): grid 3..7 adds x = 3 (t=7: last tick 6.5 -> 2.0) y = 4
    # x = 1,1,3,3,2 ; y = 2,2,1,1,4 -> x: 0,2,0,-1 ; y: 0,-1,0,3 -> -2 + 0 + 0 - 3 = -5
    assert previous_tick_covariance(x, y, 1.0, [(2.0, 7.0)]) == pytest.approx(-5.0)
