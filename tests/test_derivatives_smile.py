"""SVI / SSVI (smile.py) and SABR (sabr.py): oracles, identities, cross-checks, bad inputs."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.derivatives.pricing import bs_price
from vietquant.derivatives.sabr import (
    sabr_alpha_from_atm_vol,
    sabr_calibrate,
    sabr_lognormal_vol,
    sabr_lognormal_vol_obloj,
    sabr_normal_vol,
)
from vietquant.derivatives.smile import (
    HestonLikePhi,
    NaturalParams,
    PowerLawPhi,
    SSVISurface,
    SVIParams,
    SVISurface,
    jump_wings_to_raw,
    natural_to_raw,
    raw_to_jump_wings,
    raw_to_natural,
    slice_density,
    ssvi_conditions,
    ssvi_fit,
    ssvi_total_variance,
    svi_arbitrage_report,
    svi_butterfly_g,
    svi_calendar_check,
    svi_density,
    svi_fit,
    svi_total_variance,
    svi_w1,
    svi_w2,
)
from vietquant.numerics import brentq, normal_cdf, normal_pdf, quad

# Vogt's counter-example, Gatheral & Jacquier (2014) section 5.1: (a, b, m, rho, sigma)
VOGT = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
GOOD = SVIParams(a=0.02, b=0.10, rho=-0.4, m=0.05, sigma=0.20)


# ------------------------------------------------------------------------------ raw SVI
def test_derivatives_match_finite_differences() -> None:
    h = 1e-5
    for k in (-0.7, 0.0, 0.4):
        d1 = (svi_total_variance(GOOD, k + h) - svi_total_variance(GOOD, k - h)) / (2 * h)
        d2 = (svi_w1(GOOD, k + h) - svi_w1(GOOD, k - h)) / (2 * h)
        assert svi_w1(GOOD, k) == pytest.approx(d1, abs=1e-9)
        assert svi_w2(GOOD, k) == pytest.approx(d2, abs=1e-8)


def test_raw_svi_closed_form_values() -> None:
    # m = 0, rho = 0: w(0) = a + b sigma and w(k) = a + b sqrt(k^2 + sigma^2)
    p = SVIParams(0.01, 0.2, 0.0, 0.0, 0.1)
    assert svi_total_variance(p, 0.0) == pytest.approx(0.01 + 0.2 * 0.1, abs=1e-15)
    assert svi_total_variance(p, 0.3) == pytest.approx(
        0.01 + 0.2 * math.sqrt(0.09 + 0.01), abs=1e-15
    )
    assert p.min_variance() == pytest.approx(0.03, abs=1e-15)


# ------------------------------------------------------------------------------ butterfly
def test_vogt_counterexample_is_flagged_by_durrleman_g() -> None:
    rep = svi_arbitrage_report(VOGT)
    assert not rep.butterfly_free
    assert rep.min_g < -0.02  # g(0.88) = -0.0329 (computed here; paper: g < 0 for some k)
    assert 0.6 < rep.k_at_min_g < 1.2
    assert len(rep.violations) > 50
    assert rep.min_w > 0.0 and rep.wing_ok  # it passes every elementary parameter bound


def test_vogt_arbitrage_confirmed_by_call_price_convexity() -> None:
    # Independent route: undiscounted call c(K) = Black(F=1, K, w) must be convex in K.
    def call(strike: float) -> float:
        k = math.log(strike)
        w = svi_total_variance(VOGT, k)
        sw = math.sqrt(w)
        d1 = (-k + 0.5 * w) / sw
        return normal_cdf(d1) - strike * normal_cdf(d1 - sw)

    h = 5e-3
    strikes = [0.5 + 0.01 * i for i in range(1, 400)]
    second = [call(s - h) - 2 * call(s) + call(s + h) for s in strikes]
    assert min(second) < 0.0  # negative butterfly price -> arbitrage
    k_bad = math.log(strikes[second.index(min(second))])
    assert svi_butterfly_g(VOGT, k_bad) < 0.0

    # and the well-behaved slice is convex everywhere
    def call_good(strike: float) -> float:
        k = math.log(strike)
        w = svi_total_variance(GOOD, k)
        sw = math.sqrt(w)
        d1 = (-k + 0.5 * w) / sw
        return normal_cdf(d1) - strike * normal_cdf(d1 - sw)

    assert min(call_good(s - h) - 2 * call_good(s) + call_good(s + h) for s in strikes) > 0.0


def test_well_behaved_slice_passes_and_wing_bound_is_enforced() -> None:
    assert svi_arbitrage_report(GOOD).butterfly_free
    steep = SVIParams(0.0, 1.5, 0.5, 0.0, 0.1)  # b (1 + rho) = 2.25 > 2
    rep = svi_arbitrage_report(steep, k_min=-1.0, k_max=1.0)
    assert not rep.wing_ok and not rep.butterfly_free
    assert svi_butterfly_g(steep, 200.0) < 0.0  # the far wing really has g < 0


def test_density_is_normal_for_flat_variance_and_integrates_to_one() -> None:
    w = 0.09
    for k in (-0.4, 0.0, 0.5):
        got = slice_density(w, 0.0, 0.0, k)
        expect = math.exp(-((k + 0.5 * w) ** 2) / (2 * w)) / math.sqrt(2 * math.pi * w)
        assert got == pytest.approx(expect, abs=1e-14)
    mass = quad(lambda k: svi_density(GOOD, k), -10.0, 10.0)
    mean = quad(lambda k: svi_density(GOOD, k) * math.exp(k), -10.0, 10.0)
    assert mass == pytest.approx(1.0, abs=1e-8)
    assert mean == pytest.approx(1.0, abs=1e-8)  # martingale: E[S_T/F] = 1
    assert min(svi_density(VOGT, k / 100) for k in range(-300, 300)) < 0.0


# ------------------------------------------------------------------------------ conversions
def test_natural_parameterisation_reproduces_raw_surface() -> None:
    n = raw_to_natural(GOOD)
    for k in (-0.6, 0.0, 0.35, 1.1):
        w = n.delta + 0.5 * n.omega * (
            1.0
            + n.zeta * n.rho * (k - n.mu)
            + math.sqrt((n.zeta * (k - n.mu) + n.rho) ** 2 + 1.0 - n.rho**2)
        )
        assert w == pytest.approx(svi_total_variance(GOOD, k), abs=1e-14)
    back = natural_to_raw(n)
    assert (back.a, back.b, back.rho, back.m, back.sigma) == pytest.approx(
        (GOOD.a, GOOD.b, GOOD.rho, GOOD.m, GOOD.sigma), abs=1e-14
    )
    assert natural_to_raw(NaturalParams(0.01, 0.1, 0.3, 0.2, 2.0)).sigma == pytest.approx(
        math.sqrt(1 - 0.09) / 2.0, abs=1e-15
    )


@pytest.mark.parametrize("params", [GOOD, SVIParams(0.02, 0.10, -0.4, 0.0, 0.20), VOGT])
def test_jump_wings_round_trip_and_definitions(params: SVIParams) -> None:
    t = 0.5
    jw = raw_to_jump_wings(params, t)
    back = jump_wings_to_raw(jw)
    assert (back.a, back.b, back.rho, back.m, back.sigma) == pytest.approx(
        (params.a, params.b, params.rho, params.m, params.sigma), abs=1e-12
    )
    w0 = svi_total_variance(params, 0.0)
    assert jw.v == pytest.approx(w0 / t, abs=1e-14)
    assert jw.v_tilde == pytest.approx(params.min_variance() / t, abs=1e-14)
    h = 1e-6
    skew = (svi_total_variance(params, h) - svi_total_variance(params, -h)) / (2 * h)
    assert jw.psi == pytest.approx(skew / (2 * math.sqrt(w0)), abs=1e-8)
    far = 1e7
    assert jw.c == pytest.approx(svi_w1(params, far) / math.sqrt(w0), abs=1e-6)
    assert jw.p == pytest.approx(-svi_w1(params, -far) / math.sqrt(w0), abs=1e-6)


# ------------------------------------------------------------------------------ calendar
def test_calendar_check_flags_crossing_slices_and_passes_scaled_slices() -> None:
    short = SVIParams(0.01, 0.08, -0.3, 0.0, 0.2)
    longer = SVIParams(0.03, 0.12, -0.3, 0.0, 0.2)
    assert svi_calendar_check([(0.5, short), (1.0, longer)]).calendar_free
    flat_long = SVIParams(0.0, 0.01, 0.0, 0.0, 0.2)
    rep = svi_calendar_check([(1.0, flat_long), (0.5, short)])  # sorted internally
    assert not rep.calendar_free
    assert rep.worst_gap < -0.01 and rep.worst_pair == (0.5, 1.0)
    with pytest.raises(ValueError):
        svi_calendar_check([(1.0, short)])


# ------------------------------------------------------------------------------ calibration
def _quotes(
    p: SVIParams, n: int = 15, lo: float = -0.6, hi: float = 0.6
) -> tuple[list[float], list[float]]:
    ks = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    return ks, [svi_total_variance(p, k) for k in ks]


@pytest.mark.parametrize(
    "truth",
    [
        GOOD,
        SVIParams(-0.02, 0.20, -0.5, 0.10, 0.30),  # negative a, still min w > 0
        SVIParams(0.005, 0.06, 0.35, -0.08, 0.12),
    ],
)
def test_svi_fit_recovers_synthetic_parameters(truth: SVIParams) -> None:
    ks, ws = _quotes(truth)
    fit = svi_fit(ks, ws)
    p = fit.params
    assert fit.rmse < 1e-9
    assert (p.a, p.b, p.rho, p.m, p.sigma) == pytest.approx(
        (truth.a, truth.b, truth.rho, truth.m, truth.sigma), abs=1e-5
    )


def test_svi_fit_with_noise_stays_close_and_respects_wing_bound() -> None:
    rng = random.Random(7)
    ks, ws = _quotes(GOOD, n=25)
    noisy = [w * (1.0 + 0.002 * rng.gauss(0, 1)) for w in ws]
    fit = svi_fit(ks, noisy)
    assert fit.rmse < 2e-4
    assert svi_total_variance(fit.params, 0.0) == pytest.approx(ws[12], rel=0.01)
    p = fit.params
    assert p.b * (1 + abs(p.rho)) <= 2.0 + 1e-9
    # the constraint is active when the data want a steeper wing
    steep = SVIParams(0.0, 1.5, 0.5, 0.0, 0.1)
    ks2, ws2 = _quotes(steep, n=15, lo=-0.5, hi=0.5)
    fit2 = svi_fit(ks2, ws2)
    assert fit2.params.b * (1 + abs(fit2.params.rho)) <= 2.0 + 1e-9
    assert fit2.rmse > 1e-6
    assert svi_fit(ks2, ws2, wing_bound=4.0).rmse < 1e-9


def test_svi_fit_rejects_bad_input() -> None:
    ks, ws = _quotes(GOOD)
    with pytest.raises(ValueError):
        svi_fit(ks[:4], ws[:4])
    with pytest.raises(ValueError):
        svi_fit(ks, ws[:-1])
    with pytest.raises(ValueError):
        svi_fit(ks, [-w for w in ws])
    with pytest.raises(ValueError):
        svi_fit(ks, ws, weights=[0.0] * len(ks))


def test_svi_params_validation() -> None:
    with pytest.raises(ValueError):
        SVIParams(0.0, -0.1, 0.0, 0.0, 0.1)
    with pytest.raises(ValueError):
        SVIParams(0.0, 0.1, 1.0, 0.0, 0.1)
    with pytest.raises(ValueError):
        SVIParams(0.0, 0.1, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        SVIParams(-1.0, 0.1, 0.0, 0.0, 0.1)  # negative minimum variance
    with pytest.raises(ValueError):
        SVIParams(float("nan"), 0.1, 0.0, 0.0, 0.1)


def test_svi_surface_interpolates_linearly_in_maturity() -> None:
    s1, s2 = GOOD, SVIParams(0.04, 0.14, -0.4, 0.05, 0.25)
    surf = SVISurface((0.5, 1.0), (s1, s2))
    k = 0.2
    assert surf.w(k, 0.5) == pytest.approx(svi_total_variance(s1, k), abs=1e-15)
    assert surf.w(k, 0.75) == pytest.approx(
        0.5 * (svi_total_variance(s1, k) + svi_total_variance(s2, k)), abs=1e-15
    )
    assert surf.w(k, 0.25) == pytest.approx(0.5 * svi_total_variance(s1, k), abs=1e-15)
    with pytest.raises(ValueError):
        SVISurface((1.0, 0.5), (s1, s2))


# ------------------------------------------------------------------------------ SSVI
def test_ssvi_closed_forms() -> None:
    # ATM value theta; ATM slope theta rho phi; rho = 0: theta/2 (1 + sqrt(1 + (phi k)^2))
    theta, rho, phi = 0.09, -0.6, 1.3
    assert ssvi_total_variance(0.0, theta, rho, phi) == pytest.approx(theta, abs=1e-15)
    h = 1e-6
    slope = (ssvi_total_variance(h, theta, rho, phi) - ssvi_total_variance(-h, theta, rho, phi)) / (
        2 * h
    )
    assert slope == pytest.approx(theta * rho * phi, abs=1e-8)
    assert ssvi_total_variance(0.4, theta, 0.0, phi) == pytest.approx(
        0.5 * theta * (1 + math.sqrt(1 + (phi * 0.4) ** 2)), abs=1e-15
    )


def test_ssvi_slice_is_a_raw_svi_slice() -> None:
    phi = PowerLawPhi(0.8, 0.4)
    surf = SSVISurface(-0.5, phi, (0.5, 1.0, 2.0), (0.02, 0.05, 0.11))
    for t in (0.5, 0.8, 2.0):
        raw = surf.slice_params(t)
        for k in (-0.5, 0.0, 0.6):
            assert surf.w(k, t) == pytest.approx(svi_total_variance(raw, k), abs=1e-14)


def test_heston_like_phi_series_and_slope() -> None:
    f = HestonLikePhi(2.0)
    assert f(1e-12) == pytest.approx(0.5, abs=1e-9)  # phi(0) = 1/2
    # continuity across the series / closed-form switch (x = lam theta = 1e-2)
    below, above = f(0.5e-2 - 1e-9), f(0.5e-2 + 1e-9)
    assert below == pytest.approx(above, abs=1e-8)
    for theta in (0.0004, 0.02, 0.3, 4.0):
        h = 1e-6 * theta
        fd = ((theta + h) * f(theta + h) - (theta - h) * f(theta - h)) / (2 * h)
        assert f.theta_phi_slope(theta) == pytest.approx(fd, rel=1e-6)
    assert f(0.3) == pytest.approx((1 - (1 - math.exp(-0.6)) / 0.6) / 0.6, abs=1e-14)


def test_ssvi_conditions_pass_and_fail_as_in_gatheral_jacquier() -> None:
    ok = ssvi_conditions(-0.4, PowerLawPhi(1.0, 0.5), [0.01, 0.04, 0.09])
    assert ok.arbitrage_free
    assert ok.max_butterfly_1 < 4.0 and ok.max_butterfly_2 <= 4.0
    bad = ssvi_conditions(
        -0.4, PowerLawPhi(8.0, 0.5), [0.5]
    )  # theta phi (1+|rho|) = 8 * 0.707 * 1.4
    assert not bad.butterfly_ok
    assert not ssvi_conditions(-0.4, PowerLawPhi(1.0, 0.5), [0.09, 0.04]).calendar_ok  # theta falls
    # power-law slack: d(theta phi)/d theta = (1 - gamma) phi <= (1 + sqrt(1-rho^2)) phi / rho^2
    assert ssvi_conditions(0.95, PowerLawPhi(0.5, 0.2), [0.02, 0.2]).calendar_ok
    assert ssvi_conditions(-0.3, HestonLikePhi(1.0), [0.01, 0.1, 0.5]).arbitrage_free
    with pytest.raises(ValueError):
        ssvi_conditions(1.0, PowerLawPhi(1.0, 0.5), [0.1])


def test_ssvi_satisfying_conditions_has_no_butterfly_or_calendar_arbitrage() -> None:
    rng = random.Random(3)
    checked = 0
    for _ in range(12):
        rho = rng.uniform(-0.9, 0.9)
        phi = PowerLawPhi(rng.uniform(0.2, 1.5), rng.uniform(0.1, 0.9))
        thetas = sorted(rng.uniform(0.005, 0.3) for _ in range(3))
        cond = ssvi_conditions(rho, phi, thetas)
        if not cond.arbitrage_free:
            continue
        checked += 1
        surf = SSVISurface(rho, phi, (0.25, 0.5, 1.0), tuple(thetas))
        slices = []
        for t in surf.maturities:
            rep = svi_arbitrage_report(surf.slice_params(t), k_min=-2.5, k_max=2.5, points=401)
            assert rep.butterfly_free, (rho, phi, t, rep.min_g)
            slices.append((t, surf.slice_params(t)))
        assert svi_calendar_check(slices, k_min=-2.5, k_max=2.5, points=201).calendar_free
    assert checked >= 6


def test_ssvi_violating_conditions_can_produce_negative_density() -> None:
    phi = PowerLawPhi(6.0, 0.5)
    surf = SSVISurface(-0.7, phi, (1.0,), (0.5,))
    assert not ssvi_conditions(-0.7, phi, [0.5]).butterfly_ok
    assert not svi_arbitrage_report(surf.slice_params(1.0)).butterfly_free


@pytest.mark.parametrize("family", ["power_law", "heston"])
def test_ssvi_fit_recovers_synthetic_surface(family: str) -> None:
    if family == "power_law":
        phi: PowerLawPhi | HestonLikePhi = PowerLawPhi(0.9, 0.45)
    else:
        phi = HestonLikePhi(1.5)
    rho = -0.55
    mats = (0.25, 0.5, 1.0)
    thetas = (0.012, 0.027, 0.06)
    ks = [-0.5 + 0.1 * i for i in range(11)]
    data = [
        (t, ks, [ssvi_total_variance(k, th, rho, phi(th)) for k in ks])
        for t, th in zip(mats, thetas, strict=True)
    ]
    fit = ssvi_fit(data, family=family)
    assert fit.rmse < 1e-5
    assert fit.surface.rho == pytest.approx(rho, abs=2e-3)
    assert fit.surface.thetas == pytest.approx(thetas, rel=1e-3)
    assert fit.conditions.arbitrage_free
    if family == "power_law":
        assert fit.surface.phi.eta == pytest.approx(0.9, rel=0.05)  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        ssvi_fit(data, family="nope")
    with pytest.raises(ValueError):
        ssvi_fit([(0.5, ks[:2], [0.02, 0.02])])


# ------------------------------------------------------------------------------ SABR
# QuantLib 1.44 ql.sabrVolatility(strike, forward, expiry, alpha, beta, nu, rho)
QL_CASES = [
    # (F, T, alpha, beta, rho, nu, {K/F: vol})
    (
        100.0,
        1.0,
        0.2,
        1.0,
        -0.3,
        0.4,
        {
            0.7: 0.23318631232656825,
            0.9: 0.20864045515500604,
            1.0: 0.20110666666666668,
            1.1: 0.19648069453495295,
            1.5: 0.1983152382313704,
        },
    ),
    (
        0.03,
        2.0,
        0.025,
        0.5,
        -0.2,
        0.35,
        {
            0.7: 0.18460606126828968,
            0.9: 0.1558040991402294,
            1.0: 0.14680570895670644,
            1.1: 0.14126381433491636,
            1.5: 0.1417971858954078,
        },
    ),
    (
        100.0,
        0.5,
        2.0,
        0.0,
        0.1,
        0.8,
        {
            0.7: 0.08904007370928718,
            0.9: 0.039754764611503554,
            1.0: 0.020525500000000002,
            1.1: 0.03866870140830327,
            1.5: 0.09203521366953266,
        },
    ),
]


@pytest.mark.parametrize("case", QL_CASES)
def test_hagan_lognormal_matches_quantlib(case: tuple) -> None:
    f, t, alpha, beta, rho, nu, table = case
    for moneyness, expected in table.items():
        assert sabr_lognormal_vol(f, f * moneyness, t, alpha, beta, rho, nu) == pytest.approx(
            expected, abs=1e-12
        )


def test_hagan_atm_hand_oracle() -> None:
    # beta = 1: sigma_ATM = alpha (1 + T (rho nu alpha / 4 + (2 - 3 rho^2) nu^2 / 24))
    #         = 0.2 (1 - 0.006 + 0.0115333...) = 0.2011066666...
    assert sabr_lognormal_vol(100, 100, 1.0, 0.2, 1.0, -0.3, 0.4) == pytest.approx(
        0.2011066666666667, abs=1e-14
    )
    # beta = 0 normal vol, ATM: alpha (1 + T (2 - 3 rho^2) nu^2 / 24) = 20 (1 + 1.73 * 0.16 / 24)
    assert sabr_normal_vol(100, 100, 1.0, 20.0, 0.0, -0.3, 0.4) == pytest.approx(
        20.0 * (1 + 1.73 * 0.16 / 24.0), abs=1e-12
    )


def test_small_z_branch_is_continuous_and_nu_zero_is_flat() -> None:
    f, t = 100.0, 1.0
    base = sabr_lognormal_vol(f, f, t, 0.2, 1.0, -0.3, 0.4)
    # |z| crosses the 1e-6 switch between these strikes: no jump larger than the O(z) slope
    for eps in (1e-9, 1e-7, 1e-5):
        v = sabr_lognormal_vol(f, f * math.exp(eps), t, 0.2, 1.0, -0.3, 0.4)
        assert abs(v - base) < 3 * eps
    # nu -> 0, beta = 1: flat smile alpha
    for k in (70.0, 100.0, 140.0):
        assert sabr_lognormal_vol(f, k, t, 0.25, 1.0, 0.0, 0.0) == pytest.approx(0.25, abs=1e-15)


def test_shifted_sabr_matches_quantlib_and_shift_invariance() -> None:
    # QuantLib 1.44 ql.shiftedSabrVolatility(K, F, T, alpha, beta, nu, rho, shift)
    expected = {-0.01: 0.2041770264521861, 0.0: 0.1793326939400231, 0.01: 0.19980610181120956}
    for k, v in expected.items():
        assert sabr_lognormal_vol(-0.002, k, 2.0, 0.02, 0.4, 0.2, 0.5, shift=0.03) == pytest.approx(
            v, abs=1e-12
        )
    # shifting everything by s is the same as an unshifted model on F + s, K + s
    assert sabr_lognormal_vol(-0.002, 0.0, 2.0, 0.02, 0.4, 0.2, 0.5, 0.03) == pytest.approx(
        sabr_lognormal_vol(0.028, 0.03, 2.0, 0.02, 0.4, 0.2, 0.5), abs=1e-15
    )
    with pytest.raises(ValueError):
        sabr_lognormal_vol(-0.002, 0.0, 2.0, 0.02, 0.4, 0.2, 0.5)  # negative forward, no shift


def _bachelier_call(f: float, k: float, t: float, s: float) -> float:
    d = (f - k) / (s * math.sqrt(t))
    return (f - k) * normal_cdf(d) + s * math.sqrt(t) * normal_pdf(d)


def test_normal_vol_agrees_with_bachelier_conversion_of_hagan_black_vol() -> None:
    # The two Hagan expansions are consistent to O(T^2 nu^4 ...): Black vol -> Black price ->
    # Bachelier implied vol equals the normal-vol formula within ~2e-5 relative here.
    f, t, alpha, beta, rho, nu = 100.0, 0.25, 0.3, 0.7, -0.3, 0.5
    for k in (90.0, 100.0, 110.0):
        price = bs_price(
            f, k, t, 0.0, sabr_lognormal_vol(f, k, t, alpha, beta, rho, nu), 0.0, "call"
        )
        implied = brentq(
            lambda s, k=k, price=price: _bachelier_call(f, k, t, s) - price, 1e-6, 100.0
        )
        assert sabr_normal_vol(f, k, t, alpha, beta, rho, nu) == pytest.approx(implied, rel=1e-4)


def test_obloj_correction_properties() -> None:
    f, t = 100.0, 1.0
    # beta = 1: identical; ATM: identical for every beta
    for k in (60.0, 90.0, 130.0):
        assert sabr_lognormal_vol_obloj(f, k, t, 0.2, 1.0, -0.3, 0.4) == pytest.approx(
            sabr_lognormal_vol(f, k, t, 0.2, 1.0, -0.3, 0.4), abs=1e-14
        )
    for beta in (0.0, 0.3, 0.8):
        a = 0.2 * f ** (1 - beta)
        assert sabr_lognormal_vol_obloj(f, f, t, a, beta, -0.3, 0.4) == pytest.approx(
            sabr_lognormal_vol(f, f, t, a, beta, -0.3, 0.4), abs=1e-13
        )
    # beta = 0 leading term: nu L / x(zeta) with zeta = nu (F - K) / alpha; compare directly
    f0, k0, a0, nu0, rho0 = 100.0, 80.0, 20.0, 0.4, -0.3
    zeta = nu0 * (f0 - k0) / a0
    xz = math.log((math.sqrt(1 - 2 * rho0 * zeta + zeta**2) + zeta - rho0) / (1 - rho0))
    lead = nu0 * math.log(f0 / k0) / xz
    corr = 1 + 0.5 * (a0**2 / (24.0 * f0 * k0) + (2 - 3 * rho0**2) * nu0**2 / 24.0)  # beta = 0
    assert sabr_lognormal_vol_obloj(f0, k0, 0.5, a0, 0.0, rho0, nu0) == pytest.approx(
        lead * corr, abs=1e-12
    )
    # and it differs from Hagan's expansion away from the money when beta < 1
    assert (
        abs(
            sabr_lognormal_vol_obloj(f0, k0, 0.5, a0, 0.0, rho0, nu0)
            - sabr_lognormal_vol(f0, k0, 0.5, a0, 0.0, rho0, nu0)
        )
        > 1e-5
    )


def test_alpha_from_atm_vol_inverts_the_atm_formula() -> None:
    f, t = 100.0, 1.5
    for beta, rho, nu in ((0.6, -0.35, 0.7), (1.0, 0.2, 1.5), (0.0, -0.5, 0.3)):
        alpha = 0.25 * f ** (1 - beta)
        atm = sabr_lognormal_vol(f, f, t, alpha, beta, rho, nu)
        assert sabr_alpha_from_atm_vol(f, t, atm, beta, rho, nu) == pytest.approx(alpha, rel=1e-12)
    with pytest.raises(ValueError):
        sabr_alpha_from_atm_vol(f, t, -0.1, 0.5, 0.0, 0.3)


@pytest.mark.parametrize("formula", ["hagan", "obloj", "normal"])
def test_sabr_calibration_recovers_parameters(formula: str) -> None:
    f, t, beta = 100.0, 1.5, 0.6
    fn = {
        "hagan": sabr_lognormal_vol,
        "obloj": sabr_lognormal_vol_obloj,
        "normal": sabr_normal_vol,
    }[formula]
    alpha = 12.0 if formula == "normal" else 0.25
    ks = [70.0, 80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0, 135.0]
    vols = [fn(f, k, t, alpha, beta, -0.35, 0.7) for k in ks]
    fit = sabr_calibrate(f, t, ks, vols, beta=beta, formula=formula)
    assert fit.converged and fit.rmse < 1e-9
    assert (fit.alpha, fit.rho, fit.nu) == pytest.approx((alpha, -0.35, 0.7), rel=1e-6)


def test_sabr_calibration_with_atm_constraint_and_shift() -> None:
    f, t = 100.0, 1.5
    ks = [80.0, 90.0, 100.0, 110.0, 125.0]
    vols = [sabr_lognormal_vol(f, k, t, 0.25, 0.6, -0.35, 0.7) for k in ks]
    atm = sabr_lognormal_vol(f, f, t, 0.25, 0.6, -0.35, 0.7)
    fit = sabr_calibrate(f, t, ks, vols, beta=0.6, atm_vol=atm)
    assert (fit.alpha, fit.rho, fit.nu) == pytest.approx((0.25, -0.35, 0.7), rel=1e-6)
    ks2 = [-0.01, -0.005, -0.002, 0.0, 0.005, 0.01]
    vols2 = [sabr_lognormal_vol(-0.002, k, 2.0, 0.02, 0.4, 0.2, 0.5, 0.03) for k in ks2]
    fit2 = sabr_calibrate(-0.002, 2.0, ks2, vols2, beta=0.4, shift=0.03)
    assert (fit2.alpha, fit2.rho, fit2.nu) == pytest.approx((0.02, 0.2, 0.5), rel=1e-6)


def test_hagan_expansion_outside_its_range_raises() -> None:
    # beta = 1 at the money: alpha (1 + T (rho nu alpha / 4 + (2 - 3 rho^2) nu^2 / 24))
    #   = 0.2 (1 + 10 (-0.09 - 0.43 * 4 / 24)) = -0.12333 (Hagan et al. 2002, eq. 3.3): not a vol
    args = (100.0, 100.0, 10.0, 0.2, 1.0, -0.9, 2.0)
    for fn in (sabr_lognormal_vol, sabr_lognormal_vol_obloj, sabr_normal_vol):
        with pytest.raises(ValueError, match="outside its range"):
            fn(*args)


def test_z_over_x_keeps_its_digits_for_large_negative_z() -> None:
    # z = nu / alpha ln(F/K) = -6.9e7: (root + z - rho) / (1 - rho) - 1 cancelled to about -1.
    # Reference: alpha z / x(z) (1 + T (...)) evaluated in mpmath with 50 digits.
    vol = sabr_lognormal_vol(100.0, 200.0, 0.5, 1e-8, 1.0, 0.75, 1.0)
    assert vol == pytest.approx(0.038358884731166602, rel=1e-8)


def test_sabr_calibration_rejects_trial_points_outside_the_expansion() -> None:
    # Long-dated noise-free smiles from known parameters.  On the way the optimiser tries points
    # where the expansion is not positive, where no alpha matches the ATM vol, or where z is
    # huge; those steps are rejected instead of aborting the fit.
    f = 100.0
    ks = [f * math.exp(x) for x in (-0.5, -0.25, 0.0, 0.25, 0.5)]
    vols = [sabr_lognormal_vol(f, k, 20.0, 0.25, 1.0, 0.12, 0.7) for k in ks]
    fit = sabr_calibrate(f, 20.0, ks, vols, beta=1.0)
    assert (fit.alpha, fit.rho, fit.nu) == pytest.approx((0.25, 0.12, 0.7), rel=1e-6)
    vols = [sabr_lognormal_vol(f, k, 5.0, 0.25, 1.0, -0.6, 0.69) for k in ks]
    fit = sabr_calibrate(f, 5.0, ks, vols, beta=1.0, atm_vol=vols[2])
    assert (fit.alpha, fit.rho, fit.nu) == pytest.approx((0.25, -0.6, 0.69), rel=1e-6)


def test_sabr_rejected_inputs() -> None:
    good = (100.0, 100.0, 1.0, 0.2, 0.5, -0.3, 0.4)
    sabr_lognormal_vol(*good)
    for idx, bad in ((0, -1.0), (1, 0.0), (2, 0.0), (3, 0.0), (4, 1.5), (5, 1.0), (6, -0.1)):
        args = list(good)
        args[idx] = bad
        with pytest.raises(ValueError):
            sabr_lognormal_vol(*args)
        with pytest.raises(ValueError):
            sabr_normal_vol(*args)
    with pytest.raises(ValueError):
        sabr_calibrate(100.0, 1.0, [90.0, 100.0], [0.2, 0.2], beta=0.5)
    with pytest.raises(ValueError):
        sabr_calibrate(100.0, 1.0, [90.0, 100.0, 110.0], [0.2, 0.2, 0.2], beta=0.5, formula="x")


def test_jump_wings_symmetric_slice_raises_value_error() -> None:
    # Regression: rho = 0, m = 0 divided by zero (a and sigma are not identified).
    jw = raw_to_jump_wings(SVIParams(0.02, 0.10, 0.0, 0.0, 0.20), 1.0)
    with pytest.raises(ValueError, match="symmetric"):
        jump_wings_to_raw(jw)
