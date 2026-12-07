"""CVA / DVA, EPE and analytic exposure profile tests."""

import math
import random

import pytest

from vietquant.credit.cva import (
    effective_epe,
    effective_expected_exposure,
    expected_positive_exposure,
    forward_exposure_profile,
    normal_expected_exposure,
    option_cva,
    swap_exposure_profile,
    unilateral_cva,
    unilateral_dva,
)
from vietquant.credit.hazard import HazardCurve
from vietquant.derivatives.pricing import bs_price
from vietquant.numerics import normal_pdf, quad

CURVE = HazardCurve((1.0, 3.0, 5.0), (0.01, 0.02, 0.04))
GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0]


def curved_discount(t: float) -> float:
    return math.exp(-(0.02 + 0.002 * t) * t)


# ----------------------------------------------------------------------------- CVA / DVA
def test_cva_of_constant_exposure():
    # identity (acceptance): constant EE -> LGD * EE * sum(DF * dPD), with DF the average of
    # the two end-point discount factors (trapezoid) and dPD the exact survival decrement
    ee, rec = 7.5, 0.4
    want = (
        (1 - rec)
        * ee
        * math.fsum(
            0.5
            * (curved_discount(a) + curved_discount(b))
            * (CURVE.survival(a) - CURVE.survival(b))
            for a, b in zip(GRID[:-1], GRID[1:], strict=True)
        )
    )
    got = unilateral_cva(GRID, [ee] * len(GRID), curved_discount, CURVE, recovery=rec)
    assert got == pytest.approx(want, abs=1e-15)
    # zero rates: the sum telescopes to LGD * EE * PD(T)
    flat = unilateral_cva(GRID, [ee] * len(GRID), 0.0, CURVE, recovery=rec)
    assert flat == pytest.approx((1 - rec) * ee * CURVE.default_probability(5.0), abs=1e-15)


def test_cva_is_zero_without_default_risk_or_loss():
    ee = [0.0, 1.0, 3.0, 2.0, 4.0, 1.0, 0.0]
    # zero hazard -> no default -> CVA is exactly zero
    assert unilateral_cva(GRID, ee, 0.03, HazardCurve.flat(0.0)) == 0.0
    # full recovery -> no loss; zero exposure -> no loss
    assert unilateral_cva(GRID, ee, 0.03, CURVE, recovery=1.0) == 0.0
    assert unilateral_cva(GRID, [0.0] * len(GRID), 0.03, CURVE) == 0.0
    # linear in exposure and in loss given default
    base = unilateral_cva(GRID, ee, 0.03, CURVE, recovery=0.4)
    assert base > 0.0
    double = unilateral_cva(GRID, [2 * e for e in ee], 0.03, CURVE, recovery=0.4)
    assert double == pytest.approx(2 * base, abs=1e-15)
    assert unilateral_cva(GRID, ee, 0.03, CURVE, recovery=0.7) == pytest.approx(
        0.5 * base, abs=1e-15
    )
    # a number and the equivalent callable are the same discount curve
    assert unilateral_cva(GRID, ee, lambda t: math.exp(-0.03 * t), CURVE) == pytest.approx(
        base, abs=1e-15
    )


def test_cva_converges_to_the_integral_for_a_swap_profile():
    # independent method: CVA = LGD * integral D(t) EE(t) h(t) S(t) dt by adaptive quadrature,
    # with the closed-form swap exposure; the trapezoid error falls with the grid step squared
    maturity, vol, rec = 5.0, 0.01, 0.4

    def integrand(t: float) -> float:
        ee = 100.0 * (maturity - t) * vol * math.sqrt(t / (2 * math.pi))
        return curved_discount(t) * ee * CURVE.default_density(t)

    exact = (1 - rec) * math.fsum(quad(integrand, a, b) for a, b in [(0, 1), (1, 3), (3, 5)])
    errors = []
    for steps in (20, 80, 320):
        times = [maturity * i / steps for i in range(steps + 1)]
        profile = swap_exposure_profile(times, maturity, vol, notional=100.0)
        value = unilateral_cva(
            times, profile.expected_exposure, curved_discount, CURVE, recovery=rec
        )
        errors.append(abs(value - exact))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 2e-4 * exact  # the sqrt(t) start limits the order near t = 0


def test_dva_is_the_same_formula_on_the_negative_exposure():
    times = [0.0, 1.0, 2.0, 3.0]
    profile = forward_exposure_profile(times, 0.2, drift=0.05, notional=50.0)
    own = HazardCurve.flat(0.015)
    got = unilateral_dva(times, profile.expected_negative_exposure, 0.02, own, recovery=0.3)
    # identity: DVA is the counterparty's CVA on us
    assert got == unilateral_cva(times, profile.expected_negative_exposure, 0.02, own, recovery=0.3)
    # positive drift: we are more likely to be owed money, so CVA exceeds DVA at equal credit
    assert unilateral_cva(times, profile.expected_exposure, 0.02, own, recovery=0.3) > got
    # a symmetric position (zero drift) with equal credit quality has CVA = DVA
    sym = forward_exposure_profile(times, 0.2)
    assert unilateral_cva(times, sym.expected_exposure, 0.02, own) == pytest.approx(
        unilateral_dva(times, sym.expected_negative_exposure, 0.02, own), abs=1e-16
    )


# ----------------------------------------------------------------------------- EPE
def test_epe_and_effective_epe_by_hand():
    times = [0.0, 0.25, 0.5, 0.75, 1.0, 2.0]
    ee = [0.0, 4.0, 6.0, 5.0, 3.0, 1.0]
    # trapezoid area: 0.25*(2 + 5 + 5.5 + 4) + 1*2 = 6.125 over 2 years
    assert expected_positive_exposure(times, ee) == pytest.approx(6.125 / 2.0, abs=1e-15)
    # effective EE is the running maximum
    assert effective_expected_exposure(ee) == [0.0, 4.0, 6.0, 6.0, 6.0, 6.0]
    # Basel effective EPE over the first year: (4 + 6 + 6 + 6) * 0.25 / 1 = 5.5
    assert effective_epe(times, ee) == pytest.approx(5.5, abs=1e-15)
    # a horizon inside a step: EE(0.6) = 6 - 0.4 = 5.6 by linear interpolation, effective 6;
    # (4*0.25 + 6*0.25 + 6*0.1) / 0.6 = 3.1 / 0.6
    assert effective_epe(times, ee, horizon=0.6) == pytest.approx(3.1 / 0.6, abs=1e-15)
    # a netting set shorter than the horizon is averaged over its own life
    assert effective_epe(times[:3], ee[:3]) == pytest.approx((4 * 0.25 + 6 * 0.25) / 0.5, abs=1e-15)
    # for a profile that never falls, effective EE is EE and the right-point sum is at least
    # the trapezoid average
    rising = [0.0, 1.0, 2.0, 3.0, 4.0]
    grid = [0.0, 0.25, 0.5, 0.75, 1.0]
    assert effective_expected_exposure(rising) == rising
    assert effective_epe(grid, rising) == pytest.approx(2.5, abs=1e-15)
    assert effective_epe(grid, rising) >= expected_positive_exposure(grid, rising)
    # a constant profile: every measure equals the constant
    assert expected_positive_exposure(grid, [3.0] * 5) == pytest.approx(3.0, abs=1e-15)
    assert effective_epe(grid, [3.0] * 5) == pytest.approx(3.0, abs=1e-15)


# ----------------------------------------------------------------- analytic exposures
def test_normal_expected_exposure():
    # independent method: quadrature of max(x, 0) against the normal density
    for mean, std in [(0.0, 1.0), (0.7, 2.0), (-1.5, 0.8), (3.0, 0.1)]:
        want = quad(lambda x, m=mean, s=std: x * normal_pdf((x - m) / s) / s, 0.0, mean + 12 * std)
        assert normal_expected_exposure(mean, std) == pytest.approx(want, abs=1e-10)
    # closed form at zero mean: std / sqrt(2 pi)
    assert normal_expected_exposure(0.0, 2.0) == pytest.approx(
        2.0 / math.sqrt(2 * math.pi), abs=1e-15
    )
    # identity: E[max(X,0)] - E[max(-X,0)] = E[X]
    diff = normal_expected_exposure(0.7, 2.0) - normal_expected_exposure(-0.7, 2.0)
    assert diff == pytest.approx(0.7, abs=1e-15)
    # documented limit: no uncertainty
    assert normal_expected_exposure(1.5, 0.0) == 1.5
    assert normal_expected_exposure(-1.5, 0.0) == 0.0


def test_forward_exposure_profile():
    times = [0.0, 0.5, 1.0, 4.0]
    p = forward_exposure_profile(times, 0.3, notional=10.0)
    assert p.times == tuple(times)
    # closed form with zero mean: notional * vol * sqrt(t / (2 pi)); EE = ENE by symmetry
    for t, ee, ene in zip(times, p.expected_exposure, p.expected_negative_exposure, strict=True):
        assert ee == pytest.approx(10.0 * 0.3 * math.sqrt(t / (2 * math.pi)), abs=1e-15)
        assert ene == pytest.approx(ee, abs=1e-15)
    # identity: EE - ENE = E[V_t] = notional * (initial_value + drift * t)
    q = forward_exposure_profile(times, 0.3, drift=0.08, initial_value=-0.1, notional=10.0)
    for t, ee, ene in zip(times, q.expected_exposure, q.expected_negative_exposure, strict=True):
        assert ee - ene == pytest.approx(10.0 * (-0.1 + 0.08 * t), abs=1e-14)
    assert q.expected_exposure[0] == 0.0  # out of the money and no time elapsed
    assert q.expected_negative_exposure[0] == pytest.approx(1.0, abs=1e-15)
    # independent method: Monte Carlo of max(V_t, 0) at t = 4, 3 standard errors
    rng = random.Random(8)
    draws = [
        max(10.0 * (-0.1 + 0.08 * 4.0 + 0.3 * 2.0 * rng.gauss(0.0, 1.0)), 0.0)
        for _ in range(40_000)
    ]
    mean = math.fsum(draws) / len(draws)
    se = math.sqrt(math.fsum((d - mean) ** 2 for d in draws) / (len(draws) - 1) / len(draws))
    assert abs(q.expected_exposure[3] - mean) <= 3.0 * se


def test_swap_exposure_profile_shape():
    maturity, vol = 6.0, 0.012
    times = [maturity * i / 600 for i in range(601)]
    p = swap_exposure_profile(times, maturity, vol, notional=1e6)
    ee = p.expected_exposure
    # closed form at zero moneyness
    assert ee[100] == pytest.approx(1e6 * 5.0 * vol * math.sqrt(1.0 / (2 * math.pi)), abs=1e-9)
    # zero at both ends, peak at maturity / 3 (maximum of (T - t) sqrt(t))
    assert ee[0] == 0.0
    assert ee[-1] == 0.0
    assert ee.index(max(ee)) == 200
    assert max(ee) == pytest.approx(
        1e6 * (2 * maturity / 3) * vol * math.sqrt(maturity / 3 / (2 * math.pi)), abs=1e-9
    )
    assert p.expected_negative_exposure == ee  # symmetric at zero moneyness
    # an in-the-money swap: EE - ENE = notional * (T - t) * moneyness
    q = swap_exposure_profile(times, maturity, vol, moneyness=0.005, notional=1e6)
    for i in (0, 150, 450):
        gap = q.expected_exposure[i] - q.expected_negative_exposure[i]
        assert gap == pytest.approx(1e6 * (maturity - times[i]) * 0.005, abs=1e-8)
    assert q.expected_exposure[0] == pytest.approx(1e6 * maturity * 0.005, abs=1e-9)


# --------------------------------------------------------------------- option closed check
def test_option_cva_closed_form_matches_the_exposure_profile():
    s0, k, t, r, sig = 100.0, 105.0, 2.0, 0.03, 0.25
    v0 = bs_price(s0, k, t, r, sig)
    # the undiscounted expected exposure of a bought option is E[C(S_u, T - u)] = v0 exp(r u)
    # (the discounted price is a martingale); checked here at u = 0.8 by integrating the
    # Black-Scholes price over the lognormal density of S_u
    u = 0.8

    def integrand(z: float) -> float:
        s_u = s0 * math.exp((r - 0.5 * sig * sig) * u + sig * math.sqrt(u) * z)
        return bs_price(s_u, k, t - u, r, sig) * normal_pdf(z)

    assert quad(integrand, -10.0, 10.0) == pytest.approx(v0 * math.exp(r * u), abs=1e-9)
    # so the general grid formula with EE(u) = v0 exp(r u) must equal the closed form
    # (1 - R) v0 PD(T): D(u) EE(u) is constant, the trapezoid is exact and the sum telescopes
    times = [0.0, 0.3, 0.8, 1.0, 1.7, 2.0]
    ee = [v0 * math.exp(r * x) for x in times]
    grid_value = unilateral_cva(times, ee, r, CURVE, recovery=0.4)
    closed = option_cva(v0, t, CURVE, recovery=0.4)
    assert closed == pytest.approx(0.6 * v0 * (1.0 - CURVE.survival(2.0)), abs=1e-15)
    assert grid_value == pytest.approx(closed, abs=1e-14)
    # the result does not depend on the discount curve
    ee_curved = [v0 / curved_discount(x) for x in times]
    assert unilateral_cva(times, ee_curved, curved_discount, CURVE) == pytest.approx(
        closed, abs=1e-14
    )
    assert option_cva(v0, t, HazardCurve.flat(0.0)) == 0.0


def test_far_out_of_the_money_exposure_is_never_negative():
    # Regression: mean N(d) + std n(d) cancels for d far below zero and rounding once gave
    # -5e-324, which unilateral_cva then rejected as a negative exposure.  Identity:
    # E[max(X, 0)] >= 0.
    for std in (0.02 * math.sqrt(k / 52) for k in range(1, 261)):
        assert normal_expected_exposure(-1.0, std) >= 0.0
    times = [k / 52 for k in range(261)]
    p = forward_exposure_profile(times, 0.02, initial_value=-1.0)
    assert min(p.expected_exposure) == 0.0
    assert max(p.expected_exposure) < 1e-100
    # the profile is accepted, and an exposure this small has no measurable CVA
    value = unilateral_cva(p.times, p.expected_exposure, 0.03, HazardCurve.flat(0.02))
    assert 0.0 <= value < 1e-100


def test_validation_errors():
    ee = [1.0, 1.0, 1.0]
    times = [0.0, 1.0, 2.0]
    with pytest.raises(ValueError, match="times must start at 0"):
        unilateral_cva([0.5, 1.0, 2.0], ee, 0.03, CURVE)
    with pytest.raises(ValueError, match="times must be non-negative and strictly increasing"):
        unilateral_cva([0.0, 2.0, 1.0], ee, 0.03, CURVE)
    with pytest.raises(ValueError, match="equal length"):
        unilateral_cva(times, ee[:2], 0.03, CURVE)
    with pytest.raises(ValueError, match="expected_exposure must be non-negative"):
        unilateral_cva(times, [1.0, -1.0, 1.0], 0.03, CURVE)
    with pytest.raises(ValueError, match="expected_negative_exposure must be non-negative"):
        unilateral_dva(times, [1.0, -1.0, 1.0], 0.03, CURVE)
    with pytest.raises(ValueError, match=r"recovery must lie in \[0, 1\]"):
        unilateral_cva(times, ee, 0.03, CURVE, recovery=1.5)
    with pytest.raises(ValueError, match="curve must be a HazardCurve"):
        unilateral_cva(times, ee, 0.03, 0.02)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="discount must be a finite number"):
        unilateral_cva(times, ee, math.inf, CURVE)
    with pytest.raises(ValueError, match="times needs at least 2 observations"):
        expected_positive_exposure([0.0], [1.0])
    with pytest.raises(ValueError, match="expected_exposure must contain only finite numbers"):
        effective_expected_exposure([1.0, math.nan])
    with pytest.raises(ValueError, match="horizon must be positive"):
        effective_epe(times, ee, horizon=0.0)
    with pytest.raises(ValueError, match="std must be non-negative"):
        normal_expected_exposure(0.0, -1.0)
    with pytest.raises(ValueError, match="volatility must be non-negative"):
        forward_exposure_profile(times, -0.1)
    with pytest.raises(ValueError, match="times must not exceed maturity"):
        swap_exposure_profile(times, 1.5, 0.01)
    with pytest.raises(ValueError, match="rate_vol must be non-negative"):
        swap_exposure_profile(times, 2.0, -0.01)
    with pytest.raises(ValueError, match="option_value must be non-negative"):
        option_cva(-1.0, 1.0, CURVE)
    with pytest.raises(ValueError, match="maturity must be positive"):
        option_cva(1.0, 0.0, CURVE)
