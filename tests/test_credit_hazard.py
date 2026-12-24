"""Hazard curve, CDS legs, bootstrap, risky bond and implied-spread tests."""

import math

import pytest

from vietquant.credit.hazard import (
    HazardCurve,
    bond_implied_hazard,
    bond_z_spread,
    bootstrap_hazard_curve,
    cds_mtm,
    cds_par_spread,
    cds_premium_leg,
    cds_protection_leg,
    cds_risky_annuity,
    cds_upfront,
    credit_triangle_hazard,
    credit_triangle_spread,
    risky_bond_price,
    risky_zero_price,
)
from vietquant.numerics import quad

CURVE = HazardCurve((1.0, 3.0, 5.0), (0.01, 0.02, 0.04))


def curved_discount(t: float) -> float:
    """Upward-sloping zero curve: zero rate 2% + 0.2% per year (forward rate 2% + 0.4% t)."""
    return math.exp(-(0.02 + 0.002 * t) * t)


# ----------------------------------------------------------------------------- the curve
def test_hazard_curve_survival_by_hand():
    # hand calculation: cumulative hazard is 0.01*1, +0.02*2, +0.04*2 at the nodes
    assert CURVE.survival(0.0) == 1.0
    assert CURVE.survival(0.5) == pytest.approx(math.exp(-0.005), abs=1e-15)
    assert CURVE.survival(1.0) == pytest.approx(math.exp(-0.01), abs=1e-15)
    assert CURVE.survival(2.0) == pytest.approx(math.exp(-0.03), abs=1e-15)
    assert CURVE.survival(5.0) == pytest.approx(math.exp(-0.13), abs=1e-15)
    # documented flat extrapolation of the last hazard rate
    assert CURVE.survival(7.0) == pytest.approx(math.exp(-0.21), abs=1e-15)
    assert CURVE.cumulative_hazard(4.0) == pytest.approx(0.09, abs=1e-15)
    # hazard is left-continuous: the node belongs to the interval that ends there
    assert [CURVE.hazard(t) for t in (0.0, 1.0, 1.0001, 3.0, 4.0, 5.0, 9.0)] == [
        0.01,
        0.01,
        0.02,
        0.02,
        0.04,
        0.04,
        0.04,
    ]
    assert CURVE.default_probability(2.0) == pytest.approx(1.0 - math.exp(-0.03), abs=1e-15)
    # default_probability keeps relative precision for tiny hazards (expm1)
    assert HazardCurve.flat(1e-12).default_probability(1.0) == pytest.approx(1e-12, rel=1e-10)


def test_default_density_integrates_to_default_probability():
    # identity: integral of h(t) S(t) over [a, b] is S(a) - S(b); split at the nodes
    total = quad(CURVE.default_density, 0.0, 1.0) + quad(CURVE.default_density, 1.0, 3.0)
    total += quad(CURVE.default_density, 3.0, 4.5)
    assert total == pytest.approx(CURVE.default_probability(4.5), abs=1e-12)
    assert CURVE.default_density(2.0) == pytest.approx(0.02 * math.exp(-0.03), abs=1e-15)


def test_conditional_default_probability():
    # identity: 1 - S(t2)/S(t1); only the hazard between the two times matters
    got = CURVE.conditional_default_probability(2.0, 4.0)
    assert got == pytest.approx(1.0 - CURVE.survival(4.0) / CURVE.survival(2.0), abs=1e-15)
    assert got == pytest.approx(1.0 - math.exp(-(0.02 + 0.04)), abs=1e-15)
    assert CURVE.conditional_default_probability(2.0, 2.0) == 0.0
    assert CURVE.conditional_default_probability(0.0, 3.0) == CURVE.default_probability(3.0)
    # chain rule: S(0,4) = S(0,2) S(2,4)
    chain = (1.0 - CURVE.default_probability(2.0)) * (1.0 - got)
    assert chain == pytest.approx(CURVE.survival(4.0), abs=1e-15)


def test_hazard_curve_is_immutable_and_validated():
    flat = HazardCurve.flat(0.03)
    assert flat == HazardCurve((1.0,), (0.03,))
    assert HazardCurve([1.0, 2.0], [0.1, 0.2]).times == (1.0, 2.0)  # lists become tuples
    with pytest.raises(AttributeError):
        flat.hazards = (0.5,)  # type: ignore[misc]
    with pytest.raises(ValueError, match="times must be positive and strictly increasing"):
        HazardCurve((0.0, 1.0), (0.1, 0.1))
    with pytest.raises(ValueError, match="times must be positive and strictly increasing"):
        HazardCurve((2.0, 1.0), (0.1, 0.1))
    with pytest.raises(ValueError, match="hazards must be non-negative"):
        HazardCurve((1.0,), (-0.1,))
    with pytest.raises(ValueError, match="equal length"):
        HazardCurve((1.0, 2.0), (0.1,))
    with pytest.raises(ValueError, match="hazards must contain only finite numbers"):
        HazardCurve((1.0,), (math.nan,))
    with pytest.raises(ValueError, match="t must be non-negative"):
        flat.survival(-1.0)
    with pytest.raises(ValueError, match="t2 must not be earlier than t1"):
        flat.conditional_default_probability(2.0, 1.0)


# ----------------------------------------------------------------------------------- CDS
def test_credit_triangle_is_exact_for_continuous_premium_and_flat_hazard():
    # identity: with a flat hazard and a continuously paid premium both legs share the
    # integral of D(t) S(t), so par spread = hazard * (1 - recovery) for any discount curve
    for h, rec in [(0.02, 0.4), (0.15, 0.25), (1e-5, 0.0)]:
        curve = HazardCurve.flat(h)
        for disc in (0.05, -0.01, curved_discount):
            s = cds_par_spread(curve, 7.3, disc, recovery=rec, frequency=None)
            assert s == pytest.approx(h * (1.0 - rec), abs=1e-15)
        assert credit_triangle_spread(h, rec) == pytest.approx(h * (1.0 - rec), abs=0)
        assert credit_triangle_hazard(h * (1.0 - rec), rec) == pytest.approx(h, rel=1e-15)
    # quarterly premium with accrual on default: the triangle is an approximation, a little
    # high because premiums are paid in arrears (here by about 0.6%)
    quarterly = cds_par_spread(HazardCurve.flat(0.02), 5.0, 0.05)
    assert quarterly == pytest.approx(0.012, rel=0.01)
    assert quarterly > 0.012


def test_hull_cds_valuation_example():
    # Worked example: hazard rate 2% a year, 5-year CDS, annual premiums in arrears, risk-free
    # rate 5% (continuous), recovery 40%, defaults placed halfway through each year.  The
    # mid-year sums computed below give PV of scheduled payments 4.0728 per unit spread, PV of
    # the payoff 0.0506, PV of the accrual payment 0.0422 per unit spread and a spread of
    # about 123 basis points.  (These are the inputs of the CDS valuation example in Hull,
    # Options, Futures, and Other Derivatives; the printed figures were not looked up.)
    curve = HazardCurve.flat(0.02)
    # the mid-year discretisation, computed here so the figures are self-checking
    surv = [math.exp(-0.02 * t) for t in range(6)]
    pay = math.fsum(surv[t] * math.exp(-0.05 * t) for t in range(1, 6))
    mid = [(surv[t - 1] - surv[t]) * math.exp(-0.05 * (t - 0.5)) for t in range(1, 6)]
    assert pay == pytest.approx(4.0728, abs=5e-5)
    assert 0.6 * math.fsum(mid) == pytest.approx(0.0506, abs=5e-5)
    assert 0.5 * math.fsum(mid) == pytest.approx(0.0422, abs=5e-5)
    # this module: the scheduled payments are the same sum
    coupons = cds_risky_annuity(curve, 5.0, 0.05, frequency=1, accrual_on_default=False)
    assert coupons == pytest.approx(pay, abs=1e-14)
    # the protection leg integrates over the default time instead of using mid-year points;
    # the two differ by 3e-5 of the leg, below 4 decimals
    assert cds_protection_leg(curve, 5.0, 0.05) == pytest.approx(0.0506, abs=5e-5)
    # accrual: the continuous integral gives 0.0417 against the mid-year 0.0422 (the mean
    # default time within a year is slightly before the middle once discounting and survival
    # are applied)
    accrual = cds_risky_annuity(curve, 5.0, 0.05, frequency=1) - coupons
    assert accrual == pytest.approx(0.0422, abs=6e-4)
    # spread: 123 basis points to 4 decimals
    assert cds_par_spread(curve, 5.0, 0.05, frequency=1) == pytest.approx(0.0123, abs=5e-5)


def test_cds_legs_match_quantlib():
    # QuantLib 1.44, IntegralCdsEngine, CreditDefaultSwap(Protection.Buyer, notional 1), flat
    # hazard (FlatHazardRate) and flat continuous rate (FlatForward), both on Thirty360
    # (BondBasis) so that year fractions are exact multiples of 1/360; NullCalendar,
    # Unadjusted, backward schedule from 2024-03-20, protection from the trade date,
    # paysAtDefaultTime=True.  The engine's rectangle rule has a first-order step bias, so the
    # frozen numbers are the Richardson extrapolation 2*value(1 day) - value(2 days); the
    # 2-day/4-day extrapolation agrees with it to 3e-8, which sets the tolerance.
    cases = [
        # hazard, rate, recovery, years, frequency, coupon, premium leg, protection leg
        (0.02, 0.05, 0.40, 5.0, 1, 0.01, 0.0411450691841428, 0.050624790046862225),
        (0.02, 0.05, 0.40, 5.0, 4, 0.01, 0.04192455072690695, 0.0506247863702441),
        (0.035, 0.03, 0.25, 7.0, 2, 0.05, 0.27909676579223136, 0.1476265888454993),
    ]
    for h, r, rec, years, freq, coupon, premium, protection in cases:
        curve = HazardCurve.flat(h)
        got = cds_premium_leg(curve, years, coupon, r, frequency=freq)
        assert got == pytest.approx(premium, abs=5e-7)
        assert cds_protection_leg(curve, years, r, recovery=rec) == pytest.approx(
            protection, abs=5e-7
        )
    # without accrual on default the premium leg has no integral and QuantLib needs no
    # extrapolation: couponLegNPV = 0.2766492208915356 (settlesAccrual=False)
    no_accrual = cds_premium_leg(
        HazardCurve.flat(0.035), 7.0, 0.05, 0.03, frequency=2, accrual_on_default=False
    )
    assert no_accrual == pytest.approx(0.2766492208915356, abs=1e-13)


def test_legs_against_direct_quadrature_with_a_curved_discount_curve():
    # independent method: adaptive Gauss-Kronrod on the defining integrals, node by node
    maturity, rec = 4.5, 0.35

    def integrand(t: float) -> float:
        return curved_discount(t) * CURVE.default_density(t)

    pieces = [(0.0, 1.0), (1.0, 3.0), (3.0, 4.5)]
    protection = (1.0 - rec) * math.fsum(quad(integrand, a, b) for a, b in pieces)
    # the module interpolates the discount factor log-linearly inside each step, so the error
    # falls with the square of the step: about 1e-7 relative at 24 steps a year
    coarse = cds_protection_leg(CURVE, maturity, curved_discount, recovery=rec, steps_per_year=4)
    fine = cds_protection_leg(CURVE, maturity, curved_discount, recovery=rec, steps_per_year=96)
    default = cds_protection_leg(CURVE, maturity, curved_discount, recovery=rec)
    assert default == pytest.approx(protection, rel=1e-6)
    assert fine == pytest.approx(protection, rel=1e-7)
    assert abs(fine - protection) < abs(coarse - protection)
    # premium leg: scheduled coupons plus the accrual integral over each period
    times = [0.5, 1.5, 2.5, 3.5, 4.5]  # annual, counted back from maturity: short first period
    coupons, accrual, start = 0.0, 0.0, 0.0
    for t in times:
        coupons += (t - start) * curved_discount(t) * CURVE.survival(t)
        cuts = sorted({start, t, *(n for n in CURVE.times if start < n < t)})
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            accrual += quad(lambda u, s=start: (u - s) * integrand(u), a, b)
        start = t
    got = cds_risky_annuity(CURVE, maturity, curved_discount, frequency=1, steps_per_year=96)
    assert got == pytest.approx(coupons + accrual, rel=1e-7)
    clean = cds_risky_annuity(
        CURVE, maturity, curved_discount, frequency=1, accrual_on_default=False
    )
    assert clean == pytest.approx(coupons, abs=1e-13)
    # continuous premium annuity is the integral of D(t) S(t)
    cont = quad(lambda u: curved_discount(u) * CURVE.survival(u), 0.0, maturity)
    assert cds_risky_annuity(
        CURVE, maturity, curved_discount, frequency=None, steps_per_year=96
    ) == pytest.approx(cont, rel=1e-7)


def test_flat_rate_and_equivalent_callable_agree():
    # identity: a flat rate given as a number or as exp(-r t) is the same curve; the callable
    # goes through the refined grid, which is exact for a constant forward rate
    def flat(t: float) -> float:
        return math.exp(-0.04 * t)

    for freq in (None, 1, 4):
        a = cds_par_spread(CURVE, 4.5, 0.04, frequency=freq)
        b = cds_par_spread(CURVE, 4.5, flat, frequency=freq)
        assert a == pytest.approx(b, abs=1e-15)
    # zero hazard: no protection value and a risk-free annuity
    zero = HazardCurve.flat(0.0)
    assert cds_protection_leg(zero, 5.0, 0.04) == 0.0
    annuity = math.fsum(0.25 * math.exp(-0.04 * 0.25 * i) for i in range(1, 21))
    assert cds_risky_annuity(zero, 5.0, 0.04) == pytest.approx(annuity, abs=1e-14)


def test_upfront_par_spread_and_mtm_are_consistent():
    kw = {"recovery": 0.3, "frequency": 4}
    par = cds_par_spread(CURVE, 5.0, curved_discount, **kw)
    annuity = cds_risky_annuity(CURVE, 5.0, curved_discount, frequency=4)
    protection = cds_protection_leg(CURVE, 5.0, curved_discount, recovery=0.3)
    # identity: par spread is the ratio of the legs, and the upfront at the par spread is zero
    assert par == pytest.approx(protection / annuity, abs=1e-15)
    assert cds_upfront(CURVE, 5.0, par, curved_discount, **kw) == pytest.approx(0.0, abs=1e-15)
    assert cds_premium_leg(CURVE, 5.0, par, curved_discount, frequency=4) == pytest.approx(
        protection, abs=1e-15
    )
    # identity: upfront = (par - coupon) * risky annuity, for a standard 100 or 500 bp coupon
    for coupon in (0.01, 0.05):
        up = cds_upfront(CURVE, 5.0, coupon, curved_discount, **kw)
        assert up == pytest.approx((par - coupon) * annuity, abs=1e-15)
        assert (up > 0.0) == (par > coupon)
    # mark-to-market: buyer and seller are opposite and scale with notional
    buyer = cds_mtm(CURVE, 5.0, 0.01, curved_discount, notional=1e7, **kw)
    seller = cds_mtm(CURVE, 5.0, 0.01, curved_discount, notional=1e7, side="seller", **kw)
    assert buyer == pytest.approx(1e7 * (par - 0.01) * annuity, rel=1e-13)
    assert seller == -buyer
    # a contract struck at today's par spread is worth nothing
    assert cds_mtm(CURVE, 5.0, par, curved_discount, **kw) == pytest.approx(0.0, abs=1e-15)


def test_bootstrap_reprices_every_input_spread():
    maturities = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
    spreads = [0.0040, 0.0050, 0.0065, 0.0080, 0.0110, 0.0130, 0.0150]
    for disc in (0.03, curved_discount):
        for kw in (
            {"recovery": 0.4, "frequency": 4},
            {"recovery": 0.25, "frequency": 2, "accrual_on_default": False},
            {"recovery": 0.4, "frequency": None},
        ):
            curve = bootstrap_hazard_curve(maturities, spreads, disc, **kw)
            assert curve.times == tuple(maturities)
            for m, s in zip(maturities, spreads, strict=True):
                # round trip: acceptance requires 1e-10; Brent stops at 1e-16 on the hazard
                assert cds_par_spread(curve, m, disc, **kw) == pytest.approx(s, abs=1e-13)


def test_bootstrap_recovers_a_known_curve_and_rejects_inconsistent_quotes():
    # round trip: spreads generated from a known piecewise-constant curve give it back
    spreads = [cds_par_spread(CURVE, m, 0.02) for m in CURVE.times]
    got = bootstrap_hazard_curve(CURVE.times, spreads, 0.02)
    for a, b in zip(got.hazards, CURVE.hazards, strict=True):
        assert a == pytest.approx(b, abs=1e-12)
    # a flat spread curve with continuous premium gives the credit-triangle hazard everywhere
    flat = bootstrap_hazard_curve([1.0, 5.0, 10.0], [0.012] * 3, 0.03, frequency=None)
    for h in flat.hazards:
        assert h == pytest.approx(0.02, abs=1e-13)
    # a zero spread is a zero hazard
    assert bootstrap_hazard_curve([1.0], [0.0], 0.03).hazards == (0.0,)
    # a 5-year spread far below the 1-year spread needs a negative forward hazard
    with pytest.raises(ValueError, match=r"spreads\[1\] at maturity 5.0 needs a negative hazard"):
        bootstrap_hazard_curve([1.0, 5.0], [0.05, 0.005], 0.03)
    with pytest.raises(ValueError, match="maturities must be positive and strictly increasing"):
        bootstrap_hazard_curve([5.0, 1.0], [0.01, 0.01], 0.03)
    with pytest.raises(ValueError, match="spreads must be non-negative"):
        bootstrap_hazard_curve([1.0], [-0.01], 0.03)
    with pytest.raises(ValueError, match="equal length"):
        bootstrap_hazard_curve([1.0, 2.0], [0.01], 0.03)


# --------------------------------------------------------------------------------- bonds
def test_risky_zero_closed_forms():
    h, r, t = 0.03, 0.04, 6.0
    curve = HazardCurve.flat(h)
    # identity: zero recovery -> D(T) S(T)
    assert risky_zero_price(curve, t, r) == pytest.approx(math.exp(-(h + r) * t), abs=1e-15)
    # closed form for a flat hazard and rate with recovery of face at default:
    # exp(-(h+r)T) + R h / (h + r) (1 - exp(-(h+r)T))
    want = math.exp(-(h + r) * t) + 0.4 * h / (h + r) * (1.0 - math.exp(-(h + r) * t))
    assert risky_zero_price(curve, t, r, recovery=0.4) == pytest.approx(want, abs=1e-15)
    assert risky_zero_price(curve, t, r, recovery=0.4, face=100.0) == pytest.approx(
        100.0 * want, abs=1e-13
    )
    # no default risk -> the discount factor, also on a curved discount curve
    assert risky_zero_price(HazardCurve.flat(0.0), t, curved_discount, recovery=0.4) == (
        pytest.approx(curved_discount(t), abs=1e-15)
    )


def test_risky_bond_price_identities():
    h, r, t, c = 0.025, 0.035, 5.0, 0.06
    curve = HazardCurve.flat(h)
    # identity: with zero recovery each promised cash flow is discounted at r + h
    promised = math.fsum(0.5 * c * math.exp(-(r + h) * 0.5 * i) for i in range(1, 11))
    promised += math.exp(-(r + h) * t)
    assert risky_bond_price(curve, t, c, r, recovery=0.0) == pytest.approx(promised, abs=1e-15)
    # identity: bond = coupon strip + principal + recovery leg, each priced by another function
    annuity = cds_risky_annuity(curve, t, r, frequency=2, accrual_on_default=False)
    recovery_leg = cds_protection_leg(curve, t, r, recovery=0.0)  # unit loss paid at default
    want = 100.0 * (c * annuity + math.exp(-(r + h) * t) + 0.4 * recovery_leg)
    got = risky_bond_price(curve, t, c, r, recovery=0.4, face=100.0)
    assert got == pytest.approx(want, abs=1e-12)
    # recovery raises the price, default risk lowers it
    assert risky_bond_price(curve, t, c, r, recovery=0.0) < got / 100.0
    assert got / 100.0 < risky_bond_price(HazardCurve.flat(0.0), t, c, r)
    # between coupon dates: maturity 2.25 years, semi-annual -> five full coupons, the first at
    # 0.25 (the dirty price of the promised flows; it used to pay a 0.25-year stub)
    full = risky_bond_price(HazardCurve.flat(0.0), 2.25, c, 0.0)
    assert full == pytest.approx(1.0 + 5 * c / 2, abs=1e-15)


def test_risky_bond_between_coupon_dates_is_the_dirty_price():
    # 6% semi-annual bond with 4.75 years left: full coupons of 3 at 0.25, 0.75, ..., 4.75.
    # Closed forms for a flat hazard h and rate r: each promised flow is discounted at r + h,
    # and the recovery leg is R * h / (r + h) * (1 - exp(-(r + h) T)).
    r, t, c, face = 0.05, 4.75, 0.06, 100.0
    times = [0.25 + 0.5 * i for i in range(10)]

    def closed_form(h: float, rec: float) -> float:
        k = r + h
        return face * (
            math.fsum(c / 2 * math.exp(-k * ti) for ti in times)
            + math.exp(-k * t)
            + (rec * h / k * -math.expm1(-k * t))
        )

    for h, rec in [(0.0, 0.4), (0.03, 0.0), (0.03, 0.4)]:
        got = risky_bond_price(HazardCurve.flat(h), t, c, r, recovery=rec, face=face)
        assert got == pytest.approx(closed_form(h, rec), rel=1e-14)
    # the market dirty price of the default-free bond has zero spread (the stub convention gave
    # -33.6 bp), and a dirty price at hazard 3% gives back 3%
    assert bond_z_spread(closed_form(0.0, 0.0), t, c, r, face=face) == pytest.approx(0.0, abs=1e-12)
    implied = bond_implied_hazard(closed_form(0.03, 0.4), t, c, r, face=face)
    assert implied == pytest.approx(0.03, abs=1e-12)


def test_implied_hazard_and_z_spread_round_trips():
    r, t, c = 0.03, 7.0, 0.05
    for h, rec in [(0.01, 0.4), (0.08, 0.4), (0.3, 0.0), (0.0, 0.2)]:
        price = risky_bond_price(HazardCurve.flat(h), t, c, curved_discount, recovery=rec)
        # round trip: price -> hazard
        got = bond_implied_hazard(price, t, c, curved_discount, recovery=rec)
        assert got == pytest.approx(h, abs=1e-12)
    # identity: with zero recovery the bond is discounted at zero rate + hazard, so the
    # Z-spread equals the flat hazard rate
    price0 = risky_bond_price(HazardCurve.flat(0.045), t, c, curved_discount, recovery=0.0)
    assert bond_z_spread(price0, t, c, curved_discount) == pytest.approx(0.045, abs=1e-13)
    assert bond_implied_hazard(price0, t, c, curved_discount, recovery=0.0) == pytest.approx(
        0.045, abs=1e-12
    )
    # with recovery the Z-spread is below the hazard and near hazard * (1 - recovery)
    price_r = risky_bond_price(HazardCurve.flat(0.045), t, c, r, recovery=0.4)
    z = bond_z_spread(price_r, t, c, r)
    assert z < 0.045
    assert z == pytest.approx(credit_triangle_spread(0.045, 0.4), rel=0.1)
    # round trip on the Z-spread itself, including a bond richer than the curve (z < 0)
    flows = [(0.5 * i, 0.5 * c * 100.0) for i in range(1, 15)] + [(t, 100.0)]
    for z_true in (-0.004, 0.0, 0.0123):
        price = math.fsum(cf * math.exp(-(r + z_true) * u) for u, cf in flows)
        assert bond_z_spread(price, t, c, r, face=100.0) == pytest.approx(z_true, abs=1e-13)


def test_implied_hazard_on_a_non_monotone_price_curve():
    # Regression: a 30-year 1% bond at a 5% rate with 40% recovery.  The coupon is below
    # recovery * rate, so the model price falls from the default-free value, reaches a
    # minimum and rises back towards the recovery value 0.4, which is above the default-free
    # value.  Oracle: the module's own pricer.
    def price(h: float) -> float:
        return risky_bond_price(HazardCurve.flat(h), 30.0, 0.01, 0.05)

    free = price(0.0)
    low = min(price(0.001 * k) for k in range(1, 300))
    assert low < free < price(1.5) < 0.4
    # a hazard rate on the falling branch is recovered
    for h in (0.002, 0.01, 0.03):
        assert price(h) > price(h + 1e-4)  # still falling here
        assert bond_implied_hazard(price(h), 30.0, 0.01, 0.05) == pytest.approx(h, abs=1e-12)
    # the price at h = 0.3 (rising branch) has two solutions: the documented choice is the
    # smaller one, on the falling branch, and it reprices
    target = price(0.3)
    root = bond_implied_hazard(target, 30.0, 0.01, 0.05)
    assert root < 0.03
    assert price(root) == pytest.approx(target, abs=1e-14)
    # the price at h = 1.5 is above the default-free value: only the rising branch has it
    with pytest.raises(ValueError, match="rises with the hazard rate"):
        bond_implied_hazard(price(1.5), 30.0, 0.01, 0.05)
    # below the minimum there is no solution at all, and the message gives the minimum
    with pytest.raises(ValueError, match="price is below the lowest model price 0.33"):
        bond_implied_hazard(low - 0.01, 30.0, 0.01, 0.05)
    # the default-free price itself is a hazard rate of zero
    assert bond_implied_hazard(free, 30.0, 0.01, 0.05) == 0.0


def test_validation_errors():
    curve = HazardCurve.flat(0.02)
    with pytest.raises(ValueError, match="maturity must be positive"):
        cds_par_spread(curve, 0.0, 0.03)
    with pytest.raises(ValueError, match=r"recovery must lie in \[0, 1\)"):
        cds_protection_leg(curve, 5.0, 0.03, recovery=1.0)
    with pytest.raises(ValueError, match="frequency must be an integer"):
        cds_risky_annuity(curve, 5.0, 0.03, frequency=0)
    with pytest.raises(ValueError, match="steps_per_year must be an integer"):
        cds_risky_annuity(curve, 5.0, 0.03, steps_per_year=0)
    with pytest.raises(ValueError, match="curve must be a HazardCurve"):
        cds_par_spread(0.02, 5.0, 0.03)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="discount must be a finite number"):
        cds_par_spread(curve, 5.0, math.nan)
    with pytest.raises(ValueError, match="discount\\(t\\) must return a positive finite number"):
        cds_par_spread(curve, 5.0, lambda t: -1.0)
    with pytest.raises(ValueError, match="spread must be a finite number"):
        cds_premium_leg(curve, 5.0, math.inf, 0.03)
    with pytest.raises(ValueError, match="coupon must be a finite number"):
        cds_upfront(curve, 5.0, math.nan, 0.03)
    with pytest.raises(ValueError, match="side must be 'buyer' or 'seller'"):
        cds_mtm(curve, 5.0, 0.01, 0.03, side="long")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="hazard must be non-negative"):
        credit_triangle_spread(-0.01)
    with pytest.raises(ValueError, match="spread must be non-negative"):
        credit_triangle_hazard(-0.01)
    with pytest.raises(ValueError, match="coupon must be non-negative"):
        risky_bond_price(curve, 5.0, -0.01, 0.03)
    with pytest.raises(ValueError, match="face must be positive"):
        risky_zero_price(curve, 5.0, 0.03, face=0.0)
    # a price above the default-free value has no non-negative hazard
    rf = risky_bond_price(HazardCurve.flat(0.0), 5.0, 0.05, 0.03)
    with pytest.raises(ValueError, match="price is above the default-free value"):
        bond_implied_hazard(rf * 1.01, 5.0, 0.05, 0.03)
    # a price below the lowest value the model reaches (just under the recovery value)
    with pytest.raises(ValueError, match="price is below the lowest model price"):
        bond_implied_hazard(0.39, 5.0, 0.05, 0.03, recovery=0.4)
    with pytest.raises(ValueError, match="price must be positive"):
        bond_z_spread(0.0, 5.0, 0.05, 0.03)
    with pytest.raises(ValueError, match="no z-spread between -1 and 100"):
        bond_z_spread(1e9, 5.0, 0.05, 0.03)
