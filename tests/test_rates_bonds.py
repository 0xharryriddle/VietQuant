"""Day counts, bond price/yield/duration/convexity and bill quotations."""

import math
from datetime import date, datetime

import pytest

from vietquant.rates.bonds import (
    FixedCouponBond,
    accrued_interest,
    accrued_interest_dates,
    bill_price,
    bond_equivalent_yield,
    clean_price,
    convexity,
    dirty_price,
    discount_factor,
    discount_yield,
    dv01,
    macaulay_duration,
    modified_duration,
    money_market_yield,
    price_change_approximation,
    price_from_curve,
    rate_from_discount,
    year_fraction,
    yield_to_maturity,
    zero_coupon_price,
    zero_coupon_yield,
)
from vietquant.rates.curves import ZeroCurve

COMPOUNDINGS = ("continuous", "simple", "annual", "semiannual", "quarterly", "monthly", 3)


# ---------------------------------------------------------------------------------- day counts
def test_year_fraction_matches_quantlib():
    # QuantLib 1.44: Thirty360(Thirty360.USA), ActualActual(ActualActual.ISDA), Actual360(),
    # Actual365Fixed() .yearFraction(d1, d2); columns in that order.
    rows = [
        ((2024, 1, 31), (2024, 2, 29), 0.08055555555555556, 0.07923497267759566),
        ((2023, 2, 28), (2023, 8, 31), 0.5, 0.5041095890410959),
        ((2024, 2, 29), (2025, 2, 28), 1.0, 0.9977019237966914),
        ((2023, 11, 15), (2026, 3, 31), 2.3777777777777778, 2.372602739726027),
        ((2023, 12, 31), (2024, 1, 1), 0.002777777777777778, 0.0027397260273972603),
        ((2020, 2, 29), (2024, 2, 29), 4.0, 4.0),
        ((2023, 8, 31), (2024, 2, 29), 0.49722222222222223, 0.49818848716221276),
    ]
    for a, b, thirty, act_act in rows:
        d1, d2 = date(*a), date(*b)
        days = (d2 - d1).days
        assert year_fraction(d1, d2, "30/360") == pytest.approx(thirty, abs=1e-15)
        assert year_fraction(d1, d2, "ACT/ACT") == pytest.approx(act_act, abs=1e-15)
        # the two actual-day conventions are their definitions
        assert year_fraction(d1, d2, "ACT/360") == days / 360
        assert year_fraction(d1, d2) == days / 365


def test_year_fraction_sign_and_errors():
    d1, d2 = date(2024, 3, 15), date(2025, 9, 30)
    for conv in ("ACT/365F", "ACT/360", "30/360", "ACT/ACT"):
        # identity: swapping the dates flips the sign
        assert year_fraction(d2, d1, conv) == -year_fraction(d1, d2, conv)
        assert year_fraction(d1, d1, conv) == 0.0
    with pytest.raises(ValueError, match="unknown day count"):
        year_fraction(d1, d2, "ACT/ACT-ICMA")
    with pytest.raises(ValueError, match="start must be a datetime.date"):
        year_fraction("2024-01-01", d2)  # type: ignore[arg-type]


def test_datetimes_count_as_calendar_dates():
    # 18:00 on 1 Jan 2024 to 06:00 on 2 Jan 2024 is one calendar day in every convention
    # (2024 is a leap year: 1/366 under ACT/ACT ISDA).  ACT counts used to floor the 12 hours to
    # 0 days while 30/360 counted one day.
    a, b = datetime(2024, 1, 1, 18, 0), datetime(2024, 1, 2, 6, 0)
    want = {"ACT/365F": 1 / 365, "ACT/360": 1 / 360, "30/360": 1 / 360, "ACT/ACT": 1 / 366}
    for conv, value in want.items():
        assert year_fraction(a, b, conv) == pytest.approx(value, abs=1e-16)
    # across a year end ACT/ACT used to raise TypeError (date - datetime); 30 Dec 2023 to
    # 2 Jan 2025 is 2/365 + 1 + 1/365 under ISDA
    end = datetime(2025, 1, 2, 9, 30)
    assert year_fraction(datetime(2023, 12, 30, 23, 0), end, "ACT/ACT") == pytest.approx(
        2 / 365 + 1 + 1 / 365, abs=1e-15
    )
    # a date mixed with a datetime: 15 Jan to 15 Apr 2024 is three 30/360 months of 8% on 100
    assert accrued_interest_dates(
        0.08, date(2024, 1, 15), datetime(2024, 4, 15, 17, 0)
    ) == pytest.approx(2.0, abs=1e-14)


# ----------------------------------------------------------------------------- discount factors
def test_discount_factor_definitions_and_round_trip():
    # closed forms
    assert discount_factor(0.05, 2.0, "annual") == pytest.approx(1 / 1.05**2, abs=1e-15)
    assert discount_factor(0.05, 2.0, "semiannual") == pytest.approx(1.025**-4, abs=1e-15)
    assert discount_factor(0.05, 2.0, "continuous") == pytest.approx(math.exp(-0.1), abs=1e-15)
    assert discount_factor(0.05, 2.0, "simple") == pytest.approx(1 / 1.1, abs=1e-15)
    assert discount_factor(0.05, 2.0, 4) == discount_factor(0.05, 2.0, "quarterly")
    assert discount_factor(0.07, 0.0, "monthly") == 1.0
    # limit: frequent compounding tends to continuous compounding
    assert discount_factor(0.05, 2.0, 10**7) == pytest.approx(math.exp(-0.1), abs=1e-8)
    for comp in COMPOUNDINGS:
        df = discount_factor(0.0375, 3.3, comp)
        assert rate_from_discount(df, 3.3, comp) == pytest.approx(0.0375, abs=1e-14)


def test_discount_factor_errors():
    with pytest.raises(ValueError, match="rate must be a finite"):
        discount_factor(math.nan, 1.0)
    with pytest.raises(ValueError, match="t must be non-negative"):
        discount_factor(0.05, -1.0)
    with pytest.raises(ValueError, match="compounding"):
        discount_factor(0.05, 1.0, "weekly")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="compounding must be a positive integer"):
        discount_factor(0.05, 1.0, 0)
    with pytest.raises(ValueError, match="greater than -compounding"):
        discount_factor(-2.5, 1.0, "semiannual")
    with pytest.raises(ValueError, match="discount must be positive"):
        rate_from_discount(0.0, 1.0)
    with pytest.raises(ValueError, match="t must be positive"):
        rate_from_discount(0.9, 0.0)


# ---------------------------------------------------------------------------------------- bond
def test_cash_flows_regular_and_inside_a_period():
    bond = FixedCouponBond(0.10, 3.0, 2, 100.0)
    assert bond.cash_flows() == [
        (0.5, 5.0),
        (1.0, 5.0),
        (1.5, 5.0),
        (2.0, 5.0),
        (2.5, 5.0),
        (3.0, 105.0),
    ]
    assert bond.accrued_fraction() == 0.0 and accrued_interest(bond) == 0.0
    # 2.75 years left on a semi-annual bond: next coupon in 0.25y, half a period has elapsed
    seasoned = FixedCouponBond(0.10, 2.75, 2, 100.0)
    assert [t for t, _ in seasoned.cash_flows()] == [0.25, 0.75, 1.25, 1.75, 2.25, 2.75]
    assert seasoned.periods() == 6
    assert seasoned.accrued_fraction() == pytest.approx(0.5, abs=1e-15)
    assert accrued_interest(seasoned) == pytest.approx(2.5, abs=1e-13)
    zero = FixedCouponBond(0.0, 0.4, 1, 1000.0)
    assert zero.cash_flows() == [(0.4, 1000.0)]


def test_three_year_bond_continuous_yield_hand_calculation():
    # Hand calculation: 3-year 10% bond, semi-annual coupons of 5, yield 12% continuously
    # compounded.  Present values 5 e^(-0.12 t) for t = 0.5 .. 2.5 and 105 e^(-0.36):
    #   4.709 + 4.435 + 4.176 + 3.933 + 3.704 + 73.256 = 94.213
    # duration = sum(t * PV) / price = 2.653, convexity = sum(t^2 * PV) / price = 7.570.
    # (These are the inputs of a bond example in Hull, Options, Futures, and Other
    # Derivatives, as the author remembers it; the printed figures were not looked up here.
    # Every number above is our own arithmetic, which the assertions below recompute.)
    times = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    pvs = [c * math.exp(-0.12 * t) for t, c in zip(times, [5, 5, 5, 5, 5, 105], strict=True)]
    assert [round(v, 3) for v in pvs] == [4.709, 4.435, 4.176, 3.933, 3.704, 73.256]
    price = sum(pvs)
    duration = sum(t * v for t, v in zip(times, pvs, strict=True)) / price
    conv = sum(t * t * v for t, v in zip(times, pvs, strict=True)) / price
    assert (round(price, 3), round(duration, 3), round(conv, 3)) == (94.213, 2.653, 7.570)
    bond = FixedCouponBond(0.10, 3.0, 2, 100.0)
    assert dirty_price(bond, 0.12, compounding="continuous") == pytest.approx(price, abs=1e-12)
    assert macaulay_duration(bond, 0.12, compounding="continuous") == pytest.approx(
        duration, abs=1e-13
    )
    assert convexity(bond, 0.12, compounding="continuous") == pytest.approx(conv, abs=1e-13)
    # with continuous compounding modified and Macaulay duration coincide
    assert modified_duration(bond, 0.12, compounding="continuous") == macaulay_duration(
        bond, 0.12, compounding="continuous"
    )
    # first-order change for a 10 bp rise: -94.213 * 2.653 * 0.001 = -0.250
    change = price_change_approximation(94.213, 2.653, 0.0, 0.001)
    assert change == pytest.approx(-94.213 * 2.653 * 0.001, abs=1e-15)


def test_bond_price_and_yield_from_zero_rates_match_quantlib():
    # QuantLib 1.44: FixedRateBond (2 years, 6% semi-annual, 30/360, face 100) priced with
    # DiscountingBondEngine on ZeroCurve(zero rates 5.0%, 5.8%, 6.4%, 6.8% continuous at
    # 0.5, 1, 1.5, 2 years, Linear) -> NPV 98.3850627729396; BondFunctions.bondYield of that
    # price, Continuous -> 0.06762438716028797.
    # (The zero rates and the bond are, as the author remembers it, those of a pricing example
    # in Hull, Options, Futures, and Other Derivatives; the printed figures were not looked up
    # here, and QuantLib is the only external oracle used.)
    curve = ZeroCurve((0.5, 1.0, 1.5, 2.0), (0.05, 0.058, 0.064, 0.068))
    bond = FixedCouponBond(0.06, 2.0, 2, 100.0)
    price = price_from_curve(bond, curve)
    assert price == pytest.approx(98.3850627729396, abs=1e-12)
    assert yield_to_maturity(bond, price, compounding="continuous") == pytest.approx(
        0.06762438716028797, abs=1e-13
    )
    # a cash-flow list gives the same number as the bond object
    assert price_from_curve(bond.cash_flows(), curve) == price


def test_price_from_curve_reprices_a_hand_bootstrap():
    # Hand bootstrap from five bond prices: zeros at 0.25, 0.5 and 1 year priced 97.5, 94.9
    # and 90.0; an 8% semi-annual bond at 1.5 years priced 96.0; a 12% semi-annual bond at
    # 2 years priced 101.6.  Zero rates: z = -ln(price / 100) / t for the zeros, then each
    # coupon bond is solved for its last discount factor.
    # (The five bond prices are, as the author remembers it, the inputs of a bootstrap example
    # in Hull, Options, Futures, and Other Derivatives; the printed zero rates were not looked
    # up here.  The 10.127% ... 10.808% asserted below come from the arithmetic above, and the
    # last three lines reprice every input bond from the curve.)
    d025, d05, d1 = 0.975, 0.949, 0.900
    d15 = (96.0 - 4.0 * d05 - 4.0 * d1) / 104.0
    d2 = (101.6 - 6.0 * (d05 + d1 + d15)) / 106.0
    times = (0.25, 0.5, 1.0, 1.5, 2.0)
    rates = tuple(-math.log(d) / t for d, t in zip((d025, d05, d1, d15, d2), times, strict=True))
    assert [round(100 * r, 3) for r in rates] == [10.127, 10.469, 10.536, 10.681, 10.808]
    curve = ZeroCurve(times, rates)
    assert price_from_curve([(0.25, 100.0)], curve) == pytest.approx(97.5, abs=1e-12)
    assert price_from_curve(FixedCouponBond(0.08, 1.5), curve) == pytest.approx(96.0, abs=1e-12)
    assert price_from_curve(FixedCouponBond(0.12, 2.0), curve) == pytest.approx(101.6, abs=1e-12)


def test_price_duration_convexity_match_quantlib():
    # QuantLib 1.44: FixedRateBond (semi-annual, 30/360, settlement on a coupon date) with
    # BondFunctions.cleanPrice / duration(Macaulay) / duration(Modified) / convexity at an
    # InterestRate(y, Compounded, Semiannual).  Rows: coupon, years, yield, then the four
    # outputs per 100 face.
    # (The expected values are QuantLib's; no textbook figure was used as an oracle here.)
    rows = [
        (0.09, 5, 0.09, 100.0, 4.134395247540063, 3.9563590885550846, 19.452564325142994),
        (
            0.06,
            5,
            0.09,
            88.13092273433487,
            4.345212988734006,
            4.158098553812446,
            20.848106137219343,
        ),
        (
            0.10,
            20,
            0.11,
            91.97693765731402,
            8.598259201724527,
            8.150008722013771,
            108.43994738009827,
        ),
        (
            0.10,
            20,
            0.068,
            134.704484495315,
            10.408073555835696,
            10.065835160382685,
            150.01004766787577,
        ),
    ]
    for coupon, years, y, price, mac, mod, conv in rows:
        bond = FixedCouponBond(coupon, float(years), 2, 100.0)
        assert dirty_price(bond, y) == pytest.approx(price, abs=1e-11)
        assert macaulay_duration(bond, y) == pytest.approx(mac, abs=1e-12)
        assert modified_duration(bond, y) == pytest.approx(mod, abs=1e-12)
        assert convexity(bond, y) == pytest.approx(conv, abs=1e-10)
    # QuantLib's basisPointValue for the first row is -0.03955386460338829 (a 1 bp finite
    # difference with QuantLib's sign); the analytic DV01 agrees to the convexity term
    assert dv01(FixedCouponBond(0.09, 5.0), 0.09) == pytest.approx(0.03955386460338829, abs=2e-5)
    # face scales the price: the 20-year bond on 1000 face
    assert dirty_price(FixedCouponBond(0.10, 20.0, 2, 1000.0), 0.11) == pytest.approx(
        919.7693765731402, abs=1e-10
    )


def test_par_bond_prices_at_par_and_zero_coupon_duration():
    # identity: coupon rate = yield in the coupon's own compounding prices at face
    for freq in (1, 2, 4, 12):
        assert dirty_price(FixedCouponBond(0.07, 10.0, freq), 0.07) == pytest.approx(100, abs=1e-11)
    # identity: a zero-coupon bond's Macaulay duration is its maturity, convexity t^2 (cont.)
    flows = [(7.5, 100.0)]
    assert macaulay_duration(flows, 0.04, compounding="annual") == pytest.approx(7.5, abs=1e-13)
    assert modified_duration(flows, 0.04, compounding="annual") == pytest.approx(
        7.5 / 1.04, abs=1e-13
    )
    assert convexity(flows, 0.04, compounding="continuous") == pytest.approx(56.25, abs=1e-12)
    assert convexity(flows, 0.04, compounding="annual") == pytest.approx(
        7.5 * 8.5 / 1.04**2, abs=1e-12
    )


@pytest.mark.parametrize("comp", COMPOUNDINGS)
def test_sensitivities_match_finite_differences(comp):
    bond = FixedCouponBond(0.055, 6.75, 2, 100.0)
    y, h = 0.047, 1e-5
    p0 = dirty_price(bond, y, compounding=comp)
    up = dirty_price(bond, y + h, compounding=comp)
    dn = dirty_price(bond, y - h, compounding=comp)
    h2 = 1e-4
    up2 = dirty_price(bond, y + h2, compounding=comp)
    dn2 = dirty_price(bond, y - h2, compounding=comp)
    # central differences: truncation is O(h^2); the second difference uses a wider step
    # (1e-4) because its rounding error grows like 1e-13 / h^2
    assert modified_duration(bond, y, compounding=comp) == pytest.approx(
        -(up - dn) / (2 * h) / p0, abs=1e-7
    )
    assert convexity(bond, y, compounding=comp) == pytest.approx(
        (up2 - 2 * p0 + dn2) / (h2 * h2) / p0, abs=1e-4
    )
    assert dv01(bond, y, compounding=comp) == pytest.approx(-(up - dn) / (2 * h) * 1e-4, abs=1e-9)
    assert dv01(bond, y, compounding=comp) == pytest.approx(
        modified_duration(bond, y, compounding=comp) * p0 * 1e-4, abs=1e-14
    )


def test_modified_and_macaulay_duration_relation():
    bond = FixedCouponBond(0.05, 9.0, 2)
    for comp, m in (("annual", 1), ("semiannual", 2), (12, 12)):
        mac = macaulay_duration(bond, 0.06, compounding=comp)
        assert modified_duration(bond, 0.06, compounding=comp) == pytest.approx(
            mac / (1 + 0.06 / m), abs=1e-13
        )
    # the default compounding of a bond is its coupon frequency
    assert dirty_price(bond, 0.06) == dirty_price(bond, 0.06, compounding="semiannual")


@pytest.mark.parametrize("comp", COMPOUNDINGS)
def test_yield_to_maturity_round_trip(comp):
    bond = FixedCouponBond(0.065, 12.25, 2, 100.0)
    for y in (-0.01, 0.0, 0.03, 0.12, 0.45):
        price = dirty_price(bond, y, compounding=comp)
        assert yield_to_maturity(bond, price, compounding=comp) == pytest.approx(y, abs=1e-12)
    clean = clean_price(bond, 0.03, compounding=comp)
    assert yield_to_maturity(bond, clean, compounding=comp, clean=True) == pytest.approx(
        0.03, abs=1e-12
    )


def test_clean_price_and_accrued_interest():
    bond = FixedCouponBond(0.08, 4.9, 2, 100.0)
    # 4.9 years left: 0.1y elapsed of a 0.5y period -> 20% of a 4.0 coupon
    assert accrued_interest(bond) == pytest.approx(0.8, abs=1e-12)
    assert clean_price(bond, 0.05) == pytest.approx(dirty_price(bond, 0.05) - 0.8, abs=1e-12)
    # 30/360: three whole months of an 8% coupon on 100 is 2.0; ACT/365F counts 91 days
    assert accrued_interest_dates(0.08, date(2024, 1, 15), date(2024, 4, 15)) == pytest.approx(
        2.0, abs=1e-14
    )
    assert accrued_interest_dates(
        0.08, date(2024, 1, 15), date(2024, 4, 15), face=1000.0, convention="ACT/365F"
    ) == pytest.approx(80.0 * 91 / 365, abs=1e-12)


def test_price_change_approximation_against_repricing():
    bond = FixedCouponBond(0.05, 15.0, 2)
    y, dy = 0.05, 0.01
    p0 = dirty_price(bond, y)
    exact = dirty_price(bond, y + dy) - p0
    dur, conv = modified_duration(bond, y), convexity(bond, y)
    first = price_change_approximation(p0, dur, 0.0, dy)
    second = price_change_approximation(p0, dur, conv, dy)
    assert second == pytest.approx(p0 * (-dur * dy + 0.5 * conv * dy * dy), abs=1e-13)
    # the convexity term removes most of the duration-only error (third-order remainder)
    assert abs(second - exact) < 0.05 * abs(first - exact)


def test_zero_coupon_price_and_yield():
    assert zero_coupon_price(0.05, 10.0) == pytest.approx(100 / 1.05**10, abs=1e-12)
    assert zero_coupon_price(0.05, 10.0, compounding="continuous", face=1.0) == pytest.approx(
        math.exp(-0.5), abs=1e-15
    )
    for comp in COMPOUNDINGS:
        price = zero_coupon_price(0.043, 6.5, compounding=comp)
        assert zero_coupon_yield(price, 6.5, compounding=comp) == pytest.approx(0.043, abs=1e-14)


def test_bill_quotations():
    # Hand calculation: a 91-day bill at a discount yield of 8% costs
    # 100 - 8 * 91 / 360 = 97.9778, so the interest is 2.0222 and the return over the 91
    # days is 2.0222 / 97.9778 = 2.064%.
    # (A hand calculation of the quote conventions; no textbook figure was used.)
    price = bill_price(0.08, 91)
    assert price == pytest.approx(97.9778, abs=5e-5)
    assert discount_yield(price, 91) == pytest.approx(0.08, abs=1e-15)
    assert money_market_yield(price, 91) * 91 / 360 == pytest.approx(0.02064, abs=5e-6)
    # definition: simple yield on a 365-day year for a bill of half a year or less
    assert bond_equivalent_yield(price, 91) == pytest.approx(
        (100 - price) / price * 365 / 91, abs=1e-14
    )
    assert bond_equivalent_yield(price, 91) > money_market_yield(price, 91) > 0.08
    # long bill: the yield must satisfy its defining equation with one compounding date
    long_price = bill_price(0.05, 300)
    y = bond_equivalent_yield(long_price, 300)
    x = 300 / 365
    assert long_price * (1 + y / 2) * (1 + y / 2 * (2 * x - 1)) == pytest.approx(100, abs=1e-11)
    # the two branches agree at exactly half a year
    half = bond_equivalent_yield(97.0, 182.5)
    assert half == pytest.approx(bond_equivalent_yield(97.0, 182.5 + 1e-6), abs=1e-9)


def test_bond_validation_errors():
    with pytest.raises(ValueError, match="maturity must be positive"):
        FixedCouponBond(0.05, 0.0)
    with pytest.raises(ValueError, match="coupon_rate must be non-negative"):
        FixedCouponBond(-0.01, 5.0)
    with pytest.raises(ValueError, match="coupon_rate must be a finite"):
        FixedCouponBond(math.inf, 5.0)
    with pytest.raises(ValueError, match="frequency must be a positive integer"):
        FixedCouponBond(0.05, 5.0, 0)
    with pytest.raises(ValueError, match="face must be positive"):
        FixedCouponBond(0.05, 5.0, 2, -100.0)
    with pytest.raises(ValueError, match="compounding must be given"):
        dirty_price([(1.0, 105.0)], 0.05)
    with pytest.raises(ValueError, match="cash_flows must not be empty"):
        dirty_price([], 0.05, compounding="annual")
    with pytest.raises(ValueError, match="cash_flows time must be non-negative"):
        dirty_price([(-1.0, 5.0)], 0.05, compounding="annual")
    with pytest.raises(ValueError, match="yield_ must be a finite"):
        dirty_price(FixedCouponBond(0.05, 5.0), math.nan)
    with pytest.raises(ValueError, match="bond must be a FixedCouponBond"):
        accrued_interest([(1.0, 105.0)])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="settlement must not be before"):
        accrued_interest_dates(0.05, date(2024, 6, 1), date(2024, 1, 1))


def test_yield_and_bill_validation_errors():
    bond = FixedCouponBond(0.05, 5.0)
    with pytest.raises(ValueError, match="no yield to maturity"):
        yield_to_maturity(bond, -5.0)
    with pytest.raises(ValueError, match="clean=True needs a FixedCouponBond"):
        yield_to_maturity(bond.cash_flows(), 100.0, compounding="annual", clean=True)
    with pytest.raises(ValueError, match="price must be a finite"):
        yield_to_maturity(bond, math.nan)
    with pytest.raises(ValueError, match="yield_change must be a finite"):
        price_change_approximation(100.0, 4.0, 20.0, math.inf)
    with pytest.raises(ValueError, match="days must be positive"):
        bill_price(0.05, 0)
    with pytest.raises(ValueError, match="discount_yield must satisfy"):
        bill_price(5.0, 180)
    with pytest.raises(ValueError, match="price must be positive"):
        money_market_yield(0.0, 90)
    with pytest.raises(ValueError, match="price must be positive"):
        discount_yield(-1.0, 90)
    with pytest.raises(ValueError, match="basis must be positive"):
        bond_equivalent_yield(98.0, 90, basis=0.0)
    with pytest.raises(ValueError, match="maturity must be positive"):
        zero_coupon_price(0.05, 0.0)
    with pytest.raises(ValueError, match="price must be positive"):
        zero_coupon_yield(0.0, 5.0)
