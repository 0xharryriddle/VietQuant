"""Zero curve interpolation, bootstrapping, Nelson-Siegel/Svensson fits, key-rate durations."""

import dataclasses
import math

import pytest

from vietquant.rates.bonds import FixedCouponBond, price_from_curve
from vietquant.rates.curves import (
    CurveFit,
    ParInstrument,
    ZeroCurve,
    bootstrap_curve,
    fit_nelson_siegel,
    fit_nelson_siegel_bonds,
    fit_svensson,
    fit_svensson_bonds,
    key_rate_durations,
    nelson_siegel_forward,
    nelson_siegel_zero,
    par_instrument_price,
    svensson_forward,
    svensson_zero,
)

TIMES = (0.5, 1.0, 2.0, 5.0, 10.0)
RATES = (0.030, 0.032, 0.035, 0.040, 0.043)
NS_TRUE = (0.045, -0.02, 0.015, 1.8)
SV_TRUE = (0.05, -0.02, 0.02, -0.01, 1.2, 6.0)
TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]


# ------------------------------------------------------------------------------------ the curve
@pytest.mark.parametrize("interp", ["linear_zero", "log_linear_discount"])
def test_curve_hits_pillars(interp):
    curve = ZeroCurve(TIMES, RATES, interp)
    for t, r in zip(TIMES, RATES, strict=True):
        # definition: P(t_i) = exp(-z_i t_i)
        assert curve.discount(t) == pytest.approx(math.exp(-r * t), abs=1e-15)
        assert curve.zero(t) == pytest.approx(r, abs=1e-15)
    assert curve.discount(0.0) == 1.0


def test_linear_zero_interpolation():
    curve = ZeroCurve(TIMES, RATES)
    # definition: the zero rate is linear between pillars
    assert curve.zero(3.5) == pytest.approx(0.0375, abs=1e-15)
    assert curve.zero(0.75) == pytest.approx(0.031, abs=1e-15)
    # independent method: f(t) = -d ln P / dt by central differences inside a segment
    h = 1e-5
    fd = -(math.log(curve.discount(3.5 + h)) - math.log(curve.discount(3.5 - h))) / (2 * h)
    assert curve.instantaneous_forward(3.5) == pytest.approx(fd, abs=1e-9)
    # closed form: f = z + t z'
    assert curve.instantaneous_forward(3.5) == pytest.approx(0.0375 + 3.5 * 0.005 / 3, abs=1e-15)


def test_log_linear_discount_has_piecewise_constant_forwards():
    curve = ZeroCurve(TIMES, RATES, "log_linear_discount")
    # definition: ln P is linear, so P at a segment midpoint is the geometric mean
    mid = math.sqrt(curve.discount(2.0) * curve.discount(5.0))
    assert curve.discount(3.5) == pytest.approx(mid, abs=1e-15)
    seg = (0.040 * 5.0 - 0.035 * 2.0) / 3.0
    for t in (2.0, 2.7, 3.5, 4.999):
        assert curve.instantaneous_forward(t) == pytest.approx(seg, abs=1e-15)
    # the forward rate over any stretch inside the segment is the same constant
    assert curve.forward(2.2, 4.1) == pytest.approx(seg, abs=1e-14)
    assert curve.forward(2.0, 5.0) == pytest.approx(seg, abs=1e-14)
    # right-continuous at interior pillars, left limit at the last pillar
    assert curve.instantaneous_forward(5.0) == pytest.approx(
        (0.043 * 10 - 0.040 * 5) / 5, abs=1e-15
    )
    assert curve.instantaneous_forward(10.0) == curve.instantaneous_forward(7.0)


def test_zero_and_forward_compounding():
    curve = ZeroCurve(TIMES, RATES)
    t = 3.0
    df = curve.discount(t)
    # round trips through the definition of each compounding
    assert (1 + curve.zero(t, compounding="annual")) ** -t == pytest.approx(df, abs=1e-15)
    assert (1 + curve.zero(t, compounding="semiannual") / 2) ** (-2 * t) == pytest.approx(
        df, abs=1e-15
    )
    assert 1 / (1 + curve.zero(t, compounding="simple") * t) == pytest.approx(df, abs=1e-15)
    assert (1 + curve.zero(t, compounding=12) / 12) ** (-12 * t) == pytest.approx(df, abs=1e-14)
    # identity: P(t1) * exp(-f (t2 - t1)) = P(t2); simple: P(t1) / P(t2) = 1 + F tau
    f = curve.forward(1.0, 3.0)
    assert curve.discount(1.0) * math.exp(-2.0 * f) == pytest.approx(df, abs=1e-15)
    simple = curve.forward(1.0, 3.0, compounding="simple")
    assert 1 + 2.0 * simple == pytest.approx(curve.discount(1.0) / df, abs=1e-15)
    # forward from time 0 is the zero rate
    assert curve.forward(0.0, 3.0) == pytest.approx(curve.zero(3.0), abs=1e-15)


def test_extrapolation_is_explicit():
    strict = ZeroCurve(TIMES, RATES)
    for call in (strict.discount, strict.zero, strict.instantaneous_forward):
        with pytest.raises(ValueError, match="outside the pillar range"):
            call(0.25)
        with pytest.raises(ValueError, match="outside the pillar range"):
            call(10.5)
    with pytest.raises(ValueError, match="outside the pillar range"):
        strict.forward(9.0, 11.0)
    with pytest.raises(ValueError, match="outside the pillar range"):
        strict.zero(0.0)
    assert strict.discount(0.0) == 1.0

    flat_zero = ZeroCurve(TIMES, RATES, extrapolation="flat_zero")
    # documented rule: the nearest pillar's zero rate is held
    assert flat_zero.zero(0.1) == pytest.approx(0.030, abs=1e-15)
    assert flat_zero.zero(30.0) == pytest.approx(0.043, abs=1e-15)
    assert flat_zero.instantaneous_forward(30.0) == 0.043
    assert flat_zero.zero(0.0) == 0.030
    assert flat_zero.zero(0.0, compounding="annual") == pytest.approx(math.expm1(0.03), abs=1e-16)

    for interp in ("linear_zero", "log_linear_discount"):
        ff = ZeroCurve(TIMES, RATES, interp, "flat_forward")
        last = ff.instantaneous_forward(10.0)
        # documented rule: the last instantaneous forward is held, so P stays continuous and
        # every forward beyond the last pillar equals it
        assert ff.instantaneous_forward(25.0) == last
        assert ff.forward(12.0, 20.0) == pytest.approx(last, abs=1e-14)
        assert ff.discount(15.0) == pytest.approx(
            ff.discount(10.0) * math.exp(-5.0 * last), abs=1e-15
        )
        assert ff.zero(0.2) == pytest.approx(0.030, abs=1e-15)


def test_single_pillar_and_pillar_at_zero():
    one = ZeroCurve((2.0,), (0.04,), extrapolation="flat_forward")
    # a single pillar with flat extrapolation is a flat curve
    for t in (0.5, 2.0, 9.0):
        assert one.discount(t) == pytest.approx(math.exp(-0.04 * t), abs=1e-15)
        assert one.instantaneous_forward(t) == 0.04
    short = ZeroCurve((0.0, 1.0), (0.02, 0.03))
    # a pillar at 0 sets the short rate: z(0.5) = 0.025 and f(0) = z(0)
    assert short.zero(0.5) == pytest.approx(0.025, abs=1e-15)
    assert short.zero(0.0) == 0.02
    assert short.instantaneous_forward(0.0) == pytest.approx(0.02, abs=1e-15)
    # the t = 0 pillar is live: bumping it moves the short rate and the short end
    bumped = short.bumped(0.001, 0)
    assert bumped.zero(0.0) == pytest.approx(0.021, abs=1e-16)
    assert bumped.zero(0.5) == pytest.approx(0.0255, abs=1e-15)
    assert bumped.zero(1.0) == 0.03


def test_log_linear_discount_refuses_a_pillar_at_zero():
    # ln P(0) = 0 whatever the rate at t = 0, so that pillar could only be ignored: the
    # constructor refuses it instead of accepting a rate it would not use
    with pytest.raises(ValueError, match="times must start after 0 for 'log_linear_discount'"):
        ZeroCurve((0.0, 1.0, 3.0), (0.02, 0.03, 0.035), "log_linear_discount")
    # without it the short rate is the first pillar's zero rate (first segment's forward)
    curve = ZeroCurve((1.0, 3.0), (0.03, 0.035), "log_linear_discount", "flat_forward")
    assert curve.zero(0.0) == 0.03
    assert curve.instantaneous_forward(0.0) == 0.03
    assert curve.bumped(0.001, 0).zero(0.0) == pytest.approx(0.031, abs=1e-16)


def test_zero_and_forward_keep_precision_for_tiny_periods():
    # hand values: for t -> 0 the annual rate is e^z - 1, the simple rate z, and the
    # semi-annual forward over a tiny period 2 (e^(f/2) - 1); computing them through
    # exp(-z t) would return 0 because 1 - z t rounds to 1
    curve = ZeroCurve((1.0, 2.0), (0.03, 0.04), extrapolation="flat_zero")
    assert curve.zero(1e-17, compounding="annual") == pytest.approx(math.expm1(0.03), rel=1e-15)
    assert curve.zero(1e-17, compounding="simple") == pytest.approx(0.03, rel=1e-15)
    assert curve.zero(1e-17, compounding=12) == pytest.approx(12 * math.expm1(0.0025), rel=1e-15)
    fwd = curve.instantaneous_forward(1.0)  # 0.03 + 1.0 * 0.01
    assert curve.forward(1.0, 1.0 + 1e-9, compounding=2) == pytest.approx(
        2 * math.expm1(fwd / 2), rel=1e-6
    )
    assert curve.forward(1.0, 1.0 + 1e-9, compounding="simple") == pytest.approx(fwd, rel=1e-6)


def test_bumped_and_immutability():
    curve = ZeroCurve(TIMES, RATES)
    up = curve.bumped(0.001)
    assert up.rates == pytest.approx([r + 0.001 for r in RATES], abs=1e-16)
    one = curve.bumped(0.001, 2)
    assert one.rates[2] == pytest.approx(0.036, abs=1e-16)
    assert one.rates[:2] + one.rates[3:] == RATES[:2] + RATES[3:]
    assert curve.rates == RATES  # the original is untouched
    with pytest.raises(dataclasses.FrozenInstanceError):
        curve.rates = (0.0,) * 5  # type: ignore[misc]
    assert isinstance(ZeroCurve([1.0, 2.0], [0.01, 0.02]).times, tuple)


def test_curve_validation_errors():
    with pytest.raises(ValueError, match="times must not be empty"):
        ZeroCurve((), ())
    with pytest.raises(ValueError, match="same length"):
        ZeroCurve((1.0, 2.0), (0.01,))
    with pytest.raises(ValueError, match="strictly increasing"):
        ZeroCurve((1.0, 1.0), (0.01, 0.02))
    with pytest.raises(ValueError, match="times must be non-negative"):
        ZeroCurve((-1.0, 1.0), (0.01, 0.02))
    with pytest.raises(ValueError, match="rates must be a finite"):
        ZeroCurve((1.0, 2.0), (0.01, math.nan))
    with pytest.raises(ValueError, match="interpolation must be"):
        ZeroCurve((1.0,), (0.01,), "cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="extrapolation must be"):
        ZeroCurve((1.0,), (0.01,), "linear_zero", "flat")  # type: ignore[arg-type]
    curve = ZeroCurve(TIMES, RATES)
    with pytest.raises(ValueError, match="t must be non-negative"):
        curve.discount(-0.1)
    with pytest.raises(ValueError, match="t2 must be greater than t1"):
        curve.forward(2.0, 2.0)
    with pytest.raises(ValueError, match="pillar must index"):
        curve.bumped(0.001, 9)
    with pytest.raises(ValueError, match="shift must be a finite"):
        curve.bumped(math.inf)


# ------------------------------------------------------------------------------------ bootstrap
INSTRUMENTS = [
    ParInstrument("deposit", 0.25, 0.030),
    ParInstrument("deposit", 0.5, 0.032),
    ParInstrument("deposit", 1.0, 0.034),
    ParInstrument("bond", 2.0, 0.036, 2),
    ParInstrument("bond", 3.0, 0.038, 2),
    ParInstrument("swap", 5.0, 0.040, 1),
    ParInstrument("swap", 10.0, 0.043, 2),
    ParInstrument("swap", 7.0, 0.0415, 1),  # out of order on purpose
]


@pytest.mark.parametrize("interp", ["linear_zero", "log_linear_discount"])
def test_bootstrap_reprices_every_instrument(interp):
    curve = bootstrap_curve(INSTRUMENTS, interpolation=interp)
    assert curve.times == (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
    assert curve.interpolation == interp and curve.extrapolation == "raise"
    for inst in INSTRUMENTS:
        assert par_instrument_price(curve, inst) == pytest.approx(1.0, abs=1e-10)
    # closed form for a deposit: z = ln(1 + r T) / T
    assert curve.rates[0] == pytest.approx(math.log(1 + 0.030 * 0.25) / 0.25, abs=1e-15)
    assert curve.rates[2] == pytest.approx(math.log(1.034), abs=1e-15)


def test_bootstrap_matches_textbook_recursion():
    # independent method: with annual par rates at every year the discount factors follow
    # P_n = (1 - s_n * sum_{i<n} P_i) / (1 + s_n), with no interpolation involved.
    quotes = [0.030, 0.033, 0.036, 0.038, 0.040]
    curve = bootstrap_curve(
        [ParInstrument("swap", float(n + 1), s, 1) for n, s in enumerate(quotes)],
        interpolation="log_linear_discount",
    )
    discounts: list[float] = []
    for s in quotes:
        discounts.append((1 - s * sum(discounts)) / (1 + s))
    for n, p in enumerate(discounts):
        assert curve.discount(n + 1.0) == pytest.approx(p, abs=1e-12)


def test_bootstrap_flat_quotes_give_flat_curve():
    # identity: every par bond quoted at 5% semi-annual implies one semi-annual yield of 5%
    insts = [ParInstrument("bond", 0.5 * k, 0.05, 2) for k in range(1, 9)]
    curve = bootstrap_curve(insts)
    for t in curve.times:
        assert curve.zero(t, compounding="semiannual") == pytest.approx(0.05, abs=1e-12)


def test_bootstrap_and_instrument_errors():
    with pytest.raises(ValueError, match="instruments must not be empty"):
        bootstrap_curve([])
    with pytest.raises(ValueError, match="distinct maturities"):
        bootstrap_curve([ParInstrument("deposit", 1.0, 0.03), ParInstrument("swap", 1.0, 0.03)])
    with pytest.raises(ValueError, match="before the first pillar"):
        bootstrap_curve([ParInstrument("bond", 2.0, 0.03, 2)])
    with pytest.raises(ValueError, match="before the first pillar"):
        bootstrap_curve([ParInstrument("deposit", 1.0, 0.03), ParInstrument("bond", 2.0, 0.03, 2)])
    with pytest.raises(ValueError, match="interpolation must be"):
        bootstrap_curve(INSTRUMENTS, interpolation="spline")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind must be"):
        ParInstrument("future", 1.0, 0.03)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="maturity must be positive"):
        ParInstrument("deposit", 0.0, 0.03)
    with pytest.raises(ValueError, match="multiple of 1 / frequency"):
        ParInstrument("swap", 2.3, 0.03, 2)
    with pytest.raises(ValueError, match="rate must be a finite"):
        ParInstrument("swap", 2.0, math.nan, 2)


# ------------------------------------------------------------------- Nelson-Siegel and Svensson
def test_nelson_siegel_limits_and_forward_relation():
    b0, b1, b2, tau = NS_TRUE
    # limits of the formula: short end b0 + b1, long end b0
    assert nelson_siegel_zero(0.0, *NS_TRUE) == pytest.approx(b0 + b1, abs=1e-16)
    assert nelson_siegel_forward(0.0, *NS_TRUE) == pytest.approx(b0 + b1, abs=1e-16)
    assert nelson_siegel_zero(1e7, *NS_TRUE) == pytest.approx(b0, abs=1e-8)
    assert nelson_siegel_forward(500.0, *NS_TRUE) == pytest.approx(b0, abs=1e-15)
    # small-t series joins the general formula
    assert nelson_siegel_zero(1e-13, *NS_TRUE) == pytest.approx(b0 + b1, abs=1e-12)
    # identity f(t) = d(t z(t)) / dt, by central differences
    h = 1e-5
    for t in (0.3, 2.0, 11.0):
        fd = (
            (t + h) * nelson_siegel_zero(t + h, *NS_TRUE)
            - (t - h) * nelson_siegel_zero(t - h, *NS_TRUE)
        ) / (2 * h)
        assert nelson_siegel_forward(t, *NS_TRUE) == pytest.approx(fd, abs=1e-10)
    # hand value at t = tau: load = 1 - 1/e
    load = 1 - math.exp(-1)
    assert nelson_siegel_zero(tau, *NS_TRUE) == pytest.approx(
        b0 + b1 * load + b2 * (load - math.exp(-1)), abs=1e-16
    )


def test_svensson_reduces_to_nelson_siegel_and_forward_relation():
    for t in (0.0, 0.4, 3.0, 25.0):
        # degenerate case: beta3 = 0 removes the second hump
        assert svensson_zero(t, 0.045, -0.02, 0.015, 0.0, 1.8, 7.0) == pytest.approx(
            nelson_siegel_zero(t, *NS_TRUE), abs=1e-16
        )
        assert svensson_forward(t, 0.045, -0.02, 0.015, 0.0, 1.8, 7.0) == pytest.approx(
            nelson_siegel_forward(t, *NS_TRUE), abs=1e-16
        )
    h = 1e-5
    for t in (0.3, 2.0, 11.0):
        fd = (
            (t + h) * svensson_zero(t + h, *SV_TRUE) - (t - h) * svensson_zero(t - h, *SV_TRUE)
        ) / (2 * h)
        assert svensson_forward(t, *SV_TRUE) == pytest.approx(fd, abs=1e-10)


def test_fit_nelson_siegel_recovers_parameters():
    yields = [nelson_siegel_zero(t, *NS_TRUE) for t in TENORS]
    fit = fit_nelson_siegel(TENORS, yields)
    assert fit.model == "nelson_siegel" and fit.converged
    assert fit.params == pytest.approx(NS_TRUE, abs=1e-8)
    assert fit.rmse < 1e-12
    # the result evaluates as a curve
    assert fit.zero(4.0) == pytest.approx(nelson_siegel_zero(4.0, *NS_TRUE), abs=1e-10)
    assert fit.forward(4.0) == pytest.approx(nelson_siegel_forward(4.0, *NS_TRUE), abs=1e-10)
    assert fit.discount(4.0) == pytest.approx(math.exp(-4.0 * fit.zero(4.0)), abs=1e-16)
    # a decay far from every default start is still found
    far = (0.06, 0.01, -0.03, 0.35)
    fit2 = fit_nelson_siegel(TENORS, [nelson_siegel_zero(t, *far) for t in TENORS])
    assert fit2.params == pytest.approx(far, abs=1e-7)


def test_fit_nelson_siegel_with_noise_is_no_worse_than_the_truth():
    noise = [3e-4 * math.sin(7.0 * i + 1.0) for i in range(len(TENORS))]
    yields = [nelson_siegel_zero(t, *NS_TRUE) + e for t, e in zip(TENORS, noise, strict=True)]
    fit = fit_nelson_siegel(TENORS, yields)
    # optimality: the least-squares RMSE cannot exceed the RMSE at the true parameters
    truth_rmse = math.sqrt(sum(e * e for e in noise) / len(noise))
    assert 0.0 < fit.rmse <= truth_rmse
    # 3 bp of noise moves the level parameter by a few basis points (6 bp here), not more
    assert fit.params[0] == pytest.approx(NS_TRUE[0], abs=2e-3)


def test_fit_svensson_recovers_parameters():
    yields = [svensson_zero(t, *SV_TRUE) for t in TENORS]
    fit = fit_svensson(TENORS, yields)
    assert fit.model == "svensson" and fit.converged
    # looser than Nelson-Siegel: two decays make the problem worse conditioned
    assert fit.params == pytest.approx(SV_TRUE, abs=1e-6)
    assert fit.rmse < 1e-10
    assert fit.zero(4.0) == pytest.approx(svensson_zero(4.0, *SV_TRUE), abs=1e-10)
    assert fit.forward(4.0) == pytest.approx(svensson_forward(4.0, *SV_TRUE), abs=1e-9)


def _rmse(fit, times, yields):
    return math.sqrt(
        sum((fit.zero(t) - y) ** 2 for t, y in zip(times, yields, strict=True)) / len(times)
    )


def test_fit_svensson_reported_rmse_belongs_to_the_returned_parameters():
    # regression: the fit used to swap (beta2, tau1) with (beta3, tau2) to report
    # tau1 <= tau2, which changes the curve because beta1 also decays with tau1.
    # Oracle: recompute the RMSE from the returned parameters.
    times = [0.25, 0.5, 0.75, 1, 2, 3, 5, 7, 10, 15, 20]
    yields = [0.07751, 0.07925, 0.08057, 0.08154, 0.083, 0.08227, 0.07876, 0.07519, 0.07113]
    yields += [0.06706, 0.06476]
    fit = fit_svensson(times, yields)
    assert fit.rmse == pytest.approx(_rmse(fit, times, yields), rel=1e-9)
    assert fit.rmse < 5e-6  # the yields are rounded to 1e-5
    assert fit.params[4] > fit.params[5]  # the optimum here has tau1 > tau2


def test_fit_svensson_recovers_parameters_with_tau1_above_tau2():
    truth = (0.05, -0.02, 0.02, -0.01, 6.0, 1.2)
    yields = [svensson_zero(t, *truth) for t in TENORS]
    fit = fit_svensson(TENORS, yields)
    assert fit.converged
    assert fit.rmse == pytest.approx(_rmse(fit, TENORS, yields), abs=1e-15)
    assert fit.rmse < 1e-10
    assert fit.params == pytest.approx(truth, abs=1e-6)
    # bond prices generated with tau1 > tau2: the price RMSE recomputed from the returned
    # parameters equals the reported one
    curve = CurveFit("svensson", (0.05, -0.02, 0.02, -0.01, 8.0, 1.0), 0.0, True)
    prices = [price_from_curve(b, curve) for b in BONDS]
    fit_b = fit_svensson_bonds(BONDS, prices)
    recomputed = math.sqrt(
        sum((price_from_curve(b, fit_b) - p) ** 2 for b, p in zip(BONDS, prices, strict=True))
        / len(BONDS)
    )
    assert fit_b.rmse == pytest.approx(recomputed, abs=1e-12)
    assert fit_b.rmse < 1e-8


BONDS = [
    FixedCouponBond(c, m, 2)
    for c, m in [
        (0.02, 0.5),
        (0.03, 1.0),
        (0.03, 1.5),
        (0.035, 2.0),
        (0.04, 3.0),
        (0.04, 4.0),
        (0.04, 5.0),
        (0.045, 7.0),
        (0.05, 10.0),
        (0.05, 15.0),
        (0.055, 20.0),
        (0.06, 30.0),
    ]
]


def test_fit_to_bond_prices_recovers_parameters():
    truth = CurveFit("nelson_siegel", NS_TRUE, 0.0, True)
    prices = [price_from_curve(b, truth) for b in BONDS[:8]]
    fit = fit_nelson_siegel_bonds(BONDS[:8], prices)
    assert fit.converged and fit.rmse < 1e-10
    assert fit.params == pytest.approx(NS_TRUE, abs=1e-8)
    # cash-flow lists and weights are accepted; yield-like weights give the same optimum
    weights = [1.0 / (b.maturity * p) for b, p in zip(BONDS[:8], prices, strict=True)]
    fit_w = fit_nelson_siegel_bonds([b.cash_flows() for b in BONDS[:8]], prices, weights=weights)
    assert fit_w.params == pytest.approx(NS_TRUE, abs=1e-7)

    truth_sv = CurveFit("svensson", SV_TRUE, 0.0, True)
    prices_sv = [price_from_curve(b, truth_sv) for b in BONDS]
    fit_sv = fit_svensson_bonds(BONDS, prices_sv)
    assert fit_sv.converged and fit_sv.rmse < 1e-9
    assert fit_sv.params == pytest.approx(SV_TRUE, abs=1e-6)


def test_fit_validation_errors():
    with pytest.raises(ValueError, match="at least 4 observations"):
        fit_nelson_siegel([1.0, 2.0, 3.0], [0.03, 0.03, 0.03])
    with pytest.raises(ValueError, match="at least 6 observations"):
        fit_svensson(TENORS[:5], [0.03] * 5)
    with pytest.raises(ValueError, match="same length"):
        fit_nelson_siegel(TENORS, [0.03] * 4)
    with pytest.raises(ValueError, match="times must be positive"):
        fit_nelson_siegel([0.0, 1.0, 2.0, 3.0], [0.03] * 4)
    with pytest.raises(ValueError, match="yields must be a finite"):
        fit_nelson_siegel([0.5, 1.0, 2.0, 3.0], [0.03, math.nan, 0.03, 0.03])
    with pytest.raises(ValueError, match="tau_starts must lie in"):
        fit_nelson_siegel(TENORS, [0.03] * len(TENORS), tau_starts=[0.0])
    with pytest.raises(ValueError, match="at least 2 distinct values"):
        fit_svensson(TENORS, [0.03] * len(TENORS), tau_starts=[2.0])
    with pytest.raises(ValueError, match="tau must be positive"):
        nelson_siegel_zero(1.0, 0.04, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="tau2 must be positive"):
        svensson_forward(1.0, 0.04, 0.0, 0.0, 0.0, 1.0, -1.0)
    with pytest.raises(ValueError, match="t must be non-negative"):
        nelson_siegel_forward(-1.0, 0.04, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="beta1 must be a finite"):
        svensson_zero(1.0, 0.04, math.inf, 0.0, 0.0, 1.0, 2.0)
    with pytest.raises(ValueError, match="at least 4 instruments"):
        fit_nelson_siegel_bonds(BONDS[:3], [100.0] * 3)
    with pytest.raises(ValueError, match="at least 6 instruments"):
        fit_svensson_bonds(BONDS[:5], [100.0] * 5)
    with pytest.raises(ValueError, match="bonds and prices must have the same length"):
        fit_nelson_siegel_bonds(BONDS[:5], [100.0] * 4)
    with pytest.raises(ValueError, match="prices must be positive"):
        fit_nelson_siegel_bonds(BONDS[:4], [100.0, 100.0, -1.0, 100.0])
    with pytest.raises(ValueError, match="weights must be positive"):
        fit_nelson_siegel_bonds(BONDS[:4], [100.0] * 4, weights=[1.0, 0.0, 1.0, 1.0])


# --------------------------------------------------------------------------- key-rate durations
def test_key_rate_durations_of_single_cash_flows():
    curve = ZeroCurve(TIMES, RATES)
    # a payment on a pillar depends on that pillar only: duration t there, 0 elsewhere
    # (central difference with a 1 bp bump: error bump^2 t^3 / 6 = 2e-7)
    krd = key_rate_durations([(5.0, 100.0)], curve)
    assert krd == pytest.approx([0.0, 0.0, 0.0, 5.0, 0.0], abs=1e-6)
    # a payment at 3.5y sits halfway between the 2y and 5y pillars: linear interpolation
    # gives each half of the rate move, so each key-rate duration is 3.5 / 2
    krd = key_rate_durations([(3.5, 100.0)], curve)
    assert krd == pytest.approx([0.0, 0.0, 1.75, 1.75, 0.0], abs=1e-6)


@pytest.mark.parametrize("interp", ["linear_zero", "log_linear_discount"])
def test_key_rate_durations_sum_to_parallel_duration(interp):
    curve = ZeroCurve(TIMES, RATES, interp)
    bond = FixedCouponBond(0.05, 8.0, 2)
    h = 1e-6
    krd = key_rate_durations(bond, curve, bump=h)
    base = price_from_curve(bond, curve)
    parallel = -(price_from_curve(bond, curve.bumped(h)) - price_from_curve(bond, curve.bumped(-h)))
    parallel /= 2 * h * base
    # both sides are central differences of the same first derivatives; they differ by O(h^2)
    assert sum(krd) == pytest.approx(parallel, abs=1e-8)
    assert all(k >= 0.0 for k in krd)
    # for a parallel shift of continuously compounded zero rates the duration is the
    # PV-weighted mean time (Fisher-Weil)
    fisher_weil = sum(t * c * curve.discount(t) for t, c in bond.cash_flows()) / base
    assert parallel == pytest.approx(fisher_weil, abs=1e-8)


def test_key_rate_duration_errors():
    curve = ZeroCurve(TIMES, RATES)
    with pytest.raises(ValueError, match="bump must be positive"):
        key_rate_durations([(1.0, 100.0)], curve, bump=0.0)
    with pytest.raises(ValueError, match="curve must be a ZeroCurve"):
        key_rate_durations([(1.0, 100.0)], object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zero present value"):
        key_rate_durations([(1.0, 100.0), (1.0, -100.0)], curve)
    with pytest.raises(ValueError, match="outside the pillar range"):
        key_rate_durations([(20.0, 100.0)], curve)
