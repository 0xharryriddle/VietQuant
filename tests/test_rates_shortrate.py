"""Vasicek, CIR and Hull-White: bond prices, options, simulation and calibration."""

import math
import statistics

import pytest

from vietquant.rates.curves import ZeroCurve, nelson_siegel_zero
from vietquant.rates.shortrate import (
    HullWhite,
    _cir_exact_nll,
    _log_bessel_i,
    cir_bond_option,
    cir_bond_price,
    cir_calibrate,
    cir_simulate,
    cir_transition,
    cir_yield_curve,
    feller_condition,
    noncentral_chi2_cdf,
    vasicek_bond_option,
    vasicek_bond_price,
    vasicek_calibrate,
    vasicek_simulate,
    vasicek_transition,
    vasicek_yield_curve,
)
from vietquant.rates.swaps import fra_value, swap_value

VAS = (0.6, 0.05, 0.02)  # kappa, theta, sigma
CIR = (0.5, 0.05, 0.15)


def mc_bond_price(paths, dt):
    """Mean and standard error of exp(-integral of r) with the trapezoid rule."""
    values = [math.exp(-dt * (sum(p) - 0.5 * (p[0] + p[-1]))) for p in paths]
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def assert_moments(sample, moments, *, var_rel):
    n = len(sample)
    mean = statistics.fmean(sample)
    # sample mean within 3 standard errors of the exact conditional mean
    assert abs(mean - moments.mean) <= 3.0 * math.sqrt(moments.variance / n)
    assert statistics.pvariance(sample) == pytest.approx(moments.variance, rel=var_rel)


# -------------------------------------------------------------------------------------- Vasicek
def test_vasicek_bond_price_quantlib_and_limits():
    # QuantLib 1.44: Vasicek(r0=0.03, a=0.6, b=0.05, sigma=0.02).discountBond(0, 3, 0.03)
    assert vasicek_bond_price(0.03, *VAS, 3.0) == pytest.approx(0.8854977234801847, abs=1e-15)
    assert vasicek_bond_price(0.03, *VAS, 0.0) == 1.0
    # limit sigma = 0: the rate follows theta + (r - theta) e^(-kappa t), whose integral is
    # theta tau + (r - theta) B
    b = (1 - math.exp(-0.6 * 3.0)) / 0.6
    assert vasicek_bond_price(0.03, 0.6, 0.05, 0.0, 3.0) == pytest.approx(
        math.exp(-(0.05 * 3.0 + (0.03 - 0.05) * b)), abs=1e-15
    )
    # limit kappa -> 0 with theta = r: Merton/Ho-Lee price exp(-r tau + sigma^2 tau^3 / 6)
    assert vasicek_bond_price(0.03, 1e-6, 0.03, 0.02, 3.0) == pytest.approx(
        math.exp(-0.09 + 0.02**2 * 27 / 6), abs=1e-8
    )


def test_vasicek_yield_curve_limits():
    ys = vasicek_yield_curve(0.03, *VAS, [1e-6, 1.0, 5.0, 2000.0])
    # short end is the short rate, long end is theta - sigma^2 / (2 kappa^2)
    assert ys[0] == pytest.approx(0.03, abs=1e-7)
    assert ys[-1] == pytest.approx(0.05 - 0.02**2 / (2 * 0.6**2), abs=5e-5)
    assert ys[1] == pytest.approx(-math.log(vasicek_bond_price(0.03, *VAS, 1.0)), abs=1e-16)
    assert ys[0] < ys[1] < ys[2]  # r below the long-run mean: upward sloping
    with pytest.raises(ValueError, match="maturities must be positive"):
        vasicek_yield_curve(0.03, *VAS, [0.0, 1.0])


def test_vasicek_bond_price_against_monte_carlo():
    dt = 0.05
    paths = vasicek_simulate(0.03, *VAS, dt=dt, steps=60, paths=4000, seed=7)
    mean, stderr = mc_bond_price(paths, dt)
    # exact rates on the grid; the trapezoid error of the integral is O(dt^2) ~ 1e-6
    assert abs(mean - vasicek_bond_price(0.03, *VAS, 3.0)) <= 3.0 * stderr
    assert stderr < 1e-3


def test_vasicek_transition_and_simulation_moments():
    m = vasicek_transition(0.03, *VAS, 0.5)
    assert m.mean == pytest.approx(0.05 - 0.02 * math.exp(-0.3), abs=1e-16)
    assert m.variance == pytest.approx(0.02**2 * (1 - math.exp(-0.6)) / 1.2, abs=1e-18)
    # limits: no time gives the current rate, a long time the stationary law
    start = vasicek_transition(0.03, *VAS, 0.0)
    assert (start.mean, start.variance) == (0.03, 0.0)
    far = vasicek_transition(0.03, *VAS, 200.0)
    assert far.mean == pytest.approx(0.05, abs=1e-15)
    assert far.variance == pytest.approx(0.02**2 / 1.2, abs=1e-18)
    ends = [p[-1] for p in vasicek_simulate(0.03, *VAS, dt=0.5, steps=1, paths=20000, seed=1)]
    # sample variance of 20000 normals has relative standard error sqrt(2 / n) = 1%
    assert_moments(ends, m, var_rel=0.03)
    # two exact steps compose to one step of double length
    two = [p[-1] for p in vasicek_simulate(0.03, *VAS, dt=0.25, steps=2, paths=20000, seed=2)]
    assert_moments(two, m, var_rel=0.03)


def test_simulations_are_deterministic_and_shaped():
    a = vasicek_simulate(0.03, *VAS, dt=0.1, steps=5, paths=3, seed=11)
    assert a == vasicek_simulate(0.03, *VAS, dt=0.1, steps=5, paths=3, seed=11)
    assert a != vasicek_simulate(0.03, *VAS, dt=0.1, steps=5, paths=3, seed=12)
    assert len(a) == 3 and all(len(p) == 6 and p[0] == 0.03 for p in a)
    c = cir_simulate(0.04, *CIR, dt=0.1, steps=5, paths=3, seed=11)
    assert c == cir_simulate(0.04, *CIR, dt=0.1, steps=5, paths=3, seed=11)
    assert len(c) == 3 and all(len(p) == 6 and p[0] == 0.04 for p in c)


def test_vasicek_calibration_recovers_parameters():
    path = vasicek_simulate(0.03, 0.9, 0.05, 0.02, dt=1 / 12, steps=3000, seed=5)[0]
    fit = vasicek_calibrate(path, 1 / 12)
    assert fit.converged and fit.method == "exact"
    # 250 years of monthly data: kappa has a standard error of about sqrt(2 kappa / T) = 0.085,
    # theta of sigma / (kappa sqrt(T)) = 0.0014, sigma of sigma / sqrt(2 n) = 0.00026
    assert fit.kappa == pytest.approx(0.9, abs=0.26)
    assert fit.theta == pytest.approx(0.05, abs=0.0042)
    assert fit.sigma == pytest.approx(0.02, abs=0.0008)

    def loglik(kappa, theta, sigma):
        total = 0.0
        for a, b in zip(path, path[1:], strict=False):
            m = vasicek_transition(a, kappa, theta, sigma, 1 / 12)
            total -= 0.5 * (math.log(2 * math.pi * m.variance) + (b - m.mean) ** 2 / m.variance)
        return total

    # the reported log-likelihood is the Gaussian transition likelihood at the estimate ...
    best = loglik(fit.kappa, fit.theta, fit.sigma)
    assert fit.loglik == pytest.approx(best, rel=1e-12)
    # ... and it is a maximum: the truth and nearby points are no better
    assert best >= loglik(0.9, 0.05, 0.02)
    for dk, dth, ds in ((0.01, 0, 0), (-0.01, 0, 0), (0, 1e-4, 0), (0, -1e-4, 0), (0, 0, 1e-5)):
        assert best > loglik(fit.kappa + dk, fit.theta + dth, fit.sigma + ds)


def test_vasicek_bond_option_quantlib_parity_and_limits():
    # QuantLib 1.44: Vasicek(0.03, 0.6, 0.05, 0.02).discountBondOption(Option.Call, 0.85, 2, 5)
    # and (Option.Put, 0.9, 2, 5)
    call = vasicek_bond_option(0.03, *VAS, 2.0, 5.0, 0.85)
    assert call == pytest.approx(0.019515671375802294, abs=1e-15)
    assert vasicek_bond_option(0.03, *VAS, 2.0, 5.0, 0.9, kind="put") == pytest.approx(
        0.029347383874756664, abs=1e-15
    )
    p2, p5 = vasicek_bond_price(0.03, *VAS, 2.0), vasicek_bond_price(0.03, *VAS, 5.0)
    put = vasicek_bond_option(0.03, *VAS, 2.0, 5.0, 0.85, kind="put")
    # put-call parity: C - P = P(0, S) - K P(0, T)
    assert call - put == pytest.approx(p5 - 0.85 * p2, abs=1e-15)
    # expiry 0 and sigma 0 give the intrinsic value of the forward bond
    assert vasicek_bond_option(0.03, *VAS, 0.0, 5.0, 0.7) == pytest.approx(p5 - 0.7, abs=1e-16)
    assert vasicek_bond_option(0.03, 0.6, 0.05, 0.0, 2.0, 5.0, 0.99, kind="call") == 0.0


def test_vasicek_bond_option_against_monte_carlo():
    # independent method: simulate r(T) and the discount factor to T, then pay
    # max(P(T, S; r_T) - K, 0); 1.0 years to expiry in 20 exact steps
    dt, strike = 0.05, 0.9
    paths = vasicek_simulate(0.03, *VAS, dt=dt, steps=20, paths=6000, seed=3)
    values = []
    for p in paths:
        disc = math.exp(-dt * (sum(p) - 0.5 * (p[0] + p[-1])))
        values.append(disc * max(vasicek_bond_price(p[-1], *VAS, 2.0) - strike, 0.0))
    mean = statistics.fmean(values)
    stderr = statistics.stdev(values) / math.sqrt(len(values))
    assert abs(mean - vasicek_bond_option(0.03, *VAS, 1.0, 3.0, strike)) <= 3.0 * stderr


# ------------------------------------------------------------------------------------------ CIR
def test_cir_bond_price_quantlib_and_limits():
    # QuantLib 1.44: CoxIngersollRoss(r0=0.04, theta=0.05, k=0.5, sigma=0.15)
    # .discountBond(0, 3, 0.04)
    assert cir_bond_price(0.04, *CIR, 3.0) == pytest.approx(0.8755957270464444, abs=1e-15)
    assert cir_bond_price(0.04, *CIR, 0.0) == 1.0
    # limit sigma -> 0: same deterministic path as Vasicek (the sigma^2 correction is 6e-10)
    b = (1 - math.exp(-0.5 * 3.0)) / 0.5
    assert cir_bond_price(0.04, 0.5, 0.05, 1e-4, 3.0) == pytest.approx(
        math.exp(-(0.05 * 3.0 + (0.04 - 0.05) * b)), abs=1e-8
    )
    # r = 0 is allowed and leaves only A
    assert 0.0 < cir_bond_price(0.0, *CIR, 3.0) < 1.0
    assert cir_bond_price(0.0, *CIR, 3.0) > cir_bond_price(0.04, *CIR, 3.0)


def test_cir_yield_curve_limits():
    ys = cir_yield_curve(0.04, *CIR, [1e-6, 1.0, 3000.0])
    h = math.sqrt(0.5**2 + 2 * 0.15**2)
    # short end is the short rate, long end is 2 kappa theta / (kappa + h)
    assert ys[0] == pytest.approx(0.04, abs=1e-7)
    assert ys[-1] == pytest.approx(2 * 0.5 * 0.05 / (0.5 + h), abs=5e-5)
    assert ys[1] == pytest.approx(-math.log(cir_bond_price(0.04, *CIR, 1.0)), abs=1e-16)


def test_cir_bond_price_against_monte_carlo():
    dt = 0.05
    paths = cir_simulate(0.04, *CIR, dt=dt, steps=60, paths=4000, seed=7)
    mean, stderr = mc_bond_price(paths, dt)
    assert abs(mean - cir_bond_price(0.04, *CIR, 3.0)) <= 3.0 * stderr
    assert stderr < 1.5e-3


def test_cir_transition_formula():
    m = cir_transition(0.03, *CIR, 0.5)
    e = math.exp(-0.25)
    assert m.mean == pytest.approx(0.05 + (0.03 - 0.05) * e, abs=1e-16)
    assert m.variance == pytest.approx(
        0.03 * 0.15**2 / 0.5 * (e - e * e) + 0.05 * 0.15**2 / (2 * 0.5) * (1 - e) ** 2, abs=1e-18
    )
    start = cir_transition(0.03, *CIR, 0.0)
    assert (start.mean, start.variance) == (0.03, 0.0)
    far = cir_transition(0.03, *CIR, 200.0)
    # stationary gamma law: mean theta, variance theta sigma^2 / (2 kappa)
    assert far.mean == pytest.approx(0.05, abs=1e-15)
    assert far.variance == pytest.approx(0.05 * 0.15**2 / 1.0, abs=1e-18)


@pytest.mark.parametrize(
    ("r0", "params", "dt", "seed"),
    [
        (0.03, (0.5, 0.05, 0.15), 0.5, 1),  # Feller holds, small Poisson means
        (0.01, (0.3, 0.02, 0.30), 1.0, 2),  # Feller violated: mass near zero
        (0.05, (0.5, 0.05, 0.05), 0.01, 4),  # Poisson mean 400: the rejection sampler
    ],
)
def test_cir_simulation_moments(r0, params, dt, seed):
    ends = [p[-1] for p in cir_simulate(r0, *params, dt=dt, steps=1, paths=20000, seed=seed)]
    # the variance of a skewed law is estimated less precisely than a normal one: 6%
    assert_moments(ends, cir_transition(r0, *params, dt), var_rel=0.06)
    assert min(ends) >= 0.0


def test_feller_condition():
    assert feller_condition(0.5, 0.05, 0.15) is True
    assert feller_condition(0.3, 0.02, 0.30) is False
    assert feller_condition(1.0, 0.125, 0.5) is True  # boundary 2 kappa theta = sigma^2
    with pytest.raises(ValueError, match="sigma must be positive"):
        feller_condition(0.5, 0.05, 0.0)


def test_noncentral_chi2_cdf_matches_scipy_and_mpmath():
    # scipy 1.18.1: scipy.stats.ncx2.cdf(x, df, nc)
    rows = [
        (3.0, 2.5, 1.2, 0.517631464007547),
        (40.0, 4.4, 35.0, 0.5514841850839457),
        (900.0, 8.0, 1000.0, 0.04124497049447261),
        (0.5, 0.7, 0.0, 0.6490247029684165),
        (1500.0, 3.0, 1400.0, 0.900950904429608),
    ]
    for x, df, nc, expected in rows:
        assert noncentral_chi2_cdf(x, df, nc) == pytest.approx(expected, abs=5e-15)
    # mpmath 1.4.1 at 60 digits: Poisson mixture with the central CDFs from the recurrence
    # P(a+1, y) = P(a, y) - y^a e^-y / Gamma(a+1), at x = mean + z sd for several z.
    # (scipy 1.18.1 agrees with these to 1e-15 at nc = 300 and to 5e-14 at nc = 1e6.)
    big = [
        (197.90389056261517, 2.0, 300.0, 0.00051050485872444687),
        (284.6506484271025, 2.0, 300.0, 0.31626101208170216),
        (302.0, 2.0, 300.0, 0.51148936698081131),
        (336.6987031457949, 2.0, 300.0, 0.84153491414807781),
        (440.7948125831798, 2.0, 300.0, 0.99986806828743646),
        (301.0, 1.0, 300.0, 0.51150529522913218),
        (9404.3340036296, 4.4, 10000.0, 0.0011777278793230082),
        (10004.4, 4.4, 10000.0, 0.501994370713149),
        (10804.487995160533, 4.4, 10000.0, 0.99995716626164877),
        (98112.58597032698, 10.0, 100000.0, 0.001294342735734987),
        (99693.76432838783, 10.0, 100000.0, 0.30895536458035624),
        (100010.0, 10.0, 100000.0, 0.50063075763765493),
        (102539.88537289736, 10.0, 100000.0, 0.99996504458741265),
        (994002.9955000017, 3.0, 1000000.0, 0.001332220605822205),
        (999002.9992500002, 3.0, 1000000.0, 0.30866959748281447),
        (1000003.0, 3.0, 1000000.0, 0.50019947091579601),
        (1002003.0014999994, 3.0, 1000000.0, 0.84134480650071553),
        (1008003.0059999977, 3.0, 1000000.0, 0.99996731408819607),
        (1000007.5, 7.5, 1000000.0, 0.50019947054178957),
        (99940002.499625, 2.5, 100000000.0, 0.0013481257909536675),
        (100000002.5, 2.5, 100000000.0, 0.50001994711383722),
        (100020002.500125, 2.5, 100000000.0, 0.84134474667347994),
    ]
    for x, df, nc, expected in big:
        # measured worst error on this grid: 1.9e-15
        assert noncentral_chi2_cdf(x, df, nc) == pytest.approx(expected, abs=5e-15)
    # regression: 40 standard deviations above the mean at nc = 1e6 the CDF is 1 (it used
    # to return 1 - 2.2e-10)
    assert noncentral_chi2_cdf(1e6 + 3 + 40 * math.sqrt(4e6), 3.0, 1e6) == 1.0
    assert noncentral_chi2_cdf(0.0, 3.0, 2.0) == 0.0
    assert noncentral_chi2_cdf(1e-300, 3.0, 1e6) == 0.0
    assert noncentral_chi2_cdf(1e6, 3.0, 2.0) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError, match="df must be positive"):
        noncentral_chi2_cdf(1.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="nc must be non-negative"):
        noncentral_chi2_cdf(1.0, 2.0, -1.0)
    with pytest.raises(ValueError, match="nc must not exceed 1e\\+08"):
        noncentral_chi2_cdf(1.0, 2.0, 2e8)


def test_cir_bond_option_short_expiry_floor_and_work_bound():
    # regression cases (r, kappa, theta, sigma, expiry, bond maturity, moneyness): deep
    # in-the-money calls whose put, by parity, used to come out as -1e-11 to -1e-14
    cases = [
        (1e-06, 0.5, 0.05, 0.001, 0.0001, 1.0, 0.9),
        (0.01, 0.5, 0.05, 0.15, 0.0001, 1.0, 0.99),
        (0.01, 0.5, 0.05, 0.15, 0.01, 0.02, 0.9),
        (0.01, 0.3, 0.02, 0.3, 0.0001, 1.0, 0.9),
    ]
    for r, kappa, theta, sigma, expiry, maturity, moneyness in cases:
        p_t = cir_bond_price(r, kappa, theta, sigma, expiry)
        p_s = cir_bond_price(r, kappa, theta, sigma, maturity)
        strike = moneyness * p_s / p_t
        call = cir_bond_option(r, kappa, theta, sigma, expiry, maturity, strike)
        put = cir_bond_option(r, kappa, theta, sigma, expiry, maturity, strike, kind="put")
        assert put >= 0.0
        # the rate cannot move far in so short a time: the call is its intrinsic value
        # P(S) - K P(T) = (1 - moneyness) P(S), recomputed here
        assert call == pytest.approx((1.0 - moneyness) * p_s, abs=1e-13)
        assert put == pytest.approx(0.0, abs=1e-13)
    # the noncentrality grows like 4 r / (sigma^2 expiry) = 7e9 here: the function refuses
    # instead of summing a series of that length
    with pytest.raises(ValueError, match="expiry is too short for the CIR option formula"):
        cir_bond_option(0.04, *CIR, 1e-9, 3.0, 0.9)
    # a hundred times longer is still priced, at its intrinsic value P(S) - K P(T)
    p_s = cir_bond_price(0.04, *CIR, 3.0)
    p_t = cir_bond_price(0.04, *CIR, 1e-7)
    assert cir_bond_option(0.04, *CIR, 1e-7, 3.0, 0.8) == pytest.approx(p_s - 0.8 * p_t, abs=1e-13)


def test_yield_curves_come_from_the_log_price():
    # regression: yields used to be -log(exp(ln P)) / tau, which returned -0.0 at
    # tau = 1e-15 and raised at tau = 2e4 (the price underflows).
    # Hand values: as tau -> 0 the yield is r; as tau -> infinity
    #   Vasicek  y = theta - sigma^2 / (2 kappa^2) + ((r - theta) / kappa
    #                + 3 sigma^2 / (4 kappa^3)) / tau        (B -> 1 / kappa)
    #   CIR      y = [B r - (2 kappa theta / sigma^2)((kappa - h) tau / 2
    #                + ln(2 h / (kappa + h)))] / tau,  B -> 2 / (kappa + h)
    kappa, theta, sigma = VAS
    ys = vasicek_yield_curve(0.03, *VAS, [1e-15, 1e-17, 2e4])
    assert ys[0] == pytest.approx(0.03, rel=1e-14)
    assert ys[1] == pytest.approx(0.03, rel=1e-14)
    expected = theta - sigma**2 / (2 * kappa**2)
    expected += ((0.03 - theta) / kappa + 3 * sigma**2 / (4 * kappa**3)) / 2e4
    assert ys[2] == pytest.approx(expected, rel=1e-13)
    kappa, theta, sigma = CIR
    h = math.sqrt(kappa**2 + 2 * sigma**2)
    yc = cir_yield_curve(0.04, *CIR, [1e-15, 2e4, 1e7])
    assert yc[0] == pytest.approx(0.04, rel=1e-14)
    for tau, got in zip((2e4, 1e7), yc[1:], strict=True):
        log_a = (
            2 * kappa * theta / sigma**2 * ((kappa - h) * tau / 2 + math.log(2 * h / (kappa + h)))
        )
        assert got == pytest.approx((2 / (kappa + h) * 0.04 - log_a) / tau, rel=1e-12)
    # the bond price itself underflows to 0 at that maturity, which is its limit
    assert cir_bond_price(0.04, *CIR, 2e4) == 0.0


def test_cir_bond_option_quantlib_parity_and_limits():
    # QuantLib 1.44: CoxIngersollRoss(0.04, 0.05, 0.5, 0.15)
    # .discountBondOption(Option.Call, 0.85, 2, 5) and (Option.Put, 0.88, 2, 5).
    # 1e-11: QuantLib and this module sum the noncentral chi-square series differently.
    call = cir_bond_option(0.04, *CIR, 2.0, 5.0, 0.85)
    assert call == pytest.approx(0.02504700658585387, abs=1e-11)
    assert cir_bond_option(0.04, *CIR, 2.0, 5.0, 0.88, kind="put") == pytest.approx(
        0.018425207529116024, abs=1e-11
    )
    p2, p5 = cir_bond_price(0.04, *CIR, 2.0), cir_bond_price(0.04, *CIR, 5.0)
    put = cir_bond_option(0.04, *CIR, 2.0, 5.0, 0.85, kind="put")
    assert call - put == pytest.approx(p5 - 0.85 * p2, abs=1e-15)
    assert cir_bond_option(0.04, *CIR, 0.0, 5.0, 0.7) == pytest.approx(p5 - 0.7, abs=1e-16)
    # the bond is worth at most A(S - T) at expiry (r = 0): a higher strike is never reached
    ceiling = cir_bond_price(0.0, *CIR, 3.0)
    assert cir_bond_option(0.04, *CIR, 2.0, 5.0, ceiling + 1e-6) == 0.0
    assert cir_bond_option(0.04, *CIR, 2.0, 5.0, ceiling + 1e-6, kind="put") == pytest.approx(
        (ceiling + 1e-6) * p2 - p5, abs=1e-16
    )


def test_cir_bond_option_against_monte_carlo():
    dt, strike = 0.05, 0.9
    paths = cir_simulate(0.04, *CIR, dt=dt, steps=20, paths=6000, seed=3)
    values = []
    for p in paths:
        disc = math.exp(-dt * (sum(p) - 0.5 * (p[0] + p[-1])))
        values.append(disc * max(cir_bond_price(p[-1], *CIR, 2.0) - strike, 0.0))
    mean = statistics.fmean(values)
    stderr = statistics.stdev(values) / math.sqrt(len(values))
    assert abs(mean - cir_bond_option(0.04, *CIR, 1.0, 3.0, strike)) <= 3.0 * stderr


def test_log_bessel_and_exact_likelihood_match_scipy():
    # scipy 1.18.1: log(scipy.special.ive(nu, z)) + z
    rows = [
        (-0.5, 0.3, 0.4205358194441813),
        (0.0, 2.0, 0.8239935414829562),
        (4.0, 25.0, 22.150799528813145),
        (4.0, 240.0, 236.30786161619747),
        (3.3, 5000.0, 4994.821400764704),
        (60.0, 100.0, 79.19174702982741),
        (60.0, 9000.0, 8994.328575056827),
        (0.7, 35.0, 32.29990848313441),
        (150.0, 20000.0, 19993.56681251449),
    ]
    for nu, z, expected in rows:
        assert _log_bessel_i(nu, z) == pytest.approx(expected, rel=1e-14, abs=1e-14)
    # scipy 1.18.1: sum over transitions of log(2c) + ncx2.logpdf(2 c r', 2q + 2, 2u) with
    # kappa=0.8, theta=0.05, sigma=0.12, dt=1/12 -> 22.44789544569088
    data = [0.04, 0.035, 0.026, 0.029, 0.033, 0.037, 0.045]
    assert -_cir_exact_nll(data, 1 / 12, 0.8, 0.05, 0.12) == pytest.approx(
        22.44789544569088, abs=1e-11
    )


@pytest.mark.parametrize("method", ["exact", "quasi"])
def test_cir_calibration_recovers_parameters(method):
    true = (0.8, 0.05, 0.12)
    path = cir_simulate(0.04, *true, dt=1 / 12, steps=1500, seed=3)[0]
    fit = cir_calibrate(path, 1 / 12, method=method)
    assert fit.converged and fit.method == method
    # 125 years of monthly data: standard errors about sqrt(2 kappa / T) = 0.11 for kappa,
    # sigma sqrt(theta) / (kappa sqrt(T)) = 0.003 for theta and sigma / sqrt(2 n) = 0.002
    assert fit.kappa == pytest.approx(0.8, abs=0.33)
    assert fit.theta == pytest.approx(0.05, abs=0.009)
    assert fit.sigma == pytest.approx(0.12, abs=0.006)
    if method == "exact":
        # optimality: the maximised likelihood is at least the likelihood at the truth
        assert fit.loglik >= -_cir_exact_nll(path, 1 / 12, *true)
        assert fit.loglik == pytest.approx(
            -_cir_exact_nll(path, 1 / 12, fit.kappa, fit.theta, fit.sigma), rel=1e-13
        )


def test_short_rate_validation_errors():
    with pytest.raises(ValueError, match="kappa must be positive"):
        vasicek_bond_price(0.03, 0.0, 0.05, 0.02, 1.0)
    with pytest.raises(ValueError, match="sigma must be non-negative"):
        vasicek_bond_price(0.03, 0.5, 0.05, -0.02, 1.0)
    with pytest.raises(ValueError, match="maturity must be non-negative"):
        vasicek_bond_price(0.03, 0.5, 0.05, 0.02, -1.0)
    with pytest.raises(ValueError, match="r must be a finite"):
        vasicek_transition(math.nan, 0.5, 0.05, 0.02, 1.0)
    with pytest.raises(ValueError, match="r must be non-negative"):
        cir_bond_price(-0.01, *CIR, 1.0)
    with pytest.raises(ValueError, match="theta must be positive"):
        cir_transition(0.03, 0.5, 0.0, 0.1, 1.0)
    with pytest.raises(ValueError, match="dt must be positive"):
        vasicek_simulate(0.03, *VAS, dt=0.0, steps=5)
    with pytest.raises(ValueError, match="steps must be an integer"):
        cir_simulate(0.03, *CIR, dt=0.1, steps=0)
    with pytest.raises(ValueError, match="paths must be an integer"):
        cir_simulate(0.03, *CIR, dt=0.1, steps=5, paths=0)
    with pytest.raises(ValueError, match="bond_maturity must be greater than expiry"):
        vasicek_bond_option(0.03, *VAS, 2.0, 2.0, 0.9)
    with pytest.raises(ValueError, match="strike must be positive"):
        cir_bond_option(0.03, *CIR, 1.0, 2.0, 0.0)
    with pytest.raises(ValueError, match="kind must be"):
        cir_bond_option(0.03, *CIR, 1.0, 2.0, 0.9, kind="payer")  # type: ignore[arg-type]


def test_calibration_validation_errors():
    with pytest.raises(ValueError, match="rates needs at least 3 observations"):
        vasicek_calibrate([0.03, 0.031], 1 / 12)
    with pytest.raises(ValueError, match="rates must contain only finite"):
        vasicek_calibrate([0.03, math.nan, 0.031, 0.03], 1 / 12)
    with pytest.raises(ValueError, match="dt must be positive"):
        vasicek_calibrate([0.03, 0.031, 0.032, 0.03], 0.0)
    with pytest.raises(ValueError, match="no mean reversion"):
        vasicek_calibrate([0.01 * 1.1**i for i in range(20)], 1 / 12)
    with pytest.raises(ValueError, match="rates must not be constant"):
        vasicek_calibrate([0.03] * 10, 1 / 12)
    with pytest.raises(ValueError, match="rates must be positive"):
        cir_calibrate([0.03, 0.0, 0.031, 0.03, 0.02], 1 / 12)
    with pytest.raises(ValueError, match="method must be"):
        cir_calibrate([0.03, 0.02, 0.031, 0.03, 0.02], 1 / 12, method="ols")  # type: ignore[arg-type]


# ----------------------------------------------------------------------------------- Hull-White
FLAT = ZeroCurve((0.0, 40.0), (0.04, 0.04))
# a smooth upward-sloping curve sampled every 0.05 years
GRID = tuple(0.05 * i for i in range(0, 201))
SMOOTH = ZeroCurve(GRID, tuple(nelson_siegel_zero(t, 0.045, -0.02, 0.015, 1.8) for t in GRID))
KINKED = ZeroCurve((1.0, 3.0, 10.0), (0.03, 0.035, 0.045), "log_linear_discount", "flat_forward")
STEEP = ZeroCurve((0.0, 1.0, 3.0, 10.0), (0.02, 0.03, 0.035, 0.045), extrapolation="flat_forward")


@pytest.mark.parametrize("curve", [FLAT, SMOOTH, KINKED, STEEP])
def test_hull_white_reprices_the_initial_curve(curve):
    hw = HullWhite(curve, 0.1, 0.01)
    r0 = curve.instantaneous_forward(0.0)
    for mat in (0.0, 0.5, 1.0, 2.7, 7.0, 10.0):
        # P(0, T) from the model at r(0) = f(0, 0) is the input discount factor
        assert hw.bond_price(0.0, mat, r0) == pytest.approx(curve.discount(mat), abs=1e-15)
    assert hw.bond_price(3.0, 3.0, 0.07) == 1.0
    # a higher short rate lowers the bond price by the factor exp(-B dr)
    b = (1 - math.exp(-0.1 * 4.0)) / 0.1
    ratio = hw.bond_price(2.0, 6.0, 0.05) / hw.bond_price(2.0, 6.0, 0.04)
    assert ratio == pytest.approx(math.exp(-0.01 * b), abs=1e-15)


def test_hull_white_bond_option_and_caplet_match_quantlib():
    # QuantLib 1.44: HullWhite(flat 4% continuous curve, a=0.1, sigma=0.01)
    # .discountBondOption(Option.Call, 0.8, 2, 6), (Option.Put, 0.87, 2, 6) and the caplet
    # (1 + K tau) * discountBondOption(Option.Put, 1 / (1 + K tau), 1, 1.5) with K = 4.5%.
    hw = HullWhite(FLAT, 0.1, 0.01)
    assert hw.bond_option(2.0, 6.0, 0.8) == pytest.approx(0.0490979582291357, abs=1e-15)
    assert hw.bond_option(2.0, 6.0, 0.87, kind="put") == pytest.approx(
        0.023242126708782264, abs=1e-15
    )
    assert hw.caplet(1.0, 1.5, 0.045) == pytest.approx(0.000904597052084029, abs=1e-16)
    # parity: C - P = P(0, S) - K P(0, T)
    diff = hw.bond_option(2.0, 6.0, 0.8) - hw.bond_option(2.0, 6.0, 0.8, kind="put")
    assert diff == pytest.approx(FLAT.discount(6.0) - 0.8 * FLAT.discount(2.0), abs=1e-15)
    # limits: no time or no volatility leaves the intrinsic value of the forward bond
    assert hw.bond_option(0.0, 6.0, 0.7) == pytest.approx(FLAT.discount(6.0) - 0.7, abs=1e-16)
    quiet = HullWhite(FLAT, 0.1, 0.0)
    assert quiet.bond_option(2.0, 6.0, 0.8) == pytest.approx(
        FLAT.discount(6.0) - 0.8 * FLAT.discount(2.0), abs=1e-16
    )


def test_hull_white_bond_option_equals_vasicek_on_a_vasicek_curve():
    # Hull-White with constant parameters fitted to a Vasicek curve is the Vasicek model
    pillars = (0.0, 2.0, 5.0)
    ys = vasicek_yield_curve(0.03, *VAS, [2.0, 5.0])
    hw = HullWhite(ZeroCurve(pillars, (0.03, *ys)), VAS[0], VAS[2])
    for kind in ("call", "put"):
        assert hw.bond_option(2.0, 5.0, 0.87, kind=kind) == pytest.approx(
            vasicek_bond_option(0.03, *VAS, 2.0, 5.0, 0.87, kind=kind), abs=1e-15
        )


def test_hull_white_caplet_floorlet_parity():
    hw = HullWhite(SMOOTH, 0.1, 0.01)
    for k in (0.02, 0.04, 0.07):
        diff = hw.caplet(2.0, 2.5, k, notional=1e6) - hw.floorlet(2.0, 2.5, k, notional=1e6)
        # caplet - floorlet = payer FRA, whatever the model
        assert diff == pytest.approx(fra_value(SMOOTH, 2.0, 2.5, k, notional=1e6), abs=1e-8)
    with pytest.raises(ValueError, match="end must be greater than start"):
        hw.caplet(2.0, 2.0, 0.03)
    with pytest.raises(ValueError, match=r"1 \+ strike"):
        hw.floorlet(2.0, 2.5, -3.0)


def test_hull_white_swaption_matches_quantlib():
    # QuantLib 1.44: JamshidianSwaptionEngine(HullWhite(flat 4% continuous, a=0.1,
    # sigma=0.01)) on a 2y-into-5y swaption, notional 1, 30/360 unadjusted schedules:
    # payer K=4.5% annual 0.010130033615782129, receiver K=4% annual 0.015715665627427218,
    # payer K=4.5% semi-annual 0.009334191303719477.
    # Tolerance 1e-8: QuantLib solves the critical rate to 1e-8 only.
    hw = HullWhite(FLAT, 0.1, 0.01)
    assert hw.swaption(2.0, 5.0, 0.045) == pytest.approx(0.010130033615782129, abs=1e-8)
    assert hw.swaption(2.0, 5.0, 0.04, kind="receiver") == pytest.approx(
        0.015715665627427218, abs=1e-8
    )
    assert hw.swaption(2.0, 5.0, 0.045, frequency=2) == pytest.approx(
        0.009334191303719477, abs=1e-8
    )


def test_hull_white_swaption_parity_bounds_and_one_period_case():
    hw = HullWhite(SMOOTH, 0.05, 0.012)
    for k in (0.02, 0.045, 0.07):
        payer = hw.swaption(2.0, 5.0, k, frequency=2, notional=1e6)
        receiver = hw.swaption(2.0, 5.0, k, frequency=2, kind="receiver", notional=1e6)
        forward_swap = swap_value(SMOOTH, k, 7.0, frequency=2, start=2.0, notional=1e6)
        # payer - receiver = forward swap, a model-free identity
        assert payer - receiver == pytest.approx(forward_swap, abs=1e-8)
        # model-free bounds: at least the intrinsic value, at most the floating leg
        assert payer >= max(forward_swap, 0.0)
        assert payer <= 1e6 * (SMOOTH.discount(2.0) - SMOOTH.discount(7.0))
    # a one-period swaption is a caplet (payer) or floorlet (receiver)
    assert hw.swaption(2.0, 1.0, 0.04) == pytest.approx(hw.caplet(2.0, 3.0, 0.04), abs=1e-15)
    assert hw.swaption(2.0, 1.0, 0.04, kind="receiver") == pytest.approx(
        hw.floorlet(2.0, 3.0, 0.04), abs=1e-15
    )
    # no volatility: the swaption is worth its intrinsic value
    quiet = HullWhite(SMOOTH, 0.05, 0.0)
    itm = swap_value(SMOOTH, 0.02, 7.0, frequency=2, start=2.0)
    assert quiet.swaption(2.0, 5.0, 0.02, frequency=2) == pytest.approx(itm, abs=1e-14)
    assert quiet.swaption(2.0, 5.0, 0.02, frequency=2, kind="receiver") == pytest.approx(
        0.0, abs=1e-14
    )


def test_hull_white_transition_and_simulation():
    hw = HullWhite(SMOOTH, 0.1, 0.01)
    r0 = SMOOTH.instantaneous_forward(0.0)
    m = hw.transition(0.0, 2.0, r0)
    # from time 0 the mean is alpha(t) = f(0, t) + sigma^2 (1 - e^(-a t))^2 / (2 a^2)
    alpha = SMOOTH.instantaneous_forward(2.0) + 0.01**2 * (1 - math.exp(-0.2)) ** 2 / 0.02
    assert m.mean == pytest.approx(alpha, abs=1e-16)
    assert m.variance == pytest.approx(0.01**2 * (1 - math.exp(-0.4)) / 0.2, abs=1e-18)
    same = hw.transition(2.0, 2.0, 0.07)
    assert (same.mean, same.variance) == (0.07, 0.0)
    paths = hw.simulate(dt=0.05, steps=40, paths=4000, seed=9)
    assert paths == hw.simulate(dt=0.05, steps=40, paths=4000, seed=9)
    assert all(len(p) == 41 and p[0] == r0 for p in paths)
    ends = [p[-1] for p in paths]
    # variance of 4000 normals: relative standard error 2.2%
    assert_moments(ends, m, var_rel=0.07)
    # Monte Carlo of exp(-integral r) reprices P(0, 2)
    mean, stderr = mc_bond_price(paths, 0.05)
    assert abs(mean - SMOOTH.discount(2.0)) <= 3.0 * stderr
    # martingale check of P(t, T; r): E[exp(-int_0^2 r) P(2, 5; r_2)] = P(0, 5)
    values = [
        math.exp(-0.05 * (sum(p) - 0.5 * (p[0] + p[-1]))) * hw.bond_price(2.0, 5.0, p[-1])
        for p in paths
    ]
    mean5 = statistics.fmean(values)
    stderr5 = statistics.stdev(values) / math.sqrt(len(values))
    assert abs(mean5 - SMOOTH.discount(5.0)) <= 3.0 * stderr5


def test_hull_white_simulation_starts_at_the_curve_short_rate():
    # linear_zero with a pillar at 0: the paths start at that pillar's rate
    assert HullWhite(STEEP, 0.1, 0.01).simulate(dt=0.1, steps=2, seed=1)[0][0] == pytest.approx(
        0.02, abs=1e-15
    )
    # log_linear_discount has no pillar at 0; the short rate is the first zero rate
    assert HullWhite(KINKED, 0.1, 0.01).simulate(dt=0.1, steps=2, seed=1)[0][0] == 0.03


def test_hull_white_validation_errors():
    with pytest.raises(ValueError, match="curve must be a ZeroCurve"):
        HullWhite(object(), 0.1, 0.01)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="a must be positive"):
        HullWhite(FLAT, 0.0, 0.01)
    with pytest.raises(ValueError, match="sigma must be non-negative"):
        HullWhite(FLAT, 0.1, -0.01)
    hw = HullWhite(FLAT, 0.1, 0.01)
    with pytest.raises(ValueError, match="maturity must not be less than t"):
        hw.bond_price(2.0, 1.0, 0.03)
    with pytest.raises(ValueError, match="t must not be less than s"):
        hw.transition(2.0, 1.0, 0.03)
    with pytest.raises(ValueError, match="strike must be positive"):
        hw.swaption(2.0, 5.0, -0.01)
    with pytest.raises(ValueError, match="expiry must be positive"):
        hw.swaption(0.0, 5.0, 0.03)
    with pytest.raises(ValueError, match="kind must be"):
        hw.swaption(2.0, 5.0, 0.03, kind="call")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bond_maturity must be greater than expiry"):
        hw.bond_option(3.0, 2.0, 0.9)
    with pytest.raises(ValueError, match="steps must be an integer"):
        hw.simulate(dt=0.1, steps=0)
    # the curve's own extrapolation rule applies: no pillar at 0 and 'raise' cannot simulate
    late = HullWhite(ZeroCurve((1.0, 5.0), (0.03, 0.04)), 0.1, 0.01)
    with pytest.raises(ValueError, match="outside the pillar range"):
        late.simulate(dt=0.1, steps=3)
