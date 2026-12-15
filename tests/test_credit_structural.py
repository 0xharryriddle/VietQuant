"""Merton model, two-equation solver, KMV iteration, naive DD and Black-Cox tests."""

import math
import random

import pytest

from vietquant.credit.structural import (
    black_cox_default_probability,
    distance_to_default,
    kmv_asset_volatility,
    merton_credit_spread,
    merton_debt,
    merton_default_probability,
    merton_equity,
    merton_solve,
    naive_distance_to_default,
)
from vietquant.derivatives.pricing import bs_delta, bs_price
from vietquant.numerics import normal_cdf

V, F, T, R, SIG = 120.0, 100.0, 2.0, 0.03, 0.25


# ------------------------------------------------------------------------------ Merton
def test_equity_is_black_scholes_call_and_values_add_up():
    # identity: equity is a call on the assets struck at the debt face value
    e = merton_equity(V, F, T, R, SIG)
    assert e == pytest.approx(bs_price(V, F, T, R, SIG), abs=1e-13)
    # identity: E + D = V (balance sheet), for healthy and distressed firms
    for v in (40.0, 90.0, 120.0, 400.0):
        total = merton_equity(v, F, T, R, SIG) + merton_debt(v, F, T, R, SIG)
        assert total == pytest.approx(v, abs=1e-11)
    # identity: debt = risk-free bond minus a put on the assets
    put = bs_price(V, F, T, R, SIG, kind="put")
    assert merton_debt(V, F, T, R, SIG) == pytest.approx(F * math.exp(-R * T) - put, abs=1e-13)


def test_hull_worked_example():
    # Worked example with equity 3, equity volatility 80%, debt 10 due in 1 year, r = 5%: the
    # two-equation solve gives asset value 12.40, asset volatility 21.23%, N(-d2) = 12.7% and
    # debt value 9.40.  (These are the inputs of the Merton-model example in Hull, Options,
    # Futures, and Other Derivatives; the printed figures were not looked up.)
    sol = merton_solve(3.0, 0.80, 10.0, 1.0, 0.05)
    assert sol.asset_value == pytest.approx(12.40, abs=5e-3)
    assert sol.asset_vol == pytest.approx(0.2123, abs=5e-5)
    assert sol.default_probability == pytest.approx(0.127, abs=5e-4)
    assert sol.debt_value == pytest.approx(9.40, abs=5e-3)
    # the same example: expected loss on the debt is about 1.2% of its no-default value 9.51
    no_default = 10.0 * math.exp(-0.05)
    assert (no_default - sol.debt_value) / no_default == pytest.approx(0.012, abs=5e-4)
    # internal consistency of the dataclass
    assert merton_equity(sol.asset_value, 10.0, 1.0, 0.05, sol.asset_vol) == pytest.approx(
        3.0, abs=1e-12
    )
    assert sol.default_probability == pytest.approx(normal_cdf(-sol.distance_to_default), abs=0)
    assert sol.credit_spread == pytest.approx(
        merton_credit_spread(sol.asset_value, 10.0, 1.0, 0.05, sol.asset_vol), abs=1e-15
    )


def test_credit_spread_reprices_the_debt():
    # identity: D = F exp(-(r + s) T)
    s = merton_credit_spread(V, F, T, R, SIG)
    assert s > 0.0
    assert F * math.exp(-(R + s) * T) == pytest.approx(merton_debt(V, F, T, R, SIG), abs=1e-11)
    # limit: a firm with far more assets than debt has almost no spread, and the log1p form
    # keeps it positive instead of rounding to zero
    tiny = merton_credit_spread(1000.0, F, T, R, 0.2)
    assert 0.0 < tiny < 1e-12
    # spread rises with leverage and with asset volatility
    assert merton_credit_spread(105.0, F, T, R, SIG) > s
    assert merton_credit_spread(V, F, T, R, 0.4) > s


def test_debt_and_spread_with_extreme_asset_volatility():
    # Regression: with sigma sqrt(T) = 50 the equity is worth almost all of the assets and
    # D = V - E cancelled to 0.0 (the spread then raised a math domain error).  Oracle: mpmath
    # 1.4.1 at 60 digits, D = V N(-d1) + F exp(-rT) N(d2) and s = -ln(D / F) / T - r, for
    # (V, F, T, r) = (3, 10, 1, 0.05):
    #   sigma = 50: D = 3.2649032127947005e-137,          s = 316.52351271475003
    #   sigma = 12: D = 1.0494444611798349e-8,            s = 20.625004897382253
    #   sigma = 80: D = 3.9e-349 (below double range),    s = 804.4923851411259
    assert merton_debt(3.0, 10.0, 1.0, 0.05, 50.0) == pytest.approx(
        3.2649032127947005e-137, rel=1e-11
    )
    assert merton_credit_spread(3.0, 10.0, 1.0, 0.05, 50.0) == pytest.approx(
        316.52351271475003, rel=1e-13
    )
    assert merton_debt(3.0, 10.0, 1.0, 0.05, 12.0) == pytest.approx(
        1.0494444611798349e-8, rel=1e-12
    )
    assert merton_credit_spread(3.0, 10.0, 1.0, 0.05, 12.0) == pytest.approx(
        20.625004897382253, rel=1e-13
    )
    # the debt value underflows to the documented 0.0, the spread stays finite (logarithms);
    # d2 is about -40 here, so this goes through the Mills-ratio expansion of ln N
    assert merton_debt(3.0, 10.0, 1.0, 0.05, 80.0) == 0.0
    assert merton_credit_spread(3.0, 10.0, 1.0, 0.05, 80.0) == pytest.approx(
        804.4923851411259, rel=1e-12
    )
    # the two branches of the spread agree where they meet (put = half the risk-free value
    # is crossed between these two volatilities): both reprice the debt
    for sigma in (0.9, 1.3):
        s = merton_credit_spread(8.0, 10.0, 1.0, 0.05, sigma)
        debt = merton_debt(8.0, 10.0, 1.0, 0.05, sigma)
        assert 10.0 * math.exp(-(0.05 + s)) == pytest.approx(debt, rel=1e-13)
    # mpmath, same formula, nearly risk-free debt (V, F, T, r, sigma) = (1000, 100, 2, 0.03,
    # 0.2): s = 1.7692788021772877e-18
    assert merton_credit_spread(1000.0, 100.0, 2.0, 0.03, 0.2) == pytest.approx(
        1.7692788021772877e-18, rel=1e-6
    )
    # the solver reports the debt value without cancellation as well
    equity = merton_equity(3.0, 10.0, 1.0, 0.05, 6.0)
    equity_vol = bs_delta(3.0, 10.0, 1.0, 0.05, 6.0) * 6.0 * 3.0 / equity
    sol = merton_solve(equity, equity_vol, 10.0, 1.0, 0.05)
    assert sol.debt_value == pytest.approx(merton_debt(3.0, 10.0, 1.0, 0.05, 6.0), rel=1e-6)
    assert sol.debt_value > 0.0


def test_default_probability_and_distance_to_default():
    # hand calculation of d2 for V=120, F=100, T=2, r=3%, sigma=25%
    d2 = (math.log(1.2) + (0.03 - 0.5 * 0.0625) * 2.0) / (0.25 * math.sqrt(2.0))
    assert distance_to_default(V, F, T, R, SIG) == pytest.approx(d2, abs=1e-14)
    pd_rn = merton_default_probability(V, F, T, R, SIG)
    assert pd_rn == pytest.approx(normal_cdf(-d2), abs=1e-15)
    # independent method: the risk-neutral default probability is the undiscounted price of a
    # digital put, exp(rT) dPut/dK, here by a central difference (error O(h^2) ~ 1e-9)
    h = 1e-3
    digital = (
        (bs_price(V, F + h, T, R, SIG, kind="put") - bs_price(V, F - h, T, R, SIG, kind="put"))
        / (2.0 * h)
        * math.exp(R * T)
    )
    assert pd_rn == pytest.approx(digital, abs=1e-8)
    # a higher physical drift lowers the default probability; drift moves DD by drift*sqrt(T)/sigma
    assert merton_default_probability(V, F, T, 0.10, SIG) < pd_rn
    shift = distance_to_default(V, F, T, 0.10, SIG) - d2
    assert shift == pytest.approx(0.07 * math.sqrt(T) / SIG, abs=1e-14)


@pytest.mark.parametrize(
    ("asset", "vol", "debt", "t", "r"),
    [
        (120.0, 0.25, 100.0, 2.0, 0.03),
        (12.4, 0.2123, 10.0, 1.0, 0.05),
        (80.0, 0.45, 100.0, 5.0, 0.01),  # assets below the debt face value
        (1000.0, 0.10, 100.0, 1.0, 0.04),  # almost no default risk
        (150.0, 0.60, 100.0, 0.5, -0.01),  # negative rate
    ],
)
def test_solver_round_trip(asset, vol, debt, t, r):
    # round trip: (V, sigma) -> (E, sigma_E) by the two Merton equations -> solver -> (V, sigma)
    equity = merton_equity(asset, debt, t, r, vol)
    equity_vol = bs_delta(asset, debt, t, r, vol) * vol * asset / equity
    sol = merton_solve(equity, equity_vol, debt, t, r)
    assert sol.asset_value == pytest.approx(asset, rel=1e-9)
    assert sol.asset_vol == pytest.approx(vol, rel=1e-8)
    assert sol.debt_value == pytest.approx(asset - equity, rel=1e-9)


def test_solver_bounds_hold_for_extreme_inputs():
    # the solution always satisfies E < V <= E + F exp(-rT) and
    # sigma_E E / (E + F exp(-rT)) <= sigma <= sigma_E (equity elasticity is at least 1)
    for equity, equity_vol, debt in [(1e-3, 2.5, 100.0), (500.0, 0.02, 1.0), (5.0, 0.9, 5000.0)]:
        sol = merton_solve(equity, equity_vol, debt, 1.0, 0.02)
        cap = equity + debt * math.exp(-0.02)
        assert equity < sol.asset_value <= cap * (1 + 1e-12)
        assert equity_vol * equity / cap * (1 - 1e-12) <= sol.asset_vol <= equity_vol
        assert merton_equity(sol.asset_value, debt, 1.0, 0.02, sol.asset_vol) == pytest.approx(
            equity, rel=1e-9
        )


def test_solver_reports_inputs_it_cannot_resolve():
    # equity of 1e-8 next to debt of 1e9: E + F is not distinguishable from F in double
    # precision, so no computed asset value can reproduce the equity
    with pytest.raises(ValueError, match="no asset value and asset volatility reproduce"):
        merton_solve(1e-8, 0.3, 1e9, 1.0, 0.0)


# --------------------------------------------------------------------------------- KMV
def _asset_path(n, sigma, drift, seed, start=150.0, per_year=252):
    """GBM path whose log returns have sample mean and standard deviation exactly as asked."""
    rng = random.Random(seed)
    z = [rng.gauss(0.0, 1.0) for _ in range(n)]
    m = math.fsum(z) / n
    s = math.sqrt(math.fsum((x - m) ** 2 for x in z) / (n - 1))
    step_sd, step_mean = sigma / math.sqrt(per_year), drift / per_year
    path = [start]
    for x in z:
        path.append(path[-1] * math.exp(step_mean + step_sd * (x - m) / s))
    return path


def test_kmv_recovers_the_asset_path_that_generated_the_equity():
    # round trip: build an asset path whose annualised sample log-return volatility is exactly
    # 0.25 and mean log return exactly 0.06, price equity with the Merton formula, then run
    # the iteration.  The true path is a fixed point of the procedure, so the estimate must
    # return it up to the convergence tolerance.
    sigma, mean_log, debt, t, r = 0.25, 0.06, 100.0, 1.0, 0.03
    assets = _asset_path(250, sigma, mean_log, seed=7)
    equity = [merton_equity(a, debt, t, r, sigma) for a in assets]
    res = kmv_asset_volatility(equity, debt, t, r, tol=1e-10)
    assert res.asset_vol == pytest.approx(sigma, abs=1e-8)
    assert res.asset_drift == pytest.approx(mean_log + 0.5 * sigma**2, abs=1e-7)
    assert len(res.asset_values) == len(equity)
    for got, want in zip(res.asset_values, assets, strict=True):
        assert got == pytest.approx(want, rel=1e-7)
    dd = distance_to_default(res.asset_values[-1], debt, t, res.asset_drift, res.asset_vol)
    assert res.distance_to_default == pytest.approx(dd, abs=1e-12)
    assert res.default_probability == pytest.approx(normal_cdf(-dd), abs=1e-15)
    assert 1 < res.iterations < 50
    # the equity volatility used as the starting point is higher than the asset volatility
    rets = [math.log(b / a) for a, b in zip(equity[:-1], equity[1:], strict=True)]
    mean = math.fsum(rets) / len(rets)
    eq_vol = math.sqrt(math.fsum((x - mean) ** 2 for x in rets) / (len(rets) - 1) * 252)
    assert eq_vol > 1.5 * sigma


def test_kmv_is_deterministic_and_reports_non_convergence():
    assets = _asset_path(60, 0.3, 0.0, seed=3)
    equity = [merton_equity(a, 120.0, 1.0, 0.02, 0.3) for a in assets]
    a = kmv_asset_volatility(equity, 120.0, 1.0, 0.02)
    assert a == kmv_asset_volatility(equity, 120.0, 1.0, 0.02)
    with pytest.raises(ValueError, match="did not converge within max_iter=1"):
        kmv_asset_volatility(equity, 120.0, 1.0, 0.02, max_iter=1)


def test_naive_distance_to_default_hand_calculation():
    # Naive distance to default (constants as usually attributed to Bharath and Shumway 2008;
    # the paper was not opened), worked by hand for E = 40, sigma_E = 50%, F = 60, expected
    # return 10%, T = 1:
    #   naive sigma_D = 0.05 + 0.25 * 0.5            = 0.175
    #   naive sigma_V = 0.4 * 0.5 + 0.6 * 0.175      = 0.305
    #   naive DD = (ln(100/60) + (0.10 - 0.305^2/2)) / 0.305
    #            = (0.5108256238 + 0.0534875) / 0.305 = 1.8502069632
    res = naive_distance_to_default(40.0, 0.5, 60.0, 0.10)
    assert res.debt_vol == pytest.approx(0.175, abs=1e-15)
    assert res.asset_vol == pytest.approx(0.305, abs=1e-15)
    assert res.distance_to_default == pytest.approx(1.8502069632, abs=1e-9)
    assert res.default_probability == pytest.approx(normal_cdf(-1.8502069632), abs=1e-9)
    # identity: with maturity T the formula is the Merton DD on V = E + F
    two = naive_distance_to_default(40.0, 0.5, 60.0, 0.10, maturity=2.0)
    assert two.distance_to_default == pytest.approx(
        distance_to_default(100.0, 60.0, 2.0, 0.10, 0.305), abs=1e-14
    )


# --------------------------------------------------------------------------- Black-Cox
def _first_passage_mc(v, barrier, t, drift, sigma, debt_face, n, seed):
    """Exact simulation: terminal log value plus the minimum of the Brownian bridge to it.

    Given the end point x_T, the minimum of a Brownian motion with volatility sigma over
    [0, T] is distributed as (x_T - sqrt(x_T^2 - 2 sigma^2 T ln U)) / 2 with U uniform, so
    there is no discrete-monitoring bias.
    """
    rng = random.Random(seed)
    b = math.log(barrier / v)
    k = b if debt_face is None else math.log(debt_face / v)
    m, s2 = (drift - 0.5 * sigma * sigma) * t, sigma * sigma * t
    hits = 0
    for _ in range(n):
        x = m + math.sqrt(s2) * rng.gauss(0.0, 1.0)
        low = 0.5 * (x - math.sqrt(x * x - 2.0 * s2 * math.log(1.0 - rng.random())))
        if low <= b or x < k:
            hits += 1
    p = hits / n
    return p, math.sqrt(p * (1.0 - p) / n)


@pytest.mark.parametrize(
    ("barrier", "drift", "sigma", "debt_face"),
    [(70.0, 0.05, 0.30, None), (85.0, -0.02, 0.20, None), (60.0, 0.04, 0.35, 90.0)],
)
def test_black_cox_matches_exact_monte_carlo(barrier, drift, sigma, debt_face):
    # independent method: Monte Carlo with an exactly sampled path minimum, 3 standard errors
    exact = black_cox_default_probability(100.0, barrier, 2.0, drift, sigma, debt_face=debt_face)
    mc, se = _first_passage_mc(100.0, barrier, 2.0, drift, sigma, debt_face, 40_000, seed=11)
    assert se < 0.003
    assert abs(exact - mc) <= 3.0 * se, (exact, mc, se)


def test_black_cox_limits_and_orderings():
    args = (100.0, 1.0, 0.05, 0.3)
    merton = merton_default_probability(100.0, 80.0, 1.0, 0.05, 0.3)
    # limit: a barrier far below the assets is never hit, leaving the Merton probability
    low = black_cox_default_probability(100.0, 1e-6, 1.0, 0.05, 0.3, debt_face=80.0)
    assert low == pytest.approx(merton, abs=1e-14)
    # a barrier equal to the debt face value: the terminal test adds nothing
    flat = black_cox_default_probability(100.0, 80.0, *args[1:])
    both = black_cox_default_probability(100.0, 80.0, *args[1:], debt_face=80.0)
    assert both == pytest.approx(flat, abs=1e-15)
    # first passage is at least as likely as default at maturity only, and rises with the barrier
    assert flat > merton
    probs = [black_cox_default_probability(100.0, b, *args[1:]) for b in (50, 70, 90, 99.9)]
    assert probs == sorted(probs)
    assert probs[-1] > 0.99
    # documented limit: already at or below the barrier
    assert black_cox_default_probability(80.0, 80.0, *args[1:]) == 1.0
    assert black_cox_default_probability(50.0, 80.0, *args[1:]) == 1.0
    # zero log-drift: reflection principle, PD = 2 N(b / (sigma sqrt(T)))
    sig = 0.3
    zero = black_cox_default_probability(100.0, 80.0, 1.0, 0.5 * sig * sig, sig)
    assert zero == pytest.approx(2.0 * normal_cdf(math.log(0.8) / sig), abs=1e-15)
    # strongly negative drift: exp(2mb/sigma^2) overflows on its own, the product does not
    steep = black_cox_default_probability(100.0, 99.0, 50.0, -3.0, 0.05)
    assert steep == pytest.approx(1.0, abs=1e-12)


# ------------------------------------------------------------------------------ errors
def test_validation_errors():
    with pytest.raises(ValueError, match="asset_value must be positive"):
        merton_equity(0.0, F, T, R, SIG)
    with pytest.raises(ValueError, match="maturity must be positive"):
        merton_debt(V, F, 0.0, R, SIG)
    with pytest.raises(ValueError, match="asset_vol must be positive"):
        merton_credit_spread(V, F, T, R, 0.0)
    with pytest.raises(ValueError, match="rate must be a finite number"):
        merton_equity(V, F, T, math.nan, SIG)
    with pytest.raises(ValueError, match="drift must be a finite number"):
        merton_default_probability(V, F, T, math.inf, SIG)
    with pytest.raises(ValueError, match="debt_face must be positive"):
        distance_to_default(V, -1.0, T, R, SIG)
    with pytest.raises(ValueError, match="equity_vol must be positive"):
        merton_solve(3.0, 0.0, 10.0, 1.0, 0.05)
    with pytest.raises(ValueError, match="equity_value must be positive"):
        merton_solve(-3.0, 0.8, 10.0, 1.0, 0.05)
    with pytest.raises(ValueError, match="equity_values needs at least 3"):
        kmv_asset_volatility([1.0, 2.0], 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="equity_values must be positive"):
        kmv_asset_volatility([1.0, 0.0, 2.0], 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="equity_values must not be constant"):
        kmv_asset_volatility([2.0, 2.0, 2.0], 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="periods_per_year must be an integer"):
        kmv_asset_volatility([1.0, 2.0, 3.0], 1.0, 1.0, 0.0, periods_per_year=0)
    with pytest.raises(ValueError, match="equity_vol must be positive"):
        naive_distance_to_default(40.0, -0.5, 60.0, 0.1)
    with pytest.raises(ValueError, match="barrier must be positive"):
        black_cox_default_probability(100.0, 0.0, 1.0, 0.05, 0.3)
    with pytest.raises(ValueError, match="debt_face must be at least barrier"):
        black_cox_default_probability(100.0, 80.0, 1.0, 0.05, 0.3, debt_face=70.0)
