"""Tests for ``vietquant.stats.meanreversion``.

Oracles, in the order of the file:

* OU maximum likelihood: scipy 1.17.1 ``Nelder-Mead`` on the exact likelihood and a numpy
  central-difference Hessian (values below), plus a stdlib Hessian and a Monte Carlo check.
* Bertram (2010): the paper's first-order condition (eq. 13) solved with scipy 1.17.1
  ``brentq`` + ``special.erfi``; cycle-time moments from scipy ``integrate.quad`` nested
  integrals of the first-passage-time moment equations; a Monte Carlo of the strategy.
* Leung & Li (2015): the closed form of ``F``/``G`` for ``rate = kappa``, the value-matching /
  smooth-pasting conditions, an independent finite-difference free-boundary solver (policy
  iteration written below, no shared code), and Monte Carlo of the discounted payoffs.
* Avellaneda & Lee (2010): the thresholds of the paper and an independent AR(1) regression.
"""

from __future__ import annotations

import math
import random

import pytest

from vietquant.numerics import lstsq, normal_cdf, solve_tridiagonal
from vietquant.stats.meanreversion import (
    SScoreRules,
    bertram_cycle_time_variance,
    bertram_expected_cycle_time,
    bertram_optimal_return,
    bertram_optimal_sharpe,
    bertram_return_rate,
    bertram_sharpe_ratio,
    factor_residual_sscores,
    fit_ou_mle,
    leung_li_entry_level,
    leung_li_exit_level,
    leung_li_exit_value,
    leung_li_f,
    leung_li_g,
    leung_li_stop_loss_entry_interval,
    leung_li_stop_loss_exit_level,
    leung_li_thresholds,
    ou_loglik,
    ou_sscore,
    sscore_positions,
)


def _simulate_ou(
    seed: int, n: int, kappa: float, theta: float, sigma: float, dt: float, x0: float
) -> list[float]:
    rng = random.Random(seed)
    phi = math.exp(-kappa * dt)
    sd = sigma * math.sqrt((1.0 - phi * phi) / (2.0 * kappa))
    x = [x0]
    for _ in range(n):
        x.append(theta + (x[-1] - theta) * phi + sd * rng.gauss(0.0, 1.0))
    return x


# ---------------------------------------------------------------------------------------------
# Exact OU maximum likelihood
# ---------------------------------------------------------------------------------------------
def test_ou_mle_matches_scipy_and_numeric_hessian() -> None:
    dt = 1.0 / 52.0
    x = _simulate_ou(3, 600, 3.0, 0.7, 0.4, dt, 0.2)
    fit = fit_ou_mle(x, dt)
    # scipy 1.17.1 Nelder-Mead (xatol 1e-10) on the exact conditional log-likelihood
    assert [fit.kappa, fit.theta, fit.sigma] == pytest.approx(
        [3.4962706111287725, 0.6230452437604634, 0.3920650090074747], abs=2e-7
    )
    assert fit.loglik == pytest.approx(915.7513530163446, abs=1e-8)
    assert fit.loglik == pytest.approx(ou_loglik(x, fit.kappa, fit.theta, fit.sigma, dt), abs=1e-8)
    # numpy central-difference Hessian of the negative log-likelihood at the MLE, inverted
    assert [fit.se_kappa, fit.se_theta, fit.se_sigma] == pytest.approx(
        [0.7682911923178437, 0.0331224430349582, 0.011666744633117709], rel=1e-5
    )
    assert fit.half_life == pytest.approx(math.log(2.0) / fit.kappa, abs=1e-15)
    assert fit.se_half_life == pytest.approx(math.log(2.0) * fit.se_kappa / fit.kappa**2, rel=1e-12)
    assert fit.stationary_std == pytest.approx(fit.sigma / math.sqrt(2.0 * fit.kappa), rel=1e-12)
    assert fit.phi == pytest.approx(math.exp(-fit.kappa * dt), rel=1e-12)
    assert fit.nobs == 600
    # stdlib Hessian of the same likelihood (independent of the delta-method algebra)
    p0 = [fit.kappa, fit.theta, fit.sigma]
    steps = [1e-3 * max(abs(v), 1e-2) for v in p0]

    def neg(p: list[float]) -> float:
        return -ou_loglik(x, p[0], p[1], p[2], dt)

    hess = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):

            def at(a: float, b: float, i: int = i, j: int = j) -> float:
                p = list(p0)
                p[i] += a
                p[j] += b
                return neg(p)

            hess[i][j] = (
                at(steps[i], steps[j])
                - at(steps[i], -steps[j])
                - at(-steps[i], steps[j])
                + at(-steps[i], -steps[j])
            ) / (4.0 * steps[i] * steps[j])
    from vietquant.numerics import inv

    cov = inv(hess)
    for i in range(3):
        for j in range(3):
            assert fit.cov[i][j] == pytest.approx(cov[i][j], rel=2e-4, abs=1e-9)
    # the likelihood is maximal at the estimate
    for k in range(3):
        for sign in (-1.0, 1.0):
            p = list(p0)
            p[k] *= 1.0 + sign * 0.01
            assert ou_loglik(x, p[0], p[1], p[2], dt) < fit.loglik


def test_ou_mle_invariances() -> None:
    x = _simulate_ou(4, 400, 2.5, 1.0, 0.3, 0.1, 0.5)
    base = fit_ou_mle(x, 0.1)
    scaled = fit_ou_mle([3.0 * v - 2.0 for v in x], 0.1)
    assert scaled.kappa == pytest.approx(base.kappa, rel=1e-10)
    assert scaled.theta == pytest.approx(3.0 * base.theta - 2.0, rel=1e-10)
    assert scaled.sigma == pytest.approx(3.0 * base.sigma, rel=1e-10)
    assert scaled.se_kappa == pytest.approx(base.se_kappa, rel=1e-9)
    slower = fit_ou_mle(x, 0.2)  # same data sampled twice as sparsely in clock time
    assert slower.kappa == pytest.approx(base.kappa / 2.0, rel=1e-10)
    assert slower.half_life == pytest.approx(2.0 * base.half_life, rel=1e-10)
    # exact transition: noiseless-limit consistency of the AR(1) coefficient
    assert base.phi == pytest.approx(math.exp(-base.kappa * 0.1), rel=1e-12)


def test_ou_mle_standard_errors_match_sampling_variability() -> None:
    kappa, theta, sigma, dt = 4.0, 1.0, 0.5, 1.0 / 52.0
    estimates, errors = [], []
    for seed in range(120):
        fit = fit_ou_mle(_simulate_ou(1000 + seed, 500, kappa, theta, sigma, dt, theta), dt)
        estimates.append((fit.kappa, fit.theta, fit.sigma))
        errors.append((fit.se_kappa, fit.se_theta, fit.se_sigma))
    for k in range(3):
        values = [e[k] for e in estimates]
        mean = sum(values) / len(values)
        sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
        mean_se = sum(e[k] for e in errors) / len(errors)
        assert 0.75 < mean_se / sd < 1.3
    # theta and sigma are essentially unbiased; kappa is biased up in short samples
    assert sum(e[1] for e in estimates) / 120 == pytest.approx(theta, abs=0.15)
    assert sum(e[2] for e in estimates) / 120 == pytest.approx(sigma, rel=0.02)


def test_ou_mle_rejected_inputs() -> None:
    rng = random.Random(1)
    walk = [0.0]
    for _ in range(200):
        walk.append(walk[-1] + rng.gauss(0.0, 1.0) + 0.5)  # trending random walk: phi >= 1
    with pytest.raises(ValueError, match="mean reversion"):
        fit_ou_mle(walk)
    with pytest.raises(ValueError, match="mean reversion"):
        fit_ou_mle([(-1.0) ** i + 0.01 * i for i in range(50)])  # alternating: phi < 0
    with pytest.raises(ValueError, match="constant"):
        fit_ou_mle([1.0] * 30)
    with pytest.raises(ValueError, match="at least"):
        fit_ou_mle([1.0, 2.0, 1.5])
    with pytest.raises(ValueError, match="dt"):
        fit_ou_mle(_simulate_ou(2, 50, 2.0, 0.0, 1.0, 0.1, 0.0), 0.0)
    with pytest.raises(ValueError, match="finite"):
        fit_ou_mle([1.0, math.nan] * 10)
    with pytest.raises(ValueError, match="kappa"):
        ou_loglik([1.0, 2.0, 3.0], -1.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="exact AR"):
        fit_ou_mle([0.5**i for i in range(60)])


# ---------------------------------------------------------------------------------------------
# Bertram (2010)
# ---------------------------------------------------------------------------------------------
KAPPA, SIGMA, THETA, COST = 2.0, 0.5, 0.1, 0.05


def test_bertram_first_order_condition_matches_paper_equation() -> None:
    best = bertram_optimal_return(KAPPA, SIGMA, THETA, COST)
    # scipy 1.17.1: root of eq. (13),
    # exp(k (a-th)^2/s^2)(2(a-th)+c) = s sqrt(pi/k) erfi((a-th) sqrt(k)/s)
    assert best.entry == pytest.approx(-0.07265374181233257, abs=1e-12)
    assert best.exit == pytest.approx(2.0 * THETA - best.entry, abs=1e-14)
    # second case: kappa=1.2, sigma=0.3, theta=-0.05, cost=0.02 (same equation, scipy 1.17.1)
    other = bertram_optimal_return(1.2, 0.3, -0.05, 0.02)
    assert other.entry == pytest.approx(-0.1560785475038519, abs=1e-12)
    # brute-force scan of the return rate over symmetric thresholds
    grid = [COST / 2.0 + 1e-6 + 0.0005 * i for i in range(1, 1500)]
    rates = [bertram_return_rate(THETA - d, THETA + d, COST, KAPPA, THETA, SIGMA) for d in grid]
    d_best = grid[rates.index(max(rates))]
    assert d_best == pytest.approx(THETA - best.entry, abs=6e-4)
    assert max(rates) <= best.return_rate + 1e-12
    assert best.return_rate == pytest.approx(
        bertram_return_rate(best.entry, best.exit, COST, KAPPA, THETA, SIGMA), rel=1e-12
    )
    # stationarity of the return rate at the optimum (central difference)
    h = 1e-5
    d = THETA - best.entry
    slope = (
        bertram_return_rate(THETA - d - h, THETA + d + h, COST, KAPPA, THETA, SIGMA)
        - bertram_return_rate(THETA - d + h, THETA + d - h, COST, KAPPA, THETA, SIGMA)
    ) / (2 * h)
    assert abs(slope) < 1e-7
    # optimal threshold distance grows with the cost and exceeds half of it
    distances = [
        bertram_optimal_return(KAPPA, SIGMA, THETA, c).exit - THETA for c in (0.01, 0.05, 0.2, 0.5)
    ]
    assert distances == sorted(distances)
    assert all(dist > c / 2.0 for dist, c in zip(distances, (0.01, 0.05, 0.2, 0.5), strict=True))
    # thresholds are symmetric around theta
    assert (best.entry + best.exit) / 2.0 == pytest.approx(THETA, abs=1e-14)


def test_bertram_cycle_time_moments_match_numerical_integration() -> None:
    # scipy 1.17.1 nested quad of the first-passage moment equations (cycle = up leg + down leg),
    # kappa=2, sigma=0.5, theta=0.1: (entry, exit, E[T], Var[T]).
    expected = [
        (-0.2, 0.4, 3.9167588595880884, 5.386685585008847),
        (-0.2, 0.5, 5.279212303998965, 10.39550580061665),
        (-0.1, 0.9, 76.63372584364518, 5500.592057279331),
        (0.0, 0.3, 1.635722928897979, 1.4407694200533372),
    ]
    for entry, exit_, mean, var in expected:
        assert bertram_expected_cycle_time(entry, exit_, KAPPA, THETA, SIGMA) == pytest.approx(
            mean, rel=1e-11
        )
        assert bertram_cycle_time_variance(entry, exit_, KAPPA, THETA, SIGMA) == pytest.approx(
            var, rel=1e-9
        )
    # scaling: levels and sigma scale together, time scales with 1/kappa
    base_mean = bertram_expected_cycle_time(-0.2, 0.4, KAPPA, THETA, SIGMA)
    base_var = bertram_cycle_time_variance(-0.2, 0.4, KAPPA, THETA, SIGMA)
    assert bertram_expected_cycle_time(-0.4, 0.8, KAPPA, 2 * THETA, 2 * SIGMA) == pytest.approx(
        base_mean, rel=1e-12
    )
    assert bertram_expected_cycle_time(
        -0.2, 0.4, 3 * KAPPA, THETA, SIGMA * math.sqrt(3)
    ) == pytest.approx(base_mean / 3.0, rel=1e-12)
    assert bertram_cycle_time_variance(
        -0.2, 0.4, 3 * KAPPA, THETA, SIGMA * math.sqrt(3)
    ) == pytest.approx(base_var / 9.0, rel=1e-10)
    # reflecting the band about theta leaves the cycle unchanged
    assert bertram_expected_cycle_time(-0.2, 0.4, KAPPA, THETA, SIGMA) == pytest.approx(
        bertram_expected_cycle_time(2 * THETA - 0.4, 2 * THETA + 0.2, KAPPA, THETA, SIGMA),
        rel=1e-12,
    )
    assert bertram_cycle_time_variance(-0.2, 0.4, KAPPA, THETA, SIGMA) == pytest.approx(
        bertram_cycle_time_variance(2 * THETA - 0.4, 2 * THETA + 0.2, KAPPA, THETA, SIGMA),
        rel=1e-10,
    )


def test_bertram_strategy_monte_carlo() -> None:
    rng = random.Random(2010)
    dt = 0.002
    phi = math.exp(-KAPPA * dt)
    sd = SIGMA * math.sqrt((1.0 - phi * phi) / (2.0 * KAPPA))
    # Broadie-Glasserman-Kou continuity correction: discrete monitoring misses excursions between
    # steps, so the simulated barrier sits 0.5826 sigma sqrt(dt) closer than the continuous one
    shift = 0.5826 * SIGMA * math.sqrt(dt)
    entry, exit_ = -0.15, 0.35
    up, down = exit_ - shift, entry + shift
    times = []
    for _ in range(400):
        x, steps, going_up = entry, 0, True
        legs = 0
        while legs < 2:
            x = THETA + (x - THETA) * phi + sd * rng.gauss(0.0, 1.0)
            steps += 1
            if going_up and x >= up:
                going_up = False
                legs += 1
            elif not going_up and x <= down:
                going_up = True
                legs += 1
        times.append(steps * dt)
    mean = sum(times) / len(times)
    var = sum((t - mean) ** 2 for t in times) / (len(times) - 1)
    exact_mean = bertram_expected_cycle_time(entry, exit_, KAPPA, THETA, SIGMA)
    exact_var = bertram_cycle_time_variance(entry, exit_, KAPPA, THETA, SIGMA)
    assert abs(mean - exact_mean) < 4.0 * math.sqrt(exact_var / len(times))
    assert var == pytest.approx(exact_var, rel=0.3)


def test_bertram_sharpe_maximiser() -> None:
    best = bertram_optimal_sharpe(KAPPA, SIGMA, THETA, COST, risk_free_rate=0.02)
    # scipy 1.17.1 minimize_scalar(bounded, xatol=1e-13) of -Sharpe over d = theta - entry
    assert THETA - best.entry == pytest.approx(0.08790460716487412, abs=2e-8)
    assert best.sharpe == pytest.approx(0.9991737727409017, abs=1e-10)
    assert best.criterion == "sharpe"
    assert best.sharpe == pytest.approx(
        bertram_sharpe_ratio(best.entry, best.exit, COST, KAPPA, THETA, SIGMA, 0.02), rel=1e-12
    )
    grid = [COST / 2.0 + 0.0005 * i for i in range(1, 1500)]
    values = [
        bertram_sharpe_ratio(THETA - d, THETA + d, COST, KAPPA, THETA, SIGMA, 0.02) for d in grid
    ]
    assert max(values) <= best.sharpe + 1e-9
    assert grid[values.index(max(values))] == pytest.approx(THETA - best.entry, abs=6e-4)
    # renewal-reward identity: Sharpe = (rate - rf) / (|profit| sqrt(Var/E^3))
    profit = best.exit - best.entry - COST
    sd = abs(profit) * math.sqrt(best.cycle_variance / best.cycle_time**3)
    assert best.sharpe == pytest.approx((best.return_rate - 0.02) / sd, rel=1e-12)
    # the return maximiser has a lower Sharpe ratio under that criterion
    by_return = bertram_optimal_return(KAPPA, SIGMA, THETA, COST)
    assert (
        bertram_sharpe_ratio(by_return.entry, by_return.exit, COST, KAPPA, THETA, SIGMA, 0.02)
        < best.sharpe
    )
    assert by_return.return_rate > best.return_rate  # and the Sharpe maximiser earns less


def test_bertram_rejected_inputs() -> None:
    with pytest.raises(ValueError, match="cost"):
        bertram_optimal_return(KAPPA, SIGMA, THETA, 0.0)
    with pytest.raises(ValueError, match="kappa"):
        bertram_optimal_return(-1.0, SIGMA, THETA, 0.1)
    with pytest.raises(ValueError, match="risk_free_rate"):
        bertram_optimal_sharpe(KAPPA, SIGMA, THETA, 0.05, risk_free_rate=0.0)
    with pytest.raises(ValueError, match="cost"):
        bertram_optimal_sharpe(KAPPA, SIGMA, THETA, -0.1, risk_free_rate=0.1)
    with pytest.raises(ValueError, match="below"):
        bertram_expected_cycle_time(0.3, 0.1, KAPPA, THETA, SIGMA)
    with pytest.raises(ValueError, match="below"):
        bertram_cycle_time_variance(0.3, 0.3, KAPPA, THETA, SIGMA)
    with pytest.raises(ValueError, match="sigma"):
        bertram_return_rate(-0.1, 0.3, 0.05, KAPPA, THETA, 0.0)


# ---------------------------------------------------------------------------------------------
# Leung & Li (2015)
# ---------------------------------------------------------------------------------------------
LL = dict(kappa=3.0, theta=0.0, sigma=0.6)  # stationary sd = 0.6 / sqrt(6) = 0.245
SSD = LL["sigma"] / math.sqrt(2.0 * LL["kappa"])
RATE, CSELL, CBUY = 0.5, 0.005, 0.005


def test_f_and_g_closed_forms_and_ode() -> None:
    k, th, sg = 2.0, 0.3, 0.5
    scale = math.sqrt(2.0 * k) / sg
    # rate = kappa: F(x) = sqrt(2 pi) exp(w^2/2) Phi(w), G with w -> -w, w = scale (x - theta)
    for x in (-0.5, 0.3, 1.0):
        w = scale * (x - th)
        assert leung_li_f(x, k, th, sg, 2.0) == pytest.approx(
            math.sqrt(2 * math.pi) * math.exp(w * w / 2) * normal_cdf(w), rel=1e-9
        )
        assert leung_li_g(x, k, th, sg, 2.0) == pytest.approx(
            math.sqrt(2 * math.pi) * math.exp(w * w / 2) * normal_cdf(-w), rel=1e-9
        )
    for rate in (0.05, 0.7, 2.5):
        x = 0.1
        f0, f1, f2 = (leung_li_f(x, k, th, sg, rate, d) for d in (0, 1, 2))
        assert f0 > 0.0 and f1 > 0.0 and f2 > 0.0  # F increasing and convex
        g0, g1, g2 = (leung_li_g(x, k, th, sg, rate, d) for d in (0, 1, 2))
        assert g0 > 0.0 and g1 < 0.0 and g2 > 0.0  # G decreasing and convex
        # the generator equation  sigma^2/2 f'' + kappa (theta - x) f' = rate f
        for fn, vals in ((leung_li_f, (f0, f1, f2)), (leung_li_g, (g0, g1, g2))):
            lhs = 0.5 * sg * sg * vals[2] + k * (th - x) * vals[1]
            assert lhs == pytest.approx(rate * vals[0], rel=1e-9), fn.__name__
    # derivatives against finite differences
    h = 1e-5
    for fn in (leung_li_f, leung_li_g):
        d1 = (fn(0.2 + h, k, th, sg, 0.3) - fn(0.2 - h, k, th, sg, 0.3)) / (2 * h)
        assert d1 == pytest.approx(fn(0.2, k, th, sg, 0.3, 1), rel=1e-7)
        d2 = (fn(0.2 + h, k, th, sg, 0.3, 1) - fn(0.2 - h, k, th, sg, 0.3, 1)) / (2 * h)
        assert d2 == pytest.approx(fn(0.2, k, th, sg, 0.3, 2), rel=1e-7)


def test_exit_and_entry_satisfy_value_matching_and_smooth_pasting() -> None:
    b = leung_li_exit_level(LL["kappa"], LL["theta"], LL["sigma"], RATE, CSELL)
    assert b > CSELL  # Theorem 4.2: b* > c
    value = lambda x: leung_li_exit_value(x, LL["kappa"], LL["theta"], LL["sigma"], RATE, CSELL)  # noqa: E731
    assert value(b) == pytest.approx(b - CSELL, abs=1e-12)  # value matching
    h = 1e-6
    assert (value(b + h) - value(b - h)) / (2 * h) == pytest.approx(1.0, abs=2e-6)  # smooth pasting
    for x in (-1.0, -0.3, 0.0, 0.3, b - 0.01):
        assert value(x) > x - CSELL  # waiting strictly beats stopping below b*
    assert value(b + 0.4) == pytest.approx(b + 0.4 - CSELL, abs=1e-14)
    # b* is increasing in the cost (Proposition 4.3)
    levels = [
        leung_li_exit_level(LL["kappa"], LL["theta"], LL["sigma"], RATE, c)
        for c in (0.0, 0.02, 0.1)
    ]
    assert levels == sorted(levels)
    # entry level (Theorem 4.4): J = V - x - c_b at d*, smooth pasting with G^
    d = leung_li_entry_level(LL["kappa"], LL["theta"], LL["sigma"], RATE, CSELL, None, CBUY)
    assert d < b
    gain = lambda x: value(x) - x - CBUY  # noqa: E731
    assert gain(d) > 0.0
    k, th, sg = LL["kappa"], LL["theta"], LL["sigma"]
    g = lambda x, n=0: leung_li_g(x, k, th, sg, RATE, n)  # noqa: E731
    dv = (value(d + h) - value(d - h)) / (2 * h)
    assert g(d) * (dv - 1.0) - g(d, 1) * gain(d) == pytest.approx(0.0, abs=1e-5)
    # d* decreases with the entry cost (Proposition 4.6)
    ds = [leung_li_entry_level(k, th, sg, RATE, CSELL, None, c) for c in (0.0, 0.02, 0.1)]
    assert ds == sorted(ds, reverse=True)
    # a different entry discount rate moves the level but keeps the value-matching structure
    d_slow = leung_li_entry_level(k, th, sg, RATE, CSELL, 0.2, CBUY)
    assert d_slow != d


def test_brownian_limit_of_exit_level() -> None:
    # kappa -> 0: X ~ sigma W and b* = c + sigma / sqrt(2 rate)  (Leung & Li 2015, Section 4)
    sigma, rate, cost = 0.4, 0.5, 0.05
    b = leung_li_exit_level(0.01, 0.0, sigma, rate, cost)
    assert b == pytest.approx(cost + sigma / math.sqrt(2.0 * rate), rel=0.03)


def test_stop_loss_exit_and_entry_interval() -> None:
    k, th, sg = LL["kappa"], LL["theta"], LL["sigma"]
    stop = th - 1.2 * SSD
    b_free = leung_li_exit_level(k, th, sg, RATE, CSELL)
    b_stop = leung_li_stop_loss_exit_level(k, th, sg, RATE, CSELL, stop)
    critical = (k * th + RATE * CSELL) / (k + RATE)
    assert stop < critical < b_stop < b_free
    # value-matching at both ends and smooth pasting at b_L, from the paper's C, D
    f = lambda x, n=0: leung_li_f(x, k, th, sg, RATE, n)  # noqa: E731
    g = lambda x, n=0: leung_li_g(x, k, th, sg, RATE, n)  # noqa: E731
    det = f(b_stop) * g(stop) - f(stop) * g(b_stop)
    c_coef = ((b_stop - CSELL) * g(stop) - (stop - CSELL) * g(b_stop)) / det
    d_coef = ((stop - CSELL) * f(b_stop) - (b_stop - CSELL) * f(stop)) / det
    assert c_coef * f(stop) + d_coef * g(stop) == pytest.approx(stop - CSELL, abs=1e-10)
    assert c_coef * f(b_stop) + d_coef * g(b_stop) == pytest.approx(b_stop - CSELL, abs=1e-10)
    assert c_coef * f(b_stop, 1) + d_coef * g(b_stop, 1) == pytest.approx(1.0, abs=1e-8)
    # Proposition 5.3: b_L decreases as the stop-loss rises
    stops = [th - m * SSD for m in (2.0, 1.5, 1.0, 0.5)]
    exits = [leung_li_stop_loss_exit_level(k, th, sg, RATE, CSELL, s) for s in stops]
    assert exits == sorted(exits, reverse=True)
    # a stop-loss at or above L* leaves nothing to wait for
    with pytest.raises(ValueError, match="immediate liquidation"):
        leung_li_stop_loss_exit_level(k, th, sg, RATE, CSELL, critical)
    # entry interval [a_L, d_L] inside (L, b_L): smooth pasting with F^ at a and G^ at d
    low, high = leung_li_stop_loss_entry_interval(k, th, sg, RATE, CSELL, stop, None, CBUY)
    assert stop < low < high < b_stop
    v = lambda x: c_coef * f(x) + d_coef * g(x)  # noqa: E731
    dv = lambda x: c_coef * f(x, 1) + d_coef * g(x, 1)  # noqa: E731
    gain = lambda x: v(x) - x - CBUY  # noqa: E731
    assert gain(low) > 0.0 and gain(high) > 0.0
    assert f(low) * (dv(low) - 1.0) - f(low, 1) * gain(low) == pytest.approx(0.0, abs=1e-6)
    assert g(high) * (dv(high) - 1.0) - g(high, 1) * gain(high) == pytest.approx(0.0, abs=1e-6)
    # the interval shrinks as the cost rises and disappears when sup gain <= 0
    narrow = leung_li_stop_loss_entry_interval(k, th, sg, RATE, CSELL, stop, None, 3 * CBUY)
    assert narrow[1] - narrow[0] < high - low
    with pytest.raises(ValueError, match="no profitable entry"):
        leung_li_stop_loss_entry_interval(k, th, sg, RATE, CSELL, stop, None, 5.0)
    # the bundled summary agrees with the individual solvers
    summary = leung_li_thresholds(k, th, sg, RATE, CSELL, entry_cost=CBUY, stop_loss=stop)
    assert summary.exit == pytest.approx(b_free, abs=1e-12)
    assert summary.entry == pytest.approx(
        leung_li_entry_level(k, th, sg, RATE, CSELL, None, CBUY), abs=1e-12
    )
    assert (summary.stop_exit, summary.stop_entry_low, summary.stop_entry_high) == pytest.approx(
        (b_stop, low, high), abs=1e-10
    )
    plain = leung_li_thresholds(k, th, sg, RATE, CSELL)
    assert plain.stop_loss is None and plain.stop_exit is None and plain.stop_entry_low is None


def _solve_stopping(
    xs: list[float],
    obstacle: list[float],
    forced: list[bool],
    kappa: float,
    theta: float,
    sigma: float,
    rate: float,
) -> tuple[list[float], list[bool]]:
    """Optimal stopping on a grid (finite differences + policy iteration): independent reference.

    Solves ``V = max(obstacle, E[exp(-rate tau) V])`` for ``dX = kappa (theta - X) dt + sigma dW``
    with ``V = obstacle`` at the grid ends and at ``forced`` nodes.
    """
    n = len(xs)
    h = xs[1] - xs[0]
    half = 0.5 * sigma * sigma
    low = [half / h**2 - kappa * (theta - x) / (2 * h) for x in xs]
    up = [half / h**2 + kappa * (theta - x) / (2 * h) for x in xs]
    mid = -2.0 * half / h**2 - rate
    stop = [True] * n
    value = list(obstacle)
    for _ in range(2000):
        lo = [0.0 if stop[i] else low[i] for i in range(n)]
        di = [1.0 if stop[i] else mid for i in range(n)]
        hi = [0.0 if stop[i] else up[i] for i in range(n)]
        rhs = [obstacle[i] if stop[i] else 0.0 for i in range(n)]
        value = solve_tridiagonal(lo, di, hi, rhs)
        new_stop = list(stop)
        for i in range(n):
            if forced[i]:
                new_stop[i] = True
            elif stop[i]:
                generator = low[i] * value[i - 1] + mid * value[i] + up[i] * value[i + 1]
                if generator > 1e-10:
                    new_stop[i] = False
            elif value[i] <= obstacle[i]:
                new_stop[i] = True
        if new_stop == stop:
            break
        stop = new_stop
    return value, stop


def test_thresholds_match_finite_difference_free_boundary_solution() -> None:
    k, th, sg = LL["kappa"], LL["theta"], LL["sigma"]
    n = 700
    xs = [th - 7.0 * SSD + 14.0 * SSD * i / (n - 1) for i in range(n)]
    ends = [i in (0, n - 1) for i in range(n)]
    stop = th - 1.2 * SSD
    tol = 2.0 * (14.0 * SSD / (n - 1))  # two grid steps
    # exit without a stop-loss: obstacle x - c
    value, stopped = _solve_stopping(xs, [x - CSELL for x in xs], ends, k, th, sg, RATE)
    b_pde = min(x for x, s in zip(xs[1:-1], stopped[1:-1], strict=True) if s and x > th)
    assert b_pde == pytest.approx(leung_li_exit_level(k, th, sg, RATE, CSELL), abs=tol)
    # entry without stop-loss: obstacle V - x - c_b, absorbed at the ends
    gain = [v - x - CBUY for v, x in zip(value, xs, strict=True)]
    gain[0] = gain[-1] = 0.0
    _, entered = _solve_stopping(xs, gain, ends, k, th, sg, RATE)
    d_pde = max(
        x for x, s, gn in zip(xs[1:-1], entered[1:-1], gain[1:-1], strict=True) if s and gn > 0
    )
    assert d_pde == pytest.approx(leung_li_entry_level(k, th, sg, RATE, CSELL, None, CBUY), abs=tol)
    # exit with stop-loss: forced liquidation at and below L
    forced = [x <= stop or e for x, e in zip(xs, ends, strict=True)]
    value_l, stopped_l = _solve_stopping(xs, [x - CSELL for x in xs], forced, k, th, sg, RATE)
    b_l_pde = min(x for x, s in zip(xs, stopped_l, strict=True) if s and x > stop)
    assert b_l_pde == pytest.approx(
        leung_li_stop_loss_exit_level(k, th, sg, RATE, CSELL, stop), abs=tol
    )
    gain_l = [v - x - CBUY for v, x in zip(value_l, xs, strict=True)]
    gain_l[0] = gain_l[-1] = 0.0
    _, entered_l = _solve_stopping(xs, gain_l, ends, k, th, sg, RATE)
    region = [
        x for x, s, gn in zip(xs[1:-1], entered_l[1:-1], gain_l[1:-1], strict=True) if s and gn > 0
    ]
    low, high = leung_li_stop_loss_entry_interval(k, th, sg, RATE, CSELL, stop, None, CBUY)
    assert min(region) == pytest.approx(low, abs=tol)
    assert max(region) == pytest.approx(high, abs=tol)


def _hit_payoffs(
    rng: random.Random, start: float, barrier: float, upward: bool, rate: float, dt: float, n: int
) -> list[float]:
    k, th, sg = LL["kappa"], LL["theta"], LL["sigma"]
    phi = math.exp(-k * dt)
    sd = sg * math.sqrt((1.0 - phi * phi) / (2.0 * k))
    shift = 0.5826 * sg * math.sqrt(dt)
    level = barrier - shift if upward else barrier + shift
    horizon = int(14.0 / (rate * dt))
    out = []
    for _ in range(n):
        x = start
        value = 0.0
        for step in range(1, horizon + 1):
            x = th + (x - th) * phi + sd * rng.gauss(0.0, 1.0)
            if (x >= level) if upward else (x <= level):
                value = math.exp(-rate * step * dt)
                break
        out.append(value)
    return out


def test_laplace_functions_match_monte_carlo_hitting_transforms() -> None:
    k, th, sg = LL["kappa"], LL["theta"], LL["sigma"]
    rng = random.Random(15)
    rate, dt = 1.0, 0.004
    up_level, down_level = th + 0.8 * SSD, th - 0.8 * SSD
    samples = _hit_payoffs(rng, th, up_level, True, rate, dt, 700)
    mean = sum(samples) / len(samples)
    se = math.sqrt(sum((s - mean) ** 2 for s in samples) / (len(samples) - 1) / len(samples))
    exact = leung_li_f(th, k, th, sg, rate) / leung_li_f(up_level, k, th, sg, rate)
    assert abs(mean - exact) < 4.0 * se
    samples = _hit_payoffs(rng, th, down_level, False, rate, dt, 700)
    mean = sum(samples) / len(samples)
    se = math.sqrt(sum((s - mean) ** 2 for s in samples) / (len(samples) - 1) / len(samples))
    exact = leung_li_g(th, k, th, sg, rate) / leung_li_g(down_level, k, th, sg, rate)
    assert abs(mean - exact) < 4.0 * se


def test_round_trip_value_matches_monte_carlo() -> None:
    k, th, sg = LL["kappa"], LL["theta"], LL["sigma"]
    rate, dt = 1.0, 0.004
    b = leung_li_exit_level(k, th, sg, rate, CSELL)
    d = leung_li_entry_level(k, th, sg, rate, CSELL, None, CBUY)
    start = d + 0.6 * SSD
    # value of waiting to enter at d, then holding to b: J(start)
    f = lambda x: leung_li_f(x, k, th, sg, rate)  # noqa: E731
    g = lambda x: leung_li_g(x, k, th, sg, rate)  # noqa: E731
    exact = g(start) / g(d) * ((b - CSELL) * f(d) / f(b) - d - CBUY)
    assert exact == pytest.approx(
        g(start) / g(d) * (leung_li_exit_value(d, k, th, sg, rate, CSELL) - d - CBUY), rel=1e-9
    )
    rng = random.Random(77)
    phi = math.exp(-k * dt)
    sd = sg * math.sqrt((1.0 - phi * phi) / (2.0 * k))
    shift = 0.5826 * sg * math.sqrt(dt)
    payoffs = []
    for _ in range(600):
        x, step, state, value = start, 0, "enter", 0.0
        enter_time = 0.0
        while step < 6000:
            x = th + (x - th) * phi + sd * rng.gauss(0.0, 1.0)
            step += 1
            if state == "enter" and x <= d + shift:
                state, enter_time = "exit", step * dt
                value -= math.exp(-rate * enter_time) * (d + CBUY)
            elif state == "exit" and x >= b - shift:
                value += math.exp(-rate * step * dt) * (b - CSELL)
                break
        payoffs.append(value)
    mean = sum(payoffs) / len(payoffs)
    se = math.sqrt(sum((p - mean) ** 2 for p in payoffs) / (len(payoffs) - 1) / len(payoffs))
    assert abs(mean - exact) < 4.0 * se


def test_leung_li_rejected_inputs() -> None:
    k, th, sg = LL["kappa"], LL["theta"], LL["sigma"]
    with pytest.raises(ValueError, match="rate"):
        leung_li_f(0.0, k, th, sg, 0.0)
    with pytest.raises(ValueError, match="kappa"):
        leung_li_g(0.0, 0.0, th, sg, 0.5)
    with pytest.raises(ValueError, match="derivative"):
        leung_li_f(0.0, k, th, sg, 0.5, 3)
    with pytest.raises(ValueError, match="finite"):
        leung_li_exit_level(k, th, sg, 0.5, math.nan)
    with pytest.raises(ValueError, match="sigma"):
        leung_li_entry_level(k, th, -1.0, 0.5, 0.0)
    with pytest.raises(ValueError, match="entry_rate"):
        leung_li_entry_level(k, th, sg, 0.5, 0.0, -1.0)
    with pytest.raises(ValueError, match="stop_loss"):
        leung_li_stop_loss_exit_level(k, th, sg, 0.5, 0.0, math.inf)


# ---------------------------------------------------------------------------------------------
# Avellaneda & Lee (2010)
# ---------------------------------------------------------------------------------------------
def _ar1(seed: int, n: int, b: float, a: float, sd: float) -> list[float]:
    rng = random.Random(seed)
    x = [a / (1.0 - b)]
    for _ in range(n - 1):
        x.append(a + b * x[-1] + sd * rng.gauss(0.0, 1.0))
    return x


def test_sscore_matches_independent_regression_and_paper_formula() -> None:
    x = _ar1(7, 60, 0.9, 0.002, 0.01)
    fit = ou_sscore(x, trading_days=252)
    # independent AR(1) regression x[k+1] = a + b x[k] via the normal equations
    prev, nxt = x[:-1], x[1:]
    rows = [[1.0, p] for p in prev]
    a, b = lstsq(rows, nxt)
    resid = [q - a - b * p for p, q in zip(prev, nxt, strict=True)]
    var_zeta = sum(r * r for r in resid) / len(resid)
    sigma_eq = math.sqrt(var_zeta / (1.0 - b * b))
    m = a / (1.0 - b)
    assert fit.b == pytest.approx(b, rel=1e-12)
    assert fit.a == pytest.approx(a, rel=1e-9, abs=1e-12)
    assert fit.kappa == pytest.approx(-math.log(b) * 252.0, rel=1e-12)
    assert fit.sigma_eq == pytest.approx(sigma_eq, rel=1e-12)
    assert fit.m == pytest.approx(m, rel=1e-9, abs=1e-12)
    assert fit.score == pytest.approx((x[-1] - m) / sigma_eq, rel=1e-9)
    assert fit.tradable == (fit.kappa >= 252 / 30.0)  # the paper's 8.4 threshold (kappa > 252/30)
    # location and scale invariance of the score; centring shifts m only
    shifted = ou_sscore([5.0 * v + 3.0 for v in x])
    assert shifted.score == pytest.approx(fit.score, rel=1e-9)
    assert shifted.kappa == pytest.approx(fit.kappa, rel=1e-9)
    centred = ou_sscore(x, m_center=0.01)
    assert centred.m == pytest.approx(fit.m - 0.01, abs=1e-12)
    assert centred.score == pytest.approx((x[-1] - fit.m + 0.01) / fit.sigma_eq, rel=1e-9)
    assert ou_sscore(x, kappa_min=1e9).tradable is False
    # a series of a known OU speed recovers it (long sample, annualised)
    long = _ar1(11, 4000, math.exp(-0.05), 0.0, 1.0)
    assert ou_sscore(long).kappa == pytest.approx(0.05 * 252.0, rel=0.2)


def test_rules_and_positions_follow_the_paper() -> None:
    rules = SScoreRules()
    # Avellaneda & Lee (2010): s_bo = s_so = 1.25, s_bc = 0.75, s_sc = 0.50
    assert (rules.buy_open, rules.sell_open, rules.close_short, rules.close_long) == (
        1.25,
        1.25,
        0.75,
        0.50,
    )
    scores = [0.0, -1.3, -1.0, -0.6, -0.4, 0.0, 1.4, 1.0, 0.8, 0.7, 0.0, 1.25, -1.25, None, -0.1]
    # long on -1.3, kept at -1.0 and -0.6, closed at -0.4 (> -0.5); short on 1.4, kept at 1.0/0.8,
    # closed at 0.7 (< 0.75); +-1.25 exactly does not open; a missing score keeps the position
    assert sscore_positions(scores) == [0, 1, 1, 1, 0, 0, -1, -1, -1, 0, 0, 0, 0, 0, 0]
    assert sscore_positions([-2.0, None, None, -0.4]) == [1, 1, 1, 0]
    custom = SScoreRules(buy_open=2.0, sell_open=2.0, close_short=0.0, close_long=0.0)
    assert sscore_positions([-1.5, -2.5, -0.5, 0.5], custom) == [0, 1, 1, 0]
    # causal: position t depends on scores up to t only
    full = sscore_positions(scores)
    for cut in range(1, len(scores)):
        assert sscore_positions(scores[:cut]) == full[:cut]
    with pytest.raises(ValueError, match="inside"):
        sscore_positions([0.0], SScoreRules(close_short=2.0))


def _factor_data() -> tuple[list[float], list[list[float]]]:
    rng = random.Random(23)
    n = 160
    factor = [rng.gauss(0.0005, 0.01) for _ in range(n)]
    x = 0.0
    resid = []
    for _ in range(n):
        new = 0.85 * x + 0.004 * rng.gauss(0.0, 1.0)
        resid.append(new - x)  # increments of a mean-reverting cumulative residual
        x = new
    returns = [0.0002 + 0.9 * f + e for f, e in zip(factor, resid, strict=True)]
    return returns, [factor]


def test_factor_residual_sscores_are_causal_and_match_manual_window() -> None:
    returns, factors = _factor_data()
    window = 60
    scores = factor_residual_sscores(returns, factors, window=window, kappa_min=0.0)
    assert len(scores) == len(returns)
    assert all(s is None for s in scores[: window - 1])
    valid = [s for s in scores if s is not None]
    assert len(valid) > 50 and all(math.isfinite(s) for s in valid)
    # manual computation for one date: regress, cumulate residuals, fit the OU score
    end = 120
    lo = end - window + 1
    rows = [[1.0, factors[0][t]] for t in range(lo, end + 1)]
    coef = lstsq(rows, returns[lo : end + 1])
    resid = [returns[lo + i] - coef[0] - coef[1] * factors[0][lo + i] for i in range(window)]
    cumulative, total = [], 0.0
    for e in resid:
        total += e
        cumulative.append(total)
    manual = ou_sscore(cumulative, kappa_min=0.0)
    assert scores[end] == pytest.approx(manual.score, rel=1e-9)
    # drift-adjusted variant: s - alpha / (kappa sigma_eq) with alpha = intercept * 252
    adjusted = factor_residual_sscores(
        returns, factors, window=window, kappa_min=0.0, drift_adjust=True
    )
    assert adjusted[end] == pytest.approx(
        manual.score - coef[0] * 252.0 / (manual.kappa * manual.sigma_eq), rel=1e-9
    )
    # causality: appending future data leaves earlier scores unchanged
    prefix = factor_residual_sscores(
        returns[:130], [factors[0][:130]], window=window, kappa_min=0.0
    )
    assert prefix == scores[:130]
    # the kappa filter blanks out slow reverters
    assert all(
        s is None for s in factor_residual_sscores(returns, factors, window=window, kappa_min=1e9)
    )
    # an end-to-end rule run produces a valid position path
    positions = sscore_positions(scores)
    assert set(positions) <= {-1, 0, 1} and len(positions) == len(returns)


def test_sscore_rejected_inputs() -> None:
    with pytest.raises(ValueError, match="at least"):
        ou_sscore([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="constant"):
        ou_sscore([1.0] * 20)
    with pytest.raises(ValueError, match="constant"):  # used to give s = -4.9, sigma_eq 3e-16
        ou_sscore([0.3 if i % 2 else 0.1 + 0.2 for i in range(20)])
    with pytest.raises(ValueError, match="no mean reversion"):
        ou_sscore([1.1**i + 0.1 * (i % 3) for i in range(40)])  # explosive: b > 1
    with pytest.raises(ValueError, match="trading_days"):
        ou_sscore(_ar1(1, 40, 0.9, 0.0, 1.0), trading_days=0)
    returns, factors = _factor_data()
    with pytest.raises(ValueError, match="at least one factor"):
        factor_residual_sscores(returns, [])
    with pytest.raises(ValueError, match="equal length"):
        factor_residual_sscores(returns, [factors[0][:-1]])
    with pytest.raises(ValueError, match="window"):
        factor_residual_sscores(returns, factors, window=5)


def test_ou_mle_is_invariant_to_a_large_level_shift() -> None:
    """Regression: uncentred moment sums lost precision when the level is far from zero."""
    x = _simulate_ou(4, 400, 2.5, 1.0, 0.3, 0.1, 0.5)
    base = fit_ou_mle(x, 0.1)
    shifted = fit_ou_mle([v + 1e8 for v in x], 0.1)
    assert shifted.kappa == pytest.approx(base.kappa, rel=1e-6)
    assert shifted.theta - 1e8 == pytest.approx(base.theta, abs=1e-5)
    assert shifted.se_kappa == pytest.approx(base.se_kappa, rel=1e-5)


def test_thresholds_return_none_entry_when_no_profitable_entry() -> None:
    """Regression: documented None fields instead of an exception."""
    k, th, sg = LL["kappa"], LL["theta"], LL["sigma"]
    stop = th - 1.2 * SSD
    out = leung_li_thresholds(k, th, sg, RATE, CSELL, entry_cost=5.0, stop_loss=stop)
    assert out.stop_entry_low is None and out.stop_entry_high is None
    assert out.stop_exit == pytest.approx(
        leung_li_stop_loss_exit_level(k, th, sg, RATE, CSELL, stop), abs=1e-12
    )
    assert out.stop_loss == stop
