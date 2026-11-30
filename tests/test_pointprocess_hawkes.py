from __future__ import annotations

import math

import pytest

from vietquant.pointprocess.hawkes import (
    ExpHawkes,
    SumExpHawkes,
    compensator,
    compensator_increments,
    expected_count,
    fit_exp_em,
    fit_exp_mle,
    fit_powerlaw_mle,
    fit_sumexp_mle,
    intensity,
    loglikelihood,
    loglikelihood_gradient,
    powerlaw_hawkes,
    powerlaw_kernel,
    simulate_exact,
    simulate_thinning,
)
from vietquant.pointprocess.multivariate import (
    MultiHawkes,
    fit_multivariate_em,
    fit_multivariate_mle,
    fit_trade_sign_hawkes,
    merge_events,
    spectral_radius,
    split_by_mark,
    stationary_intensity,
)
from vietquant.pointprocess.multivariate import (
    loglikelihood as mv_loglik,
)
from vietquant.pointprocess.multivariate import (
    loglikelihood_gradient as mv_grad,
)
from vietquant.pointprocess.multivariate import (
    simulate as mv_simulate,
)


def brute_loglik(model, times, horizon):
    m = model.as_sumexp()
    ll = -m.mu * horizon
    for i, t in enumerate(times):
        lam = m.mu + sum(m.kernel(t - s) for s in times[:i])
        ll += math.log(lam)
    for s in times:
        ll -= sum(
            a / b * (1.0 - math.exp(-b * (horizon - s)))
            for a, b in zip(m.alphas, m.betas, strict=True)
        )
    return ll


# ---------------------------------------------------------------- oracle values (libraries)
def test_loglik_matches_hawkeslib_small_example():
    # hawkeslib 0.2.2 UnivariateExpHawkesProcess.set_params(0.4, 0.5, 1.5).log_likelihood(t, 5.0)
    # (its params are mu, branching n, theta=beta; ours alpha = n * beta).
    t = [0.5, 1.1, 1.3, 2.9, 4.0]
    got = loglikelihood(ExpHawkes.from_branching(0.4, 0.5, 1.5), t, 5.0)
    assert got == pytest.approx(-6.641214650190718, abs=1e-10)


def test_multivariate_loglik_matches_hawkeslib_small_example():
    # hawkeslib 0.2.2 MultivariateExpHawkesProcess.set_params(mu, A.T, 1.5).log_likelihood(t, c, 4)
    # with A_ij = branching of i -> j (our Phi is the transpose).
    t = [0.4, 0.9, 1.0, 2.2, 2.5, 3.7]
    c = [0, 1, 0, 0, 1, 1]
    labels, streams = split_by_mark(t, c, (0, 1))
    assert labels == [0, 1]
    phi = [[0.3, 0.2], [0.1, 0.4]]
    model = MultiHawkes([0.3, 0.2], [[p * 1.5 for p in r] for r in phi], 1.5)
    assert mv_loglik(model, streams, 4.0) == pytest.approx(-10.233283428267303, abs=1e-10)


def test_hand_computed_single_event():
    # One event at t=1 on [0, 3]: log L = log mu - mu T - (alpha/beta)(1 - e^{-beta (T - 1)}).
    mu, a, b = 0.7, 0.9, 1.3
    expect = math.log(mu) - mu * 3.0 - a / b * (1.0 - math.exp(-b * 2.0))
    assert loglikelihood(ExpHawkes(mu, a, b), [1.0], 3.0) == pytest.approx(expect, abs=1e-14)


def test_poisson_limit():
    t = [0.3, 0.8, 1.9, 2.2]
    expect = len(t) * math.log(0.5) - 0.5 * 3.0
    assert loglikelihood(ExpHawkes(0.5, 0.0, 2.0), t, 3.0) == pytest.approx(expect, abs=1e-14)


# --------------------------------------------------------------------------- identities
def test_recursion_equals_bruteforce():
    exp_model = ExpHawkes.from_branching(0.5, 0.6, 2.0)
    t = simulate_exact(exp_model, 150.0, seed=3)
    assert len(t) > 100
    assert loglikelihood(exp_model, t, 150.0) == pytest.approx(
        brute_loglik(exp_model, t, 150.0), abs=1e-10
    )
    sm = SumExpHawkes(0.4, (0.9, 0.2), (3.0, 0.5))
    t2 = simulate_thinning(sm, 120.0, seed=4)
    assert loglikelihood(sm, t2, 120.0) == pytest.approx(brute_loglik(sm, t2, 120.0), abs=1e-10)


def test_gradient_equals_finite_differences():
    sm = SumExpHawkes(0.4, (0.9, 0.2), (3.0, 0.5))
    t = simulate_thinning(sm, 80.0, seed=5)
    ll, g = loglikelihood_gradient(sm, t, 80.0)
    theta = [sm.mu, *sm.alphas, *sm.betas]

    def f(th):
        return loglikelihood(SumExpHawkes(th[0], th[1:3], th[3:5]), t, 80.0)

    for i in range(5):
        h = 1e-6 * theta[i]
        up, dn = list(theta), list(theta)
        up[i] += h
        dn[i] -= h
        fd = (f(up) - f(dn)) / (2 * h)
        assert g[i] == pytest.approx(fd, rel=1e-6, abs=1e-6)
    assert ll == pytest.approx(f(theta), abs=1e-12)


def test_compensator_is_integral_of_intensity():
    m = ExpHawkes.from_branching(0.5, 0.6, 2.0)
    t = simulate_exact(m, 20.0, seed=2)
    q = 15.0
    n = 3000
    grid = [q * (k + 0.5) / n for k in range(n)]
    lam = intensity(m, t, grid)
    integral = sum(lam) * q / n  # midpoint rule, intensity is piecewise smooth
    assert compensator(m, t, [q])[0] == pytest.approx(integral, rel=2e-3)
    # increments telescope to the compensator at the last event.
    inc = compensator_increments(m, t)
    assert sum(inc) == pytest.approx(compensator(m, t, [t[-1]])[0], abs=1e-10)


def test_intensity_left_limit_and_no_lookahead():
    m = ExpHawkes(0.5, 1.0, 2.0)
    assert intensity(m, [1.0, 2.0], [1.0])[0] == pytest.approx(0.5)  # event at t not included
    assert intensity(m, [1.0, 2.0], [1.0 + 1e-12])[0] == pytest.approx(1.5, abs=1e-9)
    assert intensity(m, [1.0], [1.5]) == pytest.approx([0.5 + math.exp(-1.0)])
    # future events do not change the past intensity
    assert intensity(m, [1.0, 9.0], [3.0]) == intensity(m, [1.0], [3.0])


# ------------------------------------------------------------------------- simulation
def test_expected_count_matches_both_simulators():
    m = ExpHawkes.from_branching(0.5, 0.6, 2.0)
    horizon = 100.0
    stationary = m.mu * horizon / (1.0 - m.branching)
    assert stationary == pytest.approx(125.0)
    counts_exact = [len(simulate_exact(m, horizon, seed=s, burn_in=30.0)) for s in range(60)]
    counts_thin = [
        len(simulate_thinning(m, horizon, seed=100 + s, burn_in=30.0)) for s in range(60)
    ]
    for counts in (counts_exact, counts_thin):
        mean = sum(counts) / len(counts)
        var = sum((c - mean) ** 2 for c in counts) / (len(counts) - 1)
        assert abs(mean - stationary) < 4.0 * math.sqrt(var / len(counts))
    # empty-history start: closed form E N(T)
    empty = [len(simulate_exact(m, 20.0, seed=500 + s)) for s in range(200)]
    mean = sum(empty) / len(empty)
    var = sum((c - mean) ** 2 for c in empty) / (len(empty) - 1)
    assert abs(mean - expected_count(m, 20.0)) < 4.0 * math.sqrt(var / len(empty))


def test_expected_count_sumexp_reduces_to_exp():
    e = ExpHawkes.from_branching(0.5, 0.6, 2.0)
    s = SumExpHawkes(0.5, (0.6 * 2.0 / 2, 0.6 * 2.0 / 2), (2.0, 2.0))
    assert expected_count(s, 7.0) == pytest.approx(expected_count(e, 7.0), rel=1e-9)


def test_simulation_seeded_sorted_in_horizon():
    m = ExpHawkes.from_branching(1.0, 0.5, 3.0)
    a = simulate_exact(m, 50.0, seed=11)
    assert a == simulate_exact(m, 50.0, seed=11)
    assert a != simulate_exact(m, 50.0, seed=12)
    assert a == sorted(a) and 0.0 <= a[0] and a[-1] <= 50.0
    b = simulate_thinning(m, 50.0, seed=11)
    assert b == simulate_thinning(m, 50.0, seed=11) and b == sorted(b)
    with pytest.raises(RuntimeError):
        simulate_exact(ExpHawkes(1.0, 3.0, 1.0), 200.0, max_events=500)


# ------------------------------------------------------------------------ estimation
@pytest.fixture(scope="module")
def exp_sample():
    true = ExpHawkes.from_branching(0.5, 0.6, 2.0)
    t = simulate_exact(true, 1500.0, seed=1, burn_in=50.0)
    return true, t, 1500.0


def test_mle_recovers_parameters_within_three_se(exp_sample):
    true, t, horizon = exp_sample
    fit = fit_exp_mle(t, horizon)
    assert fit.converged and len(t) > 1500
    for est, se, truth in (
        (fit.mu, fit.se_mu, true.mu),
        (fit.branching, fit.se_branching, true.branching),
        (fit.beta, fit.se_beta, true.beta),
    ):
        assert se > 0 and abs(est - truth) < 3.0 * se
    # MLE is at least as likely as the truth, and consistent with an independent brute force.
    assert fit.loglik >= loglikelihood(true, t, horizon)
    assert fit.aic == pytest.approx(6.0 - 2.0 * fit.loglik)
    # cov is symmetric and positive on the diagonal
    assert fit.cov is not None and fit.cov[0][1] == pytest.approx(fit.cov[1][0], rel=1e-6)


def test_em_close_to_mle_and_not_better(exp_sample):
    _, t, horizon = exp_sample
    mle = fit_exp_mle(t, horizon)
    em = fit_exp_em(t, horizon)
    assert em.converged
    assert em.loglik <= mle.loglik + 1e-9
    assert mle.loglik - em.loglik < 0.05
    assert em.mu == pytest.approx(mle.mu, abs=2.0 * mle.se_mu * 0.3)
    assert em.branching == pytest.approx(mle.branching, abs=0.3 * mle.se_branching)
    assert em.beta == pytest.approx(mle.beta, abs=0.3 * mle.se_beta)


def test_mle_start_independence(exp_sample):
    _, t, horizon = exp_sample
    a = fit_exp_mle(t, horizon)
    b = fit_exp_mle(t, horizon, start=(0.2, 0.2, 0.5))
    assert b.loglik == pytest.approx(a.loglik, abs=1e-6)
    assert b.beta == pytest.approx(a.beta, rel=1e-3)


def test_sumexp_mle_improves_on_single_exponential():
    true = SumExpHawkes(0.3, (1.2, 0.15), (4.0, 0.4))  # branching 0.3 + 0.375
    t = simulate_thinning(true, 800.0, seed=8, burn_in=50.0)
    one = fit_exp_mle(t, 800.0)
    two = fit_sumexp_mle(t, 800.0, 2, start=SumExpHawkes(0.3, (1.0, 0.2), (3.0, 0.5)))
    assert two.loglik > one.loglik + 3.0
    assert two.loglik >= loglikelihood(true, t, 800.0) - 1e-6
    assert two.model.betas[0] < two.model.betas[1]
    assert two.branching == pytest.approx(true.branching, abs=0.12)


def test_powerlaw_kernel_approximation_and_fit():
    n, tau0, eps = 0.6, 1.0, 0.5
    m = powerlaw_hawkes(0.2, n, tau0, eps, t_min=0.02, t_max=1e5, ratio=2.0)
    assert m.branching == pytest.approx(n, abs=1e-12)
    for s in (0.05, 0.3, 1.0, 5.0, 40.0, 500.0):
        exact = powerlaw_kernel(s, n, tau0, eps)
        assert m.kernel(s) == pytest.approx(exact, rel=0.03)
    t = simulate_thinning(m, 300.0, seed=6)
    fit = fit_powerlaw_mle(t, 300.0, t_min=0.02, t_max=1e4, ratio=3.0, max_iter=40)
    assert 0.0 < fit.branching < 1.0 and math.isfinite(fit.loglik)
    start_ll = loglikelihood(
        powerlaw_hawkes(0.5 * len(t) / 300.0, 0.5, 0.05, 0.5, t_min=0.02, t_max=1e4), t, 300.0
    )
    assert fit.loglik > start_ll


def test_rejected_inputs():
    with pytest.raises(ValueError):
        ExpHawkes(-1.0, 0.5, 1.0)
    with pytest.raises(ValueError):
        ExpHawkes(1.0, 0.5, 0.0)
    with pytest.raises(ValueError):
        SumExpHawkes(1.0, (0.5,), (1.0, 2.0))
    with pytest.raises(ValueError):
        loglikelihood(ExpHawkes(1.0, 0.5, 1.0), [2.0, 1.0], 3.0)  # decreasing
    with pytest.raises(ValueError):
        loglikelihood(ExpHawkes(1.0, 0.5, 1.0), [1.0, 4.0], 3.0)  # beyond horizon
    with pytest.raises(ValueError):
        fit_exp_mle([1.0, 2.0], 5.0)
    with pytest.raises(ValueError):
        fit_exp_mle([1.0, 2.0, 3.0], 5.0, start=(1.0, 1.5, 1.0))
    with pytest.raises(ValueError):
        simulate_exact(ExpHawkes(1.0, 0.5, 1.0), -1.0)
    with pytest.raises(ValueError):
        intensity(ExpHawkes(1.0, 0.5, 1.0), [1.0], [-1.0])


# ---------------------------------------------------------------------- multivariate
def brute_mv_loglik(model, streams, horizon):
    d = model.dim
    ll = -horizon * sum(model.mu)
    for i in range(d):
        for t in streams[i]:
            lam = model.mu[i]
            for j in range(d):
                lam += sum(
                    model.alpha[i][j] * math.exp(-model.beta[i][j] * (t - s))
                    for s in streams[j]
                    if s < t
                )
            ll += math.log(lam)
    for i in range(d):
        for j in range(d):
            ll -= sum(
                model.alpha[i][j]
                / model.beta[i][j]
                * (1 - math.exp(-model.beta[i][j] * (horizon - s)))
                for s in streams[j]
            )
    return ll


def test_spectral_radius_oracles():
    # 2x2 closed form, 3x3 with known eigenvalues, nilpotent and reducible matrices
    assert spectral_radius([[0.2, 0.3], [0.1, 0.4]]) == pytest.approx(0.5, abs=1e-14)  # eig .5,.1
    a = 0.3
    path = [[0, a, 0], [a, 0, a], [0, a, 0]]  # eigenvalues 0, +-a sqrt(2)
    assert spectral_radius(path) == pytest.approx(a * math.sqrt(2.0), abs=1e-10)
    assert spectral_radius([[0, 1], [0, 0]]) == 0.0
    assert spectral_radius([[0, 0.5, 0], [0, 0, 0.7], [0, 0, 0]]) == 0.0
    assert spectral_radius([[0.4, 0.9, 0], [0, 0.2, 0.5], [0, 0, 0.7]]) == pytest.approx(
        0.7, abs=1e-10
    )
    with pytest.raises(ValueError):
        spectral_radius([[0.1, -0.1], [0.0, 0.1]])


def test_stationary_intensity_formula_and_guard():
    model = MultiHawkes([0.3, 0.2], [[1.0, 0.6], [0.4, 1.2]], 2.0)  # Phi=[[.5,.3],[.2,.6]]
    lam = stationary_intensity(model)
    # (I - Phi) lam = mu
    for i in range(2):
        row = lam[i] - sum(model.branching_matrix[i][j] * lam[j] for j in range(2))
        assert row == pytest.approx(model.mu[i], abs=1e-12)
    # explicit 2x2 inverse: det(I - Phi) = 0.5 * 0.4 - 0.3 * 0.2 = 0.14
    assert lam[0] == pytest.approx((0.4 * 0.3 + 0.3 * 0.2) / 0.14, abs=1e-12)
    assert lam[1] == pytest.approx((0.2 * 0.3 + 0.5 * 0.2) / 0.14, abs=1e-12)
    assert model.is_stationary and model.spectral_radius == pytest.approx(0.8, abs=1e-12)
    with pytest.raises(ValueError):
        stationary_intensity(MultiHawkes([1.0, 1.0], [[2.0, 0.0], [0.0, 2.0]], 2.0))


@pytest.fixture(scope="module")
def mv_sample():
    true = MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], 2.0)
    streams = mv_simulate(true, 1000.0, seed=3, burn_in=50.0)
    return true, streams, 1000.0


def test_multivariate_simulated_counts_match_stationary_intensity():
    model = MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], 2.0)
    horizon = 100.0
    lam = stationary_intensity(model)
    runs = [mv_simulate(model, horizon, seed=s, burn_in=30.0) for s in range(40)]
    for i in range(2):
        counts = [len(r[i]) for r in runs]
        mean = sum(counts) / len(counts)
        var = sum((c - mean) ** 2 for c in counts) / (len(counts) - 1)
        assert abs(mean - lam[i] * horizon) < 4.0 * math.sqrt(var / len(counts))


def test_multivariate_loglik_recursions_agree():
    model = MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], 2.0)
    streams = mv_simulate(model, 60.0, seed=4)
    shared = mv_loglik(model, streams, 60.0)  # O(n d) per-source path
    assert shared == pytest.approx(brute_mv_loglik(model, streams, 60.0), abs=1e-10)
    pair = MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], [[2.0, 1.5], [3.0, 1.0]])
    assert mv_loglik(pair, streams, 60.0) == pytest.approx(
        brute_mv_loglik(pair, streams, 60.0), abs=1e-10
    )
    # one dimension reduces to the univariate model
    uni = ExpHawkes(0.4, 0.5, 2.0)
    t = simulate_exact(uni, 60.0, seed=5)
    one = MultiHawkes([0.4], [[0.5]], 2.0)
    assert mv_loglik(one, [t], 60.0) == pytest.approx(loglikelihood(uni, t, 60.0), abs=1e-12)


def test_multivariate_gradient_equals_finite_differences():
    pair = MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], [[2.0, 1.5], [3.0, 1.0]])
    streams = mv_simulate(pair, 50.0, seed=9)
    ll, gm, ga, gb = mv_grad(pair, streams, 50.0)

    def f(mu, alpha, beta):
        return mv_loglik(MultiHawkes(mu, alpha, beta), streams, 50.0)

    mu, al, be = list(pair.mu), [list(r) for r in pair.alpha], [list(r) for r in pair.beta]
    assert ll == pytest.approx(f(mu, al, be), abs=1e-12)
    for i in range(2):
        h = 1e-6
        up = list(mu)
        dn = list(mu)
        up[i] += h
        dn[i] -= h
        assert gm[i] == pytest.approx((f(up, al, be) - f(dn, al, be)) / (2 * h), rel=1e-6, abs=1e-6)
        for j in range(2):
            for arr, grad in ((al, ga), (be, gb)):
                orig = arr[i][j]
                arr[i][j] = orig + h
                u = f(mu, al, be)
                arr[i][j] = orig - h
                dn_v = f(mu, al, be)
                arr[i][j] = orig
                assert grad[i][j] == pytest.approx((u - dn_v) / (2 * h), rel=1e-5, abs=1e-5)


def test_multivariate_mle_and_em_recover_parameters(mv_sample):
    true, streams, horizon = mv_sample
    mle = fit_multivariate_mle(streams, horizon)
    assert mle.converged
    for i in range(2):
        assert abs(mle.model.mu[i] - true.mu[i]) < 3.0 * mle.se_mu[i]
        for j in range(2):
            assert abs(mle.model.alpha[i][j] - true.alpha[i][j]) < 3.0 * mle.se_alpha[i][j]
    assert abs(mle.model.beta[0][0] - 2.0) < 3.0 * mle.se_beta[0]
    assert mle.loglik >= mv_loglik(true, streams, horizon)
    assert abs(mle.spectral_radius - true.spectral_radius) < 0.1
    em = fit_multivariate_em(streams, horizon)
    assert em.loglik <= mle.loglik + 1e-9 and mle.loglik - em.loglik < 0.05
    for i in range(2):
        assert em.model.mu[i] == pytest.approx(mle.model.mu[i], abs=0.3 * mle.se_mu[i])
        for j in range(2):
            assert em.model.alpha[i][j] == pytest.approx(
                mle.model.alpha[i][j], abs=0.3 * mle.se_alpha[i][j]
            )


def test_multivariate_fixed_beta_and_pair_modes(mv_sample):
    _, streams, horizon = mv_sample
    fixed = fit_multivariate_em(streams, horizon, beta=2.0)
    assert fixed.beta_mode == "fixed" and fixed.se_beta == ()
    assert fixed.model.beta[0][1] == 2.0
    free = fit_multivariate_em(streams, horizon, beta_mode="shared")
    assert free.loglik >= fixed.loglik - 1e-9
    pair = fit_multivariate_em(streams, horizon, beta_mode="pair")
    assert len(pair.se_beta) == 4 and pair.loglik >= free.loglik - 1e-9
    mle_fixed = fit_multivariate_mle(streams, horizon, beta=2.0)
    assert mle_fixed.loglik == pytest.approx(fixed.loglik, abs=0.05)
    assert mle_fixed.loglik >= fixed.loglik - 1e-9


def test_trade_sign_use_case():
    # Self-exciting buys and sells, weak cross excitation: self branching must dominate.
    true = MultiHawkes([0.25, 0.25], [[0.8, 0.2], [0.2, 0.8]], 2.0)
    streams = mv_simulate(true, 800.0, seed=21, burn_in=50.0)
    merged = merge_events(streams)
    times = [t for t, _ in merged]
    signs = [1 if m == 0 else -1 for _, m in merged]
    fit, summary = fit_trade_sign_hawkes(times, signs, 800.0, method="em")
    assert summary.self_branching > 2.0 * summary.cross_branching
    assert summary.self_branching == pytest.approx(0.4, abs=0.1)
    assert abs(summary.imbalance) < 0.15
    assert fit.n_events[0] + fit.n_events[1] == len(times)
    with pytest.raises(ValueError):
        fit_trade_sign_hawkes([1.0, 2.0], [1, 0], 3.0)


def test_multivariate_rejected_inputs():
    with pytest.raises(ValueError):
        MultiHawkes([0.3, 0.2], [[0.5, 0.3]], 2.0)
    with pytest.raises(ValueError):
        MultiHawkes([0.3], [[-0.5]], 2.0)
    with pytest.raises(ValueError):
        MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], [1.0])
    with pytest.raises(ValueError):
        fit_multivariate_em([[1.0, 2.0, 3.0]], 5.0, beta_mode="bogus")
    with pytest.raises(ValueError):
        mv_loglik(MultiHawkes([1.0, 1.0], [[0, 0], [0, 0]], 1.0), [[1.0]], 3.0)
    with pytest.raises(ValueError):
        split_by_mark([1.0], [1, 2], None)


# ------------------------------------------------------------------ review regressions
def _rk4_expected_count(m, horizon, steps):
    k = len(m.alphas)

    def rhs(y):
        lam = m.mu + sum(a * x for a, x in zip(m.alphas, y[:k], strict=True))
        return [lam - b * x for b, x in zip(m.betas, y[:k], strict=True)] + [lam]

    y = [0.0] * (k + 1)
    h = horizon / steps
    for _ in range(steps):
        k1 = rhs(y)
        k2 = rhs([a + 0.5 * h * b for a, b in zip(y, k1, strict=True)])
        k3 = rhs([a + 0.5 * h * b for a, b in zip(y, k2, strict=True)])
        k4 = rhs([a + h * b for a, b in zip(y, k3, strict=True)])
        y = [
            a + h / 6.0 * (b + 2 * c + 2 * d + e)
            for a, b, c, d, e in zip(y, k1, k2, k3, k4, strict=True)
        ]
    return y[-1]


def test_expected_count_stiff_models_are_finite_and_exact():
    # Old fixed 2000-step RK4 returned NaN here (decay rates ~1e4 with h = T/2000).
    stiff = SumExpHawkes(1.0, (5.0, 0.1), (1e4, 0.5))
    got = expected_count(stiff, 10.0)
    assert math.isfinite(got)
    # fine-step RK4 (h = 1e-4, stable for beta 1e4)
    assert got == pytest.approx(_rk4_expected_count(stiff, 10.0, 100_000), rel=1e-8)
    pl = powerlaw_hawkes(0.1, 0.5, 1.0, 0.3)
    big = expected_count(pl, 86400.0)
    assert math.isfinite(big)
    # mu T / (1 - n) = 17280 minus the heavy-tail transient correction (a few percent)
    assert 0.97 * 17280.0 < big < 17280.0


def test_tied_timestamps_do_not_excite_each_other():
    m = ExpHawkes(0.6, 0.9, 1.4)
    t = [1.0, 2.0, 2.0, 3.0]
    ll = loglikelihood(m, t, 4.0)
    expect = sum(math.log(v) for v in intensity(m, t, t)) - compensator(m, t, [4.0])[0]
    assert ll == pytest.approx(expect, abs=1e-12)
    sm = SumExpHawkes(0.6, (0.9, 0.2), (1.4, 0.3))
    assert loglikelihood(sm, t, 4.0) == pytest.approx(
        sum(math.log(v) for v in intensity(sm, t, t)) - compensator(sm, t, [4.0])[0], abs=1e-12
    )
    # gradient stays consistent with finite differences on tied data
    _, g = loglikelihood_gradient(m, t, 4.0)
    h = 1e-6
    for i, (up, dn) in enumerate(
        [
            (ExpHawkes(0.6 + h, 0.9, 1.4), ExpHawkes(0.6 - h, 0.9, 1.4)),
            (ExpHawkes(0.6, 0.9 + h, 1.4), ExpHawkes(0.6, 0.9 - h, 1.4)),
            (ExpHawkes(0.6, 0.9, 1.4 + h), ExpHawkes(0.6, 0.9, 1.4 - h)),
        ]
    ):
        fd = (loglikelihood(up, t, 4.0) - loglikelihood(dn, t, 4.0)) / (2 * h)
        assert g[i] == pytest.approx(fd, rel=1e-6, abs=1e-8)


def test_rounded_timestamps_do_not_run_beta_away_and_guard_flags():
    from vietquant.pointprocess.hawkes import _resolution_check

    true = ExpHawkes.from_branching(0.5, 0.6, 2.0)
    t = simulate_exact(true, 600.0, seed=1, burn_in=50.0)
    rounded = sorted(round(x / 0.5) * 0.5 for x in t)  # resolution 0.5 ~ 1/beta, many ties
    fit = fit_exp_mle(rounded, 600.0)
    assert fit.converged and fit.beta < 10.0 and fit.message == ""
    # beta far above 1/resolution is flagged, as is a failed optimiser
    ok, msg = _resolution_check([0.0, 0.5, 1.0], 1000.0, True)
    assert not ok and "resolution" in msg
    stalled = fit_exp_mle(t, 600.0, max_iter=1)
    assert not stalled.converged and stalled.message


def test_multivariate_tied_events_consistent_with_strict_past():
    model = MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], [[2.0, 1.5], [3.0, 1.0]])
    streams = [[1.0, 2.0], [1.0, 2.0, 3.0]]
    got = mv_loglik(model, streams, 4.0)
    ll = -4.0 * sum(model.mu)
    for i in range(2):
        for t in streams[i]:
            lam = model.mu[i] + sum(
                model.alpha[i][j] * math.exp(-model.beta[i][j] * (t - s))
                for j in range(2)
                for s in streams[j]
                if s < t
            )
            ll += math.log(lam)
        for j in range(2):
            ll -= sum(
                model.alpha[i][j]
                / model.beta[i][j]
                * (1.0 - math.exp(-model.beta[i][j] * (4.0 - s)))
                for s in streams[j]
            )
    assert got == pytest.approx(ll, abs=1e-12)
    shared = MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], 2.0)
    assert mv_loglik(shared, streams, 4.0) == pytest.approx(
        mv_loglik(
            MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], [[2.0, 2.0], [2.0, 2.0]]),
            streams,
            4.0,
        ),
        abs=1e-12,
    )


def test_multivariate_mle_enforces_stationarity(mv_sample):
    _, streams, horizon = mv_sample
    with pytest.raises(ValueError, match="not stationary"):
        fit_multivariate_mle(
            streams, horizon, start=MultiHawkes([0.3, 0.2], [[2.0, 1.0], [1.0, 2.0]], 2.0)
        )
    fit = fit_multivariate_mle(streams, horizon)
    assert fit.spectral_radius < 1.0 and fit.message == ""


def test_trade_sign_reports_nonstationary_fit_instead_of_crashing(monkeypatch):
    from vietquant.pointprocess import multivariate as mvmod

    bad = MultiHawkes([0.3, 0.2], [[1.5, 0.2], [0.2, 1.5]], 1.0)  # rho = 1.7
    fake = mvmod.MultiHawkesFit(
        bad, -1.0, (0.1, 0.1), ((0.1, 0.1), (0.1, 0.1)), (0.1,), (2, 2), 6.0, 5, False, "em",
        "shared", "EM converged to a non-stationary model",
    )  # fmt: skip
    seen = {}

    def fake_em(*args, **kwargs):
        seen.update(kwargs)
        return fake

    monkeypatch.setattr(mvmod, "fit_multivariate_em", fake_em)
    with pytest.raises(ValueError, match="not stationary"):
        stationary_intensity(bad)
    fit, summary = fit_trade_sign_hawkes([1.0, 2.0, 3.0, 4.0], [1, -1, 1, -1], 6.0, method="em")
    assert seen["require_stationary"] is False
    assert fit is fake and not fit.converged
    assert summary.spectral_radius > 1.0
    assert summary.stationary_rate == (math.inf, math.inf) and math.isnan(summary.imbalance)
