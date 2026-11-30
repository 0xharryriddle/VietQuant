"""Tests for ``vietquant.stats.kalman`` (filter, smoother, EM, dynamic hedge).

Reference values marked "statsmodels 0.15.0" come from ``MLEModel.smooth`` with known
initialisation, those marked "pykalman 0.11.2" from ``KalmanFilter.em`` (``em_vars`` =
transition and observation covariance) on the data of :func:`_regression_data`.  Other checks
build the posterior as one dense Gaussian problem (precision matrix over all states) and need no
recursion at all.
"""

from __future__ import annotations

import math
import random

import pytest

from vietquant.numerics import cholesky, identity, inv, lstsq, matmul, matvec, transpose
from vietquant.stats.kalman import (
    StateSpaceModel,
    dynamic_hedge,
    em_state_space,
    kalman_filter,
    kalman_loglik,
    kalman_smoother,
)


def _regression_data() -> tuple[list[float], list[float], list[list[list[float]]]]:
    """Time-varying regression y_t = a_t + b_t x_t + noise (random-walk coefficients)."""
    rng = random.Random(5)
    n = 60
    x = [rng.gauss(0.0, 1.0) + 1.0 for _ in range(n)]
    beta, alpha = [1.0], [0.5]
    for _ in range(n - 1):
        beta.append(beta[-1] + 0.05 * rng.gauss(0.0, 1.0))
        alpha.append(alpha[-1] + 0.02 * rng.gauss(0.0, 1.0))
    y = [alpha[t] + beta[t] * x[t] + 0.3 * rng.gauss(0.0, 1.0) for t in range(n)]
    h = [[[x[t], 1.0]] for t in range(n)]
    return x, y, h


@pytest.fixture(scope="module")
def regression() -> tuple[list[float], list[float], list[list[list[float]]]]:
    return _regression_data()


def _regression_model(h: list[list[list[float]]]) -> StateSpaceModel:
    return StateSpaceModel(
        transition=[[1.0, 0.0], [0.0, 1.0]],
        observation=h,
        state_cov=[[0.05**2, 0.0], [0.0, 0.02**2]],
        obs_cov=[[0.09]],
        initial_mean=[0.5, 0.0],
        initial_cov=[[4.0, 0.0], [0.0, 4.0]],
    )


def test_filter_and_smoother_match_statsmodels(
    regression: tuple[list[float], list[float], list[list[list[float]]]],
) -> None:
    x, y, h = regression
    assert x[:2] == pytest.approx([-0.1788417512306717, -0.14816068079080158], abs=1e-15)
    model = _regression_model(h)
    flt = kalman_filter(model, y)
    smo = kalman_smoother(model, y)
    # statsmodels 0.15.0: res.llf, filtered_state[:, -1], predicted_state[:, 0 and 30],
    # smoothed_state[:, 0, 30, 59], smoothed_state_cov, forecasts_error and its covariance.
    assert flt.loglik == pytest.approx(-18.337967396954134, abs=1e-10)
    assert kalman_loglik(model, y) == flt.loglik
    assert flt.filtered_mean[-1] == pytest.approx(
        [0.9031865393062648, 0.5100614163463979], abs=1e-10
    )
    assert flt.predicted_mean[0] == [0.5, 0.0]
    assert flt.predicted_mean[30] == pytest.approx(
        [1.1788688228360626, 0.5106360302643589], abs=1e-10
    )
    assert smo.smoothed_mean[0] == pytest.approx([1.120718992709563, 0.5115660587470793], abs=1e-10)
    assert smo.smoothed_mean[30] == pytest.approx([1.19809396735712, 0.5411010378073597], abs=1e-10)
    assert smo.smoothed_mean[59] == pytest.approx(flt.filtered_mean[59], abs=1e-12)
    assert smo.smoothed_cov[0][0][0] == pytest.approx(0.014310117421874935, abs=1e-12)
    assert smo.smoothed_cov[0][0][1] == pytest.approx(-0.001294758040177535, abs=1e-12)
    assert smo.smoothed_cov[30][1][1] == pytest.approx(0.005291187335095987, abs=1e-12)
    assert [flt.innovations[t][0] for t in (0, 1, 30)] == pytest.approx(
        [0.04465970756315957, 0.3019655881283775, -0.06251104419719766], abs=1e-12
    )
    assert [flt.innovation_cov[t][0][0] for t in (0, 1, 30)] == pytest.approx(
        [4.217937487933014, 0.18124897486677763, 0.1950768905604182], abs=1e-12
    )


def _dense_posterior(
    model: StateSpaceModel, y: list[list[float]], h_list: list[list[list[float]]]
) -> tuple[list[float], list[list[float]], float]:
    """Posterior mean / covariance of the stacked states and the log-likelihood, densely."""
    n = len(model.transition)
    t_len = len(y)
    f = model.transition
    q_inv = inv(model.state_cov)
    r_inv = inv(model.obs_cov)
    p0_inv = inv(model.initial_cov)
    size = n * t_len

    def add_block(mat: list[list[float]], i: int, j: int, block: list[list[float]]) -> None:
        for a in range(n):
            for b in range(n):
                mat[i * n + a][j * n + b] += block[a][b]

    prior = [[0.0] * size for _ in range(size)]  # precision of the states, observations ignored
    add_block(prior, 0, 0, p0_inv)
    ft = transpose(f)
    for t in range(t_len - 1):
        add_block(prior, t, t, matmul(ft, matmul(q_inv, f)))
        add_block(prior, t + 1, t + 1, q_inv)
        add_block(prior, t, t + 1, [[-v for v in row] for row in matmul(ft, q_inv)])
        add_block(prior, t + 1, t, [[-v for v in row] for row in matmul(q_inv, f)])
    cov_x = inv(prior)
    mean_x: list[float] = []
    state = list(model.initial_mean)
    for _ in range(t_len):
        mean_x.extend(state)
        state = matvec(f, state)
    # joint distribution of the observations
    m = len(model.obs_cov)
    cov_y = [[0.0] * (m * t_len) for _ in range(m * t_len)]
    mean_y: list[float] = []
    for s in range(t_len):
        mean_y.extend(matvec(h_list[s], mean_x[s * n : (s + 1) * n]))
        for t in range(t_len):
            block = [[cov_x[s * n + a][t * n + b] for b in range(n)] for a in range(n)]
            val = matmul(h_list[s], matmul(block, transpose(h_list[t])))
            for a in range(m):
                for b in range(m):
                    cov_y[s * m + a][t * m + b] = val[a][b] + (
                        model.obs_cov[a][b] if s == t else 0.0
                    )
    flat_y = [v for row in y for v in row]
    resid = [a - b for a, b in zip(flat_y, mean_y, strict=True)]
    low = cholesky(cov_y)
    logdet = 2.0 * sum(math.log(low[i][i]) for i in range(len(low)))
    sol = matvec(inv(cov_y), resid)
    loglik = -0.5 * (
        len(resid) * math.log(2.0 * math.pi)
        + logdet
        + sum(a * b for a, b in zip(resid, sol, strict=True))
    )
    # posterior precision
    post = [row[:] for row in prior]
    eta = [0.0] * size
    for t in range(t_len):
        ht = transpose(h_list[t])
        add_block(post, t, t, matmul(ht, matmul(r_inv, h_list[t])))
        contrib = matvec(ht, matvec(r_inv, y[t]))
        for a in range(n):
            eta[t * n + a] += contrib[a]
    prior_eta = matvec(prior, mean_x)
    cov_post = inv(post)
    mean_post = matvec(cov_post, [a + b for a, b in zip(eta, prior_eta, strict=True)])
    return mean_post, cov_post, loglik


def test_filter_smoother_match_dense_gaussian_solution() -> None:
    rng = random.Random(21)
    t_len, n = 7, 2
    f = [[0.9, 0.2], [-0.1, 0.7]]
    q = [[0.3, 0.05], [0.05, 0.2]]
    r = [[0.4, 0.1], [0.1, 0.6]]
    p0 = [[1.5, 0.2], [0.2, 1.0]]
    m0 = [0.3, -0.4]
    h_list = [
        [[1.0 + 0.3 * rng.gauss(0, 1), 0.5 * rng.gauss(0, 1)], [rng.gauss(0, 1), 1.0]]
        for _ in range(t_len)
    ]
    y = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(t_len)]
    model = StateSpaceModel(f, h_list, q, r, m0, p0)
    mean_post, cov_post, loglik = _dense_posterior(model, y, h_list)
    flt = kalman_filter(model, y)
    smo = kalman_smoother(model, y)
    assert flt.loglik == pytest.approx(loglik, abs=1e-10)
    for t in range(t_len):
        assert smo.smoothed_mean[t] == pytest.approx(mean_post[t * n : (t + 1) * n], abs=1e-10)
        for a in range(n):
            for b in range(n):
                assert smo.smoothed_cov[t][a][b] == pytest.approx(
                    cov_post[t * n + a][t * n + b], abs=1e-10
                )
    # lag-one covariance Cov(x_{t+1}, x_t | y) is the off-diagonal block of the posterior covariance
    for t in range(t_len - 1):
        for a in range(n):
            for b in range(n):
                assert smo.lag_one_cov[t][a][b] == pytest.approx(
                    cov_post[(t + 1) * n + a][t * n + b], abs=1e-10
                )
    # the last filtered estimate is the last smoothed one
    assert flt.filtered_mean[-1] == pytest.approx(smo.smoothed_mean[-1], abs=1e-12)
    # constant observation matrix and scalar-series input give the same answer as nested lists
    h_const = h_list[0]
    const_model = StateSpaceModel(f, h_const, q, r, m0, p0)
    assert kalman_loglik(const_model, y) == pytest.approx(
        kalman_loglik(StateSpaceModel(f, [h_const] * t_len, q, r, m0, p0), y), abs=1e-12
    )


def test_zero_state_noise_is_recursive_least_squares(
    regression: tuple[list[float], list[float], list[list[list[float]]]],
) -> None:
    x, y, h = regression
    prior_var = 25.0
    m0 = [0.7, -0.2]
    model = StateSpaceModel(
        identity(2), h, [[0.0, 0.0], [0.0, 0.0]], [[0.09]], m0, [[prior_var, 0.0], [0.0, prior_var]]
    )
    flt = kalman_filter(model, y)
    smo = kalman_smoother(model, y)

    def batch(count: int) -> tuple[list[float], list[list[float]]]:
        # posterior of a ridge-type regression: (P0^-1 + X'X/R)^-1 (P0^-1 m0 + X'y/R)
        rows = [[x[t], 1.0] for t in range(count)]
        prec = [[(1.0 / prior_var if i == j else 0.0) for j in range(2)] for i in range(2)]
        rhs = [m0[i] / prior_var for i in range(2)]
        for t in range(count):
            for i in range(2):
                rhs[i] += rows[t][i] * y[t] / 0.09
                for j in range(2):
                    prec[i][j] += rows[t][i] * rows[t][j] / 0.09
        cov = inv(prec)
        return matvec(cov, rhs), cov

    for count in (1, 2, 5, 30, 60):
        mean, cov = batch(count)
        assert flt.filtered_mean[count - 1] == pytest.approx(mean, abs=1e-9)
        for i in range(2):
            assert flt.filtered_cov[count - 1][i] == pytest.approx(cov[i], abs=1e-9)
    mean, cov = batch(60)
    for t in (0, 17, 59):  # constant state: every smoothed estimate is the full-sample one
        assert smo.smoothed_mean[t] == pytest.approx(mean, abs=1e-8)
        assert smo.smoothed_cov[t][0] == pytest.approx(cov[0], abs=1e-8)
    # with a vanishing prior the posterior mean is ordinary least squares
    diffuse = StateSpaceModel(
        identity(2), h, [[0.0, 0.0], [0.0, 0.0]], [[0.09]], [0.0, 0.0], [[1e6, 0.0], [0.0, 1e6]]
    )
    ols = lstsq([[x[t], 1.0] for t in range(60)], y)
    assert kalman_filter(diffuse, y).filtered_mean[-1] == pytest.approx(ols, abs=1e-7)


def test_em_matches_pykalman_and_increases_likelihood(
    regression: tuple[list[float], list[float], list[list[list[float]]]],
) -> None:
    _, y, h = regression
    start = StateSpaceModel(
        identity(2),
        h,
        [[0.01, 0.0], [0.0, 0.01]],
        [[0.5]],
        [0.0, 0.0],
        [[4.0, 0.0], [0.0, 4.0]],
    )
    # pykalman 0.11.2: KalmanFilter(..., em_vars=["transition_covariance",
    # "observation_covariance"]).em(y, n_iter=k) from the same start
    expected = {
        1: (
            [
                [0.009305274468906815, -0.00026092328363541635],
                [-0.0002609232836354131, 0.009546901865420378],
            ],
            0.13625736772210428,
        ),
        10: (
            [
                [0.005293264628961873, -0.002536332169505901],
                [-0.0025363321695058886, 0.007441992573196553],
            ],
            0.05192644301650612,
        ),
    }
    for iterations, (q, r) in expected.items():
        fit = em_state_space(start, y, max_iter=iterations, tol=1e-300, fit_initial_mean=False)
        assert fit.iterations == iterations
        assert not fit.converged
        for i in range(2):
            assert fit.model.state_cov[i] == pytest.approx(q[i], abs=1e-10)
        assert fit.model.obs_cov[0][0] == pytest.approx(r, abs=1e-10)
        path = fit.loglik_path
        assert len(path) == iterations + 1
        assert all(b >= a - 1e-9 for a, b in zip(path, path[1:], strict=False))
    # the initial state mean update is the smoothed first state under the current parameters
    first = kalman_smoother(
        StateSpaceModel(
            identity(2), h, start.state_cov, start.obs_cov, [0.0, 0.0], start.initial_cov
        ),
        y,
    ).smoothed_mean[0]
    one = em_state_space(start, y, max_iter=1, tol=1e-300)
    assert one.model.initial_mean == pytest.approx(first, abs=1e-12)


def test_em_local_level_is_a_local_maximum_and_respects_constraints() -> None:
    rng = random.Random(9)
    level, y = 0.0, []
    for _ in range(80):
        level += rng.gauss(0.0, 0.3)
        y.append(level + rng.gauss(0.0, 0.5))
    start = StateSpaceModel([[1.0]], [[1.0]], [[0.5]], [[0.2]], [0.0], [[10.0]])
    fit = em_state_space(start, y, max_iter=400, tol=1e-10)
    assert fit.converged
    assert all(b >= a - 1e-9 for a, b in zip(fit.loglik_path, fit.loglik_path[1:], strict=False))
    q, r = fit.model.state_cov[0][0], fit.model.obs_cov[0][0]
    base = kalman_loglik(fit.model, y)
    assert base == pytest.approx(fit.loglik_path[-1], abs=1e-10)
    for a in (0.9, 1.1):
        for b in (0.9, 1.1):
            trial = StateSpaceModel(
                [[1.0]], [[1.0]], [[q * a]], [[r * b]], fit.model.initial_mean, [[10.0]]
            )
            assert kalman_loglik(trial, y) < base
    # fixed parameters stay fixed
    frozen = em_state_space(
        start, y, max_iter=5, fit_state_cov=False, fit_obs_cov=True, fit_initial_mean=False
    )
    assert frozen.model.state_cov == [[0.5]]
    assert frozen.model.initial_mean == [0.0]
    assert frozen.model.obs_cov != [[0.2]]
    # diagonal constraints
    two = StateSpaceModel(
        identity(2),
        [[[1.0, 0.0], [0.0, 1.0]]] * 30,
        [[0.3, 0.1], [0.1, 0.3]],
        [[0.5, 0.0], [0.0, 0.5]],
        [0.0, 0.0],
        [[5.0, 0.0], [0.0, 5.0]],
    )
    obs = [[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(30)]
    diag = em_state_space(two, obs, max_iter=3, diagonal_state_cov=True, diagonal_obs_cov=True)
    assert diag.model.state_cov[0][1] == 0.0
    assert diag.model.obs_cov[1][0] == 0.0
    # same inputs, same outputs
    again = em_state_space(start, y, max_iter=400, tol=1e-10)
    assert again.loglik_path == fit.loglik_path


def test_dynamic_hedge_reproduces_statsmodels_state_space(
    regression: tuple[list[float], list[float], list[list[list[float]]]],
) -> None:
    x, y, _ = regression
    res = dynamic_hedge(
        y,
        x,
        state_var=[0.05**2, 0.02**2],
        obs_var=0.09,
        prior_state=[0.5, 0.0],
        prior_var=4.0,
    )
    # statsmodels 0.15.0 (same model, state order beta, alpha)
    assert res.loglik == pytest.approx(-18.337967396954134, abs=1e-10)
    assert [res.filtered_beta[-1], res.filtered_alpha[-1]] == pytest.approx(
        [0.9031865393062648, 0.5100614163463979], abs=1e-10
    )
    assert [res.predicted_beta[30], res.predicted_alpha[30]] == pytest.approx(
        [1.1788688228360626, 0.5106360302643589], abs=1e-10
    )
    assert [res.smoothed_beta[30], res.smoothed_alpha[30]] == pytest.approx(
        [1.19809396735712, 0.5411010378073597], abs=1e-10
    )
    assert res.spread[1] == pytest.approx(0.3019655881283775, abs=1e-12)
    assert res.spread_std[1] == pytest.approx(math.sqrt(0.18124897486677763), abs=1e-12)
    assert res.zscore[1] == pytest.approx(
        0.3019655881283775 / math.sqrt(0.18124897486677763), abs=1e-12
    )
    # the prediction error is y - alpha_{t|t-1} - beta_{t|t-1} x
    for t in (0, 10, 59):
        assert res.spread[t] == pytest.approx(
            y[t] - res.predicted_alpha[t] - res.predicted_beta[t] * x[t], abs=1e-12
        )
        assert res.smoothed_spread[t] == pytest.approx(
            y[t] - res.smoothed_alpha[t] - res.smoothed_beta[t] * x[t], abs=1e-12
        )


def test_dynamic_hedge_constant_coefficients_equal_ols() -> None:
    rng = random.Random(3)
    x = [10.0 + rng.gauss(0, 1) for _ in range(80)]
    y = [2.0 + 1.5 * a + rng.gauss(0, 0.2) for a in x]
    res = dynamic_hedge(y, x, state_var=0.0, obs_var=0.04, prior_var=1e6)
    ols = lstsq([[a, 1.0] for a in x], y)
    assert res.filtered_beta[-1] == pytest.approx(ols[0], abs=1e-6)
    assert res.filtered_alpha[-1] == pytest.approx(ols[1], abs=1e-4)
    assert max(abs(b - ols[0]) for b in res.smoothed_beta) < 1e-6
    # no intercept
    plain = dynamic_hedge(y, x, intercept=False, state_var=0.0, obs_var=0.04, prior_var=1e6)
    slope = sum(a * b for a, b in zip(x, y, strict=True)) / sum(a * a for a in x)
    assert plain.filtered_beta[-1] == pytest.approx(slope, abs=1e-6)
    assert set(plain.filtered_alpha) == {0.0}


def test_dynamic_hedge_causality_and_smoothing_gain() -> None:
    rng = random.Random(17)
    n = 160
    x = [50.0 + 0.0]
    for _ in range(n - 1):
        x.append(x[-1] * math.exp(rng.gauss(0.0, 0.01)))
    beta, y = [1.0], []
    for t in range(n):
        if t:
            beta.append(beta[-1] + rng.gauss(0.0, 0.01))
        y.append(1.0 + beta[t] * x[t] + rng.gauss(0.0, 0.3))
    kwargs = dict(state_var=[1e-4, 1e-6], obs_var=0.09, prior_state=[1.0, 1.0], prior_var=10.0)
    full = dynamic_hedge(y, x, **kwargs)
    cut = 100
    part = dynamic_hedge(y[:cut], x[:cut], **kwargs)
    # filtered quantities and the z-score of day t do not depend on later data ...
    assert part.filtered_beta == pytest.approx(full.filtered_beta[:cut], abs=1e-12)
    assert part.zscore == pytest.approx(full.zscore[:cut], abs=1e-12)
    assert part.spread == pytest.approx(full.spread[:cut], abs=1e-12)
    # ... smoothed ones do (they look ahead)
    assert (
        max(abs(a - b) for a, b in zip(part.smoothed_beta, full.smoothed_beta[:cut], strict=True))
        > 1e-4
    )
    # the smoother tracks the true coefficient better than the filter on average
    err_f = sum((a - b) ** 2 for a, b in zip(full.filtered_beta, beta, strict=True))
    err_s = sum((a - b) ** 2 for a, b in zip(full.smoothed_beta, beta, strict=True))
    assert err_s < err_f
    # burn-in blanks the early statistics
    burned = dynamic_hedge(y, x, burn_in=10, **kwargs)
    assert all(math.isnan(v) for v in burned.zscore[:10])
    assert burned.zscore[10:] == pytest.approx(full.zscore[10:], abs=1e-12)
    assert all(math.isnan(v) for v in burned.smoothed_zscore[:10])


def test_dynamic_hedge_em_estimates_variances() -> None:
    rng = random.Random(8)
    n = 120
    x = [rng.gauss(0.0, 1.0) + 2.0 for _ in range(n)]
    beta = 1.0
    y = []
    for t in range(n):
        beta += rng.gauss(0.0, 0.05)
        y.append(0.3 + beta * x[t] + rng.gauss(0.0, 0.4))
    res = dynamic_hedge(y, x, em_iterations=40)
    assert 1 <= res.em_iterations <= 40
    assert res.obs_var == pytest.approx(0.16, rel=0.5)
    assert res.state_var[0] > 0.0
    assert dynamic_hedge(y, x, em_iterations=40).state_var == res.state_var


def test_rejected_inputs(
    regression: tuple[list[float], list[float], list[list[list[float]]]],
) -> None:
    x, y, h = regression
    model = _regression_model(h)
    with pytest.raises(ValueError, match="at least"):
        dynamic_hedge(y[:3], x[:3], state_var=0.1, obs_var=1.0)
    with pytest.raises(ValueError, match="equal length"):
        dynamic_hedge(y, x[:-1], state_var=0.1, obs_var=1.0)
    with pytest.raises(ValueError, match="both"):
        dynamic_hedge(y, x, state_var=0.1)
    with pytest.raises(ValueError, match="obs_var"):
        dynamic_hedge(y, x, state_var=0.1, obs_var=-1.0)
    with pytest.raises(ValueError, match="state_var"):
        dynamic_hedge(y, x, state_var=[0.1, -1.0], obs_var=1.0)
    with pytest.raises(ValueError, match="state_var"):
        dynamic_hedge(y, x, state_var=[0.1], obs_var=1.0)
    with pytest.raises(ValueError, match="prior_var"):
        dynamic_hedge(y, x, state_var=0.1, obs_var=1.0, prior_var=0.0)
    with pytest.raises(ValueError, match="burn_in"):
        dynamic_hedge(y, x, state_var=0.1, obs_var=1.0, burn_in=len(y))
    with pytest.raises(ValueError, match="finite"):
        dynamic_hedge([*y[:-1], math.nan], x, state_var=0.1, obs_var=1.0)
    with pytest.raises(ValueError, match="1 x 1"):
        kalman_filter(
            StateSpaceModel(
                [[1.0, 0.0]], h, model.state_cov, model.obs_cov, [0, 0], model.initial_cov
            ),
            y,
        )
    with pytest.raises(ValueError, match="one matrix per observation"):
        kalman_filter(
            StateSpaceModel(
                model.transition,
                h[:-1],
                model.state_cov,
                model.obs_cov,
                [0.5, 0.0],
                model.initial_cov,
            ),
            y,
        )
    with pytest.raises(ValueError, match="symmetric"):
        kalman_filter(
            StateSpaceModel(
                model.transition,
                h,
                [[1.0, 0.5], [0.0, 1.0]],
                model.obs_cov,
                [0.5, 0.0],
                model.initial_cov,
            ),
            y,
        )
    with pytest.raises(ValueError, match="positive definite"):
        kalman_filter(
            StateSpaceModel(
                model.transition, h, model.state_cov, [[0.0]], [0.5, 0.0], model.initial_cov
            ),
            y,
        )
    with pytest.raises(ValueError, match="components"):
        kalman_filter(model, [[1.0, 2.0]] * 60)
    with pytest.raises(ValueError, match="empty"):
        kalman_filter(model, [])
    with pytest.raises(ValueError, match="max_iter"):
        em_state_space(model, y, max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        em_state_space(model, y, tol=0.0)
    with pytest.raises(ValueError, match="3 observations"):
        em_state_space(
            StateSpaceModel([[1.0]], [[1.0]], [[1.0]], [[1.0]], [0.0], [[1.0]]), [1.0, 2.0]
        )


def test_smoothed_zscore_has_unit_variance_under_the_model() -> None:
    """Regression: the smoothed residual variance is R - H P_{t|T} H' (not R + ...)."""
    rng = random.Random(42)
    n = 2000
    q, r = [1e-4, 1e-4], 0.25
    x = [rng.gauss(0.0, 1.0) for _ in range(n)]
    beta, alpha, y = 1.0, 0.0, []
    for t in range(n):
        beta += rng.gauss(0.0, math.sqrt(q[0]))
        alpha += rng.gauss(0.0, math.sqrt(q[1]))
        y.append(alpha + beta * x[t] + rng.gauss(0.0, math.sqrt(r)))
    res = dynamic_hedge(y, x, state_var=q, obs_var=r, prior_state=[1.0, 0.0], prior_var=1.0)
    z = res.smoothed_zscore
    sd = math.sqrt(sum(v * v for v in z) / n)
    assert sd == pytest.approx(1.0, abs=0.05)
