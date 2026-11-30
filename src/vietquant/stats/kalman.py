"""Linear-Gaussian state-space models: Kalman filter, RTS smoother, EM and dynamic hedging.

Model (Durbin & Koopman, *Time Series Analysis by State Space Methods*, 2nd ed., Oxford
University Press, 2012; Harvey, *Forecasting, Structural Time Series Models and the Kalman
Filter*, Cambridge University Press, 1989)::

    x_1 ~ N(m0, P0)
    y_t = H_t x_t + v_t,        v_t ~ N(0, R)      (t = 1..T)
    x_{t+1} = F x_t + w_t,      w_t ~ N(0, Q)

``H_t`` may change with ``t`` (a regression with time-varying regressors is the standard
example).  The filter is the Kalman (1960, *J. Basic Engineering* 82(1), DOI 10.1115/1.3662552)
recursion with the Joseph-form covariance update; the fixed-interval smoother is Rauch, Tung
and Striebel (*AIAA Journal* 3(8), 1965, DOI 10.2514/3.3166); the lag-one smoothed covariance
``Cov(x_t, x_{t-1} | y_1..T) = P_{t|T} J_{t-1}'`` is de Jong and MacKinnon (*Biometrika* 75(3),
1988, DOI 10.1093/biomet/75.3.601); and :func:`em_state_space` is the EM algorithm of Shumway
and Stoffer (*J. Time Series Analysis* 3(4), 1982, DOI 10.1111/j.1467-9892.1982.tb00349.x) for
``Q``, ``R`` and the initial state, with ``F`` and ``H`` known.  The prior ``(m0, P0)`` is on
the *first* state ``x_1`` (the one-step prediction before the first observation).

Causality: :func:`kalman_filter` uses only data up to ``t``.  The ``filtered_*`` /
``predicted_*`` / ``zscore`` outputs of :func:`dynamic_hedge` are causal only when ``state_var``
and ``obs_var`` are given; by default they come from whole-sample EM and then leak future data
into every output.  :func:`kalman_smoother`, ``smoothed_*`` outputs and the
EM-estimated variances use the whole sample and look ahead; use them for research and
diagnostics, never as a trading signal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from vietquant.numerics import LinAlgError, cholesky, identity, inv, matmul, matvec, transpose
from vietquant.stats._validate import finite_series, int_at_least

Matrix = list[list[float]]
_LOG_2PI = math.log(2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class StateSpaceModel:
    """Parameters of a linear-Gaussian state-space model (see the module docstring).

    ``transition`` is ``F`` (``n x n``), ``observation`` is ``H`` (``m x n``) or a sequence of
    ``T`` such matrices (time-varying), ``state_cov`` is ``Q`` (``n x n``), ``obs_cov`` is ``R``
    (``m x m``), ``initial_mean`` is ``m0`` (``n``) and ``initial_cov`` is ``P0`` (``n x n``).
    """

    transition: Matrix
    observation: Matrix | list[Matrix]
    state_cov: Matrix
    obs_cov: Matrix
    initial_mean: list[float]
    initial_cov: Matrix


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Output of :func:`kalman_filter` (causal).

    Index ``t`` is 0-based.  ``predicted_*[t]`` is ``x_{t|t-1}`` (information up to ``t - 1``),
    ``filtered_*[t]`` is ``x_{t|t}``; ``innovations[t]`` is ``y_t - H_t x_{t|t-1}`` and
    ``innovation_cov[t]`` its covariance ``S_t``.  ``loglik`` is the exact Gaussian
    log-likelihood of the sample.
    """

    predicted_mean: list[list[float]]
    predicted_cov: list[Matrix]
    filtered_mean: list[list[float]]
    filtered_cov: list[Matrix]
    innovations: list[list[float]]
    innovation_cov: list[Matrix]
    loglik: float


@dataclass(frozen=True, slots=True)
class SmootherResult:
    """Output of :func:`kalman_smoother` (uses the whole sample: look-ahead).

    ``smoothed_mean[t]`` and ``smoothed_cov[t]`` are ``E[x_t | y_1..T]`` and its covariance.
    ``lag_one_cov[k]`` is ``Cov(x_{k+1}, x_k | y_1..T)`` for ``k = 0..T-2`` (0-based
    times).  ``filter`` is the underlying causal pass.
    """

    smoothed_mean: list[list[float]]
    smoothed_cov: list[Matrix]
    lag_one_cov: list[Matrix]
    filter: FilterResult


@dataclass(frozen=True, slots=True)
class EMResult:
    """Output of :func:`em_state_space`: fitted ``model``, log-likelihood after each iteration.

    ``loglik_path[0]`` is the likelihood of the starting model; the path is non-decreasing up to
    rounding.  Uses the whole sample (look-ahead).
    """

    model: StateSpaceModel
    loglik_path: list[float]
    converged: bool
    iterations: int


def _matrix(a: Sequence[Sequence[float]], name: str, rows: int, cols: int) -> Matrix:
    out = [[float(v) for v in row] for row in a]
    if len(out) != rows or any(len(row) != cols for row in out):
        raise ValueError(f"{name} must be a {rows} x {cols} matrix")
    for row in out:
        for v in row:
            if not math.isfinite(v):
                raise ValueError(f"{name} must contain only finite numbers")
    return out


def _add(a: Matrix, b: Matrix) -> Matrix:
    return [[x + y for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(a, b, strict=True)]


def _sub(a: Matrix, b: Matrix) -> Matrix:
    return [[x - y for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(a, b, strict=True)]


def _scale(a: Matrix, c: float) -> Matrix:
    return [[c * v for v in row] for row in a]


def _sym(a: Matrix) -> Matrix:
    n = len(a)
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]


def _outer(u: Sequence[float], w: Sequence[float]) -> Matrix:
    return [[a * b for b in w] for a in u]


def _logdet(a: Matrix) -> float:
    return 2.0 * sum(math.log(row[i]) for i, row in enumerate(cholesky(a)))


def _observations(y: Sequence[float] | Sequence[Sequence[float]], m: int) -> list[list[float]]:
    items = list(y)
    if not items:
        raise ValueError("observations must not be empty")
    if isinstance(items[0], Sequence) and not isinstance(items[0], str):
        rows = [finite_series(r, f"observations[{i}]") for i, r in enumerate(items)]  # type: ignore[arg-type]
    else:
        rows = [[v] for v in finite_series(items, "observations")]  # type: ignore[arg-type]
    if any(len(r) != m for r in rows):
        raise ValueError(f"every observation must have {m} components")
    return rows


@dataclass(frozen=True, slots=True)
class _Checked:
    n: int
    m: int
    f: Matrix
    h: list[Matrix]
    q: Matrix
    r: Matrix
    m0: list[float]
    p0: Matrix
    y: list[list[float]]


def _check(model: StateSpaceModel, y: Sequence[float] | Sequence[Sequence[float]]) -> _Checked:
    n = len(model.transition)
    if n == 0:
        raise ValueError("transition must be a non-empty square matrix")
    f = _matrix(model.transition, "transition", n, n)
    obs = model.observation
    time_varying = bool(obs) and bool(obs[0]) and isinstance(obs[0][0], Sequence)  # type: ignore[index]
    if time_varying:
        first = obs[0]
        m = len(first)  # type: ignore[arg-type]
        mats = [_matrix(h, f"observation[{i}]", m, n) for i, h in enumerate(obs)]  # type: ignore[arg-type]
    else:
        m = len(obs)  # type: ignore[arg-type]
        mats = [_matrix(obs, "observation", m, n)]  # type: ignore[arg-type]
    rows = _observations(y, m)
    if time_varying and len(mats) != len(rows):
        raise ValueError("a time-varying observation needs one matrix per observation")
    q = _matrix(model.state_cov, "state_cov", n, n)
    r = _matrix(model.obs_cov, "obs_cov", m, m)
    p0 = _matrix(model.initial_cov, "initial_cov", n, n)
    m0 = finite_series(model.initial_mean, "initial_mean")
    if len(m0) != n:
        raise ValueError(f"initial_mean must have {n} components")
    for name, mat, strict in (
        ("state_cov", q, False),
        ("obs_cov", r, True),
        ("initial_cov", p0, True),
    ):
        for i in range(len(mat)):
            for j in range(i):
                if abs(mat[i][j] - mat[j][i]) > 1e-10 * (1.0 + abs(mat[i][j])):
                    raise ValueError(f"{name} must be symmetric")
            if mat[i][i] < 0.0 or (strict and mat[i][i] <= 0.0):
                raise ValueError(
                    f"{name} must be positive definite"
                    if strict
                    else f"{name} must be positive semi-definite"
                )
    h_full = mats if time_varying else mats * len(rows)
    return _Checked(n, m, f, h_full, q, r, m0, p0, rows)


def _filter(c: _Checked) -> FilterResult:
    n = c.n
    ft = transpose(c.f)
    eye = identity(n)
    x_pred, p_pred = list(c.m0), c.p0
    pm, pc, fm, fc, inn, icov = [], [], [], [], [], []
    loglik = 0.0
    for t, obs in enumerate(c.y):
        h = c.h[t]
        ht = transpose(h)
        hx = matvec(h, x_pred)
        v = [a - b for a, b in zip(obs, hx, strict=True)]
        pht = matmul(p_pred, ht)
        s = _sym(_add(matmul(h, pht), c.r))
        try:
            s_inv = inv(s)
            logdet = _logdet(s)
        except (LinAlgError, ValueError) as exc:
            raise ValueError(f"innovation covariance is singular at t={t}: {exc}") from exc
        gain = matmul(pht, s_inv)
        x_f = [a + b for a, b in zip(x_pred, matvec(gain, v), strict=True)]
        ikh = _sub(eye, matmul(gain, h))
        p_f = _sym(
            _add(
                matmul(ikh, matmul(p_pred, transpose(ikh))),
                matmul(gain, matmul(c.r, transpose(gain))),
            )
        )
        quad = sum(a * b for a, b in zip(v, matvec(s_inv, v), strict=True))
        loglik -= 0.5 * (c.m * _LOG_2PI + logdet + quad)
        pm.append(x_pred)
        pc.append(p_pred)
        fm.append(x_f)
        fc.append(p_f)
        inn.append(v)
        icov.append(s)
        x_pred = matvec(c.f, x_f)
        p_pred = _sym(_add(matmul(c.f, matmul(p_f, ft)), c.q))
    return FilterResult(pm, pc, fm, fc, inn, icov, loglik)


def kalman_filter(
    model: StateSpaceModel, observations: Sequence[float] | Sequence[Sequence[float]]
) -> FilterResult:
    """Kalman filter and exact Gaussian log-likelihood (causal).

    ``observations`` is a series of scalars (one observed variable) or a list of ``m``-vectors,
    in any unit consistent with ``model``.  ``filtered_mean[t]`` uses ``y_1..t`` only.
    Raises ``ValueError`` for inconsistent shapes, a non-symmetric or indefinite covariance, or
    a singular innovation covariance.
    """
    return _filter(_check(model, observations))


def kalman_loglik(
    model: StateSpaceModel, observations: Sequence[float] | Sequence[Sequence[float]]
) -> float:
    """Exact Gaussian log-likelihood of ``observations`` under ``model`` (prediction errors)."""
    return kalman_filter(model, observations).loglik


def _smooth(c: _Checked, flt: FilterResult) -> SmootherResult:
    t_len = len(c.y)
    ft = transpose(c.f)
    xs = [list(v) for v in flt.filtered_mean]
    ps = [[row[:] for row in p] for p in flt.filtered_cov]
    gains: list[Matrix] = [[] for _ in range(max(t_len - 1, 0))]
    for t in range(t_len - 2, -1, -1):
        try:
            p_next_inv = inv(flt.predicted_cov[t + 1])
        except LinAlgError as exc:
            raise ValueError(f"predicted covariance is singular at t={t + 1}: {exc}") from exc
        j = matmul(flt.filtered_cov[t], matmul(ft, p_next_inv))
        gains[t] = j
        dx = [a - b for a, b in zip(xs[t + 1], flt.predicted_mean[t + 1], strict=True)]
        xs[t] = [a + b for a, b in zip(flt.filtered_mean[t], matvec(j, dx), strict=True)]
        dp = _sub(ps[t + 1], flt.predicted_cov[t + 1])
        ps[t] = _sym(_add(flt.filtered_cov[t], matmul(j, matmul(dp, transpose(j)))))
    lag = [matmul(ps[t + 1], transpose(gains[t])) for t in range(t_len - 1)]
    return SmootherResult(xs, ps, lag, flt)


def kalman_smoother(
    model: StateSpaceModel, observations: Sequence[float] | Sequence[Sequence[float]]
) -> SmootherResult:
    """Rauch–Tung–Striebel fixed-interval smoother with lag-one covariances (look-ahead).

    ``smoothed_mean[t]`` is ``E[x_t | y_1..T]``: it conditions on observations after ``t`` and
    must not be used as a real-time signal.  Needs every one-step predicted covariance to be
    invertible (``Q`` or ``P0`` positive definite on the states that move).
    """
    c = _check(model, observations)
    return _smooth(c, _filter(c))


def em_state_space(
    model: StateSpaceModel,
    observations: Sequence[float] | Sequence[Sequence[float]],
    *,
    max_iter: int = 100,
    tol: float = 1e-8,
    fit_state_cov: bool = True,
    fit_obs_cov: bool = True,
    fit_initial_mean: bool = True,
    fit_initial_cov: bool = False,
    diagonal_state_cov: bool = False,
    diagonal_obs_cov: bool = False,
) -> EMResult:
    """EM estimates of ``Q``, ``R`` and the initial state (Shumway–Stoffer 1982; look-ahead).

    ``F`` and ``H`` stay fixed.  Each iteration smooths with the current parameters and sets
    ``Q = mean_t E[(x_t - F x_{t-1})(x_t - F x_{t-1})']``, ``R = mean_t E[(y_t - H x_t)(.)']``
    and ``m0 = x_{1|T}`` (and ``P0 = P_{1|T}`` if ``fit_initial_cov``; estimating a prior
    covariance from one series is weakly identified, so it is off by default).  The
    log-likelihood never decreases.  Stops when the gain falls below ``tol * (1 + |loglik|)`` or
    after ``max_iter`` iterations.  ``diagonal_*`` constrain the covariance to its diagonal.
    """
    int_at_least(max_iter, "max_iter", 1)
    if not tol > 0.0:
        raise ValueError("tol must be positive")
    c = _check(model, observations)
    t_len = len(c.y)
    if t_len < 3:
        raise ValueError("EM needs at least 3 observations")
    current = c
    flt = _filter(current)
    path = [flt.loglik]
    converged = False
    iterations = 0
    n, m = c.n, c.m
    ft = transpose(c.f)
    for iterations in range(1, max_iter + 1):  # noqa: B007
        smo = _smooth(current, flt)
        xs, ps, lag = smo.smoothed_mean, smo.smoothed_cov, smo.lag_one_cov
        q, r, m0, p0 = current.q, current.r, current.m0, current.p0
        if fit_state_cov:
            acc = [[0.0] * n for _ in range(n)]
            for t in range(1, t_len):
                s_t = _add(ps[t], _outer(xs[t], xs[t]))
                s_prev = _add(ps[t - 1], _outer(xs[t - 1], xs[t - 1]))
                s_cross = _add(lag[t - 1], _outer(xs[t], xs[t - 1]))
                term = _sub(s_t, matmul(s_cross, ft))
                term = _sub(term, matmul(c.f, transpose(s_cross)))
                term = _add(term, matmul(c.f, matmul(s_prev, ft)))
                acc = _add(acc, term)
            q = _sym(_scale(acc, 1.0 / (t_len - 1)))
            q = [
                [
                    max(q[i][i], 0.0) if i == j else (0.0 if diagonal_state_cov else q[i][j])
                    for j in range(n)
                ]
                for i in range(n)
            ]
        if fit_obs_cov:
            acc = [[0.0] * m for _ in range(m)]
            for t in range(t_len):
                h = current.h[t]
                e = [a - b for a, b in zip(current.y[t], matvec(h, xs[t]), strict=True)]
                acc = _add(acc, _add(_outer(e, e), matmul(h, matmul(ps[t], transpose(h)))))
            r = _sym(_scale(acc, 1.0 / t_len))
            if diagonal_obs_cov:
                r = [[r[i][i] if i == j else 0.0 for j in range(m)] for i in range(m)]
            if any(r[i][i] <= 0.0 for i in range(m)):
                raise ValueError("EM drove the observation variance to zero; the fit is degenerate")
        if fit_initial_mean:
            m0 = list(xs[0])
        if fit_initial_cov:
            p0 = _sym(ps[0])
        current = replace(current, q=q, r=r, m0=m0, p0=p0)
        flt = _filter(current)
        gain = flt.loglik - path[-1]
        path.append(flt.loglik)
        if abs(gain) <= tol * (1.0 + abs(path[-1])):
            converged = True
            break
    fitted = StateSpaceModel(
        transition=current.f,
        observation=model.observation,
        state_cov=current.q,
        obs_cov=current.r,
        initial_mean=current.m0,
        initial_cov=current.p0,
    )
    return EMResult(fitted, path, converged, iterations)


@dataclass(frozen=True, slots=True)
class DynamicHedgeResult:
    """Output of :func:`dynamic_hedge` for ``y_t = alpha_t + beta_t x_t + e_t``.

    Causal (use only information available at ``t``) provided ``state_var`` and ``obs_var``
    were given; with the default whole-sample EM estimates these are not causal either:

    * ``predicted_beta`` / ``predicted_alpha``: the state before seeing ``y_t`` (``t - 1`` data).
    * ``filtered_beta`` / ``filtered_alpha``: the state after seeing ``(x_t, y_t)``.
    * ``spread[t] = y_t - alpha_{t|t-1} - beta_{t|t-1} x_t`` (one-step prediction error),
      ``spread_std[t]`` its standard deviation and ``zscore[t] = spread / spread_std``.

    Look-ahead (condition on the whole sample, for research only):

    * ``smoothed_beta`` / ``smoothed_alpha``, ``smoothed_spread`` (``y - alpha_{t|T} - beta_{t|T}
      x_t``) and ``smoothed_zscore`` (divided by ``sqrt(obs_var - h P_{t|T} h')``, the standard
      deviation of the smoothed residual, so it has unit variance under the model).

    ``alpha`` series are all zero when ``intercept=False``.  ``state_var`` are the variances of
    the ``(beta, alpha)`` random-walk increments and ``obs_var`` the observation variance; if
    they were estimated by EM they use the whole sample.  Entries before ``burn_in`` of
    ``spread``, ``spread_std``, ``zscore`` and ``smoothed_zscore`` are ``nan``.
    """

    predicted_beta: list[float]
    predicted_alpha: list[float]
    filtered_beta: list[float]
    filtered_alpha: list[float]
    spread: list[float]
    spread_std: list[float]
    zscore: list[float]
    smoothed_beta: list[float]
    smoothed_alpha: list[float]
    smoothed_spread: list[float]
    smoothed_zscore: list[float]
    state_var: list[float]
    obs_var: float
    loglik: float
    em_iterations: int


def dynamic_hedge(
    y: Sequence[float],
    x: Sequence[float],
    *,
    intercept: bool = True,
    state_var: float | Sequence[float] | None = None,
    obs_var: float | None = None,
    prior_state: Sequence[float] | None = None,
    prior_var: float = 1e6,
    em_iterations: int = 50,
    burn_in: int = 0,
) -> DynamicHedgeResult:
    """Time-varying hedge ratio ``y_t = alpha_t + beta_t x_t + e_t`` with random-walk coefficients.

    The state ``(beta_t, alpha_t)`` follows a random walk with diagonal covariance ``state_var``
    (a scalar applies to both; the order is beta, alpha) and ``e_t`` has variance ``obs_var``
    (all in the squared units of ``y``, and of ``y/x`` for ``beta``).  If both are ``None`` they
    are estimated by EM (:func:`em_state_space`, at most ``em_iterations`` iterations from a
    small-drift start) on the *whole sample*, which leaks future information into every
    output; pass fixed values for a strictly causal run.  Giving one of the two is an error.
    The state prior is ``N(prior_state, prior_var * I)`` (default mean zero): ``prior_var``
    must dominate the squared scale of the states, so rescale ``y`` and ``x`` (for instance to
    log prices) if their magnitudes are large.  Causal and look-ahead outputs are documented on
    :class:`DynamicHedgeResult`.
    """
    ys = finite_series(y, "y", minimum=5)
    xs = finite_series(x, "x", minimum=5)
    if len(ys) != len(xs):
        raise ValueError("y and x must have equal length")
    int_at_least(em_iterations, "em_iterations", 1)
    int_at_least(burn_in, "burn_in", 0)
    if burn_in >= len(ys):
        raise ValueError("burn_in must be smaller than the number of observations")
    if not prior_var > 0.0:
        raise ValueError("prior_var must be positive")
    if (state_var is None) != (obs_var is None):
        raise ValueError("give both state_var and obs_var, or neither (EM estimates them)")
    n_state = 2 if intercept else 1
    t_len = len(ys)
    h = [[[xs[t], 1.0][:n_state]] for t in range(t_len)]
    if prior_state is None:
        m0 = [0.0] * n_state
    else:
        m0 = finite_series(prior_state, "prior_state")
        if len(m0) != n_state:
            raise ValueError(f"prior_state must have {n_state} components")
    p0 = [[prior_var if i == j else 0.0 for j in range(n_state)] for i in range(n_state)]
    eye = identity(n_state)
    em_used = 0
    if state_var is None:
        mean_x = sum(xs) / t_len
        mean_y = sum(ys) / t_len
        vx = sum((v - mean_x) ** 2 for v in xs) / t_len
        cxy = sum((a - mean_x) * (b - mean_y) for a, b in zip(xs, ys, strict=True)) / t_len
        slope = cxy / vx if vx > 0.0 else 0.0
        resid_var = max(
            sum((b - mean_y - slope * (a - mean_x)) ** 2 for a, b in zip(xs, ys, strict=True))
            / t_len,
            1e-12,
        )
        guess = [1e-4 * resid_var / max(vx, 1e-300)] + [1e-4 * resid_var] * (n_state - 1)
        start = StateSpaceModel(
            eye,
            h,
            [[guess[i] if i == j else 0.0 for j in range(n_state)] for i in range(n_state)],
            [[resid_var]],
            m0,
            p0,
        )
        fit = em_state_space(
            start,
            ys,
            max_iter=em_iterations,
            fit_initial_mean=False,
            diagonal_state_cov=True,
        )
        model = fit.model
        em_used = fit.iterations
    else:
        q_diag = (
            [float(state_var)] * n_state if isinstance(state_var, int | float) else list(state_var)
        )
        if len(q_diag) != n_state or any(not math.isfinite(v) or v < 0.0 for v in q_diag):
            raise ValueError(f"state_var must be {n_state} non-negative finite variances")
        if not (obs_var is not None and math.isfinite(obs_var) and obs_var > 0.0):
            raise ValueError("obs_var must be positive and finite")
        model = StateSpaceModel(
            eye,
            h,
            [[q_diag[i] if i == j else 0.0 for j in range(n_state)] for i in range(n_state)],
            [[float(obs_var)]],
            m0,
            p0,
        )
    checked = _check(model, ys)
    flt = _filter(checked)
    smo = _smooth(checked, flt)
    r_var = model.obs_cov[0][0]

    def pick(means: list[list[float]], k: int) -> list[float]:
        return [mu[k] if k < n_state else 0.0 for mu in means]

    spread = [flt.innovations[t][0] if t >= burn_in else math.nan for t in range(t_len)]
    spread_std = [
        math.sqrt(flt.innovation_cov[t][0][0]) if t >= burn_in else math.nan for t in range(t_len)
    ]
    zscore = [
        a / b if t >= burn_in else math.nan
        for t, (a, b) in enumerate(zip(spread, spread_std, strict=True))
    ]
    sm_means = smo.smoothed_mean
    sm_spread, sm_z = [], []
    for t in range(t_len):
        fitted = sum(a * b for a, b in zip(h[t][0], sm_means[t], strict=True))
        e = ys[t] - fitted
        var = r_var - sum(
            h[t][0][i] * smo.smoothed_cov[t][i][j] * h[t][0][j]
            for i in range(n_state)
            for j in range(n_state)
        )
        sm_spread.append(e)
        sm_z.append(e / math.sqrt(var) if t >= burn_in and var > 0.0 else math.nan)
    return DynamicHedgeResult(
        predicted_beta=pick(flt.predicted_mean, 0),
        predicted_alpha=pick(flt.predicted_mean, 1),
        filtered_beta=pick(flt.filtered_mean, 0),
        filtered_alpha=pick(flt.filtered_mean, 1),
        spread=spread,
        spread_std=spread_std,
        zscore=zscore,
        smoothed_beta=pick(sm_means, 0),
        smoothed_alpha=pick(sm_means, 1),
        smoothed_spread=sm_spread,
        smoothed_zscore=sm_z,
        state_var=[model.state_cov[i][i] for i in range(n_state)],
        obs_var=r_var,
        loglik=flt.loglik,
        em_iterations=em_used,
    )
