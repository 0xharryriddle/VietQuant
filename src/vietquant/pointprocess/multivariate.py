"""Multivariate exponential-kernel Hawkes processes (order-flow side/sign dynamics).

Model.  For ``d`` event types the intensity of type ``i`` is
``lambda_i(t) = mu_i + sum_j sum_{t_k^j < t} alpha_ij exp(-beta_ij (t - t_k^j))``: events of type
``j`` raise the intensity of type ``i`` by ``alpha_ij`` and the effect decays at ``beta_ij``.
The branching matrix is ``Phi_ij = alpha_ij / beta_ij`` (mean number of type-``i`` children of
one type-``j`` event).  The process is stationary iff the spectral radius ``rho(Phi) < 1`` and
then the mean intensity is ``(I - Phi)^{-1} mu`` (Hawkes 1971).  A natural use is the two-type
process of buy / sell market orders (or bid / ask quote updates): the diagonal of ``Phi`` is
self-excitation (order splitting, herding), the off-diagonal is cross-excitation (reversal or
liquidity-taking cascades); see Bacry, Mastromatteo and Muzy (2015).

Computation.  The log-likelihood factorises over types; with exponential states it is exact and
O(n d) when ``beta`` depends only on the source type (scalar or per-column) and O(n d^2) for a
full per-pair ``beta`` matrix; the analytic gradient is O(n d^2).  Estimation is either the
branching-structure EM (Veen and Schoenberg 2008; Lewis and Mohler 2011; Zhou, Zha and Song 2013)
or BFGS on ``log`` parameters with the analytic gradient, with ``beta`` per pair, per source, one
shared value, or fixed.  Standard errors invert the finite-difference observed information.

Simulation is Ogata (1981) thinning (exact: all intensities decay between events), started from
an empty history; ``burn_in`` approximates stationarity.  Times are in the user's unit.  Nothing
here looks ahead except estimation, which uses the whole sample.

References:
    Hawkes (1971), Biometrika 58, 83-90, doi:10.1093/biomet/58.1.83.
    Ogata (1981), IEEE Trans. Inf. Theory 27, 23-31, doi:10.1109/TIT.1981.1056305.
    Veen and Schoenberg (2008), JASA 103, 614-624, doi:10.1198/016214508000000148.
    Zhou, Zha and Song (2013), AISTATS (PMLR 31, 641-649), Learning social infectivity in sparse
    low-rank networks using multi-dimensional Hawkes processes (EM for the exponential kernel).
    Bacry, Mastromatteo and Muzy (2015), Market Microstructure and Liquidity 1, 1550005,
    doi:10.1142/S2382626615500057.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.numerics import solve
from vietquant.pointprocess.hawkes import (
    MinimizeResult,
    bfgs_minimize,
    observed_cov,
)

Matrix = tuple[tuple[float, ...], ...]
_MAX_EVENTS = 5_000_000


def _matrix(m: Sequence[Sequence[float]], d: int, name: str) -> Matrix:
    rows = tuple(tuple(float(v) for v in r) for r in m)
    if len(rows) != d or any(len(r) != d for r in rows):
        raise ValueError(f"{name} must be a {d}x{d} matrix")
    return rows


def _beta_matrix(beta: float | Sequence[float] | Sequence[Sequence[float]], d: int) -> Matrix:
    """Scalar -> all pairs; length-d vector -> ``beta_ij = beta_j``; ``d x d`` matrix as is."""
    if isinstance(beta, int | float):
        return tuple((float(beta),) * d for _ in range(d))
    items = list(beta)
    if items and isinstance(items[0], int | float):
        if len(items) != d:
            raise ValueError("a beta vector must have one entry per source type")
        return tuple(tuple(float(b) for b in items) for _ in range(d))
    return _matrix(items, d, "beta")  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True, init=False)
class MultiHawkes:
    """``d``-type exponential Hawkes process.

    ``mu[i] > 0`` baseline of type ``i``; ``alpha[i][j] >= 0`` jump of intensity ``i`` per event
    of type ``j``; ``beta`` is a positive scalar (shared), a length-``d`` vector (decay by source
    type ``j``) or a ``d x d`` matrix (per pair); it is stored as a matrix.
    """

    mu: tuple[float, ...]
    alpha: Matrix
    beta: Matrix

    def __init__(
        self,
        mu: Sequence[float],
        alpha: Sequence[Sequence[float]],
        beta: float | Sequence[float] | Sequence[Sequence[float]],
    ) -> None:
        d = len(mu)
        if d < 1:
            raise ValueError("mu must be non-empty")
        object.__setattr__(self, "mu", tuple(float(v) for v in mu))
        object.__setattr__(self, "alpha", _matrix(alpha, d, "alpha"))
        object.__setattr__(self, "beta", _beta_matrix(beta, d))
        if any(not (math.isfinite(v) and v > 0.0) for v in self.mu):
            raise ValueError("mu must be positive and finite")
        if any(not (math.isfinite(v) and v >= 0.0) for r in self.alpha for v in r):
            raise ValueError("alpha must be non-negative and finite")
        if any(not (math.isfinite(v) and v > 0.0) for r in self.beta for v in r):
            raise ValueError("beta must be positive and finite")

    @property
    def dim(self) -> int:
        return len(self.mu)

    @property
    def branching_matrix(self) -> Matrix:
        """``Phi_ij = alpha_ij / beta_ij``."""
        return tuple(
            tuple(a / b for a, b in zip(ra, rb, strict=True))
            for ra, rb in zip(self.alpha, self.beta, strict=True)
        )

    @property
    def spectral_radius(self) -> float:
        return spectral_radius(self.branching_matrix)

    @property
    def is_stationary(self) -> bool:
        return self.spectral_radius < 1.0

    @property
    def stationary_intensity(self) -> tuple[float, ...]:
        return stationary_intensity(self)

    def _per_source_beta(self) -> list[float] | None:
        d = self.dim
        cols = [self.beta[0][j] for j in range(d)]
        for i in range(d):
            for j in range(d):
                if self.beta[i][j] != cols[j]:
                    return None
        return cols


def spectral_radius(matrix: Sequence[Sequence[float]]) -> float:
    """Spectral radius of a non-negative square matrix.

    Closed form for ``d <= 2``; otherwise ``lim ||M^(2^k)||^(1/2^k)`` by repeated squaring of
    the normalised matrix (accurate to ~1e-12, valid for reducible and nilpotent matrices).
    """
    d = len(matrix)
    rows = [[float(v) for v in r] for r in matrix]
    if d == 0 or any(len(r) != d for r in rows):
        raise ValueError("matrix must be square and non-empty")
    if any(v < 0.0 or not math.isfinite(v) for r in rows for v in r):
        raise ValueError("matrix must be finite and non-negative")
    if d == 1:
        return rows[0][0]
    if d == 2:
        tr = rows[0][0] + rows[1][1]
        det = rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]
        disc = tr * tr - 4.0 * det
        if disc >= 0.0:
            return max(abs(tr + math.sqrt(disc)), abs(tr - math.sqrt(disc))) / 2.0
        return math.sqrt(max(det, 0.0))
    top = max(max(r) for r in rows)
    if top == 0.0:
        return 0.0
    u = [[v / top for v in r] for r in rows]
    c = math.log(top)
    steps = 50
    for _ in range(steps):
        sq = [[sum(u[i][k] * u[k][j] for k in range(d)) for j in range(d)] for i in range(d)]
        nrm = max(max(r) for r in sq)
        if nrm == 0.0:
            return 0.0
        u = [[v / nrm for v in r] for r in sq]
        c = 2.0 * c + math.log(nrm)
    return math.exp(c / 2.0**steps)


def stationary_intensity(model: MultiHawkes) -> tuple[float, ...]:
    """Stationary mean intensities ``(I - Phi)^{-1} mu`` (events per time unit).

    Raises ``ValueError`` unless ``rho(Phi) < 1``.
    """
    rho = model.spectral_radius
    if rho >= 1.0:
        raise ValueError(f"process is not stationary: spectral radius {rho:.6g} >= 1")
    d = model.dim
    phi = model.branching_matrix
    a = [[(1.0 if i == j else 0.0) - phi[i][j] for j in range(d)] for i in range(d)]
    return tuple(solve(a, list(model.mu)))


# ------------------------------------------------------------------------------ helpers
def _check_streams(
    times_by_dim: Sequence[Sequence[float]], horizon: float, d: int | None = None
) -> list[list[float]]:
    if not (math.isfinite(horizon) and horizon > 0.0):
        raise ValueError("horizon T must be positive and finite")
    if len(times_by_dim) < 1 or (d is not None and len(times_by_dim) != d):
        raise ValueError("need one event-time list per dimension")
    out = []
    for stream in times_by_dim:
        ts = [float(x) for x in stream]
        prev = 0.0
        for x in ts:
            if not math.isfinite(x) or x < prev:
                raise ValueError("times must be finite, non-negative and non-decreasing")
            prev = x
        if ts and ts[-1] > horizon:
            raise ValueError("horizon T must be at least the last event time")
        out.append(ts)
    return out


def merge_events(times_by_dim: Sequence[Sequence[float]]) -> list[tuple[float, int]]:
    """Merge per-type event times into one ``(time, type)`` list sorted by time, then by type.

    Tied events carry no information about each other's order: the likelihood treats events at
    the same instant as simultaneous, none exciting another (only strictly earlier events do).
    """
    merged = [(t, m) for m, ts in enumerate(times_by_dim) for t in ts]
    merged.sort()
    return merged


def split_by_mark(
    times: Sequence[float], marks: Sequence[object], labels: Sequence[object] | None = None
) -> tuple[list[object], list[list[float]]]:
    """Split one marked stream into per-type time lists, e.g. trade signs ``+1 / -1``.

    ``labels`` fixes the order (default: sorted unique marks).  Marks not in ``labels`` raise.
    """
    if len(times) != len(marks):
        raise ValueError("times and marks must have equal length")
    labs = list(labels) if labels is not None else sorted(set(marks))  # type: ignore[type-var]
    index = {lab: k for k, lab in enumerate(labs)}
    streams: list[list[float]] = [[] for _ in labs]
    for t, mk in zip(times, marks, strict=True):
        if mk not in index:
            raise ValueError(f"mark {mk!r} not in labels")
        streams[index[mk]].append(float(t))
    return labs, streams


# ------------------------------------------------------------------------- likelihood
def _loglik_fast(
    merged: list[tuple[float, int]],
    streams: list[list[float]],
    horizon: float,
    mu: Sequence[float],
    alpha: Matrix,
    beta_src: list[float],
) -> float:
    """O(n d) log-likelihood when ``beta_ij = beta_j`` (one exponential state per source type)."""
    d = len(mu)
    state = [0.0] * d  # events strictly before the current time
    pend = [0] * d  # events at the current time: tied events do not excite each other
    last = 0.0
    ll = -horizon * sum(mu)
    for t, m in merged:
        dt = t - last
        if dt > 0.0:
            for j in range(d):
                state[j] = (state[j] + pend[j]) * math.exp(-beta_src[j] * dt)
                pend[j] = 0
        am = alpha[m]
        lam = mu[m]
        for j in range(d):
            lam += am[j] * state[j]
        if lam <= 0.0:
            return -math.inf
        ll += math.log(lam)
        pend[m] += 1
        last = t
    for j in range(d):
        g = sum(1.0 - math.exp(-beta_src[j] * (horizon - t)) for t in streams[j])
        ll -= g / beta_src[j] * sum(alpha[i][j] for i in range(d))
    return ll


def _loglik_general(
    merged: list[tuple[float, int]],
    streams: list[list[float]],
    horizon: float,
    mu: Sequence[float],
    alpha: Matrix,
    beta: Matrix,
    want_grad: bool,
) -> tuple[float, list[float], list[list[float]], list[list[float]]]:
    """Log-likelihood and gradients ``(ll, d/dmu, d/dalpha, d/dbeta)`` for per-pair ``beta``."""
    d = len(mu)
    exp = math.exp
    r = [[0.0] * d for _ in range(d)]
    dr = [[0.0] * d for _ in range(d)]
    g_mu = [-horizon] * d
    g_a = [[0.0] * d for _ in range(d)]
    g_b = [[0.0] * d for _ in range(d)]
    ll = -horizon * sum(mu)
    pend = [0] * d  # events at the current time: tied events do not excite each other
    last = 0.0
    for t, m in merged:
        dt = t - last
        if dt > 0.0:
            for i in range(d):
                ri, dri, bi = r[i], dr[i], beta[i]
                for j in range(d):
                    e = exp(-bi[j] * dt)
                    full = ri[j] + pend[j]
                    if want_grad:
                        dri[j] = e * (dri[j] - dt * full)
                    ri[j] = e * full
            pend = [0] * d
        lam = mu[m]
        am = alpha[m]
        rm = r[m]
        for j in range(d):
            lam += am[j] * rm[j]
        if lam <= 0.0:
            return -math.inf, g_mu, g_a, g_b
        ll += math.log(lam)
        if want_grad:
            inv_lam = 1.0 / lam
            g_mu[m] += inv_lam
            for j in range(d):
                g_a[m][j] += rm[j] * inv_lam
                g_b[m][j] += am[j] * dr[m][j] * inv_lam
        pend[m] += 1
        last = t
    for j in range(d):
        for i in range(d):
            a, b = alpha[i][j], beta[i][j]
            gs = 0.0
            hs = 0.0
            for t in streams[j]:
                tau = horizon - t
                e = exp(-b * tau)
                gs += 1.0 - e
                hs += tau * e
            ll -= a / b * gs
            if want_grad:
                g_a[i][j] -= gs / b
                g_b[i][j] += a / (b * b) * gs - a / b * hs
    return ll, g_mu, g_a, g_b


def loglikelihood(
    model: MultiHawkes, times_by_dim: Sequence[Sequence[float]], horizon: float
) -> float:
    """Exact log-likelihood of per-type event times on ``[0, horizon]`` (empty prior history).

    O(n d) when ``beta`` depends only on the source type, else O(n d^2).
    """
    streams = _check_streams(times_by_dim, horizon, model.dim)
    merged = merge_events(streams)
    src = model._per_source_beta()
    if src is not None:
        return _loglik_fast(merged, streams, horizon, model.mu, model.alpha, src)
    return _loglik_general(merged, streams, horizon, model.mu, model.alpha, model.beta, False)[0]


def loglikelihood_gradient(
    model: MultiHawkes, times_by_dim: Sequence[Sequence[float]], horizon: float
) -> tuple[float, list[float], list[list[float]], list[list[float]]]:
    """``(ll, d/dmu, d/dalpha[i][j], d/dbeta[i][j])``, analytic, every ``beta_ij`` free."""
    streams = _check_streams(times_by_dim, horizon, model.dim)
    merged = merge_events(streams)
    return _loglik_general(merged, streams, horizon, model.mu, model.alpha, model.beta, True)


# --------------------------------------------------------------------------- simulation
def simulate(
    model: MultiHawkes,
    horizon: float,
    *,
    seed: int = 0,
    burn_in: float = 0.0,
    max_events: int = _MAX_EVENTS,
) -> list[list[float]]:
    """Ogata thinning simulation; returns one sorted time list per type on ``[0, horizon]``.

    Deterministic given ``seed``.  ``burn_in`` simulates ``[-burn_in, horizon]`` and drops the
    first part.  Raises ``RuntimeError`` beyond ``max_events`` events (explosive process).
    """
    if not (math.isfinite(horizon) and horizon > 0.0):
        raise ValueError("horizon must be positive and finite")
    if not (math.isfinite(burn_in) and burn_in >= 0.0):
        raise ValueError("burn_in must be non-negative and finite")
    d = model.dim
    rng = random.Random(seed)
    end = burn_in + horizon
    s = [[0.0] * d for _ in range(d)]  # s[i][j] = sum alpha_ij e^{-beta_ij (t - t_k^j)}
    out: list[list[float]] = [[] for _ in range(d)]
    t = 0.0
    count = 0
    mu, alpha, beta = model.mu, model.alpha, model.beta
    while True:
        lam_bar = sum(mu) + sum(sum(r) for r in s)
        t_new = t - math.log(1.0 - rng.random()) / lam_bar
        if t_new > end:
            break
        dt = t_new - t
        lam_i = []
        for i in range(d):
            row = s[i]
            for j in range(d):
                row[j] *= math.exp(-beta[i][j] * dt)
            lam_i.append(mu[i] + sum(row))
        t = t_new
        u = rng.random() * lam_bar
        total = sum(lam_i)
        if u > total:
            continue
        acc = 0.0
        m = d - 1
        for i in range(d):
            acc += lam_i[i]
            if u <= acc:
                m = i
                break
        count += 1
        if count > max_events:
            raise RuntimeError("simulation exceeded max_events (explosive process?)")
        if t >= burn_in:
            out[m].append(t - burn_in)
        for i in range(d):
            s[i][m] += alpha[i][m]
    return out


# ------------------------------------------------------------------------------ fitting
@dataclass(frozen=True, slots=True)
class MultiHawkesFit:
    """Fitted multivariate Hawkes model.

    ``se_mu`` / ``se_alpha`` / ``se_beta`` are observed-information standard errors (``nan`` if
    the information matrix is singular, e.g. an ``alpha_ij`` at zero); ``se_beta`` lists the
    free decay parameters (one for ``"shared"``, ``d`` for ``"source"``, ``d^2`` for ``"pair"``,
    none when ``beta`` was fixed).
    """

    model: MultiHawkes
    loglik: float
    se_mu: tuple[float, ...]
    se_alpha: Matrix
    se_beta: tuple[float, ...]
    n_events: tuple[int, ...]
    horizon: float
    iterations: int
    converged: bool
    method: str
    beta_mode: str
    message: str = ""

    @property
    def branching_matrix(self) -> Matrix:
        return self.model.branching_matrix

    @property
    def spectral_radius(self) -> float:
        return self.model.spectral_radius

    @property
    def stationary_intensity(self) -> tuple[float, ...]:
        return self.model.stationary_intensity


_MODES = ("shared", "source", "pair")


def _n_free_beta(mode: str, d: int) -> int:
    return {"shared": 1, "source": d, "pair": d * d}[mode]


def _beta_from_free(free: Sequence[float], mode: str, d: int) -> Matrix:
    if mode == "shared":
        return tuple((free[0],) * d for _ in range(d))
    if mode == "source":
        return tuple(tuple(free[j] for j in range(d)) for _ in range(d))
    return tuple(tuple(free[i * d + j] for j in range(d)) for i in range(d))


def _free_from_beta_grad(gb: list[list[float]], mode: str, d: int) -> list[float]:
    if mode == "shared":
        return [sum(sum(r) for r in gb)]
    if mode == "source":
        return [sum(gb[i][j] for i in range(d)) for j in range(d)]
    return [gb[i][j] for i in range(d) for j in range(d)]


def _flat(m: Sequence[Sequence[float]]) -> list[float]:
    return [v for r in m for v in r]


def _unflat(v: Sequence[float], d: int) -> list[list[float]]:
    return [list(v[i * d : (i + 1) * d]) for i in range(d)]


def _theta_gradient(
    merged: list[tuple[float, int]],
    streams: list[list[float]],
    horizon: float,
    theta: Sequence[float],
    d: int,
    mode: str | None,
    fixed_beta: Matrix | None,
) -> tuple[float, list[float]]:
    """Log-likelihood and gradient wrt natural ``theta = [mu, alpha_flat, beta_free]``."""
    mu = list(theta[:d])
    alpha = tuple(tuple(r) for r in _unflat(theta[d : d + d * d], d))
    if fixed_beta is not None:
        beta = fixed_beta
    else:
        assert mode is not None
        beta = _beta_from_free(theta[d + d * d :], mode, d)
    ll, gm, ga, gb = _loglik_general(merged, streams, horizon, mu, alpha, beta, True)
    grad = [*gm, *_flat(ga)]
    if fixed_beta is None:
        assert mode is not None
        grad += _free_from_beta_grad(gb, mode, d)
    return ll, grad


def _make_fit(
    streams: list[list[float]],
    horizon: float,
    mu: Sequence[float],
    alpha: Matrix,
    beta: Matrix,
    mode: str | None,
    fixed: bool,
    iterations: int,
    converged: bool,
    method: str,
    message: str = "",
) -> MultiHawkesFit:
    d = len(mu)
    merged = merge_events(streams)
    model = MultiHawkes(mu, alpha, beta)
    ll = _loglik_general(merged, streams, horizon, mu, alpha, beta, False)[0]
    use_mode = None if fixed else mode
    if fixed:
        theta = [*mu, *_flat(alpha)]
    else:
        assert mode is not None
        free = _free_beta_values(beta, mode, d)
        theta = [*mu, *_flat(alpha), *free]
    fixed_beta = beta if fixed else None
    cov = observed_cov(
        lambda th: _theta_gradient(merged, streams, horizon, th, d, use_mode, fixed_beta)[1],
        theta,
    )
    if cov is None:
        se = [math.nan] * len(theta)
    else:
        se = [math.sqrt(cov[i][i]) for i in range(len(theta))]
    return MultiHawkesFit(
        model,
        ll,
        tuple(se[:d]),
        tuple(tuple(r) for r in _unflat(se[d : d + d * d], d)),
        tuple(se[d + d * d :]),
        tuple(len(s) for s in streams),
        horizon,
        iterations,
        converged,
        method,
        "fixed" if fixed else (mode or ""),
        message,
    )


def _free_beta_values(beta: Matrix, mode: str, d: int) -> list[float]:
    if mode == "shared":
        return [beta[0][0]]
    if mode == "source":
        return [beta[0][j] for j in range(d)]
    return _flat(beta)


def _check_mode(
    beta: float | Sequence[float] | Sequence[Sequence[float]] | None, beta_mode: str
) -> None:
    if beta is None and beta_mode not in _MODES:
        raise ValueError(f"beta_mode must be one of {_MODES}")


def _default_start(
    streams: list[list[float]], horizon: float
) -> tuple[list[float], list[list[float]], float]:
    d = len(streams)
    counts = [len(s) for s in streams]
    if min(counts) < 2:
        raise ValueError("every type needs at least 2 events")
    merged = merge_events(streams)
    gaps = sorted(b[0] - a[0] for a, b in zip(merged[:-1], merged[1:], strict=True))
    med = max(gaps[len(gaps) // 2], 1e-9 * horizon)
    beta0 = 1.0 / max(med, 0.05 * horizon / len(merged))
    mu0 = [0.5 * c / horizon for c in counts]
    alpha0 = [[0.5 * beta0 / d] * d for _ in range(d)]
    return mu0, alpha0, beta0


def fit_multivariate_em(
    times_by_dim: Sequence[Sequence[float]],
    horizon: float,
    *,
    beta_mode: str = "shared",
    beta: float | Sequence[float] | Sequence[Sequence[float]] | None = None,
    start: MultiHawkes | None = None,
    tol: float = 1e-9,
    max_iter: int = 1000,
    require_stationary: bool = True,
) -> MultiHawkesFit:
    """Branching-structure EM for ``(mu, alpha[, beta])`` (Veen-Schoenberg; Zhou-Zha-Song).

    E-step: event ``k`` of type ``i`` is an immigrant with probability ``mu_i / lambda_i(t_k)`` or
    a child of an earlier type-``j`` event with probability proportional to its kernel term,
    summed by exponential-state recursions in O(d^2) per event.  M-step: ``mu_i`` = immigrants
    over ``T``; ``beta`` = children over child lags (pooled according to ``beta_mode``:
    ``"shared"``, ``"source"`` or ``"pair"``) unless ``beta`` is given (fixed); ``alpha_ij`` from
    the edge-corrected kernel mass.  The ``beta`` update ignores right-censoring of the last
    events (``O(1/(beta T))`` bias).  Stops when the relative log-likelihood gain is below ``tol``.
    Pairs with no estimated excitation are left at ``alpha = 0``.  If the fixed point has
    ``rho(Phi) >= 1`` a ``ValueError`` is raised, or with ``require_stationary=False`` the fit is
    returned with ``converged=False`` and an explanatory ``message``.
    """
    _check_mode(beta, beta_mode)
    streams = _check_streams(times_by_dim, horizon)
    d = len(streams)
    if beta is not None:
        fixed = _beta_matrix(beta, d)
        if any(v <= 0.0 for r in fixed for v in r):
            raise ValueError("beta must be positive")
    else:
        fixed = None
    merged = merge_events(streams)
    if start is not None:
        if start.dim != d:
            raise ValueError("start has the wrong dimension")
        mu, alpha, bmat = (
            list(start.mu),
            [list(r) for r in start.alpha],
            [list(r) for r in start.beta],
        )
    else:
        mu, alpha, b0 = _default_start(streams, horizon)
        bmat = [[b0] * d for _ in range(d)]
    if fixed is not None:
        bmat = [list(r) for r in fixed]
    prev = -math.inf
    converged = False
    it = 0
    exp = math.exp
    for it in range(1, max_iter + 1):
        r = [[0.0] * d for _ in range(d)]
        dd = [[0.0] * d for _ in range(d)]
        p_bg = [0.0] * d
        p_ch = [[0.0] * d for _ in range(d)]
        d_sum = [[0.0] * d for _ in range(d)]
        ll = -horizon * sum(mu)
        pend = [0] * d
        last = 0.0
        for t, m in merged:
            dt = t - last
            if dt > 0.0:
                for i in range(d):
                    ri, di, bi = r[i], dd[i], bmat[i]
                    for j in range(d):
                        e = exp(-bi[j] * dt)
                        full = ri[j] + pend[j]
                        di[j] = e * (di[j] + dt * full)
                        ri[j] = e * full
                pend = [0] * d
            lam = mu[m]
            for j in range(d):
                lam += alpha[m][j] * r[m][j]
            ll += math.log(lam)
            inv_lam = 1.0 / lam
            p_bg[m] += mu[m] * inv_lam
            for j in range(d):
                p_ch[m][j] += alpha[m][j] * r[m][j] * inv_lam
                d_sum[m][j] += alpha[m][j] * dd[m][j] * inv_lam
            pend[m] += 1
            last = t
        for j in range(d):
            for i in range(d):
                ll -= (
                    alpha[i][j]
                    / bmat[i][j]
                    * sum(1.0 - exp(-bmat[i][j] * (horizon - t)) for t in streams[j])
                )
        if abs(ll - prev) <= tol * (1.0 + abs(ll)) and it > 1:
            converged = True
            break
        prev = ll
        mu = [p / horizon for p in p_bg]
        if any(v <= 0.0 for v in mu):
            raise ValueError("EM degenerated: a type has no immigrants")
        if fixed is None:
            if beta_mode == "pair":
                for i in range(d):
                    for j in range(d):
                        if p_ch[i][j] > 1e-300 and d_sum[i][j] > 0.0:
                            bmat[i][j] = p_ch[i][j] / d_sum[i][j]
            elif beta_mode == "source":
                for j in range(d):
                    pc = sum(p_ch[i][j] for i in range(d))
                    ds = sum(d_sum[i][j] for i in range(d))
                    if pc > 1e-300 and ds > 0.0:
                        for i in range(d):
                            bmat[i][j] = pc / ds
            else:
                pc = sum(sum(row) for row in p_ch)
                ds = sum(sum(row) for row in d_sum)
                if pc <= 0.0 or ds <= 0.0:
                    raise ValueError("EM degenerated: no excitation detected in the sample")
                bmat = [[pc / ds] * d for _ in range(d)]
        for i in range(d):
            for j in range(d):
                g = sum(1.0 - exp(-bmat[i][j] * (horizon - t)) for t in streams[j])
                alpha[i][j] = p_ch[i][j] * bmat[i][j] / g if g > 0.0 else 0.0
    model = MultiHawkes(mu, alpha, bmat)
    message = ""
    if model.spectral_radius >= 1.0:
        text = (
            f"EM converged to a non-stationary model (spectral radius {model.spectral_radius:.4g})"
        )
        if require_stationary:
            raise ValueError(text)
        converged, message = False, text
    mode = beta_mode if fixed is None else None
    return _make_fit(
        streams, horizon, model.mu, model.alpha, model.beta, mode, fixed is not None,
        it, converged, "em", message,
    )  # fmt: skip


def fit_multivariate_mle(
    times_by_dim: Sequence[Sequence[float]],
    horizon: float,
    *,
    beta_mode: str = "shared",
    beta: float | Sequence[float] | Sequence[Sequence[float]] | None = None,
    start: MultiHawkes | None = None,
    gtol: float = 1e-6,
    max_iter: int = 300,
) -> MultiHawkesFit:
    """Maximum likelihood by BFGS on ``log mu, log alpha, log beta`` with the analytic gradient.

    ``beta_mode`` ties the decay rates (``"shared"``, ``"source"``, ``"pair"``) or ``beta`` fixes
    them.  Without ``start`` the optimiser is warm-started from 30 EM iterations.  ``alpha_ij``
    is kept strictly positive by the log transform, so a truly absent edge converges to a tiny
    value with a large standard error.  Stationarity is enforced: parameters with spectral
    radius ``rho(Phi) >= 1`` are treated as infeasible (the line search backs off), so the fit
    always has ``rho < 1``; a ``start`` with ``rho >= 1`` raises ``ValueError``.  If the
    optimiser stops without converging, ``converged`` is False and ``message`` says so.  Not a
    forecast: uses the whole sample.
    """
    _check_mode(beta, beta_mode)
    streams = _check_streams(times_by_dim, horizon)
    d = len(streams)
    merged = merge_events(streams)
    fixed = _beta_matrix(beta, d) if beta is not None else None
    if start is None:
        try:
            warm = fit_multivariate_em(
                streams, horizon, beta_mode=beta_mode, beta=beta, max_iter=30, tol=0.0
            ).model
        except ValueError:
            warm = None
        if warm is None:
            mu0, a0, b0 = _default_start(streams, horizon)
            warm = MultiHawkes(mu0, a0, fixed if fixed is not None else b0)
        start = warm
    if start.dim != d:
        raise ValueError("start has the wrong dimension")
    if not start.is_stationary:
        raise ValueError(f"start is not stationary: spectral radius {start.spectral_radius:.4g}")
    alpha0 = [[max(v, 1e-6 * start.mu[0]) for v in r] for r in start.alpha]
    free0 = [] if fixed is not None else _free_beta_values(start.beta, beta_mode, d)
    use_mode = None if fixed is not None else beta_mode
    z0 = [math.log(v) for v in [*start.mu, *_flat(alpha0), *free0]]

    def fg(z: list[float]) -> tuple[float, list[float]]:
        theta = [math.exp(min(max(v, -40.0), 40.0)) for v in z]
        beta_now = fixed if fixed is not None else _beta_from_free(theta[d + d * d :], beta_mode, d)
        phi_now = [[theta[d + i * d + j] / beta_now[i][j] for j in range(d)] for i in range(d)]
        if spectral_radius(phi_now) >= 1.0:
            return math.inf, [0.0] * len(z)
        ll, g = _theta_gradient(merged, streams, horizon, theta, d, use_mode, fixed)
        if not math.isfinite(ll):
            return math.inf, [0.0] * len(z)
        return -ll, [-gi * ti for gi, ti in zip(g, theta, strict=True)]

    res: MinimizeResult = bfgs_minimize(fg, z0, gtol=gtol, max_iter=max_iter)
    theta = [math.exp(v) for v in res.x]
    mu = theta[:d]
    alpha = tuple(tuple(r) for r in _unflat(theta[d : d + d * d], d))
    bmat = fixed if fixed is not None else _beta_from_free(theta[d + d * d :], beta_mode, d)
    return _make_fit(
        streams, horizon, mu, alpha, bmat, use_mode, fixed is not None,
        res.iterations, res.converged, "mle",
        "" if res.converged else "optimiser did not converge (possibly at the rho = 1 barrier)",
    )  # fmt: skip


# ----------------------------------------------------------------- trade-sign use case
@dataclass(frozen=True, slots=True)
class TradeSignSummary:
    """Reading of a two-type (buy, sell) Hawkes fit.

    ``self_branching`` is the mean of ``Phi_00, Phi_11`` (same-side persistence, order splitting
    or herding); ``cross_branching`` the mean of ``Phi_01, Phi_10`` (opposite-side response, e.g.
    market-maker inventory unwinding); ``spectral_radius`` the criticality of the whole flow.
    """

    labels: tuple[object, object]
    self_branching: float
    cross_branching: float
    spectral_radius: float
    stationary_rate: tuple[float, float]
    imbalance: float


def fit_trade_sign_hawkes(
    times: Sequence[float],
    signs: Sequence[int],
    horizon: float,
    *,
    method: str = "mle",
    beta_mode: str = "shared",
) -> tuple[MultiHawkesFit, TradeSignSummary]:
    """Fit a 2-type Hawkes process to buy (``+1``) / sell (``-1``) trade times.

    ``times`` in ``[0, horizon]``, ``signs`` in ``{+1, -1}``; type 0 is buys, type 1 sells.  Use
    ``method="em"`` or ``"mle"``.  Returns the fit and a :class:`TradeSignSummary`.  Equal
    timestamps are simultaneous: tied events (same or opposite side) do not excite each other, so
    their order is irrelevant (the likelihood only uses events strictly before each time).  A
    non-stationary EM fit (``rho(Phi) >= 1``, ``fit.converged`` False, explained in
    ``fit.message``) is reported with infinite stationary rates and NaN imbalance instead of
    raising.
    """
    if any(s not in (-1, 1) for s in signs):
        raise ValueError("signs must be +1 or -1")
    labels, streams = split_by_mark(times, list(signs), (1, -1))
    if method not in ("mle", "em"):
        raise ValueError("method must be 'mle' or 'em'")
    if method == "em":
        fit = fit_multivariate_em(streams, horizon, beta_mode=beta_mode, require_stationary=False)
    else:
        fit = fit_multivariate_mle(streams, horizon, beta_mode=beta_mode)
    phi = fit.branching_matrix
    if fit.spectral_radius < 1.0:
        rate = fit.stationary_intensity
        imbalance = (rate[0] - rate[1]) / (rate[0] + rate[1])
    else:
        rate = (math.inf, math.inf)
        imbalance = math.nan
    summary = TradeSignSummary(
        (labels[0], labels[1]),
        (phi[0][0] + phi[1][1]) / 2.0,
        (phi[0][1] + phi[1][0]) / 2.0,
        fit.spectral_radius,
        (rate[0], rate[1]),
        imbalance,
    )
    return fit, summary


def rescaled_waiting_times(
    model: MultiHawkes, times_by_dim: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Per-type time-rescaled waiting times ``Lambda_i(t_k) - Lambda_i(t_{k-1})`` (Exp(1) if true).

    ``Lambda_i(t) = mu_i t + sum_j Phi_ij (N_j(t-) - R_ij(t))`` is read off the exponential
    states at each type-``i`` event; ``t_0 = 0``.  O(n d^2).
    """
    d = model.dim
    streams = _check_streams(
        times_by_dim, max([0.0, *(s[-1] for s in times_by_dim if s)]) or 1.0, d
    )
    merged = merge_events(streams)
    phi = model.branching_matrix
    r = [[0.0] * d for _ in range(d)]
    counts = [0] * d
    prev_lambda = [0.0] * d
    out: list[list[float]] = [[] for _ in range(d)]
    last = 0.0
    for t, m in merged:
        dt = t - last
        if dt > 0.0:
            for i in range(d):
                for j in range(d):
                    r[i][j] *= math.exp(-model.beta[i][j] * dt)
        lam_int = model.mu[m] * t + sum(phi[m][j] * (counts[j] - r[m][j]) for j in range(d))
        out[m].append(lam_int - prev_lambda[m])
        prev_lambda[m] = lam_int
        counts[m] += 1
        for i in range(d):
            r[i][m] += 1.0
        last = t
    return out
