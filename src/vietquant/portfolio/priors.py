"""Priors: entropy pooling, Black-Litterman with Idzorek confidences, opinion pooling.

Pure Python.  :func:`entropy_pooling` (Meucci 2008) turns scenario probabilities and views into
the closest (minimum Kullback-Leibler) posterior probabilities that satisfy the views exactly;
:func:`black_litterman_idzorek` wraps :func:`~vietquant.portfolio.optimize.black_litterman` with
view uncertainties derived from confidence levels; :func:`opinion_pooling` mixes several
probability vectors over the same scenarios.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vietquant.numerics.linalg import LinAlgError, check_covariance, matvec, solve
from vietquant.portfolio.optimize import BlackLittermanResult, black_litterman

Matrix = list[list[float]]

__all__ = [
    "EntropyPoolingResult",
    "black_litterman_idzorek",
    "entropy_pooling",
    "opinion_pooling",
]

_OPS = ("==", "<=", ">=")


@dataclass(frozen=True, slots=True)
class EntropyPoolingResult:
    """Posterior of :func:`entropy_pooling`.

    ``probabilities`` sum to 1; ``kl`` is ``Σ q ln(q/p)`` against the prior;
    ``effective_scenarios`` is ``exp(-Σ q ln q)``; ``mean`` / ``cov`` are the posterior moments of
    the scenarios; ``residual`` is the largest violation of a view (equality error, inequality
    excess); ``multipliers`` are the dual variables of the views (0 for inactive inequalities).
    """

    probabilities: tuple[float, ...]
    kl: float
    effective_scenarios: float
    mean: tuple[float, ...]
    cov: Matrix
    residual: float
    multipliers: tuple[float, ...]
    iterations: int


def _view(value: object, label: str) -> tuple[str, float]:
    if isinstance(value, int | float) and not isinstance(value, bool):
        op, number = "==", float(value)
    elif isinstance(value, tuple | list) and len(value) == 2 and value[0] in _OPS:
        op, number = str(value[0]), float(value[1])
    else:
        raise ValueError(f"{label}: give a number or an (op, number) pair with op in {_OPS}")
    if not math.isfinite(number):
        raise ValueError(f"{label}: view value must be finite")
    return op, number


def _asset(key: object, names: Sequence[str] | None, n: int) -> int:
    if isinstance(key, str):
        if names is None or key not in names:
            raise ValueError(f"unknown asset {key!r}; pass names= with the scenario columns")
        return list(names).index(key)
    if isinstance(key, bool) or not isinstance(key, int) or not 0 <= key < n:
        raise ValueError(f"asset index {key!r} out of range")
    return key


def entropy_pooling(
    scenarios: Sequence[Sequence[float]],
    *,
    prior: Sequence[float] | None = None,
    names: Sequence[str] | None = None,
    mean_views: Mapping[object, object] | None = None,
    vol_views: Mapping[object, object] | None = None,
    corr_views: Mapping[tuple[object, object], object] | None = None,
    custom: Sequence[tuple[Sequence[float], str, float]] = (),
    tol: float = 1e-10,
    max_iter: int = 200,
) -> EntropyPoolingResult:
    """Entropy pooling: ``min KL(q ‖ p)`` over probabilities ``q`` satisfying the views.

    ``scenarios`` is ``S x N`` (e.g. historical or simulated returns), ``prior`` the scenario
    probabilities (uniform by default).  Every view is linear in ``q`` and held *exactly*:

    * ``mean_views {asset: m}``: ``E[x_i] = m``;
    * ``vol_views {asset: σ}``: ``E[(x_i - c_i)²] = σ²`` where the centre ``c_i`` is the mean
      view of
      the asset if given, else its prior mean (so the posterior standard deviation equals ``σ``
      when the mean is pinned, i.e. with a mean view; otherwise it is the root mean square about
      the prior mean);
    * ``corr_views {(i, j): ρ}``: ``E[(x_i - c_i)(x_j - c_j)] = ρ σ_i σ_j`` with ``σ`` the vol view
      or the prior standard deviation;
    * ``custom [(vector, op, value)]``: ``Σ_s q_s vector_s  op  value`` for any scenario-wise
      statistic (probability of a drawdown scenario, tail mass, ...).

    A view value may be a number (equality) or ``("<=", v)`` / ``(">=", v)`` (inequality).  Assets
    are column indices or names from ``names``.  Without views the posterior equals the prior.
    Solved on the dual ``ln Σ p e^{θ·a} - θ·b`` by projected Newton (inequality multipliers
    sign-constrained); infeasible views (outside the scenarios' hull) raise ``ValueError``.
    """
    x = [[float(v) for v in r] for r in scenarios]
    s = len(x)
    if s < 2 or not x[0] or any(len(r) != len(x[0]) for r in x):
        raise ValueError("scenarios must be a rectangular S x N matrix with S >= 2")
    n = len(x[0])
    if not all(math.isfinite(v) for r in x for v in r):
        raise ValueError("scenarios must be finite")
    if names is not None and len(names) != n:
        raise ValueError("names must have one entry per scenario column")
    p = [1.0 / s] * s if prior is None else [float(v) for v in prior]
    if len(p) != s or any(not (math.isfinite(v) and v >= 0) for v in p) or sum(p) <= 0:
        raise ValueError("prior must be nonnegative probabilities, one per scenario")
    total = sum(p)
    p = [v / total for v in p]
    cols = [[r[i] for r in x] for i in range(n)]
    prior_mean = [sum(pk * v for pk, v in zip(p, c, strict=True)) for c in cols]
    prior_std = [
        math.sqrt(sum(pk * (v - m) ** 2 for pk, v in zip(p, c, strict=True)))
        for c, m in zip(cols, prior_mean, strict=True)
    ]

    rows: list[tuple[list[float], str, float]] = []
    means = {_asset(k, names, n): _view(v, "mean_views") for k, v in (mean_views or {}).items()}
    centre = {i: (means[i][1] if i in means else prior_mean[i]) for i in range(n)}
    sigma = dict.fromkeys(range(n), 0.0)
    for i in range(n):
        sigma[i] = prior_std[i]
    vols = {_asset(k, names, n): _view(v, "vol_views") for k, v in (vol_views or {}).items()}
    for i, (op, v) in vols.items():
        if v <= 0:
            raise ValueError("vol_views must be positive")
        if op == "==":
            sigma[i] = v
    for i, (op, m) in means.items():
        rows.append((cols[i], op, m))
    for i, (op, v) in vols.items():
        rows.append(([(u - centre[i]) ** 2 for u in cols[i]], op, v * v))
    for (a, b), raw in (corr_views or {}).items():
        i, j = _asset(a, names, n), _asset(b, names, n)
        if i == j:
            raise ValueError("corr_views needs two different assets")
        op, rho = _view(raw, "corr_views")
        if not -1.0 <= rho <= 1.0:
            raise ValueError("correlation views must lie in [-1, 1]")
        prod = [(u - centre[i]) * (w - centre[j]) for u, w in zip(cols[i], cols[j], strict=True)]
        rows.append((prod, op, rho * sigma[i] * sigma[j]))
    for vec, op, value in custom:
        if op not in _OPS or len(vec) != s:
            raise ValueError("custom views are (vector of length S, op, value)")
        rows.append(([float(v) for v in vec], op, float(value)))

    q, theta, residual, iters = _solve_entropy(p, rows, tol, max_iter)
    mean = [sum(qk * v for qk, v in zip(q, c, strict=True)) for c in cols]
    cov = [[sum(qk * (cols[i][k] - mean[i]) * (cols[j][k] - mean[j]) for k, qk in enumerate(q))
            for j in range(n)] for i in range(n)]  # fmt: skip
    kl = sum(qk * math.log(qk / pk) for qk, pk in zip(q, p, strict=True) if qk > 0)
    ent = -sum(qk * math.log(qk) for qk in q if qk > 0)
    return EntropyPoolingResult(
        tuple(q), kl, math.exp(ent), tuple(mean), cov, residual, tuple(theta), iters
    )


def _posterior(p: Sequence[float], rows: Sequence[Sequence[float]], theta: Sequence[float]):
    """``q ∝ p exp(θ·a)`` and ``ln Σ p exp(θ·a)`` (stable)."""
    logits = [
        (math.log(pk) if pk > 0 else -math.inf)
        + sum(t * r[k] for t, r in zip(theta, rows, strict=True))
        for k, pk in enumerate(p)
    ]
    top = max(logits)
    expo = [math.exp(v - top) if v > -math.inf else 0.0 for v in logits]
    z = sum(expo)
    return [e / z for e in expo], top + math.log(z)


def _solve_entropy(
    p: list[float], views: list[tuple[list[float], str, float]], tol: float, max_iter: int
) -> tuple[list[float], list[float], float, int]:
    if not views:
        return list(p), [], 0.0, 0
    # ">=" becomes "<=" on the negated row; each row is scaled by its prior spread
    rows: list[list[float]] = []
    target: list[float] = []
    ineq: list[bool] = []
    for vec, op, value in views:
        sign = -1.0 if op == ">=" else 1.0
        mean = sum(pk * v for pk, v in zip(p, vec, strict=True))
        spread = math.sqrt(sum(pk * (v - mean) ** 2 for pk, v in zip(p, vec, strict=True))) or 1.0
        rows.append([sign * (v - mean) / spread for v in vec])
        target.append(sign * (value - mean) / spread)
        ineq.append(op != "==")
    m = len(rows)
    theta = [0.0] * m

    def objective(th: Sequence[float]) -> float:
        return _posterior(p, rows, th)[1] - sum(t * b for t, b in zip(th, target, strict=True))

    def moments(q: Sequence[float]) -> tuple[list[float], Matrix]:
        ea = [sum(qk * v for qk, v in zip(q, r, strict=True)) for r in rows]
        h = [[sum(qk * (rows[i][k] - ea[i]) * (rows[j][k] - ea[j]) for k, qk in enumerate(q))
              for j in range(m)] for i in range(m)]  # fmt: skip
        return ea, h

    iters = 0
    residual = math.inf
    for iters in range(1, max_iter + 1):  # noqa: B007
        q, _ = _posterior(p, rows, theta)
        ea, h = moments(q)
        grad = [a - b for a, b in zip(ea, target, strict=True)]
        residual = max(
            max(abs(g) if not ineq[k] else max(g, 0.0) for k, g in enumerate(grad)),
            max((abs(theta[k] * grad[k]) for k in range(m) if ineq[k]), default=0.0),
        )
        if residual <= tol:
            break
        free = [k for k in range(m) if not (ineq[k] and theta[k] >= 0.0 and grad[k] < 0.0)]
        if not free:
            break
        hff = [[h[a][b] + (1e-12 if a == b else 0.0) for b in free] for a in free]
        try:
            step_f = solve(hff, [-grad[k] for k in free])
        except (LinAlgError, ValueError):
            step_f = [-grad[k] for k in free]
        step = [0.0] * m
        for pos, k in enumerate(free):
            step[k] = step_f[pos]
        f0 = objective(theta)
        slope = sum(g * d for g, d in zip(grad, step, strict=True))
        t = 1.0
        while True:
            trial = [
                min(th + t * d, 0.0) if ineq[k] else th + t * d
                for k, (th, d) in enumerate(zip(theta, step, strict=True))
            ]
            if objective(trial) <= f0 + 1e-4 * t * min(slope, 0.0) + 1e-15 or t < 1e-12:
                break
            t *= 0.5
        if t < 1e-12 and all(abs(a - b) < 1e-18 for a, b in zip(trial, theta, strict=True)):
            break
        theta = trial
    if residual > max(tol * 1e3, 1e-7):
        raise ValueError(
            f"entropy pooling did not converge (residual {residual:.3g}); the views may be "
            "infeasible for the scenarios or contradict each other"
        )
    q, _ = _posterior(p, rows, theta)
    # theta is per standardised row (sign-flipped for ">=" views)
    return q, theta, residual, iters


def black_litterman_idzorek(
    cov: Sequence[Sequence[float]],
    market_weights: Sequence[float],
    views_p: Sequence[Sequence[float]],
    views_q: Sequence[float],
    confidences: Sequence[float],
    *,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
) -> BlackLittermanResult:
    """Black-Litterman with Idzorek confidences ``c_k`` in ``(0, 1]`` per view.

    The view variance is ``Ω_kk = (1 - c_k)/c_k · τ p_k Σ p_k'``.  For one view this makes the
    unconstrained weights ``(risk_aversion · Σ)⁻¹ μ_post`` with the prior covariance ``Σ``
    equal to ``w_mkt + c (w_100% - w_mkt)`` exactly: ``c`` is the fraction of the way to the
    full-confidence tilt.  With the predictive ``result.cov`` (``Σ`` plus the posterior
    uncertainty) the weights move slightly off that line.  ``c = 1`` uses a variance of ``1e-12``
    of ``τ p Σ p'`` so the posterior reproduces the view (``P μ = Q``) to about ``1e-9``.
    [Closed form as used by PyPortfolioOpt; Idzorek's own iterative calibration is not
    implemented — unverified.]  Feed ``result.mu`` with ``cov`` (or ``result.cov``) to
    ``mean_variance(..., risk_aversion=risk_aversion)``.
    """
    n = check_covariance(cov)
    p = [list(map(float, r)) for r in views_p]
    k = len(p)
    if k == 0 or len(views_q) != k or len(confidences) != k or any(len(r) != n for r in p):
        raise ValueError("views_p (k x N), views_q and confidences (length k) must agree")
    omega = []
    for row, c in zip(p, confidences, strict=True):
        if not (math.isfinite(c) and 0.0 < c <= 1.0):
            raise ValueError("confidences must lie in (0, 1]")
        spread = tau * sum(a * b for a, b in zip(row, matvec(cov, row), strict=True))
        if spread <= 0:
            raise ValueError("a view with zero variance under the prior cannot be weighted")
        omega.append(spread * (1.0 - c) / c if c < 1.0 else spread * 1e-12)
    return black_litterman(
        cov,
        market_weights,
        risk_aversion=risk_aversion,
        tau=tau,
        views_p=p,
        views_q=views_q,
        omega=omega,
    )


def opinion_pooling(
    opinions: Sequence[Sequence[float]],
    *,
    weights: Sequence[float] | None = None,
    prior: Sequence[float] | None = None,
    method: str = "linear",
) -> list[float]:
    """Pool several probability vectors over the same scenarios (e.g. several entropy-pooling
    posteriors from different analysts).

    ``weights`` (one per opinion, nonnegative, sum at most 1; equal by default and summing to 1)
    leave the remainder ``1 - Σ w`` on ``prior`` (uniform by default).  ``linear``:
    ``q = Σ w_k q_k + (1 - Σ w) p``; ``log`` (geometric): ``q ∝ Π q_k^{w_k} · p^{1 - Σ w}``.
    A single opinion with weight 1 returns it; identical opinions return themselves.
    """
    if not opinions:
        raise ValueError("need at least one opinion")
    s = len(opinions[0])
    ops = [[float(v) for v in o] for o in opinions]
    if s < 1 or any(len(o) != s for o in ops):
        raise ValueError("opinions must be probability vectors of equal length")
    for o in ops:
        if any(not (math.isfinite(v) and v >= 0) for v in o) or abs(sum(o) - 1.0) > 1e-8:
            raise ValueError("each opinion must be nonnegative and sum to 1")
    w = [1.0 / len(ops)] * len(ops) if weights is None else [float(v) for v in weights]
    if len(w) != len(ops) or any(not (math.isfinite(v) and v >= 0) for v in w) or sum(w) > 1 + 1e-9:
        raise ValueError("weights must be nonnegative, one per opinion, summing to at most 1")
    base = [1.0 / s] * s if prior is None else [float(v) for v in prior]
    if len(base) != s or any(v < 0 for v in base) or abs(sum(base) - 1.0) > 1e-8:
        raise ValueError("prior must be a probability vector over the same scenarios")
    rest = max(0.0, 1.0 - sum(w))
    if method == "linear":
        out = [
            sum(wk * o[i] for wk, o in zip(w, ops, strict=True)) + rest * base[i] for i in range(s)
        ]
    elif method == "log":
        logs = []
        for i in range(s):
            terms = [(wk, o[i]) for wk, o in zip(w, ops, strict=True)] + [(rest, base[i])]
            if any(wk > 0 and v == 0 for wk, v in terms):
                logs.append(-math.inf)
            else:
                logs.append(sum(wk * math.log(v) for wk, v in terms if wk > 0))
        top = max(logs)
        if top == -math.inf:
            raise ValueError("the opinions share no scenario with positive probability")
        expo = [math.exp(v - top) if v > -math.inf else 0.0 for v in logs]
        z = sum(expo)
        out = [e / z for e in expo]
    else:
        raise ValueError("method must be 'linear' or 'log'")
    return out
