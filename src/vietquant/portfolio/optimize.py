"""Portfolio optimisers on a covariance matrix (stdlib only).

Every optimiser returns an :class:`Allocation`.  Weights are fractions of equity;
``Constraints.budget`` is the target for ``Σ w`` (1 = fully invested; with ``cash=True`` the
constraint is ``Σ w ≤ budget`` and ``Allocation.cash`` is the remainder).

Solver-based methods (``min_variance``, ``mean_variance``, ``max_sharpe`` general path) use
:func:`vietquant.portfolio._qp.solve_qp`: proximal gradient plus an active-set polish, KKT residual
reported in ``Allocation.kkt`` (documented tolerance ``1e-9``; typically ~1e-15 after polish).
Closed-form / iterative heuristics (``equal_weight``, ``inverse_volatility``, ``risk_parity``,
``hrp``) only support ``budget`` and per-asset bounds (water-filling for the bounds); they raise on
turnover, gross-leverage or short constraints rather than silently ignoring them.

Turnover penalty: ``τ Σ|w_i − current_i|`` is *added to the objective as written*
(``½ w'Σw`` for minimum variance, ``½ γ w'Σw − μ'w`` for mean–variance), so ``τ`` is in the
units of that objective (expected-return units per period for mean–variance).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.portfolio._linalg import (
    Matrix,
    check_covariance,
    check_square,
    chol_solve,
    cholesky,
    dot,
    inverse,
    matmul,
    matvec,
    quad,
    transpose,
)
from vietquant.portfolio._qp import QPResult, solve_qp
from vietquant.portfolio.covariance import cov_to_corr

__all__ = [
    "OPTIMIZERS",
    "Allocation",
    "BlackLittermanResult",
    "Constraints",
    "black_litterman",
    "equal_weight",
    "hierarchical_risk_parity",
    "inverse_volatility",
    "max_sharpe",
    "mean_variance",
    "minimum_variance",
    "optimize",
    "risk_parity",
]


@dataclass(frozen=True)
class Constraints:
    """Weight constraints shared by all optimisers.

    ``lower`` / ``upper``: scalar or per-asset sequence.  Defaults: ``[0, max(1, budget)]`` when
    ``long_only`` else ``[-1, 1]`` per asset.  ``max_gross`` bounds ``Σ|w|``.  ``current`` and
    ``turnover_penalty`` add the L1 turnover cost described in the module docstring.
    """

    long_only: bool = True
    lower: float | Sequence[float] | None = None
    upper: float | Sequence[float] | None = None
    budget: float = 1.0
    cash: bool = False
    max_gross: float | None = None
    current: Sequence[float] | None = None
    turnover_penalty: float = 0.0

    def __post_init__(self) -> None:
        if not (isinstance(self.budget, int | float) and math.isfinite(self.budget)):
            raise ValueError("budget must be finite")
        if not (math.isfinite(self.turnover_penalty) and self.turnover_penalty >= 0):
            raise ValueError("turnover_penalty must be finite and nonnegative")
        if self.turnover_penalty > 0 and self.current is None:
            raise ValueError("turnover_penalty > 0 needs current weights")
        if self.max_gross is not None and not (
            math.isfinite(self.max_gross) and self.max_gross > 0
        ):
            raise ValueError("max_gross must be positive and finite")
        if self.long_only and self.lower is not None and _min(self.lower) < 0:
            raise ValueError("long_only conflicts with a negative lower bound")

    def bounds(self, n: int) -> tuple[list[float], list[float]]:
        lo_default = 0.0 if self.long_only else -1.0
        up_default = max(1.0, self.budget) if self.long_only else 1.0
        lo = _expand(self.lower, lo_default, n, "lower")
        up = _expand(self.upper, up_default, n, "upper")
        for i in range(n):
            if lo[i] > up[i]:
                raise ValueError(f"lower bound exceeds upper bound for asset {i}")
        return lo, up

    def current_weights(self, n: int) -> list[float] | None:
        if self.current is None:
            return None
        cur = [float(v) for v in self.current]
        if len(cur) != n or not all(math.isfinite(v) for v in cur):
            raise ValueError("current must hold one finite weight per asset")
        return cur

    @property
    def trivial_for_heuristics(self) -> bool:
        return self.max_gross is None and self.turnover_penalty == 0.0


def _min(v: float | Sequence[float]) -> float:
    return float(v) if isinstance(v, int | float) else min(v)


def _expand(v: float | Sequence[float] | None, default: float, n: int, name: str) -> list[float]:
    if v is None:
        return [default] * n
    if isinstance(v, int | float):
        out = [float(v)] * n
    else:
        out = [float(x) for x in v]
        if len(out) != n:
            raise ValueError(f"{name} must have one bound per asset ({n}), got {len(out)}")
    if not all(math.isfinite(x) for x in out):
        raise ValueError(f"{name} bounds must be finite")
    return out


@dataclass(frozen=True)
class Allocation:
    """Optimiser output.  ``kkt`` is the KKT residual for solver-based methods (else ``None``)."""

    weights: tuple[float, ...]
    names: tuple[str, ...]
    method: str
    budget: float = 1.0
    objective: float | None = None
    converged: bool = True
    kkt: float | None = None
    iterations: int = 0
    info: Mapping[str, float] = field(default_factory=dict)

    @property
    def cash(self) -> float:
        return self.budget - sum(self.weights)

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.names, self.weights, strict=True))


def _names(names: Sequence[str] | None, n: int) -> tuple[str, ...]:
    if names is None:
        return tuple(f"x{i}" for i in range(n))
    out = tuple(names)
    if len(out) != n or len(set(out)) != n:
        raise ValueError("names must be unique, one per asset")
    return out


def _constraints(c: Constraints | None) -> Constraints:
    return c if c is not None else Constraints()


def _check_mu(mu: Sequence[float], n: int) -> list[float]:
    out = [float(v) for v in mu]
    if len(out) != n or not all(math.isfinite(v) for v in out):
        raise ValueError("mu must hold one finite expected return per asset")
    return out


# ----------------------------------------------------------------------------------------
# Heuristics
# ----------------------------------------------------------------------------------------


def _bounded(raw: Sequence[float], c: Constraints, method: str) -> list[float]:
    """Scale ``raw`` (nonnegative, any sum) to ``Σ = budget`` honouring per-asset bounds."""
    n = len(raw)
    if not c.trivial_for_heuristics:
        raise ValueError(f"{method} does not support max_gross or turnover penalty")
    lo, up = c.bounds(n)
    b = c.budget
    if sum(lo) > b + 1e-12 or sum(up) < b - 1e-12:
        raise ValueError(f"{method}: bounds cannot sum to the budget")
    total = sum(raw)
    if not (total > 0 and all(v >= 0 for v in raw)):
        raise ValueError(f"{method}: raw weights must be nonnegative with a positive sum")
    base = [v / total for v in raw]
    w = [b * v for v in base]
    for _ in range(n + 2):
        w = [min(max(v, lo[i]), up[i]) for i, v in enumerate(w)]
        gap = b - sum(w)
        if abs(gap) <= 1e-14:
            break
        movable = [i for i in range(n) if (w[i] < up[i] if gap > 0 else w[i] > lo[i])]
        weight = sum(base[i] for i in movable)
        if not movable:
            break
        for i in movable:
            share = base[i] / weight if weight > 0 else 1.0 / len(movable)
            w[i] += gap * share
    w = [min(max(v, lo[i]), up[i]) for i, v in enumerate(w)]
    return w


def equal_weight(n: int | Sequence[str], constraints: Constraints | None = None) -> Allocation:
    """``1/n`` each (scaled to the budget; bounds enforced by water-filling)."""
    names = _names(None if isinstance(n, int) else n, n if isinstance(n, int) else len(n))
    c = _constraints(constraints)
    w = _bounded([1.0] * len(names), c, "equal_weight")
    return Allocation(tuple(w), names, "equal_weight", c.budget)


def inverse_volatility(
    cov: Sequence[Sequence[float]],
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
) -> Allocation:
    """Weights ∝ 1/σ_i (ignores correlations)."""
    n = check_covariance(cov)
    if any(cov[i][i] <= 0 for i in range(n)):
        raise ValueError("inverse_volatility needs positive variances")
    c = _constraints(constraints)
    w = _bounded([1.0 / math.sqrt(cov[i][i]) for i in range(n)], c, "inverse_volatility")
    return Allocation(tuple(w), _names(names, n), "inverse_volatility", c.budget)


# ----------------------------------------------------------------------------------------
# Solver-based
# ----------------------------------------------------------------------------------------


def _qp(
    h: Matrix,
    lin: Sequence[float],
    c: Constraints,
    n: int,
    method: str,
    names: Sequence[str] | None,
    tol: float,
) -> tuple[Allocation, QPResult]:
    lo, up = c.bounds(n)
    res = solve_qp(
        h,
        lin,
        lo,
        up,
        budget=c.budget,
        cash=c.cash,
        tau=c.turnover_penalty,
        w0=c.current_weights(n),
        max_gross=c.max_gross,
        tol=tol,
    )
    alloc = Allocation(
        res.x, _names(names, n), method, c.budget, res.objective, res.converged, res.kkt,
        res.iterations,
    )  # fmt: skip
    return alloc, res


def minimum_variance(
    cov: Sequence[Sequence[float]],
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
    tol: float = 1e-9,
) -> Allocation:
    """``min ½ w'Σw`` (+ turnover) subject to the constraints."""
    n = check_covariance(cov)
    return _qp([list(r) for r in cov], [0.0] * n, _constraints(constraints), n,
               "min_variance", names, tol)[0]  # fmt: skip


def mean_variance(
    cov: Sequence[Sequence[float]],
    mu: Sequence[float],
    *,
    risk_aversion: float | None = None,
    target_return: float | None = None,
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
    tol: float = 1e-9,
) -> Allocation:
    """Mean–variance optimisation.

    Risk-aversion form (default ``risk_aversion=1``): ``max μ'w − ½ γ w'Σw``.
    Target form: ``min ½ w'Σw`` s.t. ``μ'w = target_return`` (found by a root search on the
    Lagrange multiplier of the return constraint; ``ValueError`` if unattainable).
    """
    n = check_covariance(cov)
    m = _check_mu(mu, n)
    c = _constraints(constraints)
    if risk_aversion is not None and target_return is not None:
        raise ValueError("give risk_aversion or target_return, not both")
    h = [list(r) for r in cov]
    if target_return is None:
        gamma = 1.0 if risk_aversion is None else float(risk_aversion)
        if not (math.isfinite(gamma) and gamma > 0):
            raise ValueError("risk_aversion must be positive and finite")
        return _qp([[gamma * v for v in r] for r in h], m, c, n, "mean_variance", names, tol)[0]
    if not math.isfinite(target_return):
        raise ValueError("target_return must be finite")

    def at(theta: float) -> tuple[Allocation, float]:
        a, _ = _qp(h, [theta * v for v in m], c, n, "mean_variance", names, tol)
        return a, dot(a.weights, m)

    base, r0 = at(0.0)
    if abs(r0 - target_return) <= 1e-12 * (1 + abs(target_return)):
        return base
    direction = 1.0 if target_return > r0 else -1.0
    scale = (sum(h[i][i] for i in range(n)) / n) / (max(abs(v) for v in m) or 1.0)
    theta = scale
    lo_t, lo_r = 0.0, r0
    for _ in range(60):
        alloc, r = at(direction * theta)
        if (r - target_return) * direction >= 0:
            hi_t, hi_r, hi_a = direction * theta, r, alloc
            break
        lo_t, lo_r = direction * theta, r
        theta *= 4.0
    else:
        raise ValueError("target_return is not attainable under the constraints")
    best = hi_a
    f_lo, f_hi = lo_r - target_return, hi_r - target_return
    side = 0
    for _ in range(200):
        if abs(f_hi) <= 1e-12 * (1 + abs(target_return)):
            break
        if f_hi == f_lo:
            mid = 0.5 * (lo_t + hi_t)
        else:
            mid = hi_t - f_hi * (hi_t - lo_t) / (f_hi - f_lo)
        alloc, r = at(mid)
        f = r - target_return
        best = alloc
        if abs(f) <= 1e-12 * (1 + abs(target_return)):
            hi_t, f_hi = mid, f
            break
        if (f > 0) == (f_hi > 0):
            hi_t, f_hi = mid, f
            if side == 1:
                f_lo *= 0.5
            side = 1
        else:
            lo_t, f_lo = mid, f
            if side == -1:
                f_hi *= 0.5
            side = -1
    return best


def max_sharpe(
    cov: Sequence[Sequence[float]],
    mu: Sequence[float],
    *,
    risk_free: float = 0.0,
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
    tol: float = 1e-9,
) -> Allocation:
    """Maximum Sharpe ratio ``(μ'w − rf) / sqrt(w'Σw)``.

    With plain long-only constraints (lower 0, non-binding upper, no cash/turnover/gross) the
    standard transform is used: ``min ½ y'Σy − (μ−rf)'y, y ≥ 0``, then ``w = budget·y/Σy`` (exact
    to the QP tolerance).  Otherwise the Sharpe ratio is maximised over the efficient
    frontier ``argmin ½ w'Σw − θ (μ−rf)'w`` by a geometric scan plus golden-section search in
    ``log θ`` (accuracy ~1e-6 in θ; each evaluation is one QP) and the reported ratio ignores any
    turnover cost.  ``ValueError`` if no allocation can have a positive excess return.
    """
    n = check_covariance(cov)
    m = [v - risk_free for v in _check_mu(mu, n)]
    c = _constraints(constraints)
    h = [list(r) for r in cov]
    lo, up = c.bounds(n)
    cone = (
        c.long_only
        and c.budget > 0
        and not c.cash
        and c.trivial_for_heuristics
        and all(v == 0.0 for v in lo)
        and all(v >= c.budget for v in up)
    )
    if cone:
        if max(m) <= 0:
            raise ValueError("max_sharpe: no asset has a positive excess return")
        big = 1e12
        res = solve_qp(h, m, [0.0] * n, [big] * n, budget=big, cash=True, tol=tol)
        total = sum(res.x)
        if total <= 0:
            raise ValueError("max_sharpe: degenerate solution")
        w = tuple(c.budget * v / total for v in res.x)
        return Allocation(w, _names(names, n), "max_sharpe", c.budget, None, res.converged,
                          res.kkt, res.iterations, {"sharpe": _sharpe(w, m, h)})  # fmt: skip

    def at(theta: float) -> tuple[Allocation, float]:
        a, _ = _qp(h, [theta * v for v in m], c, n, "max_sharpe", names, tol)
        return a, _sharpe(a.weights, m, h)

    scale = (sum(h[i][i] for i in range(n)) / n) / (max(abs(v) for v in m) or 1.0)
    grid = [(scale * 10.0**j,) + at(scale * 10.0**j) for j in range(-4, 9)]
    k = max(range(len(grid)), key=lambda i: grid[i][2])
    if grid[k][2] <= 0:
        raise ValueError("max_sharpe: no feasible allocation has a positive excess return")
    a_idx, b_idx = max(k - 1, 0), min(k + 1, len(grid) - 1)
    la, lb = math.log(grid[a_idx][0]), math.log(grid[b_idx][0])
    best_alloc, best_s = grid[k][1], grid[k][2]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = lb - phi * (lb - la), la + phi * (lb - la)
    f1, f2 = at(math.exp(x1)), at(math.exp(x2))
    for _ in range(40):
        for alloc, s in (f1, f2):
            if s > best_s:
                best_alloc, best_s = alloc, s
        if f1[1] < f2[1]:
            la, x1, f1 = x1, x2, f2
            x2 = la + phi * (lb - la)
            f2 = at(math.exp(x2))
        else:
            lb, x2, f2 = x2, x1, f1
            x1 = lb - phi * (lb - la)
            f1 = at(math.exp(x1))
    return Allocation(
        best_alloc.weights, best_alloc.names, "max_sharpe", c.budget, None,
        best_alloc.converged, best_alloc.kkt, best_alloc.iterations, {"sharpe": best_s},
    )  # fmt: skip


def _sharpe(w: Sequence[float], m: Sequence[float], cov: Sequence[Sequence[float]]) -> float:
    var = quad(cov, w)
    ret = dot(w, m)
    if var <= 1e-300:
        return math.inf if ret > 0 else 0.0
    return ret / math.sqrt(var)


# ----------------------------------------------------------------------------------------
# Risk parity
# ----------------------------------------------------------------------------------------


def risk_parity(
    cov: Sequence[Sequence[float]],
    *,
    budgets: Sequence[float] | None = None,
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> Allocation:
    """Equal risk contribution (or given risk ``budgets``), long-only, ``Σ w = budget``.

    Minimises the strictly convex ``½ y'Σy − Σ b_i log y_i`` (Spinu 2013) by damped Newton with
    backtracking, then ``w = budget · y/Σy``; at the optimum ``w_i (Σw)_i / w'Σw = b_i``.
    ``tol`` bounds the max relative deviation of risk contributions from ``b``.  Bounds other than
    the long-only default, cash, turnover and gross constraints are rejected.
    """
    n = check_covariance(cov)
    c = _constraints(constraints)
    lo, up = c.bounds(n)
    if (
        not c.trivial_for_heuristics
        or c.cash
        or any(v != 0.0 for v in lo)
        or any(v < c.budget for v in up)
        or c.budget <= 0
    ):
        raise ValueError("risk_parity supports only long-only, fully invested constraints")
    if any(cov[i][i] <= 0 for i in range(n)):
        raise ValueError("risk_parity needs positive variances")
    b = [1.0 / n] * n if budgets is None else [float(v) for v in budgets]
    if len(b) != n or any(not (math.isfinite(v) and v > 0) for v in b):
        raise ValueError("budgets must be positive, one per asset")
    total_b = sum(b)
    b = [v / total_b for v in b]
    h = [list(r) for r in cov]
    y = [1.0 / math.sqrt(h[i][i]) for i in range(n)]
    s = quad(h, y)
    y = [v / math.sqrt(s) for v in y]

    def phi(v: Sequence[float]) -> float:
        return 0.5 * quad(h, v) - sum(bi * math.log(vi) for bi, vi in zip(b, v, strict=True))

    def deviation(v: Sequence[float]) -> float:
        sy = matvec(h, v)
        tot = dot(v, sy)
        return max(abs(vi * si / tot - bi) / bi for vi, si, bi in zip(v, sy, b, strict=True))

    iterations = 0
    for _ in range(max_iter):
        if deviation(y) <= tol:
            break
        iterations += 1
        sy = matvec(h, y)
        grad = [si - bi / yi for si, bi, yi in zip(sy, b, y, strict=True)]
        hess = [[h[i][j] + (b[i] / (y[i] * y[i]) if i == j else 0.0) for j in range(n)]
                for i in range(n)]  # fmt: skip
        step = chol_solve(cholesky(hess), grad)
        f0, t = phi(y), 1.0
        while True:
            cand = [yi - t * di for yi, di in zip(y, step, strict=True)]
            if min(cand) > 0 and phi(cand) <= f0 - 1e-4 * t * dot(grad, step):
                break
            t *= 0.5
            if t < 1e-14:
                cand = y
                break
        if cand is y:
            break
        y = cand
    tot = sum(y)
    w = tuple(c.budget * v / tot for v in y)
    dev = deviation(list(w))
    return Allocation(w, _names(names, n), "risk_parity", c.budget, None, dev <= max(tol, 1e-9),
                      dev, iterations)  # fmt: skip


# ----------------------------------------------------------------------------------------
# Hierarchical risk parity
# ----------------------------------------------------------------------------------------


def _linkage(dist: Sequence[Sequence[float]], method: str) -> list[tuple[int, int]]:
    """Agglomerative clustering; returns merges ``(a, b)`` creating cluster ``n + step``.

    ``single`` / ``complete`` / ``average`` by Lance–Williams updates; ties break on the lowest
    index so the result is deterministic.
    """
    n = len(dist)
    if method not in ("single", "complete", "average"):
        raise ValueError("linkage must be 'single', 'complete' or 'average'")
    d = [list(map(float, r)) for r in dist]
    ids = list(range(n))  # slot -> cluster id
    size = [1] * n
    active = list(range(n))
    merges: list[tuple[int, int]] = []
    for step in range(n - 1):
        best = (math.inf, -1, -1)
        for ai, i in enumerate(active):
            di = d[i]
            for j in active[ai + 1 :]:
                if di[j] < best[0]:
                    best = (di[j], i, j)
        _, i, j = best
        a, b = sorted((ids[i], ids[j]))
        merges.append((a, b))
        for k in active:
            if k in (i, j):
                continue
            if method == "single":
                v = min(d[i][k], d[j][k])
            elif method == "complete":
                v = max(d[i][k], d[j][k])
            else:
                v = (size[i] * d[i][k] + size[j] * d[j][k]) / (size[i] + size[j])
            d[i][k] = d[k][i] = v
        size[i] += size[j]
        ids[i] = n + step
        active.remove(j)
    return merges


def _leaf_order(merges: Sequence[tuple[int, int]], n: int) -> list[int]:
    children = {n + s: pair for s, pair in enumerate(merges)}
    order: list[int] = []
    stack = [n + len(merges) - 1] if merges else [0]
    while stack:
        node = stack.pop()
        if node < n:
            order.append(node)
        else:
            a, b = children[node]
            stack.append(b)
            stack.append(a)
    return order


def hierarchical_risk_parity(
    cov: Sequence[Sequence[float]],
    *,
    linkage: str = "single",
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
) -> Allocation:
    """López de Prado's HRP (2016).

    1. distance ``d_ij = sqrt((1 − ρ_ij)/2)`` and, as in the book's reference code, the Euclidean
       distance between the columns of ``d`` as the clustering metric;
    2. agglomerative clustering (``single`` by default);
    3. quasi-diagonalisation: leaf order of the tree;
    4. recursive bisection: split the ordered list in halves and allocate inversely to each half's
       variance, using inverse-variance weights inside a cluster.

    Long-only.  Bounds are enforced afterwards by
    water-filling (not part of the original algorithm).
    """
    n = check_covariance(cov)
    c = _constraints(constraints)
    if any(cov[i][i] <= 0 for i in range(n)):
        raise ValueError("hrp needs positive variances")
    if n == 1:
        w = _bounded([1.0], c, "hrp")
        return Allocation(tuple(w), _names(names, n), "hrp", c.budget)
    corr, _ = cov_to_corr(cov)
    d = [[math.sqrt(max(0.0, 0.5 * (1.0 - max(-1.0, min(1.0, corr[i][j]))))) for j in range(n)]
         for i in range(n)]  # fmt: skip
    dbar = [[math.sqrt(sum((d[i][k] - d[j][k]) ** 2 for k in range(n))) for j in range(n)]
            for i in range(n)]  # fmt: skip
    order = _leaf_order(_linkage(dbar, linkage), n)
    w = [1.0] * n
    groups = [order]
    while groups:
        nxt = []
        for g in groups:
            if len(g) < 2:
                continue
            half = len(g) // 2
            left, right = g[:half], g[half:]
            v0, v1 = _cluster_var(cov, left), _cluster_var(cov, right)
            alpha = 1.0 - v0 / (v0 + v1)
            for i in left:
                w[i] *= alpha
            for i in right:
                w[i] *= 1.0 - alpha
            nxt += [left, right]
        groups = nxt
    out = _bounded(w, c, "hrp")
    return Allocation(tuple(out), _names(names, n), "hrp", c.budget,
                      info={})  # fmt: skip


def _cluster_var(cov: Sequence[Sequence[float]], idx: Sequence[int]) -> float:
    inv = [1.0 / cov[i][i] for i in idx]
    total = sum(inv)
    w = [v / total for v in inv]
    return sum(w[a] * w[b] * cov[i][j] for a, i in enumerate(idx) for b, j in enumerate(idx))


# ----------------------------------------------------------------------------------------
# Black–Litterman
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BlackLittermanResult:
    """Posterior mean ``mu``, predictive covariance ``cov`` (= Σ + posterior mean covariance),
    prior equilibrium returns ``equilibrium`` and the view uncertainty ``omega`` used."""

    mu: tuple[float, ...]
    cov: Matrix
    equilibrium: tuple[float, ...]
    omega: Matrix


def black_litterman(
    cov: Sequence[Sequence[float]],
    market_weights: Sequence[float],
    *,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    views_p: Sequence[Sequence[float]] | None = None,
    views_q: Sequence[float] | None = None,
    omega: Sequence[Sequence[float]] | Sequence[float] | None = None,
) -> BlackLittermanResult:
    """Black–Litterman posterior (He & Litterman form).

    Equilibrium excess returns ``π = δ Σ w_mkt``.  With ``k`` views ``P μ = Q + ε``,
    ``ε ~ N(0, Ω)``: ``μ_BL = π + τΣP'(PτΣP' + Ω)^{-1}(Q − Pπ)``.  ``omega`` may be a ``k×k``
    matrix or a length-``k`` list of variances; default ``diag(P τΣ P')`` (He–Litterman).  Without
    views ``μ_BL = π``.  Feed ``mu`` and ``cov`` (or the prior ``cov``) to :func:`mean_variance`
    with ``risk_aversion=δ``.
    """
    n = check_covariance(cov)
    if len(market_weights) != n:
        raise ValueError("market_weights must have one entry per asset")
    if not (math.isfinite(risk_aversion) and risk_aversion > 0):
        raise ValueError("risk_aversion must be positive and finite")
    if not (math.isfinite(tau) and tau > 0):
        raise ValueError("tau must be positive and finite")
    pi = [risk_aversion * v for v in matvec(cov, list(market_weights))]
    ts = [[tau * v for v in r] for r in cov]
    if (views_p is None) != (views_q is None):
        raise ValueError("views_p and views_q must be given together")
    if views_p is None:
        return BlackLittermanResult(tuple(pi), [list(r) for r in _add(cov, ts)], tuple(pi), [])
    p = [list(map(float, r)) for r in views_p]
    q = [float(v) for v in views_q or ()]
    k = len(p)
    if k == 0 or len(q) != k or any(len(r) != n for r in p):
        raise ValueError("views_p must be k×n and views_q of length k")
    if not all(math.isfinite(v) for r in p for v in r) or not all(math.isfinite(v) for v in q):
        raise ValueError("views must be finite")
    pts = matmul(p, ts)  # k×n
    ptp = matmul(pts, transpose(p))  # k×k
    if omega is None:
        om = [[ptp[i][i] if i == j else 0.0 for j in range(k)] for i in range(k)]
    elif len(omega) == k and all(isinstance(v, int | float) for v in omega):
        om = [[float(omega[i]) if i == j else 0.0 for j in range(k)] for i in range(k)]
    else:
        check_square(omega, "omega")  # type: ignore[arg-type]
        om = [list(map(float, r)) for r in omega]  # type: ignore[union-attr]
        if len(om) != k:
            raise ValueError("omega must be k×k")
    if any(om[i][i] <= 0 for i in range(k)):
        raise ValueError("omega must have positive diagonal (view variances)")
    a = _add(ptp, om)
    resid = [qi - pi_p for qi, pi_p in zip(q, matvec(p, pi), strict=True)]
    try:
        lower = cholesky(a)
    except ValueError:
        raise ValueError("P τΣ P' + Ω is not positive definite (redundant views?)") from None
    z = chol_solve(lower, resid)
    mu = [a_ + b_ for a_, b_ in zip(pi, matvec(transpose(pts), z), strict=True)]  # τΣP' z
    # posterior covariance of the mean: τΣ − τΣP' A^{-1} PτΣ
    inv_a = inverse(a)
    adj = matmul(transpose(pts), matmul(inv_a, pts))
    mean_cov = [[ts[i][j] - adj[i][j] for j in range(n)] for i in range(n)]
    return BlackLittermanResult(tuple(mu), _add(cov, mean_cov), tuple(pi), om)


def _add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    return [[x + y for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(a, b, strict=True)]


# ----------------------------------------------------------------------------------------
# Dispatch
# ----------------------------------------------------------------------------------------

OPTIMIZERS = (
    "equal_weight",
    "inverse_volatility",
    "min_variance",
    "mean_variance",
    "max_sharpe",
    "risk_parity",
    "hrp",
)


def optimize(
    method: str,
    cov: Sequence[Sequence[float]],
    *,
    mu: Sequence[float] | None = None,
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
    **options: Any,
) -> Allocation:
    """Run a named optimiser (see :data:`OPTIMIZERS`); ``options`` are forwarded to it
    (``risk_aversion``/``target_return``, ``risk_free``, ``linkage``, ``budgets``, ``tol``).
    Expected returns ``mu`` are required by ``mean_variance`` and ``max_sharpe`` only."""
    if method not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {method!r}; choose from {list(OPTIMIZERS)}")
    if method in ("mean_variance", "max_sharpe"):
        if mu is None:
            raise ValueError(f"{method} needs expected returns (mu)")
        fn = mean_variance if method == "mean_variance" else max_sharpe
        return fn(cov, mu, constraints=constraints, names=names, **options)
    if method == "equal_weight":
        check_covariance(cov)
        if options:
            raise ValueError(f"equal_weight takes no options, got {sorted(options)}")
        return equal_weight(names if names is not None else len(cov), constraints)
    simple = {
        "inverse_volatility": inverse_volatility,
        "min_variance": minimum_variance,
        "risk_parity": risk_parity,
        "hrp": hierarchical_risk_parity,
    }[method]
    if method in ("inverse_volatility", "min_variance"):
        return simple(cov, constraints, names, **options)
    return simple(cov, constraints=constraints, names=names, **options)
