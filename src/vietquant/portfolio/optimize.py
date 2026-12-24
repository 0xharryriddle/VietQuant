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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

from vietquant.numerics.linalg import (
    Matrix,
    check_covariance,
    check_psd,
    check_square,
    cholesky,
    dot,
    matmul,
    matvec,
    transpose,
)
from vietquant.numerics.linalg import (
    cho_solve as chol_solve,
)
from vietquant.numerics.linalg import (
    inv_spd as inverse,
)
from vietquant.numerics.linalg import (
    quad_form as quad,
)
from vietquant.plugins import Registry
from vietquant.portfolio._cardinality import clean_zero, solve_cardinality
from vietquant.portfolio._qp import InfeasibleError, QPResult, solve_qp, solve_qp_general
from vietquant.portfolio.covariance import cov_to_corr
from vietquant.portfolio.lp import LPModel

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
    "optimizers",
    "risk_parity",
]


@dataclass(frozen=True)
class Constraints:
    """Weight constraints shared by all optimisers.

    ``lower`` / ``upper``: scalar or per-asset sequence.  Defaults: ``[0, max(1, budget)]`` when
    ``long_only`` else ``[-1, 1]`` per asset.  ``max_gross`` bounds ``Σ|w|``.  ``current`` and
    ``turnover_penalty`` add the L1 turnover cost described in the module docstring.

    Realistic-portfolio extensions (solver-based optimisers and :func:`mean_risk` only; the
    closed-form heuristics raise on them):

    * ``groups`` / ``group_bounds``: ``groups`` maps a group name to its members (asset names or
      integer positions); ``group_bounds`` maps the name to ``(low, high)`` bounds on
      ``Σ_{i∈g} w_i`` (``None`` for an open side).  Satisfied to ~1e-12.
    * ``net_bounds``: ``(low, high)`` on ``Σ w``; *replaces* the ``budget`` equality (use it for
      long/short books); ``max_long`` / ``max_short`` cap ``Σ max(w, 0)`` and ``Σ max(−w, 0)``.
    * ``max_turnover``: hard bound on ``Σ|w − current|`` (needs ``current``), in addition to the
      objective penalty ``turnover_penalty``.
    * ``max_assets`` (cardinality) and ``min_weight`` (every held weight has ``|w| ≥ min_weight``):
      exact branch-and-bound for small universes, a drop-and-resolve heuristic with swap
      improvement otherwise, labelled in ``Allocation.notes``.  ``cardinality`` is ``"auto"``
      (exact up to ``cardinality_exact_max`` assets, else heuristic), ``"exact"`` or
      ``"heuristic"``; ``cardinality_nodes`` caps the number of B&B nodes.  Without ``min_weight``
      a weight below ``1e-6`` counts as not held.
    * ``benchmark`` + ``tracking_error``: ``sqrt((w − b)'Σ(w − b)) ≤ tracking_error`` (per-period
      units of the covariance; ``0`` pins the weights to the benchmark).
    * ``l2``: adds ``l2 · Σ w²`` to the objective (objective units, like ``turnover_penalty``).
    """

    long_only: bool = True
    lower: float | Sequence[float] | None = None
    upper: float | Sequence[float] | None = None
    budget: float = 1.0
    cash: bool = False
    max_gross: float | None = None
    current: Sequence[float] | None = None
    turnover_penalty: float = 0.0
    groups: Mapping[str, Sequence[str | int]] | None = None
    group_bounds: Mapping[str, tuple[float | None, float | None]] | None = None
    net_bounds: tuple[float, float] | None = None
    max_long: float | None = None
    max_short: float | None = None
    max_turnover: float | None = None
    max_assets: int | None = None
    min_weight: float | None = None
    cardinality: str = "auto"
    cardinality_exact_max: int = 16
    cardinality_nodes: int = 4000
    benchmark: Sequence[float] | None = None
    tracking_error: float | None = None
    l2: float = 0.0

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
        for label, value in (
            ("max_long", self.max_long),
            ("max_short", self.max_short),
            ("max_turnover", self.max_turnover),
            ("min_weight", self.min_weight),
        ):
            if value is not None and not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{label} must be finite and nonnegative")
        if self.max_turnover is not None and self.current is None:
            raise ValueError("max_turnover needs current weights")
        if self.max_assets is not None and not (
            isinstance(self.max_assets, int)
            and not isinstance(self.max_assets, bool)
            and self.max_assets >= 1
        ):
            raise ValueError("max_assets must be a positive integer")
        if self.cardinality not in ("auto", "exact", "heuristic"):
            raise ValueError("cardinality must be 'auto', 'exact' or 'heuristic'")
        if self.cardinality_nodes < 1 or self.cardinality_exact_max < 1:
            raise ValueError("cardinality_nodes and cardinality_exact_max must be positive")
        if not (math.isfinite(self.l2) and self.l2 >= 0):
            raise ValueError("l2 must be finite and nonnegative")
        if self.net_bounds is not None:
            lo, hi = self.net_bounds
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError("net_bounds must be finite (low, high) with low <= high")
        if (self.groups is None) != (self.group_bounds is None):
            raise ValueError("groups and group_bounds must be given together")
        if self.groups is not None and self.group_bounds is not None:
            if set(self.groups) != set(self.group_bounds):
                raise ValueError("groups and group_bounds must name the same groups")
            for name, (low, high) in self.group_bounds.items():
                if low is not None and high is not None and low > high:
                    raise ValueError(f"group {name!r}: low bound exceeds high bound")
        if (self.benchmark is None) != (self.tracking_error is None):
            raise ValueError("benchmark and tracking_error must be given together")
        if self.tracking_error is not None and not (
            math.isfinite(self.tracking_error) and self.tracking_error >= 0
        ):
            raise ValueError("tracking_error must be finite and nonnegative")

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

    def benchmark_weights(self, n: int) -> list[float] | None:
        if self.benchmark is None:
            return None
        bench = [float(v) for v in self.benchmark]
        if len(bench) != n or not all(math.isfinite(v) for v in bench):
            raise ValueError("benchmark must hold one finite weight per asset")
        return bench

    def group_rows(self, names: Sequence[str]) -> list[tuple[list[int], float, float]]:
        """``(member positions, low, high)`` per group (open sides are ±inf)."""
        if self.groups is None or self.group_bounds is None:
            return []
        index = {name: i for i, name in enumerate(names)}
        rows: list[tuple[list[int], float, float]] = []
        for gname, members in self.groups.items():
            pos: list[int] = []
            for member in members:
                if isinstance(member, int) and not isinstance(member, bool):
                    if not 0 <= member < len(names):
                        raise ValueError(f"group {gname!r}: position {member} is out of range")
                    pos.append(member)
                elif member in index:
                    pos.append(index[member])
                else:
                    raise ValueError(f"group {gname!r}: unknown asset {member!r}")
            if not pos or len(set(pos)) != len(pos):
                raise ValueError(f"group {gname!r} must hold distinct assets")
            low, high = self.group_bounds[gname]
            rows.append(
                (pos, -math.inf if low is None else float(low),
                 math.inf if high is None else float(high))
            )  # fmt: skip
        return rows

    @property
    def needs_general(self) -> bool:
        """Whether the box+budget fast solver cannot express the constraints."""
        return (
            self.groups is not None
            or self.net_bounds is not None
            or self.max_long is not None
            or self.max_short is not None
            or self.max_turnover is not None
        )

    @property
    def has_cardinality(self) -> bool:
        return self.max_assets is not None or bool(self.min_weight)

    @property
    def trivial_for_heuristics(self) -> bool:
        return (
            self.max_gross is None
            and self.turnover_penalty == 0.0
            and not self.needs_general
            and not self.has_cardinality
            and self.tracking_error is None
            and self.l2 == 0.0
        )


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
    notes: tuple[str, ...] = ()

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
        raise ValueError(
            f"{method} supports only budget and per-asset bounds (no max_gross, turnover, "
            "group, cardinality, tracking-error or L2 constraints)"
        )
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


def _objective(
    h: Matrix, lin: Sequence[float], c: Constraints, n: int, w: Sequence[float]
) -> float:
    value = 0.5 * quad(h, w) - dot(lin, w)
    cur = c.current_weights(n)
    if c.turnover_penalty and cur is not None:
        value += c.turnover_penalty * sum(abs(a - b) for a, b in zip(w, cur, strict=True))
    return value


def _general_qp(
    h: Matrix,
    lin: Sequence[float],
    c: Constraints,
    n: int,
    names: Sequence[str] | None,
    tol: float,
    excess: Sequence[float] | None = None,
    at_least: tuple[Sequence[float], float] | None = None,
) -> QPResult:
    """Active-set solve of ``½w'Hw − lin'w (+ τ Σ|w − cur|)`` under every linear constraint,
    and ``values'w ≥ floor`` when ``at_least = (values, floor)``.

    With ``excess`` it solves the homogenised maximum-Sharpe problem instead (Charnes–Cooper):
    ``min ½y'Hy`` s.t. ``excess'y = max|excess|`` (row and ``y`` of unit size) and
    every constraint scaled by ``κ ≥ 0`` (``y = κw``), and returns ``w = y/κ``; ``lin`` and the
    turnover penalty must then be zero."""
    lo, up = c.bounds(n)
    cost, lower, upper, rows_in, rows_eq = _linear_constraints(c, n, _names(names, n))
    q = [-float(v) for v in lin] + cost[n:]
    if at_least is not None:
        values, floor = at_least
        size = max(map(abs, values)) or 1.0
        rows_in.append(({i: -v / size for i, v in enumerate(values) if v}, -floor / size))
    if excess is not None:
        lower[:n], upper[:n] = [-math.inf] * n, [math.inf] * n
        kappa = len(q)
        q.append(0.0)
        lower.append(0.0)
        upper.append(math.inf)
        rows_in = [({**r, kappa: -b} if b else r, 0.0) for r, b in rows_in]
        rows_eq = [({**r, kappa: -b} if b else r, 0.0) for r, b in rows_eq]
        for i in range(n):
            if up[i] < math.inf:
                rows_in.append(({i: 1.0, kappa: -up[i]}, 0.0))
            if lo[i] > -math.inf:
                rows_in.append(({i: -1.0, kappa: lo[i]}, 0.0))
        top = max(map(abs, excess))
        rows_eq.append(({i: v / top for i, v in enumerate(excess) if v}, 1.0))
    total = len(q)
    extra = total - n
    hh = [list(h[i]) + [0.0] * extra for i in range(n)] + [[0.0] * total for _ in range(extra)]

    def dense(sparse: dict[int, float]) -> list[float]:
        row = [0.0] * total
        for j, v in sparse.items():
            row[j] = v
        return row

    res = solve_qp_general(
        hh, q, lower=lower, upper=upper,
        a_in=[dense(r) for r, _ in rows_in], b_in=[b for _, b in rows_in],
        a_eq=[dense(r) for r, _ in rows_eq], b_eq=[b for _, b in rows_eq],
        tol=tol,
    )  # fmt: skip
    x = res.x[:n]
    if excess is not None:
        k = res.x[total - 1]
        if k <= 0.0:
            raise ValueError("max_sharpe: degenerate solution")
        # y_i ≥ lo_i·κ holds to rounding only: clip so that a zero weight is not −1e-17 (or −0.0)
        x = tuple(min(up[i], max(lo[i], v / k)) for i, v in enumerate(x))
    return QPResult(x, res.objective, res.kkt, res.iterations, True, res.converged)


def _linear_constraints(
    c: Constraints, n: int, nm: tuple[str, ...]
) -> tuple[
    list[float],
    list[float],
    list[float],
    list[tuple[dict[int, float], float]],
    list[tuple[dict[int, float], float]],
]:
    """Every linear constraint of ``c`` (not the tracking error) over the weights and the
    auxiliary variables they need: ``(cost, lower, upper, rows_le, rows_eq)``, where ``cost``
    is the turnover penalty on those variables."""
    lo, up = c.bounds(n)
    lower, upper = list(lo), list(up)
    cost = [0.0] * n
    rows_in: list[tuple[dict[int, float], float]] = []
    rows_eq: list[tuple[dict[int, float], float]] = []

    def add_vars(count: int, price: float = 0.0) -> list[int]:
        first = len(cost)
        for _ in range(count):
            cost.append(price)
            lower.append(0.0)
            upper.append(math.inf)
        return list(range(first, first + count))

    ones = {i: 1.0 for i in range(n)}
    if c.net_bounds is not None:
        net_lo, net_hi = c.net_bounds
        rows_in.append((dict(ones), net_hi))
        rows_in.append(({i: -1.0 for i in range(n)}, -net_lo))
    elif c.cash:
        rows_in.append((dict(ones), c.budget))
    else:
        rows_eq.append((dict(ones), c.budget))
    for pos, g_lo, g_hi in c.group_rows(nm):
        if g_lo == g_hi:
            rows_eq.append(({i: 1.0 for i in pos}, g_lo))
            continue
        if g_hi < math.inf:
            rows_in.append(({i: 1.0 for i in pos}, g_hi))
        if g_lo > -math.inf:
            rows_in.append(({i: -1.0 for i in pos}, -g_lo))
    cur = c.current_weights(n)
    if cur is not None and (c.max_turnover is not None or c.turnover_penalty > 0):
        plus = add_vars(n, c.turnover_penalty)
        minus = add_vars(n, c.turnover_penalty)
        for i in range(n):
            rows_eq.append(({i: 1.0, plus[i]: -1.0, minus[i]: 1.0}, cur[i]))
        if c.max_turnover is not None:
            rows_in.append(({j: 1.0 for j in plus + minus}, c.max_turnover))
    if c.max_gross is not None:
        if all(v >= 0.0 for v in lo):
            rows_in.append((dict(ones), c.max_gross))
        else:
            gross = add_vars(n)
            for i in range(n):
                rows_in.append(({i: 1.0, gross[i]: -1.0}, 0.0))
                rows_in.append(({i: -1.0, gross[i]: -1.0}, 0.0))
            rows_in.append(({j: 1.0 for j in gross}, c.max_gross))
    if c.max_long is not None or c.max_short is not None:
        longs, shorts = add_vars(n), add_vars(n)
        for i in range(n):
            rows_eq.append(({i: 1.0, longs[i]: -1.0, shorts[i]: 1.0}, 0.0))
        if c.max_long is not None:
            rows_in.append(({j: 1.0 for j in longs}, c.max_long))
        if c.max_short is not None:
            rows_in.append(({j: 1.0 for j in shorts}, c.max_short))
    return cost, lower, upper, rows_in, rows_eq


def _highest(values: Sequence[float], c: Constraints, n: int, names: Sequence[str] | None) -> float:
    """The largest ``values'w`` the linear constraints allow (``inf`` when there is none)."""
    _, lower, upper, rows_in, rows_eq = _linear_constraints(c, n, _names(names, n))
    largest = max(map(abs, values)) or 1.0  # the simplex tolerance is absolute
    model = LPModel()
    for j, (low, high) in enumerate(zip(lower, upper, strict=True)):
        model.add_var(low, high, -values[j] / largest if j < n else 0.0)
    for row, rhs in rows_in:
        model.add_row(row, -math.inf, rhs)
    for row, rhs in rows_eq:
        model.add_row(row, rhs, rhs)
    res = model.solve()
    return -res.objective * largest if res.status == "optimal" else math.inf


def _qp_core(
    h: Matrix,
    lin: Sequence[float],
    c: Constraints,
    n: int,
    names: Sequence[str] | None,
    tol: float,
) -> QPResult:
    if c.needs_general:
        return _general_qp(h, lin, c, n, names, tol)
    lo, up = c.bounds(n)
    return solve_qp(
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


class _NotConverged(ValueError):
    """A QP solve stopped before its optimality conditions held: its point is not used."""


def _converged(res: QPResult, method: str) -> QPResult:
    if not res.converged:
        raise _NotConverged(
            f"{method}: the QP solver did not converge (KKT residual {res.kkt:.1e}), "
            "so no weights are returned"
        )
    return res


def _qp(
    h: Matrix,
    lin: Sequence[float],
    c: Constraints,
    n: int,
    method: str,
    names: Sequence[str] | None,
    tol: float,
    cov: Sequence[Sequence[float]] | None = None,
) -> tuple[Allocation, QPResult]:
    """Solve ``min ½w'Hw − lin'w`` (+ turnover) under ``c``: L2 is folded into ``H``, the
    tracking-error limit is enforced by a Lagrangian search (``cov`` is then the risk matrix),
    everything else by the fast box+budget solver or the general active-set solver.  A solve
    that does not converge raises ``ValueError``."""
    notes: list[str] = []
    if c.l2:
        h = [
            [v + (2.0 * c.l2 if i == j else 0.0) for j, v in enumerate(r)] for i, r in enumerate(h)
        ]
    if c.tracking_error is None:
        res = _converged(_qp_core(h, lin, c, n, names, tol), method)
    else:
        if cov is None:
            raise ValueError("tracking_error needs a covariance matrix")
        res, note = _qp_tracking(h, lin, c, n, names, tol, cov, method)
        res = QPResult(res.x, _objective(h, lin, c, n, res.x), res.kkt, res.iterations,
                       res.polished, res.converged)  # fmt: skip
        notes.append(note)
    alloc = Allocation(
        res.x, _names(names, n), method, c.budget, res.objective, res.converged, res.kkt,
        res.iterations, notes=tuple(notes),
    )  # fmt: skip
    return alloc, res


def _qp_tracking(
    h: Matrix,
    lin: Sequence[float],
    c: Constraints,
    n: int,
    names: Sequence[str] | None,
    tol: float,
    cov: Sequence[Sequence[float]],
    method: str,
    free: QPResult | None = None,
) -> tuple[QPResult, str]:
    """``sqrt((w−b)'Σ(w−b)) ≤ limit`` by bisection on the multiplier ``λ`` of the equivalent
    penalty ``½λ(w−b)'Σ(w−b)`` (tracking error falls monotonically with ``λ``, down to the
    smallest tracking error the other constraints allow, which is solved for first)."""
    bench = c.benchmark_weights(n)
    limit = c.tracking_error
    assert bench is not None and limit is not None
    sigma = [list(r) for r in cov]
    base = replace(c, benchmark=None, tracking_error=None)

    def te(w: Sequence[float]) -> float:
        d = [a - b for a, b in zip(w, bench, strict=True)]
        return math.sqrt(max(quad(sigma, d), 0.0))

    sb = matvec(sigma, bench)

    def at(lam: float) -> QPResult:
        hh = [
            [a + lam * b for a, b in zip(r, s, strict=True)] for r, s in zip(h, sigma, strict=True)
        ]
        ll = [a + lam * b for a, b in zip(lin, sb, strict=True)]
        return _converged(_qp_core(hh, ll, base, n, names, tol), method)

    if limit == 0.0:
        lo_b, up_b = base.bounds(n)
        if any(not lo_b[i] - 1e-12 <= bench[i] <= up_b[i] + 1e-12 for i in range(n)):
            raise InfeasibleError("tracking_error=0: the benchmark violates the weight bounds")
        pinned = replace(base, lower=bench, upper=bench, long_only=False)
        res = _converged(_qp_core(h, lin, pinned, n, names, tol), method)
        return res, "tracking_error=0: weights pinned to the benchmark"
    res = at(0.0) if free is None else free  # the solution without the limit
    if te(res.x) <= limit:
        return res, f"tracking_error limit not binding (te={te(res.x):.3e})"
    closest = _converged(
        _qp_core(sigma, sb, replace(base, turnover_penalty=0.0), n, names, tol), method
    )
    least = te(closest.x)
    if least > limit * (1.0 + 1e-9):
        raise InfeasibleError(
            "tracking_error limit is not attainable under the constraints "
            f"(the smallest tracking error they allow is {least:.6e})"
        )
    if least >= limit * (1.0 - 1e-9):
        return closest, f"tracking_error limit met only by the smallest attainable te={least:.6e}"
    scale = (sum(h[i][i] for i in range(n)) or 1.0) / (sum(sigma[i][i] for i in range(n)) or 1.0)
    lo_lam, hi_lam = 0.0, scale
    best = at(hi_lam)
    for _ in range(80):
        if te(best.x) <= limit:
            break
        lo_lam, hi_lam = hi_lam, hi_lam * 4.0
        best = at(hi_lam)
    else:
        raise InfeasibleError("tracking_error limit is not attainable under the constraints")
    for _ in range(100):
        t = te(best.x)
        if limit - t <= 1e-9 * limit:
            break
        mid = 0.5 * (lo_lam + hi_lam)
        cand = at(mid)
        if te(cand.x) <= limit:
            hi_lam, best = mid, cand
        else:
            lo_lam = mid
    return (
        best,
        f"tracking_error limit enforced by Lagrangian search "
        f"(te={te(best.x):.6e}, lambda={hi_lam:.4g})",
    )


def _cardinal(
    c: Constraints,
    n: int,
    run: Any,
    value: Any,
) -> Allocation:
    """Run ``run(constraints) -> Allocation`` under cardinality / minimum-position constraints
    by branch-and-bound (see :mod:`vietquant.portfolio._cardinality`); ``value`` maps an
    allocation to the number being minimised."""
    lo, up = c.bounds(n)
    base = replace(c, max_assets=None, min_weight=None)

    def solve(lower: list[float], upper: list[float]) -> tuple[float, Any, Allocation]:
        a = run(replace(base, lower=lower, upper=upper))
        return value(a), a.weights, a

    out = solve_cardinality(
        solve, lo, up, max_assets=c.max_assets, min_weight=c.min_weight,
        method=c.cardinality, exact_max=c.cardinality_exact_max,
        node_limit=c.cardinality_nodes,
    )  # fmt: skip
    alloc: Allocation = out.payload
    return replace(alloc, weights=clean_zero(out.weights), notes=alloc.notes + out.notes)


def minimum_variance(
    cov: Sequence[Sequence[float]],
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
    tol: float = 1e-9,
) -> Allocation:
    """``min ½ w'Σw`` (+ turnover) subject to the constraints."""
    n = check_psd(cov)
    c = _constraints(constraints)
    if c.has_cardinality:
        return _cardinal(c, n, lambda cc: minimum_variance(cov, cc, names, tol),
                         lambda a: a.objective)  # fmt: skip
    return _qp([list(r) for r in cov], [0.0] * n, c, n, "min_variance", names, tol, cov)[0]


def _variance_floor(
    cov: Sequence[Sequence[float]],
    mu: Sequence[float],
    floor: float | None,
    c: Constraints,
    names: Sequence[str] | None = None,
    tol: float = 1e-9,
) -> Allocation:
    """The minimum-variance allocation whose expected return is at least ``floor``: the return
    bound is either slack at :func:`minimum_variance` or binding, where the problem is the
    target-return form of :func:`mean_variance`.  Under cardinality limits the bound holds in every
    branch, so a higher floor never gives a lower variance."""
    if c.has_cardinality:
        return _cardinal(c, len(mu), lambda cc: _variance_floor(cov, mu, floor, cc, names, tol),
                         lambda a: 0.5 * quad(cov, a.weights))  # fmt: skip
    a = minimum_variance(cov, c, names, tol)
    if floor is None or dot(a.weights, mu) >= floor - 1e-12 * (1.0 + abs(floor)):
        return a
    try:
        return mean_variance(cov, mu, target_return=floor, constraints=c, names=names, tol=tol)
    except InfeasibleError as exc:
        raise InfeasibleError("infeasible: min_return is not attainable") from exc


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
    n = check_psd(cov)
    m = _check_mu(mu, n)
    c = _constraints(constraints)
    if risk_aversion is not None and target_return is not None:
        raise ValueError("give risk_aversion or target_return, not both")
    if c.has_cardinality:
        return _cardinal(
            c, n,
            lambda cc: mean_variance(cov, mu, risk_aversion=risk_aversion,
                                     target_return=target_return, constraints=cc,
                                     names=names, tol=tol),
            (lambda a: a.objective) if target_return is None
            else (lambda a: 0.5 * quad(cov, a.weights)),
        )  # fmt: skip
    h = [list(r) for r in cov]
    if target_return is None:
        gamma = 1.0 if risk_aversion is None else float(risk_aversion)
        if not (math.isfinite(gamma) and gamma > 0):
            raise ValueError("risk_aversion must be positive and finite")
        return _qp([[gamma * v for v in r] for r in h], m, c, n, "mean_variance", names, tol,
                   cov)[0]  # fmt: skip
    if not math.isfinite(target_return):
        raise ValueError("target_return must be finite")

    def at(theta: float) -> tuple[Allocation, float]:
        a, _ = _qp(h, [theta * v for v in m], c, n, "mean_variance", names, tol, cov)
        return a, dot(a.weights, m)

    base, r0 = at(0.0)
    if abs(r0 - target_return) <= 1e-12 * (1 + abs(target_return)):
        return base
    direction = 1.0 if target_return > r0 else -1.0
    # beyond what the constraints reach, the search would only drive the multiplier to values
    # at which the solver fails: that is infeasibility, not non-convergence
    reach = _highest([direction * v for v in m], c, n, names)
    if direction * target_return > reach + 1e-9 * max(abs(reach), abs(target_return)):
        raise InfeasibleError("target_return is not attainable under the constraints")
    if c.tracking_error is None and direction * target_return >= reach - 1e-7 * abs(reach):
        # at the most the constraints reach, the multiplier of the return grows without bound:
        # put the return among the constraints instead
        risk = [[v + (2.0 * c.l2 if i == j else 0.0) for j, v in enumerate(r)]
                for i, r in enumerate(h)]  # fmt: skip
        floor = min(direction * target_return, reach)
        res = _general_qp(risk, [0.0] * n, c, n, names, tol,
                          at_least=([direction * v for v in m], floor))  # fmt: skip
        _converged(res, "mean_variance")
        return Allocation(res.x, _names(names, n), "mean_variance", c.budget, res.objective,
                          True, res.kkt, res.iterations)  # fmt: skip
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
        raise InfeasibleError("target_return is not attainable under the constraints")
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
    to the QP tolerance).  Other linear constraints (bounds, groups, cash, net, gross, long/short
    caps, hard turnover) use the Charnes–Cooper form ``min ½ y'Σy`` s.t. ``(μ−rf)'y = 1`` and
    every constraint scaled by ``κ ≥ 0``, ``w = y/κ`` (one exact active-set QP).  With a turnover
    penalty, an L2 penalty or a tracking-error limit the Sharpe ratio is maximised over the
    frontier ``argmin ½ w'Σw − θ (μ−rf)'w`` by a geometric scan plus golden-section search in
    ``log θ`` (accuracy ~1e-6 in θ; each evaluation is one QP, solves that do not converge are
    skipped) and the reported ratio ignores any turnover cost.  ``ValueError`` if no allocation
    can have a positive excess return.
    """
    n = check_psd(cov)
    m = [v - risk_free for v in _check_mu(mu, n)]
    c = _constraints(constraints)
    if c.has_cardinality:
        return _cardinal(
            c, n,
            lambda cc: max_sharpe(cov, mu, risk_free=risk_free, constraints=cc, names=names,
                                  tol=tol),
            lambda a: -a.info["sharpe"],
        )  # fmt: skip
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
            raise InfeasibleError("max_sharpe: no asset has a positive excess return")
        big = 1e12
        res = solve_qp(h, m, [0.0] * n, [big] * n, budget=big, cash=True, tol=tol)
        total = sum(res.x)
        if total <= 0:
            raise ValueError("max_sharpe: degenerate solution")
        _converged(res, "max_sharpe")
        w = tuple(c.budget * v / total for v in res.x)
        return Allocation(w, _names(names, n), "max_sharpe", c.budget, None, True,
                          res.kkt, res.iterations, {"sharpe": _sharpe(w, m, h)})  # fmt: skip
    if not (c.turnover_penalty or c.l2 or c.tracking_error is not None):
        try:
            res = _general_qp(h, [0.0] * n, c, n, names, tol, excess=m)
        except InfeasibleError:
            _qp_core([[0.0] * n for _ in range(n)], [0.0] * n, c, n, names, tol)  # names a bad set
            raise InfeasibleError(
                "max_sharpe: no feasible allocation has a positive excess return"
            ) from None
        _converged(res, "max_sharpe")
        return Allocation(res.x, _names(names, n), "max_sharpe", c.budget, None, True, res.kkt,
                          res.iterations, {"sharpe": _sharpe(res.x, m, h)})  # fmt: skip

    def at(theta: float) -> tuple[Allocation | None, float]:
        try:
            a, _ = _qp(h, [theta * v for v in m], c, n, "max_sharpe", names, tol, h)
        except _NotConverged:
            return None, -math.inf
        return a, _sharpe(a.weights, m, h)

    scale = (sum(h[i][i] for i in range(n)) / n) / (max(abs(v) for v in m) or 1.0)
    grid = [(scale * 10.0**j,) + at(scale * 10.0**j) for j in range(-4, 9)]
    top = max(g[2] for g in grid)
    if top == -math.inf:
        raise _NotConverged("max_sharpe: no QP solve on the frontier converged")
    k = next(i for i, g in enumerate(grid) if g[2] >= top - 1e-9 * abs(top))  # first of a plateau
    if grid[k][2] <= 0:
        raise InfeasibleError("max_sharpe: no feasible allocation has a positive excess return")
    a_idx, b_idx = max(k - 1, 0), min(k + 1, len(grid) - 1)
    la, lb = math.log(grid[a_idx][0]), math.log(grid[b_idx][0])
    best_alloc, best_s = grid[k][1], grid[k][2]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1, x2 = lb - phi * (lb - la), la + phi * (lb - la)
    f1, f2 = at(math.exp(x1)), at(math.exp(x2))
    for _ in range(40):
        for alloc, s in (f1, f2):
            if alloc is not None and s > best_s:
                best_alloc, best_s = alloc, s
        tied = abs(f1[1] - f2[1]) <= 1e-9 * max(abs(f1[1]), abs(f2[1]), 1e-300)
        if tied and abs(f1[1] - grid[b_idx][2]) <= 1e-9 * abs(grid[b_idx][2]):
            go_right = False  # flat max-return plateau on the right: the peak is to the left
        elif tied and abs(f1[1] - grid[a_idx][2]) <= 1e-9 * abs(grid[a_idx][2]):
            go_right = True  # flat min-variance plateau on the left
        else:
            go_right = f1[1] < f2[1]
        if go_right:
            la, x1, f1 = x1, x2, f2
            x2 = la + phi * (lb - la)
            f2 = at(math.exp(x2))
        else:
            lb, x2, f2 = x2, x1, f1
            x1 = lb - phi * (lb - la)
            f1 = at(math.exp(x1))
    assert best_alloc is not None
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
    n = check_psd(cov)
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
        f0, t, slope = phi(y), 1.0, dot(grad, step)
        # a decrease below the rounding of phi cannot be seen: then take the Newton step
        blind = slope <= 1e-12 * (1.0 + abs(f0))
        while True:
            cand = [yi - t * di for yi, di in zip(y, step, strict=True)]
            if min(cand) > 0 and (blind or phi(cand) <= f0 - 1e-4 * t * slope):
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
        diag = [float(v) for v in omega if isinstance(v, int | float)]
        om = [[diag[i] if i == j else 0.0 for j in range(k)] for i in range(k)]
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

Optimizer = Callable[..., Allocation]


def _covariance_optimizer(method: str, fn: Callable[..., Allocation]) -> Optimizer:
    def run(
        cov: Sequence[Sequence[float]] | None,
        *,
        mu: Sequence[float] | None = None,
        constraints: Constraints | None = None,
        names: Sequence[str] | None = None,
        returns: Sequence[Sequence[float]] | None = None,
        **options: Any,
    ) -> Allocation:
        if cov is None:
            raise ValueError(f"{method} needs a covariance matrix")
        if method in ("mean_variance", "max_sharpe"):
            if mu is None:
                raise ValueError(f"{method} needs expected returns (mu)")
            return fn(cov, mu, constraints=constraints, names=names, **options)
        if method == "equal_weight":
            check_covariance(cov)
            if options:
                raise ValueError(f"equal_weight takes no options, got {sorted(options)}")
            return fn(names if names is not None else len(cov), constraints)
        if method in ("inverse_volatility", "min_variance"):
            return fn(cov, constraints, names, **options)
        return fn(cov, constraints=constraints, names=names, **options)

    run.__name__ = run.__qualname__ = fn.__name__
    return run


def _scenario_optimizer(method: str) -> Optimizer:
    def run(
        cov: Sequence[Sequence[float]] | None,
        *,
        mu: Sequence[float] | None = None,
        constraints: Constraints | None = None,
        names: Sequence[str] | None = None,
        returns: Sequence[Sequence[float]] | None = None,
        **options: Any,
    ) -> Allocation:
        from vietquant.portfolio import meanrisk

        if returns is None:
            raise ValueError(f"{method} needs the scenario matrix (returns=)")
        if method == "risk_budget":
            if constraints is not None and not constraints.trivial_for_heuristics:
                raise ValueError("risk_budget supports only budget (no other constraints)")
            extra = {"budget": constraints.budget} if constraints is not None else {}
            return meanrisk.risk_budgeting(returns, names=names, **extra, **options)
        if method == "mean_risk":
            return meanrisk.mean_risk(
                returns, mu=mu, constraints=constraints, names=names, **options
            )
        options.setdefault("objective", "min_risk")
        return meanrisk.mean_risk(
            returns, method, mu=mu, constraints=constraints, names=names, **options
        )

    run.__module__ = "vietquant.portfolio.meanrisk"
    run.__name__ = run.__qualname__ = "risk_budgeting" if method == "risk_budget" else "mean_risk"
    return run


@cache
def _builtin_optimizers() -> dict[str, Optimizer]:
    from vietquant.portfolio.meanrisk import SCENARIO_OPTIMIZERS

    on_covariance = {
        "equal_weight": equal_weight,
        "inverse_volatility": inverse_volatility,
        "min_variance": minimum_variance,
        "mean_variance": mean_variance,
        "max_sharpe": max_sharpe,
        "risk_parity": risk_parity,
        "hrp": hierarchical_risk_parity,
    }
    return {
        **{name: _covariance_optimizer(name, fn) for name, fn in on_covariance.items()},
        **{name: _scenario_optimizer(name) for name in SCENARIO_OPTIMIZERS},
    }


optimizers: Registry[Optimizer] = Registry(
    "optimizer",
    "vietquant.optimizers",
    callable,
    "a callable optimizer(cov, *, mu, constraints, names, returns, **options) -> "
    "vietquant.portfolio.Allocation: cov is the N x N covariance (None when the caller has "
    "only scenarios), mu the expected returns or None, constraints a Constraints or None, "
    "names the asset names or None, returns the T x N return rows or None",
    _builtin_optimizers,
    usage="optimize(N, cov, mu=..., constraints=..., names=..., returns=..., **options); "
    'config "optimizer": N of optimized_portfolio (a plugged-in optimizer gets the estimated '
    "covariance, the sample-mean mu, the lookback returns and the budget and bound "
    "constraints); apply_weights(multi, weights=N)",
)


def optimize(
    method: str,
    cov: Sequence[Sequence[float]] | None = None,
    *,
    mu: Sequence[float] | None = None,
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
    returns: Sequence[Sequence[float]] | None = None,
    **options: Any,
) -> Allocation:
    """Run a named optimiser of the :data:`optimizers` slot (the built-ins are
    :data:`OPTIMIZERS` and the scenario optimisers below); ``options`` are forwarded to it
    (``risk_aversion``/``target_return``, ``risk_free``, ``linkage``, ``budgets``, ``tol``).
    Expected returns ``mu`` are required by ``mean_variance`` and ``max_sharpe`` only.

    The scenario optimisers of :data:`vietquant.portfolio.meanrisk.SCENARIO_OPTIMIZERS`
    (``mean_risk``, ``min_cvar``, ``min_mad``, ``min_semi_mad``, ``min_cdar``, ``min_worst``,
    ``min_evar``, ``min_mdd``, ``min_gmd``, ``risk_budget``) take the scenario matrix as
    ``returns`` (``cov`` is not used); ``mean_risk`` and ``risk_budget`` read ``measure`` (and
    ``objective``, ``level``, ...) from ``options``.

    One rule for every method (and so for the ``optimized_portfolio`` strategy): an allocation
    whose solver did not converge is not returned, ``ValueError`` is raised.  A direct call to the
    optimiser function (``risk_budgeting``, ``mean_risk``, ...) returns it with
    ``converged=False`` and the reason in ``notes``."""
    out = optimizers.get(method)(
        cov, mu=mu, constraints=constraints, names=names, returns=returns, **options
    )
    if not out.converged:
        why = "; ".join(out.notes) or "the solver stopped before reaching its tolerance"
        raise ValueError(f"{method}: the optimiser did not converge, no weights are used ({why})")
    return out
