"""Bounded-variable simplex linear-programming solver (stdlib; NumPy accelerates big tableaus).

Solves ``min c'x`` subject to row constraints ``lo_i ≤ a_i'x ≤ hi_i`` and variable bounds
``l_j ≤ x_j ≤ u_j`` (either side may be infinite).  The method is the two-phase *bounded* simplex
on a dense tableau: nonbasic variables sit at a bound (or at 0 when free), so bounds never become
extra rows, a nonbasic variable can flip between its bounds without a pivot, and ranged rows cost
one bounded slack.  Phase I minimises the artificial infeasibility from a crash basis that uses
every usable slack; Dantzig pricing with a Harris two-pass ratio test; Bland's rule takes over
after a run of degenerate pivots, so the method terminates.

Every result carries its own optimality certificate computed from the *original* data (not the
tableau): primal row/bound violation, the row duals ``y`` and reduced costs, the sign conditions
that make them dual feasible, and the stationarity residual ``c − A'y − d``.  ``LPResult.kkt`` is
the maximum of those, so ``kkt <= tol`` means the point is optimal to that tolerance.

The tableau is ``m × (n + slacks + artificials)``; each pivot costs one pass over it, so a CVaR
problem with 250 scenarios solves in seconds with NumPy and in minutes in pure Python.  NumPy is
used automatically when importable (``backend="auto"``) and the tableau is large; the pure-Python
path gives identical answers.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = ["INF", "LPModel", "LPResult", "solve_lp"]

INF = math.inf


@dataclass(frozen=True, slots=True)
class LPResult:
    """Outcome of an LP solve.

    ``status`` is ``optimal``, ``infeasible``, ``unbounded`` or ``iteration_limit``.  ``y`` holds
    one dual per row (derivative of the objective with respect to the active bound of that row;
    0 for a row that is not binding) and ``reduced_costs`` one per variable, both in the sign
    convention of the *requested* sense (``maximize`` flips them).  ``primal_residual`` is the
    worst row or bound violation, ``dual_residual`` the worst dual sign violation, and ``kkt`` the
    maximum of those and the stationarity residual ``|c − A'y − d|``.
    """

    x: tuple[float, ...]
    objective: float
    status: str
    iterations: int
    primal_residual: float
    dual_residual: float
    kkt: float
    y: tuple[float, ...]
    reduced_costs: tuple[float, ...]
    backend: str

    @property
    def optimal(self) -> bool:
        return self.status == "optimal"


class LPModel:
    """Incremental LP builder: variables with bounds and cost, sparse rows with two-sided bounds."""

    def __init__(self) -> None:
        self.lower: list[float] = []
        self.upper: list[float] = []
        self.cost: list[float] = []
        self.rows: list[tuple[dict[int, float], float, float]] = []
        # variables / rows that ``solve(perturb=...)`` may relax (all of them when both are empty)
        self.soft_vars: set[int] = set()
        self.soft_rows: set[int] = set()

    @property
    def n_vars(self) -> int:
        return len(self.cost)

    def add_var(self, lower: float = 0.0, upper: float = INF, cost: float = 0.0) -> int:
        """Add a variable; returns its index."""
        if math.isnan(lower) or math.isnan(upper) or not math.isfinite(cost):
            raise ValueError("variable bounds must not be NaN and cost must be finite")
        self.lower.append(float(lower))
        self.upper.append(float(upper))
        self.cost.append(float(cost))
        return len(self.cost) - 1

    def add_vars(
        self, count: int, lower: float = 0.0, upper: float = INF, cost: float = 0.0
    ) -> list[int]:
        return [self.add_var(lower, upper, cost) for _ in range(count)]

    def add_row(self, coeffs: Mapping[int, float], lower: float = -INF, upper: float = INF) -> int:
        """Add ``lower ≤ Σ coeffs[j]·x_j ≤ upper``; returns the row index."""
        if math.isnan(lower) or math.isnan(upper):
            raise ValueError("row bounds must not be NaN")
        clean: dict[int, float] = {}
        for j, v in coeffs.items():
            if not 0 <= j < len(self.cost):
                raise ValueError(f"row references unknown variable {j}")
            if not math.isfinite(v):
                raise ValueError("row coefficients must be finite")
            if v != 0.0:
                clean[j] = clean.get(j, 0.0) + float(v)
        self.rows.append((clean, float(lower), float(upper)))
        return len(self.rows) - 1

    def copy(self) -> LPModel:
        out = LPModel()
        out.lower, out.upper, out.cost = list(self.lower), list(self.upper), list(self.cost)
        out.rows = list(self.rows)
        out.soft_vars, out.soft_rows = set(self.soft_vars), set(self.soft_rows)
        return out

    def solve(
        self,
        *,
        maximize: bool = False,
        tol: float = 1e-9,
        max_iter: int | None = None,
        backend: str = "auto",
        perturb: float = 0.0,
    ) -> LPResult:
        """Solve the model.  ``perturb > 0`` widens every finite variable/slack bound by a random
        amount of about ``perturb · (1 + |bound|)`` (fixed seed) before solving (only the
        variables in ``soft_vars`` and slacks of ``soft_rows`` when those are set), which breaks the
        ties that make highly degenerate programmes (drawdown LPs) stall; the returned point may
        then violate a bound or row by that much (reported in ``primal_residual``) and its
        objective differs by the same order.  Equality rows are never perturbed."""
        return _solve_model(self, maximize, tol, max_iter, backend, perturb)


def solve_lp(
    c: Sequence[float],
    *,
    a_ub: Sequence[Sequence[float]] | None = None,
    b_ub: Sequence[float] | None = None,
    a_eq: Sequence[Sequence[float]] | None = None,
    b_eq: Sequence[float] | None = None,
    lower: float | Sequence[float] = 0.0,
    upper: float | Sequence[float] = INF,
    maximize: bool = False,
    tol: float = 1e-9,
    max_iter: int | None = None,
    backend: str = "auto",
    perturb: float = 0.0,
) -> LPResult:
    """Dense-matrix front end: ``min c'x`` s.t. ``A_ub x ≤ b_ub``, ``A_eq x = b_eq``,
    ``lower ≤ x ≤ upper`` (scalars broadcast; defaults ``x ≥ 0``)."""
    n = len(c)
    model = LPModel()
    lo = [float(lower)] * n if isinstance(lower, int | float) else [float(v) for v in lower]
    up = [float(upper)] * n if isinstance(upper, int | float) else [float(v) for v in upper]
    if len(lo) != n or len(up) != n:
        raise ValueError("lower and upper must match the number of variables")
    for j in range(n):
        model.add_var(lo[j], up[j], float(c[j]))
    for a, b, kind in ((a_ub, b_ub, "ub"), (a_eq, b_eq, "eq")):
        if a is None:
            continue
        if b is None or len(a) != len(b):
            raise ValueError(f"b_{kind} must match the rows of a_{kind}")
        for row, rhs in zip(a, b, strict=True):
            if len(row) != n:
                raise ValueError("constraint rows must have one coefficient per variable")
            coeffs = {j: float(v) for j, v in enumerate(row)}
            if kind == "ub":
                model.add_row(coeffs, -INF, float(rhs))
            else:
                model.add_row(coeffs, float(rhs), float(rhs))
    return model.solve(
        maximize=maximize, tol=tol, max_iter=max_iter, backend=backend, perturb=perturb
    )


# ----------------------------------------------------------------------------------------
# Simplex core
# ----------------------------------------------------------------------------------------

_LOWER, _UPPER, _FREE = 0, 1, 2
_PIVOT_TOL = 1e-12


def _numpy() -> object | None:
    try:
        import numpy
    except ImportError:
        return None
    return numpy


class _Simplex:
    """Dense-tableau bounded simplex on ``A x = b`` with bounds (rows already in equality form)."""

    def __init__(
        self,
        a: list[list[float]],
        b: list[float],
        lb: list[float],
        ub: list[float],
        slack: list[tuple[int, float] | None],
        tol: float,
        backend: str,
    ) -> None:
        m = len(a)
        n = len(lb)
        self.m, self.n, self.tol = m, n, tol
        x = [lb[j] if lb[j] > -INF else (ub[j] if ub[j] < INF else 0.0) for j in range(n)]
        self.st = [_LOWER if lb[j] > -INF else (_UPPER if ub[j] < INF else _FREE) for j in range(n)]
        basis = [-1] * m
        factor = [1.0] * m
        art_rows: list[int] = []
        art_sign: list[float] = []
        for i in range(m):
            r = b[i] - sum(v * x[j] for j, v in enumerate(a[i]) if v != 0.0)
            placed = False
            if slack[i] is not None:
                s, sg = slack[i]  # type: ignore[misc]
                v = x[s] + sg * r
                slack_tol = 1e-12 * (1.0 + abs(v))
                if lb[s] - slack_tol <= v <= ub[s] + slack_tol:
                    basis[i] = s
                    factor[i] = sg
                    x[s] = min(max(v, lb[s]), ub[s])
                    placed = True
            if not placed:
                sign = 1.0 if r >= 0.0 else -1.0
                art_rows.append(i)
                art_sign.append(sign)
                factor[i] = sign
                basis[i] = n + len(art_rows) - 1
        self.n_art = len(art_rows)
        total = n + self.n_art
        self.total = total
        rows: list[list[float]] = []
        for i in range(m):
            row = [factor[i] * v for v in a[i]] + [0.0] * self.n_art + [factor[i] * b[i]]
            rows.append(row)
        for k, i in enumerate(art_rows):
            rows[i][n + k] = 1.0
        self.art_rows, self.art_sign = art_rows, art_sign
        self.lb = list(lb) + [0.0] * self.n_art
        self.ub = list(ub) + [INF] * self.n_art
        self.st += [_LOWER] * self.n_art
        # artificials of rows that start basic carry their value
        self.x = x + [0.0] * self.n_art
        for k, i in enumerate(art_rows):
            r = b[i] - sum(v * x[j] for j, v in enumerate(a[i]) if v != 0.0)
            self.x[n + k] = abs(r)
        self.basis = basis
        # a basic value is rounded in proportion to the right-hand sides it is computed from
        self.reach = 1.0 + max(map(abs, b), default=0.0)
        self.is_basic = [False] * total
        for j in basis:
            self.is_basic[j] = True
        self.np = None
        if backend not in ("auto", "numpy", "python"):
            raise ValueError("backend must be 'auto', 'numpy' or 'python'")
        if m > 0 and (backend == "numpy" or (backend == "auto" and m * total > 3000)):
            self.np = _numpy()
            if self.np is None and backend == "numpy":
                raise ImportError("backend='numpy' needs NumPy; install the 'fast' extra")
        self.M = self.np.array(rows, dtype=float) if self.np is not None else rows  # type: ignore[attr-defined]
        # the original rows: the tableau of any basis is rebuilt from them, so that rounding
        # errors do not accumulate over pivots (see ``_refactor``)
        self.base = self.M.copy() if self.np is not None else [row[:] for row in rows]  # type: ignore[attr-defined]
        self.refactor_every = max(50, m)
        self.cost: list[float] = []
        self.d: object = []
        self.iterations = 0

    # -- tableau helpers -------------------------------------------------------------

    def _set_costs(self, cost: list[float]) -> None:
        """Reduced costs ``d = c − c_B' B⁻¹A`` (length ``total + 1``; last entry unused)."""
        if self.np is not None:
            np = self.np
            c = np.array(cost + [0.0], dtype=float)  # type: ignore[attr-defined]
            cb = np.array([cost[j] for j in self.basis], dtype=float)  # type: ignore[attr-defined]
            self.d = c - cb @ self.M if self.m else c
        else:
            d = cost + [0.0]
            for i, j in enumerate(self.basis):
                cb = cost[j]
                if cb != 0.0:
                    row = self.M[i]
                    d = [a - cb * b for a, b in zip(d, row, strict=True)]
            self.d = d

    def _column(self, j: int) -> list[float]:
        if self.np is not None:
            return self.M[:, j].tolist()  # type: ignore[index]
        return [row[j] for row in self.M]  # type: ignore[union-attr]

    def _d_list(self) -> list[float]:
        return self.d.tolist() if self.np is not None else self.d  # type: ignore[attr-defined,return-value]

    def _pivot(self, r: int, j: int) -> None:
        if self.np is not None:
            np = self.np
            pv = self.M[r, j]  # type: ignore[index]
            prow = self.M[r] / pv  # type: ignore[index]
            col = self.M[:, j].copy()  # type: ignore[index]
            col[r] = 0.0
            idx = np.nonzero(col)[0]  # type: ignore[attr-defined]
            if idx.size:
                self.M[idx] -= np.outer(col[idx], prow)  # type: ignore[index,attr-defined]
            self.M[r] = prow  # type: ignore[index]
            self.M[:, j] = 0.0  # type: ignore[index]
            self.M[r, j] = 1.0  # type: ignore[index]
            f = self.d[j]  # type: ignore[index]
            if f != 0.0:
                self.d = self.d - f * prow  # type: ignore[operator]
                self.d[j] = 0.0  # type: ignore[index]
            return
        M = self.M
        prow = M[r]
        inv = 1.0 / prow[j]
        prow = [v * inv for v in prow]
        prow[j] = 1.0
        M[r] = prow  # type: ignore[index]
        for i in range(len(M)):  # type: ignore[arg-type]
            if i == r:
                continue
            row = M[i]  # type: ignore[index]
            f = row[j]
            if f != 0.0:
                new = [a - f * b for a, b in zip(row, prow, strict=True)]
                new[j] = 0.0
                M[i] = new  # type: ignore[index]
        f = self.d[j]  # type: ignore[index]
        if f != 0.0:
            d = [a - f * b for a, b in zip(self.d, prow, strict=True)]  # type: ignore[arg-type]
            d[j] = 0.0
            self.d = d

    def _refactor(self) -> bool:
        """Rebuild the tableau ``B⁻¹ [A | b]`` of the current basis from the original rows
        (Gauss-Jordan with partial pivoting), then the reduced costs and the basic values.
        ``False`` (tableau kept) if the basis is numerically singular."""
        m = self.m
        if m == 0:
            return True
        basis = self.basis
        if self.np is not None:
            np = self.np
            base = self.base
            try:
                fresh = np.linalg.solve(base[:, basis], base)  # type: ignore[index]
            except np.linalg.LinAlgError:  # type: ignore[attr-defined]
                return False
            if not np.isfinite(fresh).all():  # type: ignore[attr-defined]
                return False
            fresh[:, basis] = np.eye(m)  # type: ignore[attr-defined]
            self.M = fresh
        else:
            aug = [row[:] for row in self.base]  # type: ignore[union-attr]
            for k, j in enumerate(basis):
                p = max(range(k, m), key=lambda r: abs(aug[r][j]))
                scale = max(abs(row[j]) for row in self.base)  # type: ignore[union-attr]
                pv = aug[p][j]
                if abs(pv) <= 1e-12 * scale:
                    return False
                aug[k], aug[p] = aug[p], aug[k]
                prow = [v / pv for v in aug[k]]
                aug[k] = prow
                for r in range(m):
                    f = aug[r][j]
                    if r != k and f != 0.0:
                        aug[r] = [a - f * b for a, b in zip(aug[r], prow, strict=True)]
            for k, j in enumerate(basis):
                for r in range(m):
                    aug[r][j] = 1.0 if r == k else 0.0
            self.M = aug
        self._set_costs(self.cost)
        self._refresh()
        return True

    def _refresh(self) -> None:
        """Recompute basic values from the nonbasic ones (removes accumulated drift)."""
        nz = [j for j in range(self.total) if not self.is_basic[j] and self.x[j] != 0.0]
        last = self.total
        for i, j in enumerate(self.basis):
            if self.np is not None:
                row = self.M[i]  # type: ignore[index]
                value = float(row[last]) - sum(float(row[k]) * self.x[k] for k in nz)
            else:
                row = self.M[i]  # type: ignore[index]
                value = row[last] - sum(row[k] * self.x[k] for k in nz)
            self.x[j] = value

    # -- iteration -------------------------------------------------------------------

    def run(self, cost: list[float], max_iter: int) -> str:
        """Simplex iterations on ``cost``.  The tableau is rebuilt from the original rows every
        ``refactor_every`` pivots and before any verdict (optimal, unbounded) or small pivot that
        rests on pivots made since the last rebuild, so the decisions use an accurate tableau."""
        tol = self.tol
        self.cost = cost
        self._set_costs(cost)
        stall = 0
        since = 0  # pivots since the tableau was last rebuilt from the original rows
        while True:
            if self.iterations >= max_iter:
                return "iteration_limit"
            d = self._d_list()
            # Bland's rule is slow and leaves only when the stall ends: a stall shorter than
            # one basis is ordinary degeneracy, not a cycle
            bland = stall > max(40, self.m)
            enter, direction, best = -1, 0, 0.0
            for j in range(self.total):
                if self.is_basic[j] or self.lb[j] == self.ub[j]:
                    continue
                dj = d[j]
                st = self.st[j]
                if st == _LOWER and dj < -tol:
                    score, dr = -dj, 1
                elif st == _UPPER and dj > tol:
                    score, dr = dj, -1
                elif st == _FREE and abs(dj) > tol:
                    score, dr = abs(dj), (1 if dj < 0 else -1)
                else:
                    continue
                if bland:
                    enter, direction = j, dr
                    break
                if score > best:
                    enter, direction, best = j, dr, score
            if enter < 0:
                if since and self._refactor():
                    since = 0
                    continue
                repaired = self._dual_pivot()
                if repaired is None:
                    return "optimal"
                if not repaired:
                    return "infeasible"
                self.iterations += 1
                since += 1
                continue
            col = self._column(enter)
            t, leave, to_upper = self._ratio(enter, direction, col, bland)
            if since and (t == INF or (leave >= 0 and abs(col[leave]) < 1e-7 * max(map(abs, col)))):
                if self._refactor():
                    since = 0
                    continue
            if t == INF:
                return "unbounded"
            self.iterations += 1
            stall = stall + 1 if t <= 1e-12 else 0
            step = direction * t
            if step != 0.0:
                for i, j in enumerate(self.basis):
                    a = col[i]
                    if a != 0.0:
                        self.x[j] -= step * a
            if leave < 0:  # bound flip of the entering variable
                if direction > 0:
                    self.x[enter], self.st[enter] = self.ub[enter], _UPPER
                else:
                    self.x[enter], self.st[enter] = self.lb[enter], _LOWER
                continue
            self.x[enter] += step
            out = self.basis[leave]
            if to_upper:
                self.x[out], self.st[out] = self.ub[out], _UPPER
            else:
                self.x[out], self.st[out] = self.lb[out], _LOWER
            self.is_basic[out] = False
            self.is_basic[enter] = True
            self.basis[leave] = enter
            self._pivot(leave, enter)
            since += 1
            if since >= self.refactor_every and self._refactor():
                since = 0

    def _dual_pivot(self) -> bool | None:
        """One dual simplex pivot that puts the basic variable furthest outside its bounds back on
        the bound (rounding in an ill-conditioned basis can leave it outside, which only the
        rebuilt tableau shows).  ``None`` when every basic value is within bounds, ``False`` when
        no variable can move it: the constraints admit no point."""
        worst, row, upper = 0.0, -1, False
        for i, j in enumerate(self.basis):
            v = self.x[j]
            for bound, miss, at_upper in ((self.lb[j], self.lb[j] - v, False),
                                          (self.ub[j], v - self.ub[j], True)):  # fmt: skip
                if miss > worst and miss > 1e-7 * max(1.0 + abs(bound), self.reach):
                    worst, row, upper = miss, i, at_upper
        if row < 0:
            return None
        line = self.M[row].tolist() if self.np is not None else self.M[row]  # type: ignore[union-attr,index]
        d = self._d_list()
        enter, best, size = -1, INF, 0.0
        for j in range(self.total):
            alpha = line[j]
            if self.is_basic[j] or self.lb[j] == self.ub[j] or abs(alpha) <= 1e-9:
                continue
            # the basic value changes by -alpha per unit of x_j: up to leave a lower bound
            direction = 1 if (alpha < 0.0) != upper else -1
            st = self.st[j]
            if (st == _LOWER and direction < 0) or (st == _UPPER and direction > 0):
                continue
            ratio = abs(d[j]) / abs(alpha)
            if ratio < best - 1e-12 or (ratio <= best + 1e-12 and abs(alpha) > size):
                enter, best, size = j, ratio, abs(alpha)
        if enter < 0:
            return False
        out = self.basis[row]
        self.x[out], self.st[out] = (self.ub[out], _UPPER) if upper else (self.lb[out], _LOWER)
        self.is_basic[out] = False
        self.is_basic[enter] = True
        self.basis[row] = enter
        self._pivot(row, enter)
        self._refresh()
        return True

    def _ratio(
        self, enter: int, direction: int, col: list[float], bland: bool
    ) -> tuple[float, int, bool]:
        """Largest step ``t ≥ 0``; returns ``(t, leaving row or -1 for a flip, hits upper)``."""
        flip = self.ub[enter] - self.lb[enter]
        cand: list[tuple[float, int, bool, float]] = []
        harris = INF
        slack = 1e-9
        for i, j in enumerate(self.basis):
            alpha = col[i] * direction
            if abs(alpha) <= _PIVOT_TOL:
                continue
            xj = self.x[j]
            if alpha > 0.0:  # basic var decreases
                if self.lb[j] == -INF:
                    continue
                gap = max(xj - self.lb[j], 0.0)
                harris = min(harris, (gap + slack) / alpha)
                cand.append((gap / alpha, i, False, abs(alpha)))
            else:  # increases
                if self.ub[j] == INF:
                    continue
                gap = max(self.ub[j] - xj, 0.0)
                harris = min(harris, (gap + slack) / -alpha)
                cand.append((gap / -alpha, i, True, abs(alpha)))
        if not cand:
            return (flip, -1, False) if flip < INF else (INF, -1, False)
        if bland:
            tmin = min(c[0] for c in cand)
            pick = min((c for c in cand if c[0] <= tmin + 1e-12), key=lambda c: self.basis[c[1]])
        else:
            pick = max((c for c in cand if c[0] <= harris), key=lambda c: c[3])
        t = max(pick[0], 0.0)
        if flip <= t:
            return flip, -1, False
        return t, pick[1], pick[2]


def _solve_model(
    model: LPModel,
    maximize: bool,
    tol: float,
    max_iter: int | None,
    backend: str,
    perturb: float = 0.0,
) -> LPResult:
    n = len(model.cost)
    sense = -1.0 if maximize else 1.0
    cost = [sense * c for c in model.cost]
    for j in range(n):
        if model.lower[j] > model.upper[j]:
            return _failed("infeasible", n, len(model.rows), "python")
    # equality form: struct columns then one slack per inequality row
    rows_info: list[tuple[dict[int, float], float, float]] = []
    keep: list[int] = []
    for i, (coeffs, lo, hi) in enumerate(model.rows):
        if lo > hi:
            return _failed("infeasible", n, len(model.rows), "python")
        if lo == -INF and hi == INF:
            continue
        keep.append(i)
        rows_info.append((coeffs, lo, hi))
    n_slack = sum(1 for _, lo, hi in rows_info if lo != hi)
    ncols = n + n_slack
    a: list[list[float]] = []
    b: list[float] = []
    lb = list(model.lower) + [0.0] * n_slack
    ub = list(model.upper) + [INF] * n_slack
    slack: list[tuple[int, float] | None] = []
    k = n
    soft_slacks: set[int] = set()
    for r_idx, (coeffs, lo, hi) in enumerate(rows_info):
        row = [0.0] * ncols
        if keep[r_idx] in model.soft_rows and lo != hi:
            soft_slacks.add(k)
        for j, v in coeffs.items():
            row[j] = v
        if lo == hi:
            b.append(lo)
            slack.append(None)
        elif hi < INF:
            row[k] = 1.0
            if lo > -INF:
                ub[k] = hi - lo
            b.append(hi)
            slack.append((k, 1.0))
            k += 1
        else:
            row[k] = -1.0
            b.append(lo)
            slack.append((k, -1.0))
            k += 1
        a.append(row)
    if perturb > 0.0:
        jitter = random.Random(20240607)
        everything = not model.soft_vars and not model.soft_rows
        for j in range(len(lb)):
            if lb[j] < ub[j] and (everything or j in model.soft_vars or j in soft_slacks):
                if lb[j] > -INF:
                    lb[j] -= perturb * (1.0 + abs(lb[j])) * (0.5 + jitter.random())
                if ub[j] < INF:
                    ub[j] += perturb * (1.0 + abs(ub[j])) * (0.5 + jitter.random())
    sim = _Simplex(a, b, lb, ub, slack, tol, backend)
    m = len(a)
    limit = max_iter if max_iter is not None else 40 * (m + sim.total) + 20000
    status = "optimal"
    if sim.n_art:
        phase1 = [0.0] * ncols + [1.0] * sim.n_art
        status = sim.run(phase1, limit)
        sim._refresh()
        infeas = sum(sim.x[ncols + q] for q in range(sim.n_art))
        scale = 1.0 + max((abs(v) for v in b), default=0.0)
        if status == "optimal" and infeas > 1e-7 * scale:
            status = "infeasible"
        if status == "optimal":
            for q in range(sim.n_art):
                j = ncols + q
                sim.ub[j] = 0.0
                if not sim.is_basic[j]:
                    sim.x[j] = 0.0
    if status == "optimal":
        status = sim.run(cost + [0.0] * (n_slack + sim.n_art), limit)
        sim._refresh()
    x = [min(max(v, model.lower[j]), model.upper[j]) if abs(v) < INF else v
         for j, v in enumerate(sim.x[:n])]  # fmt: skip
    # row duals from the unit column of each kept row
    d = sim._d_list()
    y_kept: list[float] = []
    for pos, row_slack in enumerate(slack):
        if row_slack is not None:
            col, sg = row_slack
            y_kept.append(-d[col] / sg)
        else:
            q = sim.art_rows.index(pos)
            y_kept.append(-d[ncols + q] / sim.art_sign[q])
    y_full = [0.0] * len(model.rows)
    for pos, i in enumerate(keep):
        y_full[i] = y_kept[pos]
    result = _certificate(model, cost, x, y_full, status, sim.iterations, tol, sim.np is not None)
    if maximize:
        result = LPResult(
            result.x, -result.objective if math.isfinite(result.objective) else result.objective,
            result.status, result.iterations, result.primal_residual, result.dual_residual,
            result.kkt, tuple(-v for v in result.y), tuple(-v for v in result.reduced_costs),
            result.backend,
        )  # fmt: skip
    return result


def _failed(status: str, n: int, m: int, backend: str) -> LPResult:
    nan = math.nan
    return LPResult((nan,) * n, nan, status, 0, math.inf, math.inf, math.inf, (0.0,) * m,
                    (0.0,) * n, backend)  # fmt: skip


def _certificate(
    model: LPModel,
    cost: list[float],
    x: list[float],
    y: list[float],
    status: str,
    iterations: int,
    tol: float,
    numpy_used: bool,
) -> LPResult:
    """Optimality residuals from the original data (``cost`` is the minimisation cost)."""
    n = len(x)
    primal = 0.0
    for j in range(n):
        primal = max(primal, model.lower[j] - x[j], x[j] - model.upper[j])
    act: list[float] = []
    for coeffs, lo, hi in model.rows:
        a = math.fsum(v * x[j] for j, v in coeffs.items())
        act.append(a)
        primal = max(primal, lo - a, a - hi)
    s = list(cost)
    for (coeffs, _, _), yi in zip(model.rows, y, strict=True):
        if yi != 0.0:
            for j, v in coeffs.items():
                s[j] -= yi * v
    scale = 1.0 + max((abs(v) for v in cost), default=0.0)
    dual = 0.0
    for (_, lo, hi), a, yi in zip(model.rows, act, y, strict=True):
        at_lo = a <= lo + 1e-7 * (1 + abs(lo)) if lo > -INF else False
        at_hi = a >= hi - 1e-7 * (1 + abs(hi)) if hi < INF else False
        if at_lo and at_hi:
            continue
        if at_hi:
            dual = max(dual, yi)
        elif at_lo:
            dual = max(dual, -yi)
        else:
            dual = max(dual, abs(yi))
    for j in range(n):
        at_lo = (
            x[j] <= model.lower[j] + 1e-9 * (1 + abs(model.lower[j]))
            if model.lower[j] > -INF
            else False
        )
        at_up = (
            x[j] >= model.upper[j] - 1e-9 * (1 + abs(model.upper[j]))
            if model.upper[j] < INF
            else False
        )
        if at_lo and at_up:
            continue
        if at_lo:
            dual = max(dual, -s[j])
        elif at_up:
            dual = max(dual, s[j])
        else:
            dual = max(dual, abs(s[j]))
    primal_rel = primal
    dual_rel = dual / scale
    objective = math.fsum(c * v for c, v in zip(cost, x, strict=True))
    kkt = max(primal_rel, dual_rel)
    return LPResult(
        tuple(x), objective, status, iterations, primal_rel, dual_rel, kkt, tuple(y), tuple(s),
        "numpy" if numpy_used else "python",
    )  # fmt: skip
