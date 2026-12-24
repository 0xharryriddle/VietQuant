"""Box + budget quadratic programme solver (stdlib only).

Solves  ``min  ½ x'Hx − c'x + τ Σ|x_i − w0_i|``  subject to

* ``lower ≤ x ≤ upper``,
* ``Σ x = budget`` (or ``Σ x ≤ budget`` when ``cash=True``),
* optionally ``Σ|x_i| ≤ max_gross``,

for symmetric positive semidefinite ``H``.  Method: accelerated proximal gradient (FISTA with
gradient restart).  The prox of the box, budget, turnover and gross terms is separable up to
scalar multipliers found by safeguarded Newton/bisection, so every iterate is feasible.  Whenever
the active set looks settled, an *active-set polish* solves the equality-constrained KKT system
on the free variables with a Cholesky factorisation; its answer is accepted only if the final
KKT residual (stationarity + primal feasibility, with optimal multipliers, see
:func:`kkt_residual`) is below ``tol``.  The polish makes results exact to ~1e-12 when the
active set is identified; otherwise the proximal-gradient iterate (typically 1e-6..1e-9) is
returned and ``QPResult.converged`` is ``False`` if ``tol`` was not met.  With a *binding* gross
constraint (``Σ|x| ≤ max_gross`` with shorts) the polish is skipped, so ``tol`` is floored at 1e-8.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.numerics.linalg import (
    LinAlgError,
    _lu,
    _lu_solve,
    cho_solve,
    cholesky,
    dot,
    matvec,
    power_iteration_max,
    solve,
)

_EPS = 1e-9  # classification tolerance for "at a bound / at a kink"


class InfeasibleError(ValueError):
    """No portfolio satisfies the constraints (or reaches the required return)."""


@dataclass(frozen=True, slots=True)
class QPResult:
    x: tuple[float, ...]
    objective: float
    kkt: float
    iterations: int
    polished: bool
    converged: bool


@dataclass(frozen=True, slots=True)
class _Problem:
    h: Sequence[Sequence[float]]
    c: Sequence[float]
    lower: list[float]
    upper: list[float]
    budget: float
    cash: bool
    tau: float
    w0: list[float]
    gross: float | None

    @property
    def n(self) -> int:
        return len(self.c)

    def objective(self, x: Sequence[float]) -> float:
        value = 0.5 * dot(x, matvec(self.h, x)) - dot(self.c, x)
        if self.tau:
            value += self.tau * sum(abs(a - b) for a, b in zip(x, self.w0, strict=True))
        return value


def solve_qp(
    h: Sequence[Sequence[float]],
    c: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    budget: float,
    cash: bool = False,
    tau: float = 0.0,
    w0: Sequence[float] | None = None,
    max_gross: float | None = None,
    tol: float = 1e-9,
    max_iter: int = 20000,
) -> QPResult:
    n = len(c)
    if len(h) != n or len(lower) != n or len(upper) != n:
        raise ValueError("H, c, lower and upper must agree in size")
    lo, up = [float(v) for v in lower], [float(v) for v in upper]
    for i in range(n):
        if not lo[i] <= up[i]:
            raise ValueError(f"lower bound exceeds upper bound for asset {i}")
    if not (math.isfinite(tau) and tau >= 0.0):
        raise ValueError("turnover penalty must be finite and nonnegative")
    base = [float(v) for v in w0] if w0 is not None else [0.0] * n
    if len(base) != n:
        raise ValueError("current weights must have one entry per asset")
    gross = max_gross
    if gross is not None and all(v >= 0.0 for v in lo):
        # long-only: gross == sum, so it is just a tighter budget
        if cash:
            budget = min(budget, gross)
        elif budget > gross + 1e-12:
            raise InfeasibleError("max_gross is below the budget: no feasible portfolio")
        gross = None
    if sum(lo) > budget + 1e-12:
        raise InfeasibleError("infeasible: lower bounds sum above the budget")
    if not cash and sum(up) < budget - 1e-12:
        raise InfeasibleError("infeasible: upper bounds sum below the budget")
    if gross is not None:
        _check_gross_feasible(lo, up, budget, cash, gross)
    p = _Problem(h, [float(v) for v in c], lo, up, float(budget), cash, tau, base, gross)
    if gross is not None:
        tol = max(tol, 1e-8)
    return _run(p, tol, max_iter)


def _check_gross_feasible(
    lo: list[float], up: list[float], budget: float, cash: bool, gross: float
) -> None:
    anchor = [min(max(0.0, a), b) for a, b in zip(lo, up, strict=True)]
    need = budget - sum(anchor)
    cost = sum(abs(v) for v in anchor) + (max(0.0, -need) if cash else abs(need))
    if cost > gross + 1e-12:
        raise InfeasibleError("infeasible: max_gross is below the minimum gross the bounds allow")


class _Prox:
    """Prox of box ∩ budget ∩ gross plus the turnover term, for a given step ``t``."""

    def __init__(self, p: _Problem) -> None:
        self.p = p

    def _coord(self, y: float, i: int, a: float, k: float) -> float:
        p = self.p
        lo, up = p.lower[i], p.upper[i]
        if a == 0.0 and k == 0.0:
            x = y
        elif k == 0.0:
            d = y - p.w0[i]
            x = p.w0[i] + (d - a if d > a else d + a if d < -a else 0.0)
        elif a == 0.0:
            x = y - k if y > k else y + k if y < -k else 0.0
        else:
            w0 = p.w0[i]
            lo_k, hi_k = (0.0, w0) if w0 > 0 else (w0, 0.0)
            if y >= hi_k + a + k:
                x = y - a - k
            elif y + a + k <= lo_k:
                x = y + a + k
            elif w0 > 0:
                x = min(max(y + a - k, lo_k), hi_k)
            elif w0 < 0:
                x = min(max(y - a + k, lo_k), hi_k)
            else:
                x = 0.0
        return lo if x < lo else up if x > up else x

    def _at(self, z: Sequence[float], nu: float, a: float, k: float) -> list[float]:
        coord = self._coord
        return [coord(zi - nu, i, a, k) for i, zi in enumerate(z)]

    def _budget(self, z: Sequence[float], a: float, k: float) -> list[float]:
        p = self.p
        x = self._at(z, 0.0, a, k)
        total = sum(x)
        if p.cash and total <= p.budget:
            return x
        if abs(total - p.budget) <= 1e-15 * (1.0 + abs(p.budget)):
            return x
        pad = a + k + 1.0
        nu_lo = min(zi - u for zi, u in zip(z, p.upper, strict=True)) - pad
        nu_hi = max(zi - lo for zi, lo in zip(z, p.lower, strict=True)) + pad
        nu = 0.0
        for _ in range(200):
            x = self._at(z, nu, a, k)
            err = sum(x) - p.budget
            if abs(err) <= 1e-15 * (1.0 + abs(p.budget)):
                return x
            if err > 0:
                nu_lo = max(nu_lo, nu)
            else:
                nu_hi = min(nu_hi, nu)
            free = sum(
                1
                for xi, lo, up, w in zip(x, p.lower, p.upper, p.w0, strict=True)
                if xi != lo and xi != up and not (a and xi == w) and not (k and xi == 0.0)
            )
            nxt = nu + err / free if free else 0.5 * (nu_lo + nu_hi)
            if not nu_lo < nxt < nu_hi:
                nxt = 0.5 * (nu_lo + nu_hi)
            if nxt == nu:
                break
            nu = nxt
        return self._at(z, nu, a, k)

    def __call__(self, z: Sequence[float], t: float) -> list[float]:
        p = self.p
        a = t * p.tau
        x = self._budget(z, a, 0.0)
        if p.gross is None or sum(map(abs, x)) <= p.gross:
            return x
        k_hi = max(abs(v) for v in z) + a + 1.0
        for _ in range(80):
            if sum(map(abs, self._budget(z, a, k_hi))) <= p.gross:
                break
            k_hi *= 2.0
        else:
            raise InfeasibleError("infeasible: cannot satisfy max_gross")
        k_lo = 0.0
        x = self._budget(z, a, k_hi)
        for _ in range(60):
            mid = 0.5 * (k_lo + k_hi)
            xm = self._budget(z, a, mid)
            if sum(map(abs, xm)) <= p.gross:
                k_hi, x = mid, xm
            else:
                k_lo = mid
            if k_hi - k_lo <= 1e-15 * (1.0 + k_hi):
                break
        return x


def _run(p: _Problem, tol: float, max_iter: int) -> QPResult:
    n = p.n
    prox = _Prox(p)
    lam = power_iteration_max(p.h) * 1.05
    if lam <= 0.0:
        lam = 1.0
    step = 1.0 / lam
    start = p.w0 if any(p.w0) else [p.budget / n] * n
    x = prox(start, step)
    y, theta = x, 1.0
    best = (math.inf, x, False)
    done = False
    iterations = 0
    for stage in (150, 1000, 6000, max_iter):
        stage_end = min(stage, max_iter)
        while iterations < stage_end:
            iterations += 1
            grad = [g - ci for g, ci in zip(matvec(p.h, y), p.c, strict=True)]
            xn = prox([yi - step * gi for yi, gi in zip(y, grad, strict=True)], step)
            if (
                dot(
                    [a - b for a, b in zip(y, xn, strict=True)],
                    [a - b for a, b in zip(xn, x, strict=True)],
                )
                > 0.0
            ):
                theta, y = 1.0, xn  # momentum restart
                move = max(abs(a - b) for a, b in zip(xn, x, strict=True))
                x = xn
            else:
                theta_n = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * theta * theta))
                beta = (theta - 1.0) / theta_n
                y = [a + beta * (a - b) for a, b in zip(xn, x, strict=True)]
                theta = theta_n
                move = max(abs(a - b) for a, b in zip(xn, x, strict=True))
                x = xn
            if move <= 1e-13:
                break
        polished = _polish(p, x, tol)
        for cand, flag in ((polished, True), (x, False)):
            if cand is None:
                continue
            r = kkt_residual(p, cand)
            if r < best[0]:
                best = (r, cand, flag)
        done = best[0] <= tol
        if done or iterations >= max_iter:
            break
    residual, xs, flag = best
    return QPResult(tuple(xs), p.objective(xs), residual, iterations, flag, done)


# ----------------------------------------------------------------------------------------
# Optimality
# ----------------------------------------------------------------------------------------


def _sign_interval(x: float, anchor: float, weight: float) -> tuple[float, float]:
    if weight == 0.0:
        return 0.0, 0.0
    if abs(x - anchor) <= _EPS:
        return -weight, weight
    return (weight, weight) if x > anchor else (-weight, -weight)


def _violation(
    p: _Problem, x: Sequence[float], g: Sequence[float], nu: float, kappa: float
) -> float:
    worst = 0.0
    for i in range(p.n):
        a_lo, a_hi = _sign_interval(x[i], p.w0[i], p.tau)
        k_lo, k_hi = _sign_interval(x[i], 0.0, kappa)
        dlo = g[i] + nu + a_lo + k_lo
        dhi = g[i] + nu + a_hi + k_hi
        lo, up = p.lower[i], p.upper[i]
        if lo == up:
            continue
        if x[i] <= lo + _EPS:
            v = max(0.0, -dhi)
        elif x[i] >= up - _EPS:
            v = max(0.0, dlo)
        else:
            v = max(0.0, dlo, -dhi)
        worst = max(worst, v)
    return worst


def _minimise(fn, lo: float, hi: float, rounds: int = 90) -> float:  # type: ignore[no-untyped-def]
    """Minimum of a convex scalar function by ternary search."""
    for _ in range(rounds):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if fn(m1) <= fn(m2):
            hi = m2
        else:
            lo = m1
    return fn(0.5 * (lo + hi))


def kkt_residual(p: _Problem, x: Sequence[float]) -> float:
    """Max of stationarity violation (best multipliers) and primal infeasibility."""
    g = [a - b for a, b in zip(matvec(p.h, x), p.c, strict=True)]
    total = sum(x)
    primal = max(
        [max(0.0, lo - xi, xi - up) for xi, lo, up in zip(x, p.lower, p.upper, strict=True)]
        + [max(0.0, total - p.budget) if p.cash else abs(total - p.budget)]
        + ([max(0.0, sum(map(abs, x)) - p.gross)] if p.gross is not None else [])
    )
    reach = max(map(abs, g), default=0.0) + p.tau + 1.0
    scale = max(1.0, max(map(abs, g), default=0.0))
    gross_binding = p.gross is not None and sum(map(abs, x)) >= p.gross - 1e-9

    def over_nu(kappa: float) -> float:
        if p.cash and total < p.budget - 1e-9:
            return _violation(p, x, g, 0.0, kappa)
        lo = 0.0 if p.cash else -reach
        return _minimise(lambda nu: _violation(p, x, g, nu, kappa), lo, reach)

    if gross_binding:
        stationarity = _minimise(over_nu, 0.0, reach, rounds=45)
    else:
        stationarity = over_nu(0.0)
    return max(primal, stationarity / scale)


# ----------------------------------------------------------------------------------------
# Active-set polish
# ----------------------------------------------------------------------------------------


def _polish(p: _Problem, x0: Sequence[float], tol: float) -> list[float] | None:
    if p.gross is not None and sum(map(abs, x0)) >= p.gross - 1e-9:
        return None  # binding gross: left to the proximal solution
    modes = ["eq"]
    if p.cash:
        modes = ["off", "eq"] if sum(x0) < p.budget - 1e-9 else ["eq", "off"]
    best: list[float] | None = None
    best_r = math.inf
    for mode in modes:
        out = _polish_mode(p, x0, mode)
        if out is None:
            continue
        r = kkt_residual(p, out)
        if r < best_r:
            best, best_r = out, r
        if r <= tol:
            break
    return best


def _polish_mode(p: _Problem, x0: Sequence[float], mode: str) -> list[float] | None:
    n = p.n
    x = list(x0)
    # state: None = free; else pinned value.   sign: orientation of |x - w0| for free variables
    pinned: list[float | None] = [None] * n
    sign = [0.0] * n
    for i in range(n):
        if x[i] <= p.lower[i] + _EPS:
            pinned[i] = p.lower[i]
        elif x[i] >= p.upper[i] - _EPS:
            pinned[i] = p.upper[i]
        elif p.tau and abs(x[i] - p.w0[i]) <= _EPS:
            pinned[i] = p.w0[i]
        else:
            sign[i] = (1.0 if x[i] > p.w0[i] else -1.0) if p.tau else 0.0
    seen: set[tuple[tuple[int, ...], tuple[float, ...]]] = set()
    single = False
    for _ in range(150):
        free = [i for i in range(n) if pinned[i] is None]
        fixed = [i for i in range(n) if pinned[i] is not None]
        key = (tuple(free), tuple(sign[i] for i in free))
        if key in seen:
            if single:
                return None
            single = True
        seen.add(key)
        vp = {i: pinned[i] for i in fixed}
        xs = list(x)
        for i in fixed:
            xs[i] = vp[i]  # type: ignore[assignment]
        nu = 0.0
        if free:
            rhs = []
            for i in free:
                row = p.h[i]
                rhs.append(p.c[i] - sum(row[j] * xs[j] for j in fixed) - p.tau * sign[i])
            sub = [[p.h[i][j] for j in free] for i in free]
            try:
                lower = cholesky(sub)
            except LinAlgError:
                # scaled by the largest variance of all: the free block may hold only cash
                ridge = 1e-12 * (max(p.h[k][k] for k in range(n)) or 1.0)
                try:
                    lower = cholesky(
                        [
                            [v + (ridge if a == b else 0.0) for b, v in enumerate(r)]
                            for a, r in enumerate(sub)
                        ]
                    )
                except LinAlgError:
                    return None
            u = cho_solve(lower, rhs)
            if mode == "eq":
                v = cho_solve(lower, [1.0] * len(free))
                target = p.budget - sum(xs[j] for j in fixed)
                denom = sum(v)
                if denom <= 0.0:
                    return None
                nu = (sum(u) - target) / denom
                sol = [a - nu * b for a, b in zip(u, v, strict=True)]
            else:
                sol = u
            for pos, i in enumerate(free):
                xs[i] = sol[pos]
        x = xs
        # primal feasibility of the free variables: pin violators
        changed = False
        for i in free:
            lo, up = p.lower[i], p.upper[i]
            if x[i] < lo:
                pinned[i], x[i], changed = lo, lo, True
            elif x[i] > up:
                pinned[i], x[i], changed = up, up, True
            elif p.tau and (x[i] - p.w0[i]) * sign[i] < 0.0:
                pinned[i], x[i], changed = p.w0[i], p.w0[i], True
        if changed:
            continue
        if mode == "eq" and p.cash and nu < -1e-12:
            return None
        g = [a - b for a, b in zip(matvec(p.h, x), p.c, strict=True)]
        scale = max(1.0, max(map(abs, g)))
        threshold = 1e-11 * scale
        releases: list[tuple[float, int, float]] = []
        for i in fixed:
            a_lo, a_hi = _sign_interval(x[i], p.w0[i], p.tau)
            dlo, dhi = g[i] + nu + a_lo, g[i] + nu + a_hi
            lo, up = p.lower[i], p.upper[i]
            if lo == up:
                continue
            at_lo, at_up = x[i] <= lo + _EPS, x[i] >= up - _EPS
            if at_lo and dhi < -threshold:
                releases.append((-dhi, i, 1.0 if lo >= p.w0[i] else -1.0))
            elif at_up and dlo > threshold:
                releases.append((dlo, i, 1.0 if up > p.w0[i] else -1.0))
            elif not at_lo and not at_up:
                if dlo > threshold:
                    releases.append((dlo, i, -1.0))
                elif dhi < -threshold:
                    releases.append((-dhi, i, 1.0))
        if not releases:
            return x
        releases.sort(reverse=True)
        for _, i, s in releases[: 1 if single else len(releases)]:
            pinned[i] = None
            sign[i] = s if p.tau else 0.0
    return None


# ----------------------------------------------------------------------------------------
# General linear constraints: primal active-set method
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GeneralQPResult:
    """``x`` minimises ``½x'Hx + q'x`` over the polyhedron; ``kkt`` is the worst of primal
    infeasibility, multiplier sign violation and stationarity (all scaled)."""

    x: tuple[float, ...]
    objective: float
    kkt: float
    iterations: int
    converged: bool


def _solve_dependent(mat: list[list[float]], rhs: list[float], nf: int) -> list[float]:
    """Solve the KKT system ``mat x = rhs`` whose constraint rows (from ``nf`` on) are dependent.

    A small negative diagonal on those rows makes it regular, but then the step leaves the
    constraints by that much times the multiplier, which drifts when multipliers are large; two
    refinement steps against the exact rows remove the error.
    """
    size = len(rhs)
    for r in range(nf, size):
        mat[r][r] = -1e-12
    factors, perm, _ = _lu(mat, "solve")  # once: three right-hand sides
    sol = _lu_solve(factors, perm, rhs)
    for _ in range(2):
        left = [b - dot(row, sol) for b, row in zip(rhs, mat, strict=True)]
        for r in range(nf, size):
            left[r] -= 1e-12 * sol[r]
        sol = [a + b for a, b in zip(sol, _lu_solve(factors, perm, left), strict=True)]
    return sol


def solve_qp_general(
    h: Sequence[Sequence[float]],
    q: Sequence[float],
    *,
    lower: Sequence[float],
    upper: Sequence[float],
    a_in: Sequence[Sequence[float]] = (),
    b_in: Sequence[float] = (),
    a_eq: Sequence[Sequence[float]] = (),
    b_eq: Sequence[float] = (),
    tol: float = 1e-9,
    max_iter: int | None = None,
) -> GeneralQPResult:
    """``min ½x'Hx + q'x`` s.t. ``A_in x ≤ b_in``, ``A_eq x = b_eq``, ``lower ≤ x ≤ upper``.

    Primal active-set method (Nocedal & Wright §16.5): the start is a feasible vertex found by the
    simplex solver in :mod:`vietquant.portfolio.lp`, variables sitting on a bound are eliminated,
    and each step solves the equality-constrained KKT system on the free variables (a ridge of
    ``1e-10`` of the largest Hessian diagonal keeps it nonsingular when ``H`` is only semidefinite,
    e.g. on lifted ``|w|`` variables); a face counts as solved when the step is zero or the
    gradient left after the multipliers is rounding noise.  Exact on termination (no iterative
    tolerance in the solution), cost ``O((n + m_active)³)`` per iteration, intended for ``n`` up
    to a few hundred.
    Raises :class:`InfeasibleError` when the constraints admit no point.
    """
    from vietquant.portfolio.lp import LPModel

    n = len(q)
    if len(h) != n or len(lower) != n or len(upper) != n:
        raise ValueError("H, q, lower and upper must agree in size")
    lo, up = [float(v) for v in lower], [float(v) for v in upper]
    ain = [[float(v) for v in row] for row in a_in]
    bin_ = [float(v) for v in b_in]
    aeq = [[float(v) for v in row] for row in a_eq]
    beq = [float(v) for v in b_eq]
    if len(ain) != len(bin_) or len(aeq) != len(beq):
        raise ValueError("constraint matrices and right-hand sides must agree")
    model = LPModel()
    for j in range(n):
        model.add_var(lo[j], up[j], 0.0)
    for row, rhs in zip(ain, bin_, strict=True):
        model.add_row({j: v for j, v in enumerate(row) if v}, -math.inf, rhs)
    for row, rhs in zip(aeq, beq, strict=True):
        model.add_row({j: v for j, v in enumerate(row) if v}, rhs, rhs)
    start = model.solve()
    if start.status != "optimal":
        raise InfeasibleError("infeasible: the constraints admit no portfolio")
    x = list(start.x)
    # work in units of the largest variance: the tolerances below are absolute, and the variance
    # of 1-minute returns is about 1e-7 (the objective and the certificate are scaled back)
    unit = max((abs(h[i][i]) for i in range(n)), default=1.0) or 1.0
    h = [[v / unit for v in row] for row in h]
    q = [v / unit for v in q]
    ridge = 1e-10
    scale_q = max(map(abs, q), default=0.0)
    fixed: dict[int, int] = {}  # var -> 0 lower / 1 upper
    for j in range(n):
        if lo[j] == up[j]:
            fixed[j] = 0
            x[j] = lo[j]
    working: list[int] = []
    limit = max_iter if max_iter is not None else 60 * (n + len(ain)) + 2000
    iterations = 0
    dual = math.inf
    converged = False
    # the last step was a full one: it ended at the minimiser on the face, so a second solve that
    # proposes as long a step again shows rounding, which nearly parallel rows magnify; along a
    # nearly flat direction the ridge makes each step a fraction of the way, and they get shorter
    on_minimiser = False
    last = 0.0
    while iterations < limit:
        iterations += 1
        free = [j for j in range(n) if j not in fixed]
        rows_c = [aeq[i] for i in range(len(aeq))] + [ain[i] for i in working]
        k = len(rows_c)
        g = [dot(h[i], x) + q[i] for i in range(n)]
        nf = len(free)
        size = nf + k
        mat = [[0.0] * size for _ in range(size)]
        rhs = [0.0] * size
        for a_i, i in enumerate(free):
            hi = h[i]
            row = mat[a_i]
            for b_i, j in enumerate(free):
                row[b_i] = hi[j]
            row[a_i] += ridge
            rhs[a_i] = -g[i]
        for r_i, crow in enumerate(rows_c):
            for a_i, i in enumerate(free):
                v = crow[i]
                mat[nf + r_i][a_i] = v
                mat[a_i][nf + r_i] = v
        try:
            sol = solve(mat, rhs) if size else []
        except LinAlgError:
            sol = _solve_dependent(mat, rhs, nf)
        p = sol[:nf]
        lam = sol[nf:]
        pmax = max((abs(v) for v in p), default=0.0)
        # stationary when the step is zero, or when the gradient left over after the multipliers
        # is rounding noise: along a flat direction of a singular H the step never settles
        residual = max(
            (
                abs(g[i] + sum(v * crow[i] for v, crow in zip(lam, rows_c, strict=True)))
                for i in free
            ),
            default=0.0,
        )
        size_x = max((abs(v) for v in x), default=0.0)
        flat = residual <= 1e-13 * (max(1.0, size_x) + scale_q)
        # as many active constraints as free variables: a corner, so a step that small is rounding
        # (blocked, it would add a constraint that the others already imply)
        corner = k >= nf and pmax <= 1e-6 * last
        if (on_minimiser and pmax > 0.9 * last) or flat or corner or pmax <= 1e-11 * (1.0 + size_x):
            # stationary on the face: test multiplier signs
            worst, drop = tol, None
            dual = 0.0  # worst stationarity or multiplier sign error
            for r_i, i in enumerate(working):
                mu = lam[len(aeq) + r_i]
                dual = max(dual, -mu)
                if -mu > worst:
                    worst, drop = -mu, ("row", i)
            for j in range(n):
                if lo[j] == up[j]:
                    continue
                gj = g[j] + sum(lam[r_i] * crow[j] for r_i, crow in enumerate(rows_c))
                side = fixed.get(j)
                viol = abs(gj) if side is None else (-gj if side == 0 else gj)
                dual = max(dual, viol)
                if side is not None and viol > worst:
                    worst, drop = viol, ("var", j)
            if drop is None:
                converged = True
                dual = dual * unit / max(1.0, unit * max(map(abs, g), default=0.0))
                break
            if drop[0] == "row":
                working.remove(drop[1])
            else:
                del fixed[drop[1]]
            on_minimiser = False
            continue
        alpha = 1.0
        block: tuple[Any, ...] | None = None
        for i in range(len(ain)):
            if i in working:
                continue
            ap = sum(ain[i][j] * p[a_i] for a_i, j in enumerate(free))
            if ap > 1e-12:
                step = max((bin_[i] - dot(ain[i], x)) / ap, 0.0)
                if step < alpha:
                    alpha, block = step, ("row", i)
        for a_i, j in enumerate(free):
            pj = p[a_i]
            if pj > 1e-14 and up[j] < math.inf:
                step = max((up[j] - x[j]) / pj, 0.0)
                if step < alpha:
                    alpha, block = step, ("var", j, 1)
            elif pj < -1e-14 and lo[j] > -math.inf:
                step = max((lo[j] - x[j]) / pj, 0.0)
                if step < alpha:
                    alpha, block = step, ("var", j, 0)
        for a_i, j in enumerate(free):
            x[j] += alpha * p[a_i]
        on_minimiser, last = block is None, pmax
        if block is not None:
            if block[0] == "row":
                working.append(block[1])
            else:
                fixed[block[1]] = block[2]
                x[block[1]] = up[block[1]] if block[2] else lo[block[1]]
    # certificate
    primal = 0.0
    for j in range(n):
        primal = max(primal, lo[j] - x[j], x[j] - up[j])
    for row, rhs_v in zip(ain, bin_, strict=True):
        primal = max(primal, dot(row, x) - rhs_v)
    for row, rhs_v in zip(aeq, beq, strict=True):
        primal = max(primal, abs(dot(row, x) - rhs_v))
    kkt_value = max(primal, dual) if converged else max(primal, 1.0)
    obj = unit * (0.5 * dot(x, matvec(h, x)) + dot(q, x))
    return GeneralQPResult(tuple(x), obj, kkt_value, iterations, converged)
