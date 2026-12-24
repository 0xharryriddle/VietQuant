"""Nonlinear least squares by Levenberg–Marquardt (standard library only).

Marquardt's diagonal scaling with Nielsen's damping update (Nielsen 1999, IMM-REP-1999-05;
Madsen–Nielsen–Tingleff, *Methods for Non-Linear Least Squares Problems*, 2004).  Box bounds
are enforced by projection.  The Jacobian is analytic when given, otherwise forward
differences.  The gradient test is MINPACK's (Moré, Garbow and Hillstrom 1980, ANL-80-74): the
cosine of the angle between the residual vector and each free Jacobian column, which does not
depend on the scale of the residuals or of the parameters.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from vietquant.numerics.linalg import LinAlgError, solve

__all__ = [
    "LeastSquaresResult",
    "MinimizeResult",
    "NelderMeadResult",
    "bfgs_minimize",
    "levenberg_marquardt",
    "nelder_mead",
]

Residuals = Callable[[list[float]], Sequence[float]]
Jacobian = Callable[[list[float]], Sequence[Sequence[float]]]


@dataclass(frozen=True)
class LeastSquaresResult:
    """Outcome of :func:`levenberg_marquardt`; ``cost = 0.5 * sum(residuals ** 2)``."""

    x: tuple[float, ...]
    cost: float
    residuals: tuple[float, ...]
    iterations: int
    evaluations: int
    converged: bool
    message: str


def _numeric_jacobian(
    fun: Residuals, x: list[float], r: Sequence[float], lower: list[float], upper: list[float]
) -> list[list[float]]:
    m, n = len(r), len(x)
    jac = [[0.0] * n for _ in range(m)]
    for j in range(n):
        h = 1.4901161193847656e-08 * max(1.0, abs(x[j]))
        step = h if x[j] + h <= upper[j] else -h
        xp = list(x)
        xp[j] += step
        rp = fun(xp)
        for i in range(m):
            jac[i][j] = (rp[i] - r[i]) / step
    return jac


def levenberg_marquardt(
    fun: Residuals,
    x0: Sequence[float],
    *,
    jac: Jacobian | None = None,
    lower: Sequence[float] | None = None,
    upper: Sequence[float] | None = None,
    ftol: float = 1e-12,
    xtol: float = 1e-12,
    gtol: float = 1e-12,
    max_iter: int = 200,
) -> LeastSquaresResult:
    """Minimise ``0.5 * ||fun(x)||^2`` subject to ``lower <= x <= upper``.

    Stops with ``converged=True`` when the residuals are zero, when the largest cosine between
    the residual vector and a free Jacobian column is at most ``gtol``, when an accepted step
    lowers the cost by at most ``ftol`` relative, or when a step is shorter than ``xtol``
    relative.  It also stops when the cost is below ``1e-30`` of the starting cost and the
    largest cosine is at most ``sqrt(gtol)``: zero residuals with a Jacobian that is singular
    at the solution (Powell's singular function) converge only linearly and the normal
    equations lose precision there, so the ``gtol`` test is not reached.  The cosine condition
    keeps a very bad start from ending the fit as soon as the cost has fallen by ``1e30``.
    None of these tests depends on the scale of the residuals.
    """
    n = len(x0)
    lo = list(lower) if lower is not None else [-math.inf] * n
    hi = list(upper) if upper is not None else [math.inf] * n
    if len(lo) != n or len(hi) != n or any(a > b for a, b in zip(lo, hi, strict=True)):
        raise ValueError("levenberg_marquardt: bounds must match x0 and satisfy lower <= upper")
    x = [min(max(float(v), a), b) for v, a, b in zip(x0, lo, hi, strict=True)]
    r = list(fun(x))
    evals = 1
    if not all(math.isfinite(v) for v in r):
        raise ValueError("levenberg_marquardt: residuals are not finite at x0")
    cost = 0.5 * math.fsum(v * v for v in r)
    small_cost = 1e-30 * cost
    loose_gtol = math.sqrt(max(gtol, 0.0))
    mu = -1.0
    nu = 2.0
    message = "maximum iterations reached"
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        jm = (
            [list(row) for row in jac(x)]
            if jac is not None
            else _numeric_jacobian(fun, x, r, lo, hi)
        )
        if jac is None:
            evals += n
        m = len(r)
        jtj = [
            [math.fsum(jm[k][i] * jm[k][j] for k in range(m)) for j in range(n)] for i in range(n)
        ]
        g = [math.fsum(jm[k][i] * r[k] for k in range(m)) for i in range(n)]
        # A variable at a bound whose descent direction points outside stays fixed this step;
        # convergence is judged on the projected gradient of the free variables.
        free = [
            i
            for i in range(n)
            if not ((x[i] >= hi[i] and g[i] < 0.0) or (x[i] <= lo[i] and g[i] > 0.0))
        ]
        if cost == 0.0:
            converged, message = True, "zero residual"
            break
        # MINPACK's gtol test: |J_i' r| / (||J_i|| ||r||) for every free column with ||J_i|| > 0
        rnorm = math.sqrt(2.0 * cost)
        cosine = max(
            (abs(g[i]) / (math.sqrt(jtj[i][i]) * rnorm) for i in free if jtj[i][i] > 0.0),
            default=0.0,
        )
        if cosine <= gtol:
            converged, message = True, "projected gradient below gtol"
            break
        if cost <= small_cost and cosine <= loose_gtol:
            converged, message = True, "cost below 1e-30 of the start"
            break
        diag = [max(jtj[i][i], 1e-300) for i in range(n)]
        if mu < 0.0:
            # Marquardt scaling (damping mu * diag(J'J)) makes mu dimensionless
            mu = 1e-3
        while True:
            a = [[jtj[i][j] + (mu * diag[i] if i == j else 0.0) for j in free] for i in free]
            try:
                reduced = solve(a, [-g[i] for i in free])
            except LinAlgError:
                mu *= nu
                nu *= 2.0
                if mu > 1e300:
                    return LeastSquaresResult(
                        tuple(x), cost, tuple(r), it, evals, False, "damping overflow"
                    )
                continue
            step = [0.0] * n
            for i, s in zip(free, reduced, strict=True):
                step[i] = s
            x_new = [min(max(x[i] + step[i], lo[i]), hi[i]) for i in range(n)]
            dx = [x_new[i] - x[i] for i in range(n)]
            r_new = list(fun(x_new))
            evals += 1
            cost_new = (
                0.5 * math.fsum(v * v for v in r_new)
                if all(math.isfinite(v) for v in r_new)
                else math.inf
            )
            predicted = -math.fsum(g[i] * dx[i] for i in range(n)) - 0.5 * math.fsum(
                dx[i] * math.fsum(jtj[i][j] * dx[j] for j in range(n)) for i in range(n)
            )
            rho = (cost - cost_new) / predicted if predicted > 0.0 else -1.0
            small_step = math.sqrt(math.fsum(d * d for d in dx)) <= xtol * (
                xtol + math.sqrt(math.fsum(v * v for v in x))
            )
            if rho > 0.0:
                small_drop = cost - cost_new <= ftol * max(cost, 1e-300)
                x, r, cost = x_new, r_new, cost_new
                mu *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
                if small_step or small_drop or cost == 0.0:
                    converged = True
                    message = "step below xtol" if small_step else "cost change below ftol"
                    if cost == 0.0:
                        message = "zero residual"
                break
            if small_step:
                # the (projected) damped step can no longer move x: a stationary point of the
                # bounded problem up to xtol, as in MINPACK's xtol test on the trial step
                return LeastSquaresResult(
                    tuple(x), cost, tuple(r), it, evals, True, "step below xtol"
                )
            mu *= nu
            nu *= 2.0
            if mu > 1e300:
                return LeastSquaresResult(
                    tuple(x), cost, tuple(r), it, evals, False, "no further progress"
                )
        if converged:
            break
    return LeastSquaresResult(tuple(x), cost, tuple(r), it, evals, converged, message)


@dataclass(frozen=True, slots=True)
class NelderMeadResult:
    """Outcome of :func:`nelder_mead`: the best vertex and its value.

    ``converged`` is ``True`` when the simplex values agreed to ``tol`` before ``max_iter``
    iterations ran out; ``False`` means the iteration budget was spent first and ``x`` is only
    the best vertex found.
    """

    x: list[float]
    fun: float
    iterations: int
    converged: bool


def nelder_mead(
    f: Callable[[list[float]], float],
    x0: Sequence[float],
    step: float = 0.3,
    tol: float = 1e-10,
    max_iter: int = 2000,
) -> NelderMeadResult:
    """Minimise ``f`` with the Nelder–Mead simplex (standard coefficients 1, 2, 0.5, 0.5)."""
    n = len(x0)
    pts = [list(x0)]
    for i in range(n):
        p = list(x0)
        p[i] += step
        pts.append(p)
    vals = [f(p) for p in pts]
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        order = sorted(range(n + 1), key=vals.__getitem__)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (1.0 + abs(vals[0])):
            converged = True
            iterations -= 1
            break
        cen = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]

        def at(c: float, cen: list[float] = cen, worst: list[float] = pts[-1]) -> list[float]:
            return [cen[j] + c * (worst[j] - cen[j]) for j in range(n)]

        xr = at(-1.0)
        fr = f(xr)
        if fr < vals[0]:
            xe = at(-2.0)
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = at(-0.5) if fr < vals[-1] else at(0.5)
            fc = f(xc)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:
                best = pts[0]
                pts = [best] + [
                    [best[j] + 0.5 * (p[j] - best[j]) for j in range(n)] for p in pts[1:]
                ]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    else:
        # the loop spent its budget; the last update may have closed the simplex
        converged = abs(max(vals) - min(vals)) <= tol * (1.0 + abs(min(vals)))
    i = min(range(n + 1), key=vals.__getitem__)
    return NelderMeadResult(pts[i], vals[i], iterations, converged)


@dataclass(frozen=True, slots=True)
class MinimizeResult:
    """Outcome of :func:`bfgs_minimize`: the point, the value and gradient there."""

    x: list[float]
    fun: float
    grad: list[float]
    iterations: int
    converged: bool


def bfgs_minimize(
    fg: Callable[[list[float]], tuple[float, list[float]]],
    x0: Sequence[float],
    *,
    gtol: float = 1e-7,
    max_iter: int = 300,
    max_step: float = 2.0,
) -> MinimizeResult:
    """BFGS with Armijo backtracking on ``fg(x) -> (f, grad)`` (unconstrained, hand-written)."""
    n = len(x0)
    x = list(x0)
    f, g = fg(x)
    if not math.isfinite(f):
        raise ValueError("objective is not finite at the starting point")
    hinv = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        if max(abs(v) for v in g) < gtol:
            converged = True
            it -= 1
            break
        p = [-sum(hinv[i][j] * g[j] for j in range(n)) for i in range(n)]
        slope = sum(a * b for a, b in zip(g, p, strict=True))
        if slope >= 0.0:
            hinv = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
            p = [-v for v in g]
            slope = -sum(v * v for v in g)
        biggest = max(abs(v) for v in p)
        if biggest > max_step:
            p = [v * max_step / biggest for v in p]
            slope *= max_step / biggest
        step = 1.0
        accepted = False
        for _ in range(50):
            xn = [a + step * b for a, b in zip(x, p, strict=True)]
            fn, gn = fg(xn)
            if math.isfinite(fn) and fn <= f + 1e-4 * step * slope:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            converged = max(abs(v) for v in g) < 1e-4
            break
        s = [a - b for a, b in zip(xn, x, strict=True)]
        y = [a - b for a, b in zip(gn, g, strict=True)]
        sy = sum(a * b for a, b in zip(s, y, strict=True))
        if sy > 1e-12 * math.sqrt(sum(a * a for a in s) * sum(b * b for b in y)):
            hy = [sum(hinv[i][j] * y[j] for j in range(n)) for i in range(n)]
            yhy = sum(a * b for a, b in zip(y, hy, strict=True))
            for i in range(n):
                for j in range(n):
                    hinv[i][j] += (sy + yhy) * s[i] * s[j] / (sy * sy) - (
                        hy[i] * s[j] + s[i] * hy[j]
                    ) / sy
        small = abs(f - fn) <= 1e-13 * (1.0 + abs(f))
        x, f, g = xn, fn, gn
        if small and max(abs(v) for v in g) < 1e-3:
            converged = True
            break
    else:
        converged = max(abs(v) for v in g) < gtol
    return MinimizeResult(x, f, g, it, converged)
