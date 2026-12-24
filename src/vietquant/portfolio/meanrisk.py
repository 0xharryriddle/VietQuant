"""Scenario mean-risk optimisation (Riskfolio / skfolio / PyPortfolioOpt class) and risk budgeting.

``mean_risk(R, measure, objective, ...)`` minimises a risk measure of the scenario portfolio
series ``R·w`` (rows of ``R`` are historical or simulated periods), maximises return under a risk
limit, maximises ``μ'w − λ·risk`` or maximises the return-to-risk ratio, under the weight
constraints of :class:`~vietquant.portfolio.optimize.Constraints` (box, budget, groups, net/long/
short caps, gross, hard and penalised turnover, cardinality / minimum position, tracking error,
L2).

Formulations (``T`` scenarios, ``α = level``; see :mod:`~vietquant.portfolio.riskmeasures` for
the measures themselves):

* **Linear programmes, exact** (solved by :mod:`~vietquant.portfolio.lp`): ``cvar``
  (Rockafellar–Uryasev: ``a + Σu_t/(T(1−α))``, ``u_t ≥ −R_t·w − a``), ``mad``, ``semi_mad`` /
  ``flpm`` (lower partial moment about ``target``, default the mean), ``worst`` (``z ≥ −R_t·w``),
  and the drawdown family on the uncompounded cumulative-return path ``mdd``, ``add``, ``cdar``
  (peak variables ``v_t ≥ v_{t−1}``, ``v_t ≥ C_t``).
* **Exact QP**: ``min_risk`` with ``variance`` or ``std`` and no ``l2`` or turnover penalty is
  :func:`~vietquant.portfolio.optimize.minimum_variance` on the scenario covariance (with
  ``min_return``, the target-return :func:`~vietquant.portfolio.optimize.mean_variance` when the
  bound binds).
* **Outer approximation** (Kelley cutting planes on top of the same LP; *approximate*): the convex
  measures without an LP form here — ``evar``, ``gmd``, ``ulcer``, ``slpm``, ``semi_variance``,
  ``variance``, ``std`` — plus the quadratic pieces ``l2`` and ``tracking_error`` when combined
  with an LP measure.  The loop keeps the best feasible point and the best lower bound, drops
  cuts that stay slack, and stops when the certified relative gap between them, reported in
  ``info["kelley_gap"]``, is at most ``kelley_tol``.  A problem still far off after 50 linear
  programmes (many assets, long/short) is also cut between the LP point and the best point
  (in-out stabilisation).  ``converged`` means the gap is at most ``max(kelley_tol, 5e-6)``:
  within 5e-6 the loop also ends when the gap stops improving or ``max_cuts`` is reached.
* **Ratio** objective: the Charnes–Cooper transform when the problem is a pure LP (one LP,
  exact), else Dinkelbach iterations on the utility problem.  With ``l2`` or a turnover penalty the
  penalty is subtracted from the numerator (excess return) before dividing by risk.

Cardinality / minimum position wrap the whole solve in the branch-and-bound of
:mod:`~vietquant.portfolio._cardinality`; the note in ``Allocation.notes`` says whether the result
is proven optimal.  Dense-tableau simplex cost grows with ``T²``: a few hundred scenarios take
seconds with NumPy installed and minutes in pure Python (see :mod:`~vietquant.portfolio.lp`).

``risk_budgeting`` finds the long-only fully invested portfolio whose Euler risk contributions
are proportional to the given budgets, for any convex homogeneous measure that is positive on
long-only portfolios (an asset's marginal risk may be negative: a hedge).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from vietquant.numerics.linalg import LinAlgError, cho_solve, cholesky
from vietquant.portfolio._cardinality import clean_zero, solve_cardinality
from vietquant.portfolio._qp import InfeasibleError, QPResult
from vietquant.portfolio.covariance import sample_covariance
from vietquant.portfolio.lp import INF, LPModel
from vietquant.portfolio.optimize import (
    Allocation,
    Constraints,
    _names,
    _qp_tracking,
    _variance_floor,
    risk_parity,
)
from vietquant.portfolio.riskmeasures import (
    CUT_MEASURES,
    LP_MEASURES,
    _builtin_measure,
    check_scenarios,
    portfolio_risk,
    risk_gradient,
)

__all__ = [
    "OBJECTIVES",
    "SCENARIO_OPTIMIZERS",
    "mean_risk",
    "risk_budgeting",
]

OBJECTIVES = ("min_risk", "max_return", "utility", "ratio")
_ALIASES = {
    "min_cvar": "cvar",
    "min_mad": "mad",
    "min_semi_mad": "semi_mad",
    "min_cdar": "cdar",
    "min_worst": "worst",
    "min_evar": "evar",
    "min_mdd": "mdd",
    "min_gmd": "gmd",
}
SCENARIO_OPTIMIZERS = ("mean_risk", "risk_budget", *_ALIASES)
# a certified relative gap that counts as solved (cutting planes, risk budgeting)
_ENOUGH_GAP = 5e-6
_CUT_ROUND = 50  # cutting planes: solves between the looks at how the gap is doing
_CUT_IDLE = 25  # cutting planes: solves a cut may stay slack before it is dropped
# measures whose gradient is continuous (almost everywhere): risk budgeting tries Newton steps
_SMOOTH_MEASURES = ("semi_variance", "slpm", "evar", "ulcer")


@dataclass
class _Spec:
    rows: list[list[float]]
    t: int
    n: int
    mu: list[float]
    mean: list[float]
    measure: str
    level: float
    target: float | None
    names: tuple[str, ...]

    def perturb(self) -> float:
        """Size of the LP anti-degeneracy perturbation: ``1e-8`` of the typical absolute scenario
        return (floored at ``1e-12``, capped at ``1e-8``), so the objective error it causes is
        about ``1e-8`` relative to the returns, whatever their units.  Without scenarios (no
        measure) there is no degenerate block to perturb."""
        if not self.rows:
            return 0.0
        mean_abs = math.fsum(abs(v) for r in self.rows for v in r) / (self.t * self.n)
        return min(1e-8, max(1e-12, 1e-8 * mean_abs))

    def risk(self, w: Sequence[float]) -> float:
        return portfolio_risk(self.measure, w, self.rows, level=self.level, target=self.target)

    def gradient(self, w: Sequence[float]) -> list[float]:
        return risk_gradient(self.measure, w, self.rows, level=self.level, target=self.target)


@dataclass
class _Out:
    w: list[float]
    iterations: int = 0
    cuts: int = 0
    gap: float = 0.0
    kkt: float = 0.0
    converged: bool = True
    notes: tuple[str, ...] = ()


def _check_level(measure: str, level: float) -> float:
    if measure in ("cvar", "cdar", "evar"):
        if not (isinstance(level, int | float) and 0.5 <= level < 1.0):
            raise ValueError("level must satisfy 0.5 <= level < 1")
    return float(level)


class _Builder:
    """Assemble the LP: weights, measure auxiliaries, constraints; optionally homogenised."""

    def __init__(
        self, spec: _Spec, c: Constraints, lo: list[float], up: list[float], homog: bool
    ) -> None:
        self.spec, self.c, self.homog = spec, c, homog
        self.m = LPModel()
        n = spec.n
        self.kappa = self.m.add_var(0.0, INF) if homog else -1
        if homog:
            self.w = self.m.add_vars(n, -INF, INF)
            for i in range(n):
                if lo[i] > -INF:
                    self.row({self.w[i]: 1.0}, lo[i], INF)
                if up[i] < INF:
                    self.row({self.w[i]: 1.0}, -INF, up[i])
        else:
            self.w = [self.m.add_var(lo[i], up[i]) for i in range(n)]
        self.risk: dict[int, float] = {}
        self.tf = -1  # outer-approximated measure value, in units of ``unit``
        self.unit = 1.0
        self.t2 = -1  # outer-approximated sum of squares (L2)
        self.turn: list[int] = []  # turnover variables p, m (for the penalty)
        self.pin_te = False
        self._constraints(lo, up)
        first_var, first_row = self.m.n_vars, len(self.m.rows)
        self._measure()
        # only the measure's auxiliaries may be relaxed by the LP anti-degeneracy perturbation
        self.m.soft_vars = set(range(first_var, self.m.n_vars))
        self.m.soft_rows = set(range(first_row, len(self.m.rows)))

    # -- helpers ---------------------------------------------------------------------

    def row(self, coeffs: dict[int, float], lo: float, hi: float) -> None:
        if not self.homog:
            self.m.add_row(coeffs, lo, hi)
            return
        k = self.kappa
        if lo == hi:
            self.m.add_row({**coeffs, k: coeffs.get(k, 0.0) - lo}, 0.0, 0.0)
            return
        if hi < INF:
            self.m.add_row({**coeffs, k: coeffs.get(k, 0.0) - hi}, -INF, 0.0)
        if lo > -INF:
            self.m.add_row({**coeffs, k: coeffs.get(k, 0.0) - lo}, 0.0, INF)

    def _constraints(self, lo: list[float], up: list[float]) -> None:
        c, n, w = self.c, self.spec.n, self.w
        total = {w[i]: 1.0 for i in range(n)}
        if c.net_bounds is not None:
            self.row(dict(total), c.net_bounds[0], c.net_bounds[1])
        elif c.cash:
            self.row(dict(total), -INF, c.budget)
        else:
            self.row(dict(total), c.budget, c.budget)
        for pos, g_lo, g_hi in c.group_rows(self.spec.names):
            self.row({w[i]: 1.0 for i in pos}, g_lo, g_hi)
        cur = c.current_weights(n)
        if cur is not None and (c.max_turnover is not None or c.turnover_penalty > 0):
            plus = self.m.add_vars(n)
            minus = self.m.add_vars(n)
            self.turn = plus + minus
            for i in range(n):
                self.row({w[i]: 1.0, plus[i]: -1.0, minus[i]: 1.0}, cur[i], cur[i])
            if c.max_turnover is not None:
                self.row({j: 1.0 for j in self.turn}, -INF, c.max_turnover)
        if c.max_gross is not None:
            if all(v >= 0.0 for v in lo):
                self.row(dict(total), -INF, c.max_gross)
            else:
                g = self.m.add_vars(n)
                for i in range(n):
                    self.row({w[i]: 1.0, g[i]: -1.0}, -INF, 0.0)
                    self.row({w[i]: -1.0, g[i]: -1.0}, -INF, 0.0)
                self.row({j: 1.0 for j in g}, -INF, c.max_gross)
        if c.max_long is not None or c.max_short is not None:
            longs, shorts = self.m.add_vars(n), self.m.add_vars(n)
            for i in range(n):
                self.row({w[i]: 1.0, longs[i]: -1.0, shorts[i]: 1.0}, 0.0, 0.0)
            if c.max_long is not None:
                self.row({j: 1.0 for j in longs}, -INF, c.max_long)
            if c.max_short is not None:
                self.row({j: 1.0 for j in shorts}, -INF, c.max_short)
        bench = c.benchmark_weights(n)
        if bench is not None and c.tracking_error == 0.0:
            for i in range(n):
                self.row({w[i]: 1.0}, bench[i], bench[i])
            self.pin_te = True

    def _measure(self) -> None:
        s, m, w = self.spec, self.m, self.w
        t, n, name = s.t, s.n, s.measure
        rows = s.rows
        if not name:  # no risk measure: only the constraints (highest return)
            return
        if name in CUT_MEASURES:
            # the variable is the measure divided by its value at equal weights, so that the cut
            # rows have coefficients of order one whatever the units of the returns
            self.unit = abs(s.risk([self.c.budget / n] * n)) or 1.0
            # EVaR is negative when even the bad scenarios gain (a deposit)
            self.tf = m.add_var(-INF if name == "evar" else 0.0, INF)
            self.risk = {self.tf: self.unit}
            return
        if name == "flpm" and s.target is None:
            name = "semi_mad"
        if name in ("mad", "semi_mad"):
            rc = [[rows[a][i] - s.mean[i] for i in range(n)] for a in range(t)]
            u = m.add_vars(t)
            for a in range(t):
                lin = {w[i]: rc[a][i] for i in range(n)}
                self.row({**lin, u[a]: 1.0}, 0.0, INF)  # u + Rc·w ≥ 0
                if name == "mad":
                    self.row({**{k: -v for k, v in lin.items()}, u[a]: 1.0}, 0.0, INF)
            self.risk = {j: 1.0 / t for j in u}
        elif name == "flpm":
            tau = float(s.target)  # type: ignore[arg-type]
            u = m.add_vars(t)
            for a in range(t):
                self.row({**{w[i]: rows[a][i] for i in range(n)}, u[a]: 1.0}, tau, INF)
            self.risk = {j: 1.0 / t for j in u}
        elif name == "cvar":
            alpha = m.add_var(-INF, INF)
            u = m.add_vars(t)
            for a in range(t):
                self.row({**{w[i]: rows[a][i] for i in range(n)}, u[a]: 1.0, alpha: 1.0}, 0.0, INF)
            self.risk = {alpha: 1.0, **{j: 1.0 / (t * (1.0 - s.level)) for j in u}}
        elif name == "worst":
            z = m.add_var(-INF, INF)
            for a in range(t):
                self.row({**{w[i]: rows[a][i] for i in range(n)}, z: 1.0}, 0.0, INF)
            self.risk = {z: 1.0}
        else:  # mdd, add, cdar: drawdown on the cumulative path
            cum: list[list[float]] = []
            run = [0.0] * n
            for a in range(t):
                run = [x + y for x, y in zip(run, rows[a], strict=True)]
                cum.append(run)
            v = m.add_vars(t)
            for a in range(t):
                if a:
                    self.row({v[a]: 1.0, v[a - 1]: -1.0}, 0.0, INF)
                self.row({**{w[i]: -cum[a][i] for i in range(n)}, v[a]: 1.0}, 0.0, INF)
            if name == "add":
                risk = {j: 1.0 / t for j in v}
                for i in range(n):
                    risk[w[i]] = -math.fsum(cum[a][i] for a in range(t)) / t
                self.risk = risk
            elif name == "mdd":
                big = m.add_var(0.0, INF)
                for a in range(t):
                    self.row(
                        {**{w[i]: cum[a][i] for i in range(n)}, big: 1.0, v[a]: -1.0}, 0.0, INF
                    )
                self.risk = {big: 1.0}
            else:
                alpha = m.add_var(-INF, INF)
                u = m.add_vars(t)
                for a in range(t):
                    lin = {w[i]: cum[a][i] for i in range(n)}
                    self.row({**lin, u[a]: 1.0, v[a]: -1.0, alpha: 1.0}, 0.0, INF)
                self.risk = {alpha: 1.0, **{j: 1.0 / (t * (1.0 - s.level)) for j in u}}


def _solve_lp(model: LPModel, backend: str, tol: float, perturb: float) -> Any:
    # the simplex tolerance is absolute: with small returns it would stop early, so the objective
    # is solved in units of its largest coefficient and scaled back
    cost = model.cost
    largest = max(map(abs, cost), default=0.0) or 1.0
    model.cost = [v / largest for v in cost]
    try:
        res = model.solve(tol=tol, backend=backend, perturb=perturb)
    finally:
        model.cost = cost
    if res.status == "infeasible":
        raise InfeasibleError("infeasible: the constraints admit no portfolio")
    if res.status == "unbounded":
        raise ValueError("mean_risk: the problem is unbounded under these constraints")
    if res.status != "optimal":
        raise ValueError(f"mean_risk: LP solver stopped with status {res.status}")
    if res.kkt > 1e-6:
        raise ValueError(
            f"mean_risk: LP solution failed its optimality certificate (kkt={res.kkt:.2e})"
        )
    return replace(res, objective=res.objective * largest)


def _optimise(
    spec: _Spec,
    c: Constraints,
    kind: str,
    *,
    lam: float = 1.0,
    limit: float | None = None,
    min_return: float | None = None,
    kelley_tol: float,
    max_cuts: int,
    backend: str,
    tol: float,
) -> _Out:
    """Minimise (``min_risk``), maximise return under ``limit`` (``max_return``) or maximise
    ``μ'w − lam·risk`` (``utility``) with LP + Kelley cuts for the nonlinear pieces."""
    n = spec.n
    lo, up = c.bounds(n)
    b = _Builder(spec, c, lo, up, homog=False)
    m, w = b.m, b.w
    bench = c.benchmark_weights(n)
    te_limit = None if (bench is None or b.pin_te) else c.tracking_error
    if te_limit is not None:
        sigma = _scenario_cov(spec)
    # Holding nothing has risk 0 under every cut measure (with no fixed target).  Where that is
    # allowed and no portfolio can have a negative risk, it is the minimum: cutting planes cannot
    # certify an optimum of 0 by a relative gap, so say it in closed form.
    if b.tf >= 0 and spec.target is None and _admits_zero(spec, c):
        if spec.measure != "evar" or _tail_cannot_gain(spec, c):
            cur = c.current_weights(n)
            free = c.turnover_penalty == 0.0 or cur is None or not any(cur)
            if kind == "min_risk" and (min_return is None or min_return <= 0.0) and free:
                note = f"holding nothing is allowed and no portfolio has a negative {spec.measure}"
                return _Out([0.0] * n, 0, 0, 0.0, 0.0, True, (note,))
            m.lower[b.tf] = 0.0
    if c.l2 > 0:
        b.t2 = m.add_var(0.0, INF)
    cost: dict[int, float] = {}
    if kind == "min_risk":
        for j, v in b.risk.items():
            cost[j] = cost.get(j, 0.0) + v
    elif kind == "utility":
        for j, v in b.risk.items():
            cost[j] = cost.get(j, 0.0) + lam * v
    if kind in ("max_return", "utility"):
        for i in range(n):
            cost[w[i]] = cost.get(w[i], 0.0) - spec.mu[i]
    if kind == "max_return" and limit is not None:
        if b.tf >= 0:
            b.row({b.tf: 1.0}, -INF, limit / b.unit)
        else:
            b.row(dict(b.risk), -INF, limit)
    if min_return is not None:
        # in units of the largest expected return: the simplex tolerance is absolute, and beside
        # the highest return a tracking-error limit allows that decides whether a point exists
        top = max(map(abs, spec.mu), default=0.0) or 1.0
        b.row({w[i]: spec.mu[i] / top for i in range(n)}, min_return / top, INF)
    if b.t2 >= 0:
        cost[b.t2] = cost.get(b.t2, 0.0) + c.l2
    if b.turn and c.turnover_penalty > 0:
        for j in b.turn:
            cost[j] = cost.get(j, 0.0) + c.turnover_penalty
    for j, v in cost.items():
        m.cost[j] = v
    nonlinear = b.tf >= 0 or b.t2 >= 0 or te_limit is not None
    notes: list[str] = []
    if not nonlinear:
        res = _solve_lp(m, backend, tol, spec.perturb())
        x = [res.x[j] for j in w]
        return _Out(x, res.iterations, 0, 0.0, res.kkt, True, tuple(notes))
    # Kelley's cutting planes: every LP is an outer approximation, so its optimum is a lower bound
    # of the true optimum, and every LP point that meets the nonlinear constraints is a feasible
    # portfolio whose true objective is an upper bound.  The loop stops when the best upper bound
    # is within ``kelley_tol`` of the best lower bound (a certified gap) and returns that point.
    # Cuts that stayed slack for many solves are dropped, which keeps the LP small and its
    # basis well conditioned; a dropped cut is valid, so the bounds stay valid.  In many
    # dimensions the LP point jumps between far corners and the plain method crawls; then the
    # cuts are made halfway to the best point (in-out), and at the LP point only when the
    # halfway cut does not exclude it.
    base_rows = list(m.rows)
    cuts: list[list[Any]] = []  # [(coeffs, low, high), solves in a row it was slack]
    added = 0
    iterations = 0

    def cut(point: Sequence[float]) -> None:
        nonlocal added
        rows: list[tuple[dict[int, float], float, float]] = []
        if b.tf >= 0:
            u = b.unit
            f = spec.risk(point)
            g = spec.gradient(point)
            const = f - math.fsum(gi * pi for gi, pi in zip(g, point, strict=True))
            rows.append(
                ({b.tf: 1.0, **{w[i]: -g[i] / u for i in range(n) if g[i]}}, const / u, INF)
            )
        if b.t2 >= 0:
            sq = math.fsum(p * p for p in point)
            rows.append(({b.t2: 1.0, **{w[i]: -2.0 * point[i] for i in range(n)}}, -sq, INF))
        if te_limit is not None and sigma is not None and bench is not None:
            d = [p - q for p, q in zip(point, bench, strict=True)]
            sd = _matvec(sigma, d)
            te = math.sqrt(max(math.fsum(a * q for a, q in zip(d, sd, strict=True)), 0.0))
            if te > 1e-14:
                grad = [v / te for v in sd]
                rhs = te_limit - te + math.fsum(gi * p for gi, p in zip(grad, point, strict=True))
                top = max(map(abs, grad))  # the row divided by its largest coefficient
                rows.append(({w[i]: grad[i] / top for i in range(n) if grad[i]}, -INF, rhs / top))
        for coeffs, low, high in rows:
            cuts.append([({j: v for j, v in coeffs.items() if v}, low, high), 0])
            added += 1

    def slack(row: tuple[dict[int, float], float, float], at: Sequence[float]) -> float:
        """How far inside the cut ``row`` the LP point ``at`` is, relative to the row's size."""
        coeffs, low, high = row
        act = math.fsum(v * at[j] for j, v in coeffs.items())
        bound = low if low > -INF else high
        inside = act - low if low > -INF else high - act
        return inside / max(abs(act), abs(bound), 1e-300)

    def tracking(x: Sequence[float]) -> float:
        assert sigma is not None and bench is not None
        d = [p - q for p, q in zip(x, bench, strict=True)]
        return math.sqrt(
            max(math.fsum(a * q for a, q in zip(d, _matvec(sigma, d), strict=True)), 0.0)
        )

    cut([c.budget / n] * n)
    best: list[float] | None = None
    best_value = upper = math.inf
    lower = -math.inf
    gap = math.inf
    kkt = 0.0
    converged = False
    x: list[float] = []
    stabilise = False
    mark = math.inf  # the gap at the previous look
    for solves in range(1, max_cuts + 1):
        m.rows = base_rows + [entry[0] for entry in cuts]
        res = _solve_lp(m, backend, tol, spec.perturb())
        iterations += res.iterations
        kkt = max(kkt, res.kkt)
        lower = max(lower, res.objective)
        x = [res.x[j] for j in w]
        # true objective at x: the LP objective with the true values of the approximated pieces
        value, size = res.objective, 0.0
        feasible = True
        if b.tf >= 0:
            f = spec.risk(x)
            value += m.cost[b.tf] * (f / b.unit - res.x[b.tf])
            if kind == "max_return" and limit is not None and f > limit * (1.0 + kelley_tol):
                feasible = False
        if b.t2 >= 0:
            value += m.cost[b.t2] * (math.fsum(p * p for p in x) - res.x[b.t2])
        if te_limit is not None and tracking(x) > te_limit * (1.0 + kelley_tol):
            feasible = False
        if feasible and value < best_value:
            best, best_value = x, value
            size = math.fsum(abs(m.cost[j] * res.x[j]) for j in range(m.n_vars))
            upper = max(abs(value), size, 1e-300)
        if best is not None:
            gap = max(best_value - lower, 0.0) / upper
            if gap <= kelley_tol:
                break
        if solves % _CUT_ROUND == 0:
            if gap <= _ENOUGH_GAP and gap > 0.5 * mark:
                break  # stuck at the precision of the linear programmes
            stabilise = stabilise or (solves == _CUT_ROUND and gap > 1e-3)
            mark = gap
        for entry in cuts:
            entry[1] = entry[1] + 1 if slack(entry[0], res.x) > 1e-9 else 0
        cuts[:] = [entry for entry in cuts if entry[1] < _CUT_IDLE]
        if stabilise and best is not None:
            first = len(cuts)
            cut([0.5 * (p + q) for p, q in zip(x, best, strict=True)])
            if all(slack(row, res.x) >= -1e-9 for row, _ in cuts[first:]):
                cut(x)
        else:
            cut(x)
    converged = gap <= max(kelley_tol, _ENOUGH_GAP)
    if best is not None:
        x = best
    cuts_count = added
    pieces = [
        label
        for label, on in (
            (f"{spec.measure} (cutting planes)", b.tf >= 0),
            ("l2", b.t2 >= 0),
            ("tracking_error", te_limit is not None),
        )
        if on
    ]
    notes.append(
        f"approximate: outer approximation of {', '.join(pieces)} with {cuts_count} cuts, "
        f"certified relative gap {gap:.2e}" + ("" if converged else " (not converged)")
    )
    return _Out(x, iterations, cuts_count, gap, kkt, converged, tuple(notes))


def _admits_zero(spec: _Spec, c: Constraints) -> bool:
    """Whether holding nothing meets the constraints."""
    n = spec.n
    lo, up = c.bounds(n)
    if max(lo) > 0.0 or min(up) < 0.0:
        return False
    zero = [0.0] * n
    model = _Builder(replace(spec, measure=""), c, zero, zero, homog=False)
    if model.m.solve().status != "optimal":
        return False
    bench = c.benchmark_weights(n)
    if bench is None or not c.tracking_error:  # a zero limit is among the rows of the model
        return True
    return math.sqrt(max(_dot(bench, _matvec(_scenario_cov(spec), bench)), 0.0)) <= c.tracking_error


def _tail_cannot_gain(spec: _Spec, c: Constraints) -> bool:
    """Whether no portfolio the constraints allow has a negative CVaR, hence (EVaR is never
    below CVaR at the same level) none has a negative EVaR: a linear programme.  A deposit, or an
    arbitrage among the scenarios, makes it false."""
    model = _Builder(replace(spec, measure="cvar"), c, *c.bounds(spec.n), homog=False)
    for j, v in model.risk.items():
        model.m.cost[j] = v
    res = _solve_lp(model.m, "auto", 1e-9, spec.perturb())
    size = math.fsum(abs(v) for row in spec.rows for v in row) / (spec.t * spec.n)
    return res.objective >= -1e-6 * size


def _highest_return(
    mu: Sequence[float],
    constraints: Constraints | None,
    cov: Sequence[Sequence[float]],
    names: Sequence[str] | None = None,
) -> Allocation:
    """The allocation with the highest expected return the constraints allow (where an efficient
    frontier ends): a linear programme; when its solution breaks a tracking-error limit (measured
    with ``cov``), the multiplier search of the quadratic optimisers; branch-and-bound for
    cardinality.  Penalties (L2, turnover) restrict nothing and are ignored."""
    n = len(mu)
    c = constraints if constraints is not None else Constraints()
    nm = _names(names, n)
    values = [float(v) for v in mu]
    if c.has_cardinality:
        lo, up = c.bounds(n)
        base = replace(c, max_assets=None, min_weight=None)

        def solve(lower: list[float], upper: list[float]) -> tuple[float, Any, Allocation]:
            a = _highest_return(values, replace(base, lower=lower, upper=upper), cov, nm)
            assert a.objective is not None
            return -a.objective, a.weights, a

        out = solve_cardinality(
            solve, lo, up, max_assets=c.max_assets, min_weight=c.min_weight,
            method=c.cardinality, exact_max=c.cardinality_exact_max, node_limit=c.cardinality_nodes,
        )  # fmt: skip
        inner: Allocation = out.payload
        return replace(inner, weights=clean_zero(out.weights), notes=inner.notes + out.notes)
    c = replace(c, l2=0.0, turnover_penalty=0.0)
    limit = c.tracking_error
    spec = _Spec([], 0, n, values, values, "", 0.95, None, nm)
    linear = replace(c, benchmark=None, tracking_error=None) if limit else c
    model = _Builder(spec, linear, *c.bounds(n), homog=False)
    # unit-sized objective: the solver tolerances are absolute, expected returns can be tiny
    largest = max(map(abs, values)) or 1.0
    scaled = [v / largest for v in values]
    for j, value in zip(model.w, scaled, strict=True):
        model.m.cost[j] = -value
    res = _solve_lp(model.m, "auto", 1e-9, 0.0)
    w = [res.x[j] for j in model.w]
    kkt, converged, notes = res.kkt, True, ()
    if limit:
        bench = c.benchmark_weights(n)
        assert bench is not None
        d = [a - q for a, q in zip(w, bench, strict=True)]
        if math.sqrt(max(_dot(d, _matvec(cov, d)), 0.0)) > limit:
            zero = [[0.0] * n for _ in range(n)]
            free = QPResult(tuple(w), -_dot(scaled, w), res.kkt, res.iterations, True, True)
            best, note = _qp_tracking(
                zero, scaled, c, n, nm, 1e-9, cov, "highest_return", free=free
            )
            w, kkt, converged, notes = list(best.x), best.kkt, best.converged, (note,)
    lo, up = c.bounds(n)
    w = clean_zero([min(max(v, lo[i]), up[i]) for i, v in enumerate(w)])
    return Allocation(
        tuple(w), nm, "highest_return", c.budget, _dot(values, w), converged, kkt, res.iterations,
        notes=notes,
    )  # fmt: skip


def _min_variance(spec: _Spec, c: Constraints, min_return: float | None, tol: float) -> _Out:
    """``min_risk`` for ``variance`` and ``std`` (same minimiser) without objective penalties:
    the exact QP on the scenario covariance."""
    a = _variance_floor(_scenario_cov(spec), spec.mu, min_return, c, spec.names, tol)
    note = "exact QP on the scenario covariance"
    return _Out(list(a.weights), a.iterations, 0, 0.0, a.kkt or 0.0, a.converged, (note,))


def _barrier_newton_step(grad: Any, y: list[float], g: list[float], b: list[float]) -> list[float]:
    """Newton direction for ``f(y) − Σ b_i ln y_i``: the Hessian of ``f`` by forward differences
    of its gradient (symmetrised) plus ``diag(b / y²)``, with Levenberg damping added until the
    Cholesky factorisation succeeds."""
    n = len(y)
    hess = [[0.0] * n for _ in range(n)]
    for j in range(n):
        h = 1e-6 * y[j]
        moved = list(y)
        moved[j] += h
        gj = grad(moved)
        for i in range(n):
            hess[i][j] = (gj[i] - g[i]) / h
    hess = [[0.5 * (hess[i][j] + hess[j][i]) for j in range(n)] for i in range(n)]
    for i in range(n):
        hess[i][i] += b[i] / (y[i] * y[i])
    rhs = [gi - bi / yi for gi, bi, yi in zip(g, b, y, strict=True)]
    damp = 0.0
    top = max(hess[i][i] for i in range(n))
    while True:
        trial = [
            [v + (damp if i == j else 0.0) for j, v in enumerate(row)] for i, row in enumerate(hess)
        ]
        try:
            return cho_solve(cholesky(trial), rhs)
        except LinAlgError:
            damp = max(2.0 * damp, 1e-10 * top)


_Gradient = Callable[[Sequence[float]], list[float]]
_Atoms = dict[tuple[float, ...], float]  # subgradient -> its weight in the mixture


def _dot(x: Sequence[float], y: Sequence[float]) -> float:
    return math.fsum(p * q for p, q in zip(x, y, strict=True))


def _mixture(atoms: _Atoms, n: int) -> list[float]:
    return [math.fsum(lam * v[i] for v, lam in atoms.items()) for i in range(n)]


def _positive_atoms(grad: _Gradient, b: list[float], max_iter: int) -> _Atoms | None:
    """Subgradients of a sublinear measure ``f`` with mixture weights whose mixture ``u`` is
    positive in every asset, or ``None`` when some long-only portfolio has ``f ≤ 0`` (to the
    precision of the LP): such a ``u`` exists exactly when ``min f`` over the long-only
    portfolios is positive.  That minimum is approached by cutting planes and the LP duals of
    the cuts are the mixture."""
    n = len(b)
    atoms = [tuple(grad(b))]
    scale = max(map(abs, atoms[0])) or 1.0
    if min(atoms[0]) > 1e-12 * scale:  # a constant asset has a marginal risk of rounding noise
        return {atoms[0]: 1.0}
    for _ in range(max_iter):
        model = LPModel()
        y = [model.add_var(0.0, 1.0) for _ in range(n)]
        z = model.add_var(-INF, INF, 1.0)
        for v in atoms:
            model.add_row({**{y[i]: v[i] / scale for i in range(n) if v[i]}, z: -1.0}, -INF, 0.0)
        model.add_row(dict.fromkeys(y, 1.0), 1.0, 1.0)
        res = model.solve()
        if res.status != "optimal":
            raise ValueError(f"risk_budgeting: LP solver stopped with status {res.status}")
        if res.objective > 1e-12:
            weights = [abs(v) for v in res.y[: len(atoms)]]
            total = math.fsum(weights)
            return {v: lam / total for v, lam in zip(atoms, weights, strict=True) if lam > 0.0}
        point = [res.x[j] for j in y]
        cut = tuple(grad(point))
        value = _dot(cut, point)
        if value <= 0.0 or value / scale <= res.objective + 1e-12:
            return None
        atoms.append(cut)
    return None


def _shift(
    atoms: _Atoms,
    b: list[float],
    u: list[float],
    to: tuple[float, ...],
    frm: tuple[float, ...],
) -> list[float]:
    """Move weight from ``frm`` to ``to`` by an exact line search on ``Σ b_i ln u_i`` and
    return the new mixture ``u`` (which stays positive)."""
    d = [p - q for p, q in zip(to, frm, strict=True)]
    step = atoms[frm]
    for ui, di in zip(u, d, strict=True):
        if di < 0.0:
            step = min(step, -0.999999 * ui / di)

    def slope(g: float) -> float:
        return math.fsum(bi * di / (ui + g * di) for bi, ui, di in zip(b, u, d, strict=True))

    if slope(step) < 0.0:
        low, high = 0.0, step
        for _ in range(50):
            mid = 0.5 * (low + high)
            if slope(mid) > 0.0:
                low = mid
            else:
                high = mid
        step = low
    atoms[to] = atoms.get(to, 0.0) + step
    atoms[frm] -= step
    if atoms[frm] <= 0.0:
        del atoms[frm]
    return _mixture(atoms, len(b))


def _barrier_dual(
    grad: _Gradient, b: list[float], atoms: _Atoms, tol: float, max_iter: int
) -> tuple[list[float], float, int]:
    """Minimise ``f(y) − Σ b_i ln y_i`` for a sublinear ``f`` through its dual: maximise
    ``Σ b_i ln u_i`` over the convex set of subgradients ``u``, so that ``y_i = b_i/u_i``
    (fully corrective Frank-Wolfe; ``atoms`` is updated in place).  Returns ``(y, gap, steps)``
    with ``gap = f(y) − u·y`` (``u·y = 1``), a bound on how far ``y`` is from the minimum, and
    ``y`` the point with the smallest gap met.  Stops at ``gap ≤ tol``; polyhedral measures get
    there in a few steps, curved ones (ulcer, evar) level off, so after 30 steps a gap within
    ``_ENOUGH_GAP`` is taken."""
    u = _mixture(atoms, len(b))
    best: tuple[float, list[float]] = (math.inf, [])
    steps = 0
    while True:
        y = [bi / ui for bi, ui in zip(b, u, strict=True)]
        cut = tuple(grad(y))
        gap = _dot(cut, y) - 1.0
        if gap < best[0]:
            best = (gap, y)
        if gap <= tol or steps >= min(max_iter, 300) or (steps >= 30 and best[0] <= _ENOUGH_GAP):
            return best[1], best[0], steps
        steps += 1
        u = _shift(atoms, b, u, cut, min(atoms, key=lambda v: _dot(v, y)))
        for _ in range(100):  # re-optimise the weights of the subgradients already known
            y = [bi / ui for bi, ui in zip(b, u, strict=True)]
            high = max(atoms, key=lambda v: _dot(v, y))
            low = min(atoms, key=lambda v: _dot(v, y))
            if _dot(high, y) - _dot(low, y) <= max(tol, 0.1 * gap):
                break
            u = _shift(atoms, b, u, high, low)


def _barrier_newton(
    value: Callable[[Sequence[float]], float],
    grad: _Gradient,
    b: list[float],
    y: list[float],
    tol: float,
    max_iter: int,
) -> tuple[list[float], int]:
    """Damped Newton steps on ``f(y) − Σ b_i ln y_i`` (an Armijo line search staying in
    ``y > 0``) until the risk shares are within ``tol`` of ``b`` or no descent is left; returns
    ``(y, steps)``.  Where the gradient is continuous this takes about ten steps."""

    def phi(v: Sequence[float]) -> float:
        return value(v) - math.fsum(bi * math.log(vi) for bi, vi in zip(b, v, strict=True))

    steps = 0
    while steps < min(max_iter, 50):
        g = grad(y)
        f = _dot(y, g)
        if (
            not f > 0
            or max(abs(yi * gi / f - bi) for yi, gi, bi in zip(y, g, b, strict=True)) <= tol
        ):
            break
        steps += 1
        direction = _barrier_newton_step(grad, y, g, b)
        slope = math.fsum(
            (gi - bi / yi) * di for gi, bi, yi, di in zip(g, b, y, direction, strict=True)
        )
        if not slope > 0:
            break
        t = min([1.0] + [0.99 * yi / di for yi, di in zip(y, direction, strict=True) if di > 0])
        base = phi(y)
        # a decrease below the rounding of phi cannot be seen: then take the Newton step
        blind = slope <= 1e-12 * (1.0 + abs(base))
        while t > 1e-12:
            cand = [yi - t * di for yi, di in zip(y, direction, strict=True)]
            if blind or phi(cand) <= base - 1e-4 * t * slope:
                break
            t *= 0.5
        else:
            break  # rounding: no descent left at this precision
        y = cand
    return y, steps


def _matvec(a: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    return [math.fsum(p * q for p, q in zip(row, x, strict=True)) for row in a]


def _scenario_cov(spec: _Spec) -> list[list[float]]:
    t, n = spec.t, spec.n
    rc = [[spec.rows[a][i] - spec.mean[i] for i in range(n)] for a in range(t)]
    return [
        [math.fsum(rc[a][i] * rc[a][j] for a in range(t)) / (t - 1) for j in range(n)]
        for i in range(n)
    ]


def _charnes_cooper(spec: _Spec, c: Constraints, rf: float, *, backend: str, tol: float) -> _Out:
    n = spec.n
    lo, up = c.bounds(n)
    b = _Builder(spec, c, lo, up, homog=True)
    for j, v in b.risk.items():
        b.m.cost[j] = v
    # normalise the excess return to its natural scale so that y = κ·w stays O(1)
    scale = max((abs(m - rf) for m in spec.mu), default=1.0) or 1.0
    b.m.add_row({**{b.w[i]: spec.mu[i] for i in range(n)}, b.kappa: -rf}, scale, scale)
    try:
        res = _solve_lp(b.m, backend, tol, spec.perturb())
    except ValueError as exc:
        if isinstance(exc, InfeasibleError) or "unbounded" in str(exc):
            raise InfeasibleError(
                "ratio: no feasible portfolio has a positive excess return"
            ) from exc
        raise
    kappa = res.x[b.kappa]
    if kappa <= 1e-12:
        raise InfeasibleError("ratio: no feasible portfolio has a positive excess return")
    x = [res.x[j] / kappa for j in b.w]
    return _Out(x, res.iterations, 0, 0.0, res.kkt, True, ("ratio solved by Charnes-Cooper LP",))


def _dinkelbach(
    spec: _Spec, c: Constraints, rf: float, *, kelley_tol: float, max_cuts: int,
    backend: str, tol: float,
) -> _Out:  # fmt: skip
    n = spec.n
    penalty_l2, tau = c.l2, c.turnover_penalty
    cur = c.current_weights(n)
    base = c

    def numerator(x: Sequence[float]) -> float:
        value = math.fsum(m * v for m, v in zip(spec.mu, x, strict=True)) - rf
        if penalty_l2:
            value -= penalty_l2 * math.fsum(v * v for v in x)
        if tau and cur is not None:
            value -= tau * math.fsum(abs(a - b) for a, b in zip(x, cur, strict=True))
        return value

    q = 0.0
    total_iters = 0
    out: _Out | None = None
    used = 0
    for _ in range(80):
        used += 1
        out = _optimise(
            spec, base, "utility", lam=q, kelley_tol=kelley_tol, max_cuts=max_cuts,
            backend=backend, tol=tol,
        )  # fmt: skip
        total_iters += out.iterations
        risk = spec.risk(out.w)
        num = numerator(out.w)
        if num - q * risk <= 1e-10 * (1.0 + abs(num)):
            break
        if risk <= 1e-300:
            raise ValueError("ratio: a feasible portfolio has zero risk and positive excess return")
        q = num / risk
    assert out is not None
    if numerator(out.w) <= 0:
        raise InfeasibleError("ratio: no feasible portfolio has a positive excess return")
    return replace(
        out,
        iterations=total_iters,
        notes=out.notes + (f"ratio solved by Dinkelbach ({used} iterations)",),
    )


def mean_risk(
    scenarios: Sequence[Sequence[float]],
    measure: str = "cvar",
    objective: str = "min_risk",
    *,
    mu: Sequence[float] | None = None,
    level: float = 0.95,
    target: float | None = None,
    risk_free: float = 0.0,
    risk_aversion: float = 1.0,
    risk_limit: float | None = None,
    min_return: float | None = None,
    constraints: Constraints | None = None,
    names: Sequence[str] | None = None,
    tol: float = 1e-9,
    kelley_tol: float = 1e-7,
    max_cuts: int = 800,
    backend: str = "auto",
) -> Allocation:
    """Scenario mean-risk optimisation (see the module docstring for the formulations).

    ``scenarios[t][i]`` are per-period asset returns; ``mu`` the expected returns (default the
    scenario means).  ``objective``: ``"min_risk"`` (optionally with ``min_return``),
    ``"max_return"`` (subject to ``risk_limit`` when given), ``"utility"`` (maximise
    ``μ'w − risk_aversion·risk``) or ``"ratio"`` (maximise ``(μ'w − risk_free)/risk``).
    ``level`` is the confidence of ``cvar``/``evar``/``cdar``; ``target`` the fixed threshold of
    ``flpm``/``slpm``/``semi_variance`` (default: the scenario mean).  ``Allocation.objective``
    is the optimised quantity in its natural sense (the risk for ``min_risk``, the return for
    ``max_return``, the utility, the ratio); ``info`` carries ``risk``, ``return`` and ``ratio``.
    """
    measure = _ALIASES.get(measure, measure)
    _builtin_measure(measure, "mean_risk")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {list(OBJECTIVES)}")
    rows, t, n = check_scenarios(scenarios)
    nm = _names(names, n)
    c = constraints if constraints is not None else Constraints()
    mean = [math.fsum(rows[a][i] for a in range(t)) / t for i in range(n)]
    if mu is None:
        mu_list = list(mean)
    else:
        mu_list = [float(v) for v in mu]
        if len(mu_list) != n or not all(math.isfinite(v) for v in mu_list):
            raise ValueError("mu must hold one finite expected return per asset")
    lev = _check_level(measure, level)
    if not (math.isfinite(risk_aversion) and risk_aversion > 0):
        raise ValueError("risk_aversion must be positive and finite")
    if risk_limit is not None and (objective != "max_return" or not risk_limit > 0):
        raise ValueError("risk_limit is a positive bound used only with objective='max_return'")
    if min_return is not None and objective != "min_risk":
        raise ValueError("min_return is used only with objective='min_risk'")
    if target is not None and measure not in ("flpm", "slpm", "semi_variance"):
        raise ValueError("target applies only to flpm, slpm and semi_variance")
    if c.has_cardinality:

        def run(cc: Constraints) -> Allocation:
            return mean_risk(
                rows, measure, objective, mu=mu_list, level=lev, target=target,
                risk_free=risk_free, risk_aversion=risk_aversion, risk_limit=risk_limit,
                min_return=min_return, constraints=cc, names=nm, tol=tol,
                kelley_tol=kelley_tol, max_cuts=max_cuts, backend=backend,
            )  # fmt: skip

        def value(a: Allocation) -> float:
            assert a.objective is not None
            return a.objective if objective == "min_risk" else -a.objective

        lo0, up0 = c.bounds(n)
        base = replace(c, max_assets=None, min_weight=None)

        def solve(lower: list[float], upper: list[float]) -> tuple[float, Any, Allocation]:
            a = run(replace(base, lower=lower, upper=upper))
            return value(a), a.weights, a

        out = solve_cardinality(
            solve, lo0, up0, max_assets=c.max_assets, min_weight=c.min_weight,
            method=c.cardinality, exact_max=c.cardinality_exact_max, node_limit=c.cardinality_nodes,
        )  # fmt: skip
        inner: Allocation = out.payload
        return replace(inner, weights=clean_zero(out.weights), notes=inner.notes + out.notes)
    spec = _Spec(rows, t, n, mu_list, mean, measure, lev, target, nm)
    common = {"kelley_tol": kelley_tol, "max_cuts": max_cuts, "backend": backend, "tol": tol}
    if objective == "ratio":
        pure_lp = (
            measure in LP_MEASURES
            and c.l2 == 0.0
            and c.turnover_penalty == 0.0
            and (c.tracking_error is None or c.tracking_error == 0.0)
        )
        if pure_lp:
            out_r = _charnes_cooper(spec, c, risk_free, backend=backend, tol=tol)
        else:
            out_r = _dinkelbach(spec, c, risk_free, **common)
    elif (
        objective == "min_risk"
        and measure in ("variance", "std")
        and not (c.l2 or c.turnover_penalty)
    ):
        out_r = _min_variance(spec, c, min_return, tol)
    elif objective == "min_risk":
        out_r = _optimise(spec, c, "min_risk", min_return=min_return, **common)
    elif objective == "max_return":
        out_r = _optimise(spec, c, "max_return", limit=risk_limit, **common)
        if risk_limit is not None:
            # the LP's anti-degeneracy perturbation (1e-8 absolute) and the Kelley gap can leave the
            # risk a little above the limit; tighten the limit by the excess until it holds
            lo_, up_ = c.bounds(n)
            tight = risk_limit
            for _ in range(4):
                wv = [min(max(v, lo_[i]), up_[i]) for i, v in enumerate(out_r.w)]
                excess = spec.risk(wv) - risk_limit
                if excess <= 1e-12 * risk_limit:
                    break
                tight -= excess * 1.05
                if tight <= 0:
                    break
                try:
                    out_r = _optimise(spec, c, "max_return", limit=tight, **common)
                except ValueError:  # the limit sits at the minimum attainable risk
                    break
    else:
        out_r = _optimise(spec, c, "utility", lam=risk_aversion, **common)
    lo, up = c.bounds(n)
    w = clean_zero([min(max(v, lo[i]), up[i]) for i, v in enumerate(out_r.w)])
    risk = spec.risk(w)
    ret = math.fsum(m * v for m, v in zip(mu_list, w, strict=True))
    info: dict[str, float] = {"risk": risk, "return": ret, "cuts": float(out_r.cuts),
                              "lp_iterations": float(out_r.iterations)}  # fmt: skip
    if risk > 0:
        info["ratio"] = (ret - risk_free) / risk
    if out_r.cuts:
        info["kelley_gap"] = out_r.gap
    natural = {
        "min_risk": risk,
        "max_return": ret,
        "utility": ret - risk_aversion * risk,
        "ratio": info.get("ratio", math.nan),
    }[objective]
    return Allocation(
        tuple(w), nm, f"mean_risk:{measure}:{objective}", c.budget, natural, out_r.converged,
        out_r.kkt, out_r.iterations, info, out_r.notes,
    )  # fmt: skip


# ----------------------------------------------------------------------------------------
# Risk budgeting
# ----------------------------------------------------------------------------------------


def risk_budgeting(
    scenarios: Sequence[Sequence[float]],
    measure: str = "cvar",
    budgets: Sequence[float] | None = None,
    *,
    level: float = 0.95,
    target: float | None = None,
    budget: float = 1.0,
    names: Sequence[str] | None = None,
    tol: float = 1e-9,
    max_iter: int = 5000,
) -> Allocation:
    """Long-only portfolio with Euler risk contributions proportional to ``budgets`` (default
    equal), ``Σ w = budget``.

    For a positively homogeneous convex measure ``f`` the minimiser of the convex
    ``φ(y) = f(y) − Σ b_i ln y_i`` over ``y > 0`` has contributions proportional to the budgets;
    it is rescaled to the budget.  An asset may have a negative marginal risk (a hedge).
    variance and std are :func:`~vietquant.portfolio.optimize.risk_parity` on the scenario
    covariance.  The other measures with a continuous gradient (semi_variance, slpm, evar, ulcer)
    are solved by Newton steps.  The rest, and a smooth one where Newton stops short (a kink, e.g.
    evar of very few scenarios), are solved through the dual over the subgradients of ``f``
    (Frank-Wolfe on the risk envelope), which gives a certificate, ``info["gap"]``: an upper
    bound on ``φ`` above its minimum.  ``info["rc_error"]`` is the largest difference between the
    budgets and the shares of the measure's own gradient (``euler_contributions``); at the
    optimum of a piecewise-linear measure (cvar, mad, cdar, ...) the portfolio can sit on a kink,
    where contributions are not unique, so ``rc_error`` may stay above ``tol`` although the
    weights are optimal.  ``converged`` means ``rc_error <= max(tol, 1e-7)`` or
    ``gap <= max(tol, 5e-6)``; when it is ``False`` a direct call still returns the weights,
    flagged in ``notes``, while :func:`~vietquant.portfolio.optimize` refuses them.  Raises when
    ``f`` is
    not positive on every long-only portfolio: then ``φ`` is unbounded below and no risk-budget
    portfolio exists.
    """
    measure = _ALIASES.get(measure, measure)
    _builtin_measure(measure, "risk_budgeting")
    rows, _, n = check_scenarios(scenarios)
    nm = _names(names, n)
    b = [1.0 / n] * n if budgets is None else [float(v) for v in budgets]
    if len(b) != n or any(not (math.isfinite(v) and v > 0) for v in b):
        raise ValueError("budgets must be positive, one per asset")
    total_b = sum(b)
    b = [v / total_b for v in b]
    if not (math.isfinite(budget) and budget > 0):
        raise ValueError("budget must be positive and finite")
    lev = _check_level(measure, level)
    degree = 2 if measure in ("variance", "semi_variance") else 1
    from vietquant.portfolio.riskmeasures import _degree

    _degree(measure, target)

    # a degree-2 measure has the risk shares of its square root, which is sublinear
    def value(v: Sequence[float]) -> float:
        risk = portfolio_risk(measure, v, rows, level=lev, target=target)
        return math.sqrt(risk) if degree == 2 else risk

    def grad(v: Sequence[float]) -> list[float]:
        g = risk_gradient(measure, v, rows, level=lev, target=target)
        if degree == 1:
            return g
        root = math.sqrt(max(_dot(v, g) / 2.0, 0.0))
        return [c / (2.0 * root) for c in g] if root > 0.0 else [0.0] * n

    def share_error(v: Sequence[float]) -> float:
        g = grad(v)
        f = _dot(v, g)
        return max(abs(vi * gi / f - bi) for vi, gi, bi in zip(v, g, b, strict=True))

    atoms = _positive_atoms(grad, b, max_iter)
    if atoms is None:
        raise ValueError(
            f"risk_budgeting: {measure} is not positive on every long-only portfolio, so "
            "f(y) − Σ b ln y is unbounded below and no risk-budget portfolio exists"
        )
    accept = max(tol, 1e-7)
    enough = max(tol, _ENOUGH_GAP)
    info: dict[str, float] = {}
    steps = 0
    y: list[float] | None = None
    if measure in ("variance", "std"):
        parity = risk_parity(sample_covariance(rows), budgets=b, names=nm)
        y, steps = list(parity.weights), parity.iterations
    elif measure in _SMOOTH_MEASURES:
        # start at equal weights scaled to f(y) = 1, the value of f at the minimiser
        start = [1.0 / (n * value([1.0 / n] * n))] * n
        y, steps = _barrier_newton(value, grad, b, start, tol, max_iter)
        if share_error(y) > accept:
            cut = tuple(grad(y))  # close to the minimiser: a warm start for the dual
            if min(cut) > 0.0:
                atoms = {cut: 1.0}
            y = None
    if y is None:
        y, info["gap"], more = _barrier_dual(grad, b, atoms, tol, max_iter - steps)
        steps += more
    w = [budget * v / sum(y) for v in y]
    info["rc_error"] = err = share_error(w)
    gap = info.get("gap", math.inf)
    converged = err <= accept or gap <= enough
    notes: tuple[str, ...] = ()
    if not converged:
        notes = (f"approximate: certified gap {gap:.2e} above {enough:.0e}",)
    elif err > accept:
        notes = (
            f"optimal (certified gap {max(gap, 0.0):.1e}) at a kink of {measure}: contributions "
            f"are not unique there, those of its gradient differ from the budgets by {err:.2e}",
        )
    return Allocation(
        tuple(w), nm, f"risk_budget:{measure}", budget,
        portfolio_risk(measure, w, rows, level=lev, target=target), converged, None, steps,
        info, notes,
    )  # fmt: skip
