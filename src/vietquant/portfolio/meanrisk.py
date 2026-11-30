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
* **Outer approximation** (Kelley cutting planes on top of the same LP; *approximate*, gap reported
  in ``info["kelley_gap"]`` and ``Allocation.converged``): the convex measures without an LP form
  here — ``evar``, ``gmd``, ``ulcer``, ``slpm``, ``semi_variance``, ``variance``, ``std`` — plus
  the quadratic pieces ``l2`` and ``tracking_error`` when combined with an LP measure.  Variance
  proper belongs to :func:`~vietquant.portfolio.optimize.minimum_variance` (exact QP).
* **Ratio** objective: the Charnes–Cooper transform when the problem is a pure LP (one LP,
  exact), else Dinkelbach iterations on the utility problem.  With ``l2`` or a turnover penalty the
  penalty is subtracted from the numerator (excess return) before dividing by risk.

Cardinality / minimum position wrap the whole solve in the branch-and-bound of
:mod:`~vietquant.portfolio._cardinality`; the note in ``Allocation.notes`` says whether the result
is proven optimal.  Dense-tableau simplex cost grows with ``T²``: a few hundred scenarios take
seconds with NumPy installed and minutes in pure Python (see :mod:`~vietquant.portfolio.lp`).

``risk_budgeting`` finds the long-only fully invested portfolio whose Euler risk contributions
are proportional to the given budgets, for any measure with positive marginal risks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from vietquant.portfolio._cardinality import clean_zero, solve_cardinality
from vietquant.portfolio.lp import INF, LPModel
from vietquant.portfolio.optimize import Allocation, Constraints, _names
from vietquant.portfolio.riskmeasures import (
    CUT_MEASURES,
    LP_MEASURES,
    MEASURES,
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
        about ``1e-8`` relative to the returns, whatever their units."""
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
        self.tf = -1  # outer-approximated measure value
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
        if name in CUT_MEASURES:
            self.tf = m.add_var(0.0, INF)
            self.risk = {self.tf: 1.0}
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
    res = model.solve(tol=tol, backend=backend, perturb=perturb)
    if res.status == "infeasible":
        raise ValueError("infeasible: the constraints admit no portfolio")
    if res.status == "unbounded":
        raise ValueError("mean_risk: the problem is unbounded under these constraints")
    if res.status != "optimal":
        raise ValueError(f"mean_risk: LP solver stopped with status {res.status}")
    if res.kkt > 1e-6:
        raise ValueError(
            f"mean_risk: LP solution failed its optimality certificate (kkt={res.kkt:.2e})"
        )
    return res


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
    sigma: list[list[float]] | None = None
    te_limit = None if (bench is None or b.pin_te) else c.tracking_error
    if te_limit is not None:
        sigma = _scenario_cov(spec)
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
        b.row(dict(b.risk), -INF, limit)
    if min_return is not None:
        b.row({w[i]: spec.mu[i] for i in range(n)}, min_return, INF)
    if b.t2 >= 0:
        cost[b.t2] = cost.get(b.t2, 0.0) + c.l2
    if b.turn and c.turnover_penalty > 0:
        for j in b.turn:
            cost[j] = cost.get(j, 0.0) + c.turnover_penalty
    for j, v in cost.items():
        m.cost[j] = v
    nonlinear = b.tf >= 0 or b.t2 >= 0 or te_limit is not None
    notes: list[str] = []
    cuts = 0
    iterations = 0
    start = [c.budget / n] * n

    def add_cuts(point: Sequence[float]) -> None:
        nonlocal cuts
        if b.tf >= 0:
            f = spec.risk(point)
            g = spec.gradient(point)
            const = f - math.fsum(gi * pi for gi, pi in zip(g, point, strict=True))
            m.add_row({b.tf: 1.0, **{w[i]: -g[i] for i in range(n) if g[i]}}, const, INF)
            cuts += 1
        if b.t2 >= 0:
            sq = math.fsum(p * p for p in point)
            m.add_row({b.t2: 1.0, **{w[i]: -2.0 * point[i] for i in range(n)}}, -sq, INF)
            cuts += 1
        if te_limit is not None and sigma is not None and bench is not None:
            d = [p - q for p, q in zip(point, bench, strict=True)]
            sd = _matvec(sigma, d)
            te = math.sqrt(max(math.fsum(a * q for a, q in zip(d, sd, strict=True)), 0.0))
            if te > 1e-14:
                grad = [v / te for v in sd]
                rhs = te_limit - te + math.fsum(gi * p for gi, p in zip(grad, point, strict=True))
                m.add_row({w[i]: grad[i] for i in range(n) if grad[i]}, -INF, rhs)
                cuts += 1

    if not nonlinear:
        res = _solve_lp(m, backend, tol, spec.perturb())
        x = [res.x[j] for j in w]
        return _Out(x, res.iterations, 0, 0.0, res.kkt, True, tuple(notes))
    add_cuts(start)
    x = list(start)
    gap = math.inf
    kkt = 0.0
    converged = False
    for _ in range(max_cuts):
        res = _solve_lp(m, backend, tol, spec.perturb())
        iterations += res.iterations
        kkt = max(kkt, res.kkt)
        x = [res.x[j] for j in w]
        gap = 0.0
        if b.tf >= 0:
            f = spec.risk(x)
            gap = max(gap, (f - res.x[b.tf]) / max(abs(f), 1e-300))
        if b.t2 >= 0:
            sq = math.fsum(p * p for p in x)
            gap = max(gap, (sq - res.x[b.t2]) / max(sq, 1e-300))
        if te_limit is not None and sigma is not None and bench is not None:
            d = [p - q for p, q in zip(x, bench, strict=True)]
            te = math.sqrt(
                max(math.fsum(a * q for a, q in zip(d, _matvec(sigma, d), strict=True)), 0.0)
            )
            gap = max(gap, (te - te_limit) / max(te_limit, 1e-300))
        if gap <= kelley_tol:
            converged = True
            break
        add_cuts(x)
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
        f"approximate: outer approximation of {', '.join(pieces)} with {cuts} cuts, "
        f"relative gap {max(gap, 0.0):.2e}" + ("" if converged else " (not converged)")
    )
    return _Out(x, iterations, cuts, max(gap, 0.0), kkt, converged, tuple(notes))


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
        if "infeasible" in str(exc) or "unbounded" in str(exc):
            raise ValueError("ratio: no feasible portfolio has a positive excess return") from exc
        raise
    kappa = res.x[b.kappa]
    if kappa <= 1e-12:
        raise ValueError("ratio: no feasible portfolio has a positive excess return")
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
        raise ValueError("ratio: no feasible portfolio has a positive excess return")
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
    max_cuts: int = 400,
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
    if measure not in MEASURES:
        raise ValueError(f"unknown risk measure {measure!r}; choose from {list(MEASURES)}")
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

    For a positively homogeneous convex measure ``f`` the minimiser of ``f(y) − Σ b_i ln y_i`` has
    ``y_i ∂f/∂y_i = b_i``; it is found by a damped multiplicative fixed point
    ``y ← y^{1−η} (b/∇f)^η`` (η halves when the budget error stops falling) and rescaled to the
    budget.  Smooth measures (variance, std, ulcer, slpm, semi_variance, evar) converge to
    ``tol``; piecewise-linear ones (cvar, mad, cdar, ...) have kinked gradients and can stall at a
    larger error, reported in ``info["rc_error"]`` with ``converged=False``.  Raises when some
    asset has a non-positive marginal risk (no long-only portfolio can spend its budget).
    """
    measure = _ALIASES.get(measure, measure)
    if measure not in MEASURES:
        raise ValueError(f"unknown risk measure {measure!r}; choose from {list(MEASURES)}")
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
    y = [1.0 / n] * n
    eta = 0.5
    err_prev = math.inf
    err = math.inf
    it = 0
    for _ in range(max_iter):
        it += 1
        g = risk_gradient(measure, y, rows, level=lev, target=target)
        if any(v <= 0 for v in g):
            raise ValueError(
                "risk_budgeting: an asset has non-positive marginal risk under "
                f"{measure}; its contribution cannot be budgeted"
            )
        f = math.fsum(yi * gi for yi, gi in zip(y, g, strict=True)) / degree
        share = [yi * gi / degree / f for yi, gi in zip(y, g, strict=True)]
        err = max(abs(s - bi) for s, bi in zip(share, b, strict=True))
        if err <= tol:
            break
        if err >= err_prev:
            eta = max(eta * 0.5, 1e-3)
        err_prev = err
        z = [bi / gi for bi, gi in zip(b, g, strict=True)]
        y = [(yi ** (1.0 - eta)) * (zi**eta) for yi, zi in zip(y, z, strict=True)]
        s = sum(y)
        y = [v / s for v in y]
    w = [budget * v / sum(y) for v in y]
    g = risk_gradient(measure, w, rows, level=lev, target=target)
    f = math.fsum(wi * gi for wi, gi in zip(w, g, strict=True)) / degree
    err = max(abs(wi * gi / degree / f - bi) for wi, gi, bi in zip(w, g, b, strict=True))
    return Allocation(
        tuple(w), nm, f"risk_budget:{measure}", budget, portfolio_risk(
            measure, w, rows, level=lev, target=target
        ), err <= tol, None, it,
        {"rc_error": err}, (() if err <= tol else (
            f"approximate: risk-contribution error {err:.2e} above tol {tol:.0e} "
            "(kinked gradient or iteration limit)",
        )),
    )  # fmt: skip
