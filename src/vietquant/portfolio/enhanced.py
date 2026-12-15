"""Enhanced indexing: maximise a signal's active return inside a tracking-error budget.

``enhanced_index`` solves::

    max   s'(w − b) − τ Σ|w − w0|
    s.t.  sqrt((w − b)' Σ (w − b)) ≤ te_budget,   Σ w = Σ b,
          |w_i − b_i| ≤ max_active,   lower ≤ w ≤ upper

where ``b`` are the benchmark weights, ``s`` the expected active return per asset, ``τ`` the
turnover penalty against the current holdings ``w0`` (default ``b``).  The tracking-error
constraint is handled by its Lagrangian: for a multiplier ``λ`` the problem is the QP
``min ½λ(w−b)'Σ(w−b) − s'(w−b) + τ Σ|w−w0|`` (box + budget + L1, solved by the fast solver of
:mod:`~vietquant.portfolio._qp`), whose tracking error falls monotonically in ``λ``; ``λ`` is
bracketed and bisected until the tracking error sits on the budget (relative gap 1e-9).  A budget of
``0`` returns the benchmark exactly.  When the box constraints already keep the tracking error
under the budget the budget is not binding and the note says so.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from vietquant.numerics.linalg import check_covariance, dot, matvec, quad_form
from vietquant.portfolio._qp import solve_qp
from vietquant.portfolio.lp import LPModel
from vietquant.portfolio.optimize import Allocation, _names

__all__ = ["enhanced_index"]


def enhanced_index(
    signal: Sequence[float],
    benchmark_weights: Sequence[float],
    cov: Sequence[Sequence[float]],
    te_budget: float,
    max_active: float | Sequence[float] | None = None,
    turnover_penalty: float = 0.0,
    *,
    current: Sequence[float] | None = None,
    long_only: bool = True,
    names: Sequence[str] | None = None,
    tol: float = 1e-9,
) -> Allocation:
    """Active weights maximising the signal under a tracking-error budget (module docstring).

    ``te_budget`` is in the units of ``sqrt(cov)`` (per period).  ``max_active`` bounds
    ``|w_i − b_i|`` (scalar or per asset); with ``long_only`` (default) weights are also ``≥ 0``.
    ``Allocation.objective`` is the expected active return ``s'(w − b)``; ``info`` has
    ``tracking_error``, ``active_return``, ``active_share``, ``lambda``.
    """
    n = check_covariance(cov)
    s = [float(v) for v in signal]
    bench = [float(v) for v in benchmark_weights]
    if len(s) != n or len(bench) != n or not all(map(math.isfinite, s + bench)):
        raise ValueError("signal and benchmark_weights must hold one finite value per asset")
    if not (math.isfinite(te_budget) and te_budget >= 0):
        raise ValueError("te_budget must be finite and nonnegative")
    if not (math.isfinite(turnover_penalty) and turnover_penalty >= 0):
        raise ValueError("turnover_penalty must be finite and nonnegative")
    nm = _names(names, n)
    budget = sum(bench)
    if max_active is None:
        cap = [math.inf] * n
    elif isinstance(max_active, int | float):
        cap = [float(max_active)] * n
    else:
        cap = [float(v) for v in max_active]
    if len(cap) != n or any(not v >= 0 for v in cap):
        raise ValueError("max_active must be nonnegative, scalar or one per asset")
    lo = [max(0.0 if long_only else -1.0, b - c) for b, c in zip(bench, cap, strict=True)]
    up = [
        min(max(1.0, budget) if long_only else 1.0, b + c) for b, c in zip(bench, cap, strict=True)
    ]
    if any(a > b + 1e-12 for a, b in zip(lo, up, strict=True)):
        raise ValueError("benchmark violates the weight bounds")
    lo = [min(a, b) for a, b in zip(lo, bench, strict=True)]
    up = [max(a, b) for a, b in zip(up, bench, strict=True)]
    w0 = bench if current is None else [float(v) for v in current]
    if len(w0) != n:
        raise ValueError("current must hold one weight per asset")
    sigma = [list(r) for r in cov]
    sb = matvec(sigma, bench)

    def te(w: Sequence[float]) -> float:
        d = [a - b for a, b in zip(w, bench, strict=True)]
        return math.sqrt(max(quad_form(sigma, d), 0.0))

    def stats(w: Sequence[float], lam: float, note: str, converged: bool, kkt: float) -> Allocation:
        active = dot(s, [a - b for a, b in zip(w, bench, strict=True)])
        share = 0.5 * sum(abs(a - b) for a, b in zip(w, bench, strict=True))
        info = {"tracking_error": te(w), "active_return": active, "active_share": share,
                "lambda": lam}  # fmt: skip
        return Allocation(tuple(w), nm, "enhanced_index", budget, active, converged, kkt, 0, info,
                          (note,))  # fmt: skip

    if te_budget == 0.0:
        return stats(bench, math.inf, "te_budget=0: benchmark returned", True, 0.0)

    def at(lam: float):  # type: ignore[no-untyped-def]
        h = [[lam * v for v in r] for r in sigma]
        lin = [si + lam * sbi for si, sbi in zip(s, sb, strict=True)]
        return solve_qp(h, lin, lo, up, budget=budget, tau=turnover_penalty, w0=w0, tol=tol)

    # Budget slack first: the linear programme (λ = 0) is exact where the λ → 0 limit of the QP
    # (a vanishing Hessian) is numerically hopeless.
    free_lp = _signal_lp(s, lo, up, budget, turnover_penalty, w0)
    if free_lp is not None and te(free_lp) <= te_budget * (1.0 + 1e-9):
        note = "tracking-error budget not binding (box constraints limit the active risk)"
        return stats(free_lp, 0.0, note, True, 0.0)

    mean_var = sum(sigma[i][i] for i in range(n)) / n
    scale = max(abs(v) for v in s) or 1.0
    lam0 = scale / (te_budget * math.sqrt(max(mean_var, 1e-300)) * math.sqrt(n))
    res = at(lam0)
    lo_lam, hi_lam = None, None
    best = res
    if te(res.x) <= te_budget:
        hi_lam = lam0
        for _ in range(30):
            lam = hi_lam / 4.0
            cand = at(lam)
            if not cand.converged:
                break
            if te(cand.x) > te_budget:
                lo_lam = lam
                break
            hi_lam, best = lam, cand
        else:
            lo_lam = None
        if lo_lam is None:
            note = "tracking-error budget not binding (box constraints limit the active risk)"
            return stats(best.x, hi_lam, note, best.converged, best.kkt)
    else:
        lo_lam = lam0
        for _ in range(60):
            lam = lo_lam * 4.0
            cand = at(lam)
            if te(cand.x) <= te_budget:
                hi_lam, best = lam, cand
                break
            lo_lam = lam
        else:
            raise ValueError("tracking-error budget is not attainable")
    assert lo_lam is not None and hi_lam is not None
    for _ in range(100):
        if te_budget - te(best.x) <= 1e-9 * te_budget:
            break
        mid = math.sqrt(lo_lam * hi_lam)
        cand = at(mid)
        if te(cand.x) <= te_budget:
            hi_lam, best = mid, cand
        else:
            lo_lam = mid
    return stats(best.x, hi_lam, "tracking-error budget binding (Lagrangian bisection)",
                 best.converged, best.kkt)  # fmt: skip


def _signal_lp(
    signal: Sequence[float],
    lo: Sequence[float],
    up: Sequence[float],
    budget: float,
    tau: float,
    w0: Sequence[float],
) -> list[float] | None:
    """``max s'w − τ Σ|w − w0|`` over the box and ``Σ w = budget`` (no risk term); ``None`` if the
    solver does not report an optimal point."""
    n = len(signal)
    model = LPModel()
    w = [model.add_var(lo[i], up[i], -signal[i]) for i in range(n)]
    if tau > 0.0:
        plus = model.add_vars(n, cost=tau)
        minus = model.add_vars(n, cost=tau)
        for i in range(n):
            model.add_row({w[i]: 1.0, plus[i]: -1.0, minus[i]: 1.0}, w0[i], w0[i])
    model.add_row(dict.fromkeys(w, 1.0), budget, budget)
    res = model.solve()
    return [res.x[j] for j in w] if res.status == "optimal" and res.kkt <= 1e-7 else None
