"""Finite-difference solver for one-dimensional inventory-control HJB equations.

The solver treats the generic problem (Cartea, Jaimungal and Penalva, *Algorithmic and
High-Frequency Trading*, CUP 2015, ch. 6 and Appendix; Cartea and Jaimungal, "Incorporating
order-flow into optimal execution", *Mathematics and Financial Economics* 10, 2016, DOI
10.1007/s11579-016-0162-z; upwind monotone schemes: Barles and Souganidis, *Asymptotic
Analysis* 4, 1991; Forsyth and Labahn, *J. Comput. Finance* 11(2), 2007)::

    h_t(t, q) + source(t, q) + max_u { reward(t, q, u) + u h_q(t, q) } = 0,   h(T, q) = terminal(q)

for the value ``h`` of a deterministic inventory ``q`` that moves at the controlled rate
``dq/dt = u``.  ``reward`` is the running reward per unit time of the control, ``source`` the
control-free running reward.  For optimal liquidation with selling speed ``nu = -u`` the
Cartea-Jaimungal equation is ``reward = -k u^2 + b q u`` (impact temporary ``k``, permanent
``b``), ``source = b mu q - phi q^2`` and ``terminal = -alpha q^2``; see
:meth:`vietquant.optimal.execution.CarteaJaimungalLiquidation.value` for its closed form.

**Scheme.**  The inventory lives on a uniform grid ``q_i = q_min + i * step`` (use ``step = 1``
for integer lots).  ``h_q`` is approximated by a one-sided difference taken in the direction of
motion (forward for ``u > 0``, backward for ``u < 0``), which makes the scheme monotone and so
convergent to the viscosity solution at first order in ``step`` and ``dt``.  Controls that would
leave the grid are removed at the boundary nodes (a state constraint).  At every node the control
is maximised separately on ``[0, u_max]`` and on ``[u_min, 0]`` by golden-section search, which
assumes ``reward(t, q, .)`` is concave in ``u`` (true for quadratic impact costs).

* ``scheme="explicit"``: backward Euler step ``h^n = h^{n+1} + dt (source + H)``; stable only if
  ``dt max(|u_min|, |u_max|) <= step`` (checked, ``ValueError`` otherwise).
* ``scheme="implicit"`` (default): the control is frozen by policy iteration (Howard), each
  iteration solving a tridiagonal M-matrix system; unconditionally stable in ``dt``.

Every function is deterministic, uses only the standard library and never looks ahead: the
value at time ``t_n`` depends on the data at times ``>= t_n`` (backward induction).  Units are
whatever the callables use; the solver is unit-free.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from vietquant.numerics import LinAlgError, solve_tridiagonal

__all__ = ["HJBSolution", "InventoryGrid", "solve_inventory_hjb"]

_GOLD = 0.5 * (math.sqrt(5.0) - 1.0)


@dataclass(frozen=True, slots=True)
class InventoryGrid:
    """Uniform inventory grid ``q_min, q_min + step, ..., q_max`` (at least three nodes)."""

    q_min: float
    q_max: float
    step: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (("q_min", self.q_min), ("q_max", self.q_max), ("step", self.step)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.step <= 0.0:
            raise ValueError("step must be positive")
        ratio = (self.q_max - self.q_min) / self.step
        if ratio < 2.0 - 1e-9 or abs(ratio - round(ratio)) > 1e-9 * max(1.0, ratio):
            raise ValueError("(q_max - q_min) must be an integer multiple (>= 2) of step")

    @property
    def size(self) -> int:
        return round((self.q_max - self.q_min) / self.step) + 1

    @property
    def nodes(self) -> list[float]:
        return [self.q_min + i * self.step for i in range(self.size)]


@dataclass(frozen=True, slots=True)
class HJBSolution:
    """Value and optimal control on the grid.

    ``times`` has ``steps + 1`` entries, ``values[n][i] = h(times[n], nodes[i])`` and
    ``controls[n][i]`` is the optimal ``u = dq/dt`` at ``times[n]`` for ``n < steps`` (the
    terminal time has no control, so ``controls`` has ``steps`` rows).
    """

    times: list[float]
    nodes: list[float]
    values: list[list[float]]
    controls: list[list[float]]
    scheme: str

    def value(self, n: int, q: float) -> float:
        """Linear interpolation of ``h(times[n], q)`` between grid nodes."""
        return _interp(self.nodes, self.values[n], q)

    def control(self, n: int, q: float) -> float:
        """Linear interpolation of the optimal ``u`` at ``times[n]`` (``n < steps``)."""
        return _interp(self.nodes, self.controls[n], q)


def _interp(nodes: list[float], ys: list[float], q: float) -> float:
    if not nodes[0] - 1e-12 <= q <= nodes[-1] + 1e-12:
        raise ValueError("q outside the inventory grid")
    step = nodes[1] - nodes[0]
    pos = min(max((q - nodes[0]) / step, 0.0), len(nodes) - 1.0)
    i = min(int(pos), len(nodes) - 2)
    w = pos - i
    return ys[i] * (1.0 - w) + ys[i + 1] * w


def _golden(f: Callable[[float], float], lo: float, hi: float) -> tuple[float, float]:
    """Maximise a concave ``f`` on ``[lo, hi]``; returns ``(u, f(u))`` (endpoints included)."""
    if hi - lo <= 0.0:
        return lo, f(lo)
    tol = 1e-9 * (hi - lo)
    a, b = lo, hi
    c, d = b - _GOLD * (b - a), a + _GOLD * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - _GOLD * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLD * (b - a)
            fd = f(d)
    best_u, best_f = (c, fc) if fc > fd else (d, fd)
    for u in (lo, hi):  # concave maxima can sit on the boundary
        fu = f(u)
        if fu > best_f:
            best_u, best_f = u, fu
    return best_u, best_f


Reward = Callable[[float, float, float], float]


def _best_control(
    reward: Reward,
    t: float,
    q: float,
    d_fwd: float | None,
    d_bwd: float | None,
    u_min: float,
    u_max: float,
) -> tuple[float, float]:
    """``max_u {reward + u * h_q}`` with upwind ``h_q``; ``None`` removes that direction."""
    best_u, best_v = 0.0, reward(t, q, 0.0)
    if d_fwd is not None and u_max > 0.0:
        d = d_fwd
        u, v = _golden(lambda x: reward(t, q, x) + x * d, 0.0, u_max)
        if v > best_v:
            best_u, best_v = u, v
    if d_bwd is not None and u_min < 0.0:
        d = d_bwd
        u, v = _golden(lambda x: reward(t, q, x) + x * d, u_min, 0.0)
        if v > best_v:
            best_u, best_v = u, v
    return best_u, best_v


def _node_best(
    reward: Reward,
    t: float,
    nodes: list[float],
    h: list[float],
    i: int,
    step: float,
    u_min: float,
    u_max: float,
) -> tuple[float, float]:
    n = len(nodes)
    fwd = (h[i + 1] - h[i]) / step if i < n - 1 else None
    bwd = (h[i] - h[i - 1]) / step if i > 0 else None
    return _best_control(reward, t, nodes[i], fwd, bwd, u_min, u_max)


def solve_inventory_hjb(
    *,
    grid: InventoryGrid,
    horizon: float,
    steps: int,
    reward: Reward,
    terminal: Callable[[float], float],
    control_bounds: tuple[float, float],
    source: Callable[[float, float], float] | None = None,
    scheme: str = "implicit",
    policy_tol: float = 1e-6,
    max_policy_iter: int = 50,
) -> HJBSolution:
    """Solve ``h_t + source + max_u{reward + u h_q} = 0``, ``h(T, .) = terminal`` backwards.

    ``reward(t, q, u)`` and ``source(t, q)`` are in value units per unit time, ``terminal(q)``
    in value units; ``control_bounds = (u_min, u_max)`` with ``u_min <= 0 <= u_max`` bounds the
    inventory rate ``u = dq/dt``.  The result is exact backward induction (no look-ahead).
    Complexity is ``O(steps * nodes)`` reward evaluations times the golden-section depth
    (about 40 per direction) times the policy iterations (implicit only).
    """
    if scheme not in ("explicit", "implicit"):
        raise ValueError("scheme must be 'explicit' or 'implicit'")
    if not (isinstance(horizon, (int, float)) and math.isfinite(horizon) and horizon > 0.0):
        raise ValueError("horizon must be a positive finite number")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    u_min, u_max = float(control_bounds[0]), float(control_bounds[1])
    if not (math.isfinite(u_min) and math.isfinite(u_max) and u_min <= 0.0 <= u_max):
        raise ValueError("control_bounds must be finite with u_min <= 0 <= u_max")
    if u_min == 0.0 and u_max == 0.0:
        raise ValueError("control_bounds must allow some trading")
    if policy_tol <= 0.0 or max_policy_iter < 1:
        raise ValueError("policy_tol must be positive and max_policy_iter >= 1")
    nodes = grid.nodes
    step = grid.step
    n = len(nodes)
    dt = horizon / steps
    if scheme == "explicit" and dt * max(-u_min, u_max) > step * (1.0 + 1e-12):
        raise ValueError(
            "explicit scheme violates the CFL condition dt*max|u| <= step; "
            "use scheme='implicit', more steps or tighter control_bounds"
        )
    src = source if source is not None else (lambda _t, _q: 0.0)
    times = [horizon * j / steps for j in range(steps + 1)]
    h = [float(terminal(q)) for q in nodes]
    if not all(math.isfinite(v) for v in h):
        raise ValueError("terminal condition must be finite on the grid")
    values = [h]
    controls: list[list[float]] = []
    span = max(u_max, -u_min)
    for j in range(steps - 1, -1, -1):
        if scheme == "explicit":
            t = times[j + 1]
            new_h = [0.0] * n
            u_row = [0.0] * n
            for i in range(n):
                u, v = _node_best(reward, t, nodes, h, i, step, u_min, u_max)
                u_row[i] = u
                new_h[i] = h[i] + dt * (src(t, nodes[i]) + v)
        else:
            t = times[j]
            u_row, new_h = _implicit_step(
                reward, src, t, nodes, h, step, dt, u_min, u_max, policy_tol * span, max_policy_iter
            )
        if not all(math.isfinite(v) for v in new_h):
            raise ValueError("HJB iteration diverged (non-finite values)")
        h = new_h
        values.append(h)
        controls.append(u_row)
    values.reverse()
    controls.reverse()
    return HJBSolution(times, nodes, values, controls, scheme)


def _implicit_step(
    reward: Reward,
    src: Callable[[float, float], float],
    t: float,
    nodes: list[float],
    h_next: list[float],
    step: float,
    dt: float,
    u_min: float,
    u_max: float,
    u_tol: float,
    max_iter: int,
) -> tuple[list[float], list[float]]:
    n = len(nodes)
    u = [_node_best(reward, t, nodes, h_next, i, step, u_min, u_max)[0] for i in range(n)]
    h = h_next
    for _ in range(max_iter):
        h_prev = h
        lower = [0.0] * n
        diag = [1.0] * n
        upper = [0.0] * n
        rhs = [0.0] * n
        for i in range(n):
            a = dt * abs(u[i]) / step
            diag[i] = 1.0 + a
            if u[i] > 0.0:
                upper[i] = -a
            elif u[i] < 0.0:
                lower[i] = -a
            rhs[i] = h_next[i] + dt * (src(t, nodes[i]) + reward(t, nodes[i], u[i]))
        try:
            h = solve_tridiagonal(lower, diag, upper, rhs)
        except LinAlgError as exc:  # pragma: no cover - M-matrix is never singular
            raise ValueError(f"implicit HJB step failed: {exc}") from exc
        u_new = [_node_best(reward, t, nodes, h, i, step, u_min, u_max)[0] for i in range(n)]
        change = max(abs(a - b) for a, b in zip(u, u_new, strict=True))
        u = u_new
        # golden-section resolves u only to ~sqrt(machine eps), so also stop on a stalled value
        scale = 1.0 + max(abs(v) for v in h)
        if (
            change <= u_tol
            or max(abs(a - b) for a, b in zip(h, h_prev, strict=True)) <= 1e-12 * scale
        ):
            break
    else:
        raise ValueError("policy iteration did not converge; reduce dt or relax policy_tol")
    return u, h
