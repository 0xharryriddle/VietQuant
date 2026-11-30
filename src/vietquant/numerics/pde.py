"""One-dimensional parabolic PDE solver for option pricing in log-spot (standard library only).

Solves the backward Black-Scholes-type equation (``x = ln S``, ``tau = T - t``)::

    V_tau = 0.5 sigma(t, x)^2 V_xx + (r - q - 0.5 sigma(t, x)^2) V_x - r V

with a theta-scheme (Crank-Nicolson by default), Rannacher start-up (implicit-Euler half
steps that damp the oscillations caused by the non-smooth payoff), a non-uniform sinh grid
concentrated near the strike with the spot, strike and barrier placed exactly on nodes,
Dirichlet or linearity (zero-gamma) boundaries, American exercise through Brennan-Schwartz
projection or the penalty method, a time- and space-dependent local volatility and
continuously monitored knock-out / knock-in barriers.

References:
    Rannacher, R. (1984), "Finite element solution of diffusion problems with irregular
    data", Numerische Mathematik 43, 309-327, doi:10.1007/BF01390130.
    Brennan, M. and Schwartz, E. (1977), "The valuation of American put options", Journal of
    Finance 32(2), 449-462, doi:10.1111/j.1540-6261.1977.tb03284.x.
    Jaillet, P., Lamberton, D. and Lapeyre, B. (1990), "Variational inequalities and the
    pricing of American options", Acta Applicandae Mathematicae 21, 263-289,
    doi:10.1007/BF00047211 (validity of the Brennan-Schwartz algorithm).
    Forsyth, P. and Vetzal, K. (2002), "Quadratic convergence for valuing American options
    using a penalty method", SIAM J. Sci. Comput. 23(6), 2095-2122, doi:10.1137/S1064827500382324.
    Tavella, D. and Randall, C. (2000), "Pricing Financial Instruments: The Finite Difference
    Method", Wiley (sinh grid concentration).
    Pooley, D., Vetzal, K. and Forsyth, P. (2003), "Convergence remedies for non-smooth
    payoffs in option pricing", Journal of Computational Finance 6(4), 25-40.

Conventions: ``rate`` and ``dividend`` are continuously compounded annual numbers,
``maturity`` is in years, a callable ``sigma(t, x)`` receives calendar time ``t`` in years
(``0 <= t <= maturity``) and the log-spot ``x = ln S``; it must return a positive number.
All inputs are known at ``t = 0``; nothing looks ahead.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics.linalg import solve_tridiagonal

Sigma = float | Callable[[float, float], float]

__all__ = ["PDEResult", "pde_price"]


@dataclass(frozen=True, slots=True)
class PDEResult:
    """Price and Greeks at the spot read from the final grid (units of the option price).

    ``delta = dV/dS`` and ``gamma = d2V/dS2`` come from three-point finite differences on the
    non-uniform grid at the spot node.  ``spots`` and ``values`` are the grid and the time-0
    solution (for plotting or interpolation).
    """

    price: float
    delta: float
    gamma: float
    space_steps: int
    time_steps: int
    spots: tuple[float, ...]
    values: tuple[float, ...]


# ----------------------------------------------------------------------------- grid
def _allocate(lengths: list[float], n: int) -> list[int]:
    """Split ``n`` intervals over segments proportionally to ``lengths`` (each at least 1)."""
    total = sum(lengths)
    raw = [n * ln / total for ln in lengths]
    counts = [max(1, int(r)) for r in raw]
    while sum(counts) < n:
        j = max(range(len(counts)), key=lambda i: raw[i] - counts[i])
        counts[j] += 1
    while sum(counts) > n:
        j = max((i for i in range(len(counts)) if counts[i] > 1), key=lambda i: counts[i] - raw[i])
        counts[j] -= 1
    return counts


def _build_grid(
    x_lo: float, x_hi: float, nodes: list[float], n: int, center: float, conc: float
) -> list[float]:
    """Sinh grid on ``[x_lo, x_hi]`` with ``n`` intervals and ``nodes`` as grid points."""
    c = conc * (x_hi - x_lo)

    def to_xi(x: float) -> float:
        return math.asinh((x - center) / c)

    knots = [x_lo]
    for x in sorted(nodes):
        if x_lo + 1e-12 < x < x_hi - 1e-12 and x - knots[-1] > 1e-12:
            knots.append(x)
    knots.append(x_hi)
    xis = [to_xi(x) for x in knots]
    counts = _allocate([b - a for a, b in zip(xis, xis[1:], strict=False)], n)
    grid = [x_lo]
    for seg, cnt in enumerate(counts):
        a, b = xis[seg], xis[seg + 1]
        for i in range(1, cnt + 1):
            grid.append(center + c * math.sinh(a + (b - a) * i / cnt))
        grid[-1] = knots[seg + 1]  # exact knot
    return grid


# ----------------------------------------------------------------------------- operator
def _operator(
    grid: list[float], sig: list[float], rate: float, div: float
) -> tuple[list[float], list[float], list[float]]:
    """Interior rows of ``L`` (index ``i`` for node ``i``; entries 0 and n unused)."""
    n = len(grid) - 1
    lo = [0.0] * (n + 1)
    di = [0.0] * (n + 1)
    up = [0.0] * (n + 1)
    for i in range(1, n):
        hm = grid[i] - grid[i - 1]
        hp = grid[i + 1] - grid[i]
        hs = hm + hp
        v = 0.5 * sig[i] * sig[i]
        mu = rate - div - v
        lo[i] = v * 2.0 / (hm * hs) - mu * hp / (hm * hs)
        di[i] = -v * 2.0 / (hm * hp) + mu * (hp - hm) / (hm * hp) - rate
        up[i] = v * 2.0 / (hp * hs) + mu * hm / (hp * hs)
    return lo, di, up


def _sigma_row(sigma: Sigma, t: float, grid: list[float]) -> list[float]:
    if callable(sigma):
        out = []
        for x in grid:
            s = float(sigma(t, x))
            if not (math.isfinite(s) and s > 0.0):
                raise ValueError(f"sigma(t={t}, x={x}) must be positive and finite, got {s}")
            out.append(s)
        return out
    return [float(sigma)] * len(grid)


# ----------------------------------------------------------------------------- solvers
def _solve_bs(
    lo: list[float],
    di: list[float],
    up: list[float],
    rhs: list[float],
    floor: list[float],
    from_top: bool,
) -> list[float]:
    """Brennan-Schwartz: solve ``A x = b`` subject to ``x >= floor`` (tridiagonal M-matrix).

    ``from_top=False`` (put-like, exercise region touches the low boundary) eliminates the
    upper diagonal and substitutes upward from node 0; ``from_top=True`` is the classical
    Thomas sweep with the projection applied during back-substitution.
    """
    n = len(di)
    x = [0.0] * n
    if from_top:
        d = list(di)
        b = list(rhs)
        for i in range(1, n):
            w = lo[i] / d[i - 1]
            d[i] -= w * up[i - 1]
            b[i] -= w * b[i - 1]
        x[n - 1] = max(floor[n - 1], b[n - 1] / d[n - 1])
        for i in range(n - 2, -1, -1):
            x[i] = max(floor[i], (b[i] - up[i] * x[i + 1]) / d[i])
    else:
        d = list(di)
        b = list(rhs)
        for i in range(n - 2, -1, -1):
            w = up[i] / d[i + 1]
            d[i] -= w * lo[i + 1]
            b[i] -= w * b[i + 1]
        x[0] = max(floor[0], b[0] / d[0])
        for i in range(1, n):
            x[i] = max(floor[i], (b[i] - lo[i] * x[i - 1]) / d[i])
    return x


def _solve_penalty(
    lo: list[float],
    di: list[float],
    up: list[float],
    rhs: list[float],
    floor: list[float],
    guess: list[float],
    big: float,
) -> list[float]:
    """Forsyth-Vetzal penalty iteration for the LCP ``A x >= b, x >= floor``."""
    n = len(di)
    x = list(guess)
    for _ in range(50):
        active = [x[i] < floor[i] for i in range(n)]
        d2 = [di[i] + (big if active[i] else 0.0) for i in range(n)]
        b2 = [rhs[i] + (big * floor[i] if active[i] else 0.0) for i in range(n)]
        new = solve_tridiagonal(lo, d2, up, b2)
        new_active = [new[i] < floor[i] for i in range(n)]
        x = new
        if new_active == active:
            break
    return [max(v, f) for v, f in zip(x, floor, strict=True)]


# ----------------------------------------------------------------------------- driver
def _check(name: str, value: float, positive: bool = True) -> float:
    v = float(value)
    if not math.isfinite(v) or (positive and v <= 0.0):
        raise ValueError(f"{name} must be {'positive and ' if positive else ''}finite, got {value}")
    return v


def _solve(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: Sigma,
    div: float,
    kind: str,
    american: bool,
    barrier: float | None,
    barrier_side: str | None,
    rebate: float,
    nx: int,
    nt: int,
    n_std: float,
    conc: float,
    theta: float,
    rannacher: int,
    boundary: str,
    method: str,
) -> PDEResult:
    xs = math.log(spot)
    xk = math.log(strike)
    if callable(sigma):
        probe = [float(sigma(maturity * j / 4, xs)) for j in range(5)]
        sig_ref = max(probe)
        if not (math.isfinite(sig_ref) and min(probe) > 0.0):
            raise ValueError("sigma(t, x) must be positive and finite")
    else:
        sig_ref = float(sigma)
    width = n_std * sig_ref * math.sqrt(maturity) + abs(rate - div - 0.5 * sig_ref**2) * maturity
    width = max(width, 0.5 * sig_ref * math.sqrt(maturity))
    x_lo = min(xs, xk) - width
    x_hi = max(xs, xk) + width
    if barrier is not None:
        xb = math.log(barrier)
        if barrier_side == "down":
            if xb >= xs:
                raise ValueError("down barrier must lie below the spot")
            x_lo = xb
        else:
            if xb <= xs:
                raise ValueError("up barrier must lie above the spot")
            x_hi = xb
        if barrier_side == "down":
            x_hi = max(x_hi, xs + width)
        else:
            x_lo = min(x_lo, xs - width)
    center = xk if x_lo < xk < x_hi else xs
    grid = _build_grid(x_lo, x_hi, [xs, xk], nx, center, conc)
    n = len(grid) - 1
    spots = [math.exp(x) for x in grid]
    js = min(range(n + 1), key=lambda i: abs(grid[i] - xs))
    sign = 1.0 if kind == "call" else -1.0
    payoff = [max(sign * (s - strike), 0.0) for s in spots]
    barrier_lo = barrier is not None and barrier_side == "down"
    barrier_hi = barrier is not None and barrier_side == "up"
    floor = payoff if american else None
    # exercise side: put exercises at low S, call at high S
    from_top = kind == "call"

    def boundary_values(tau: float) -> tuple[float, float]:
        dr = math.exp(-rate * tau)
        dq = math.exp(-div * tau)
        s_lo, s_hi = spots[0], spots[n]
        if kind == "call":
            lo_v = 0.0
            fwd_hi = s_hi * dq - strike * dr
            hi_v = max(s_hi - strike, fwd_hi) if american else fwd_hi
        else:
            fwd_lo = strike * dr - s_lo * dq
            lo_v = max(strike - s_lo, fwd_lo) if american else fwd_lo
            hi_v = 0.0
        if barrier_lo:
            lo_v = rebate
        if barrier_hi:
            hi_v = rebate
        return lo_v, hi_v

    linear_lo = boundary == "linear" and not barrier_lo
    linear_hi = boundary == "linear" and not barrier_hi
    # linear extrapolation weights: V_N = V_{N-1} + (V_{N-1} - V_{N-2}) * (h_N / h_{N-1})
    ext_hi = (spots[n] - spots[n - 1]) / (spots[n - 1] - spots[n - 2])
    ext_lo = (spots[1] - spots[0]) / (spots[2] - spots[1])

    v = list(payoff)
    if barrier_lo:
        v[0] = rebate
    if barrier_hi:
        v[n] = rebate
    if linear_lo:
        v[0] = v[1] + (v[1] - v[2]) * ext_lo
    if linear_hi:
        v[n] = v[n - 1] + (v[n - 1] - v[n - 2]) * ext_hi
    dt = maturity / nt
    cache: dict[float, tuple[list[float], list[float], list[float]]] = {}

    def op_at(t: float) -> tuple[list[float], list[float], list[float]]:
        key = round(t, 14)
        if key not in cache:
            if len(cache) > 4:
                cache.clear()
            cache[key] = _operator(
                grid, _sigma_row(sigma, min(max(t, 0.0), maturity), grid), rate, div
            )
        return cache[key]

    def step(v: list[float], tau0: float, h: float, th: float) -> list[float]:
        """Advance from backward time ``tau0`` to ``tau0 + h`` with implicit weight ``th``."""
        l0, d0, u0 = op_at(maturity - tau0)
        l1, d1, u1 = op_at(maturity - tau0 - h)
        m = n - 1  # unknown interior nodes 1..n-1 -> index i-1
        rhs = [0.0] * m
        low = [0.0] * m
        dia = [0.0] * m
        upp = [0.0] * m
        for i in range(1, n):
            k = i - 1
            r = v[i]
            if th < 1.0:
                r += (1.0 - th) * h * (l0[i] * v[i - 1] + d0[i] * v[i] + u0[i] * v[i + 1])
            rhs[k] = r
            low[k] = -th * h * l1[i]
            dia[k] = 1.0 - th * h * d1[i]
            upp[k] = -th * h * u1[i]
        # new boundary values (Dirichlet) or linear elimination
        lo_v, hi_v = boundary_values(tau0 + h)
        if not linear_lo:
            rhs[0] -= low[0] * lo_v
        else:
            # V_0 = (1 + e) V_1 - e V_2
            dia[0] += low[0] * (1.0 + ext_lo)
            upp[0] += low[0] * (-ext_lo)
        low[0] = 0.0
        if not linear_hi:
            rhs[m - 1] -= upp[m - 1] * hi_v
        else:
            # V_n = (1 + e) V_{n-1} - e V_{n-2}
            dia[m - 1] += upp[m - 1] * (1.0 + ext_hi)
            low[m - 1] += upp[m - 1] * (-ext_hi)
        upp[m - 1] = 0.0
        if american:
            fl = floor[1:n]  # type: ignore[index]
            if method == "penalty":
                big = 1.0e8
                interior = _solve_penalty(low, dia, upp, rhs, fl, v[1:n], big)
            else:
                interior = _solve_bs(low, dia, upp, rhs, fl, from_top)
        else:
            interior = solve_tridiagonal(low, dia, upp, rhs)
        out = [0.0] + interior + [0.0]
        if linear_lo:
            out[0] = out[1] + (out[1] - out[2]) * ext_lo
        else:
            out[0] = lo_v
        if linear_hi:
            out[n] = out[n - 1] + (out[n - 1] - out[n - 2]) * ext_hi
        else:
            out[n] = hi_v
        return out

    tau = 0.0
    start = min(rannacher, nt)
    for _ in range(start):
        for _half in range(2):
            v = step(v, tau, 0.5 * dt, 1.0)
            tau += 0.5 * dt
    for _ in range(nt - start):
        v = step(v, tau, dt, theta)
        tau += dt
    hm = grid[js] - grid[js - 1]
    hp = grid[js + 1] - grid[js]
    hs = hm + hp
    vx = -hp / (hm * hs) * v[js - 1] + (hp - hm) / (hm * hp) * v[js] + hm / (hp * hs) * v[js + 1]
    vxx = 2.0 / (hm * hs) * v[js - 1] - 2.0 / (hm * hp) * v[js] + 2.0 / (hp * hs) * v[js + 1]
    s0 = spots[js]
    # exact node may differ from spot by round-off only (spot is a knot)
    return PDEResult(
        price=v[js],
        delta=vx / s0,
        gamma=(vxx - vx) / (s0 * s0),
        space_steps=n,
        time_steps=nt,
        spots=tuple(spots),
        values=tuple(v),
    )


def pde_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    sigma: Sigma,
    dividend: float = 0.0,
    kind: Literal["call", "put"] = "call",
    *,
    style: Literal["european", "american"] = "european",
    barrier: float | None = None,
    barrier_type: Literal["down-out", "up-out", "down-in", "up-in"] | None = None,
    rebate: float = 0.0,
    space_steps: int = 200,
    time_steps: int = 100,
    n_std: float = 5.0,
    concentration: float = 0.05,
    theta: float = 0.5,
    rannacher_steps: int = 2,
    boundary: Literal["dirichlet", "linear"] = "dirichlet",
    american_method: Literal["brennan_schwartz", "penalty"] = "brennan_schwartz",
) -> PDEResult:
    """Finite-difference price, delta and gamma of a vanilla or barrier option.

    Args:
        spot, strike: positive price levels (same currency units); ``maturity`` in years.
        rate, dividend: continuously compounded annual rate and dividend yield.
        sigma: constant volatility (annualised, per sqrt-year) or ``sigma(t, x)`` with
            calendar time ``t`` and log-spot ``x = ln S`` (a local-volatility surface).
        kind: ``"call"`` or ``"put"``.
        style: ``"european"`` or ``"american"`` (early exercise by projection:
            ``american_method="brennan_schwartz"``, or ``"penalty"``).
        barrier, barrier_type: continuously monitored knock-out (``"down-out"``/``"up-out"``,
            the barrier is the domain boundary where the value equals ``rebate``, paid at the
            hit) or knock-in (European only, by in/out parity with the vanilla option).
        space_steps, time_steps: grid intervals and (uniform) time steps.
        n_std: domain half-width in standard deviations ``sigma sqrt(T)`` around spot/strike.
        concentration: sinh-grid parameter as a fraction of the domain width (smaller means
            stronger clustering around the strike).
        theta: implicit weight (0.5 Crank-Nicolson, 1 implicit Euler).
        rannacher_steps: number of initial full steps replaced by two implicit-Euler half steps.
        boundary: ``"dirichlet"`` (discounted intrinsic asymptotics) or ``"linear"``
            (``V_SS = 0`` at the artificial boundaries).

    Returns:
        :class:`PDEResult`; ``delta`` and ``gamma`` are with respect to the spot ``S``.
    """
    spot = _check("spot", spot)
    strike = _check("strike", strike)
    maturity = _check("maturity", maturity)
    rate = _check("rate", rate, positive=False)
    dividend = _check("dividend", dividend, positive=False)
    rebate = _check("rebate", rebate, positive=False)
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if style not in ("european", "american"):
        raise ValueError("style must be 'european' or 'american'")
    if boundary not in ("dirichlet", "linear"):
        raise ValueError("boundary must be 'dirichlet' or 'linear'")
    if american_method not in ("brennan_schwartz", "penalty"):
        raise ValueError("american_method must be 'brennan_schwartz' or 'penalty'")
    if not callable(sigma):
        _check("sigma", sigma)
    if space_steps < 8 or time_steps < 1:
        raise ValueError("space_steps must be >= 8 and time_steps >= 1")
    if not 0.5 <= theta <= 1.0:
        raise ValueError("theta must lie in [0.5, 1]")
    if rannacher_steps < 0 or n_std <= 0.0 or concentration <= 0.0:
        raise ValueError("rannacher_steps must be >= 0; n_std and concentration positive")
    if (barrier is None) != (barrier_type is None):
        raise ValueError("barrier and barrier_type must be given together")
    side: str | None = None
    knock_in = False
    if barrier is not None:
        barrier = _check("barrier", barrier)
        assert barrier_type is not None
        if barrier_type not in ("down-out", "up-out", "down-in", "up-in"):
            raise ValueError("barrier_type must be down-out, up-out, down-in or up-in")
        side, direction = barrier_type.split("-")
        knock_in = direction == "in"
        if knock_in and style == "american":
            raise ValueError("knock-in barriers are only supported for European exercise")
        if rebate and knock_in:
            raise ValueError("rebate is only supported for knock-out barriers")
    args = (
        spot,
        strike,
        maturity,
        rate,
        sigma,
        dividend,
        kind,
        style == "american",
    )
    tail = (
        space_steps,
        time_steps,
        n_std,
        concentration,
        theta,
        rannacher_steps,
        boundary,
        american_method,
    )
    if knock_in:
        out = _solve(*args, barrier, side, 0.0, *tail)
        van = _solve(*args, None, None, 0.0, *tail)
        # in/out parity: knock-in = vanilla - knock-out (grids differ, so no grid is returned)
        return PDEResult(
            price=van.price - out.price,
            delta=van.delta - out.delta,
            gamma=van.gamma - out.gamma,
            space_steps=out.space_steps,
            time_steps=out.time_steps,
            spots=(),
            values=(),
        )
    return _solve(*args, barrier, side, rebate, *tail)
