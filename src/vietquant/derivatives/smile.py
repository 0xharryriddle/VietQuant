"""SVI and SSVI implied-variance parameterisations with no-arbitrage tools (standard library only).

Everything works in *total implied variance* ``w(k) = sigma_BS(k, T)^2 T`` against forward
log-moneyness ``k = ln(K / F_T)``.

* Raw SVI ``w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))``, its derivatives, the
  natural and jump-wings parameterisations and the conversions between them
  (Gatheral & Jacquier 2014, sections 3-4).
* Butterfly (density) check with Durrleman's function ``g(k)`` on a grid, the
  ``svi_arbitrage_report`` summary and the calendar-spread check across slices.
* Quasi-explicit slice calibration (Zeliade Systems 2009): for fixed ``(m, sigma)`` the
  remaining ``(a, d = rho b sigma, c = b sigma)`` solve a linear least-squares problem over a
  polytope; the outer two-dimensional search is Nelder-Mead, followed by a Levenberg-Marquardt
  polish of all five raw parameters.
* SSVI surfaces ``w(k, theta) = theta/2 (1 + rho phi(theta) k + sqrt((phi(theta) k + rho)^2 +
  1 - rho^2))`` with power-law and Heston-like ``phi``, the closed-form conditions of
  Gatheral & Jacquier (2014) Theorems 4.1 and 4.2, and a surface fit.
* The risk-neutral density of ``X = ln(S_T / F)`` implied by a slice (Breeden & Litzenberger
  1978 written through ``g``).

References:
    Gatheral, J. (2004), "A parsimonious arbitrage-free implied volatility parameterization
    with application to the valuation of volatility derivatives", Global Derivatives talk.
    Gatheral, J. and Jacquier, A. (2014), "Arbitrage-free SVI volatility surfaces",
    Quantitative Finance 14(1), 59-71, doi:10.1080/14697688.2013.819986, arXiv:1204.0646.
    Zeliade Systems (2009), "Quasi-explicit calibration of Gatheral's SVI model", white paper.
    Lee, R. (2004), "The moment formula for implied volatility at extreme strikes",
    Mathematical Finance 14(3), 469-480, doi:10.1111/j.0960-1627.2004.00200.x.
    Durrleman, V. (2004), "From implied to spot volatilities", PhD thesis, Princeton.
    Breeden, D. and Litzenberger, R. (1978), "Prices of state-contingent claims implicit in
    option prices", Journal of Business 51(4), 621-651.

All functions are pure functions of the quotes passed in; none looks ahead in time.
Total variances are dimensionless, maturities are in years.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

from vietquant.numerics.linalg import LinAlgError, solve
from vietquant.numerics.optimize import levenberg_marquardt
from vietquant.synth.calibrate import nelder_mead

__all__ = [
    "HestonLikePhi",
    "JumpWingsParams",
    "NaturalParams",
    "PowerLawPhi",
    "SSVIConditions",
    "SSVIFit",
    "SSVISurface",
    "SVIArbitrageReport",
    "SVICalendarReport",
    "SVIFit",
    "SVIParams",
    "SVISurface",
    "jump_wings_to_raw",
    "natural_to_raw",
    "raw_to_jump_wings",
    "raw_to_natural",
    "slice_density",
    "ssvi_conditions",
    "ssvi_fit",
    "ssvi_total_variance",
    "svi_arbitrage_report",
    "svi_butterfly_g",
    "svi_calendar_check",
    "svi_density",
    "svi_fit",
    "svi_total_variance",
    "svi_w1",
    "svi_w2",
]

_TINY = 1e-300


# ----------------------------------------------------------------------------- raw SVI
@dataclass(frozen=True, slots=True)
class SVIParams:
    """Raw SVI parameters ``(a, b, rho, m, sigma)`` of one maturity slice.

    Validation: ``b >= 0``, ``|rho| < 1``, ``sigma > 0`` and ``a + b sigma sqrt(1 - rho^2) >= 0``
    (the minimum of ``w`` is non-negative).  These are necessary, not sufficient, for absence
    of butterfly arbitrage (see :func:`svi_arbitrage_report`).
    """

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self) -> None:
        for name in ("a", "b", "rho", "m", "sigma"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"SVI parameter {name} must be finite")
        if self.b < 0.0:
            raise ValueError("SVI requires b >= 0")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("SVI requires |rho| < 1")
        if self.sigma <= 0.0:
            raise ValueError("SVI requires sigma > 0")
        if self.a + self.b * self.sigma * math.sqrt(1.0 - self.rho**2) < -1e-12:
            raise ValueError("SVI requires a + b sigma sqrt(1 - rho^2) >= 0 (negative variance)")

    def min_variance(self) -> float:
        """Minimum of ``w`` over ``k``: ``a + b sigma sqrt(1 - rho^2)``."""
        return self.a + self.b * self.sigma * math.sqrt(1.0 - self.rho**2)


def svi_total_variance(p: SVIParams, k: float) -> float:
    """Raw SVI total variance ``w(k)`` (dimensionless) at log-moneyness ``k``."""
    x = k - p.m
    return p.a + p.b * (p.rho * x + math.sqrt(x * x + p.sigma * p.sigma))


def svi_w1(p: SVIParams, k: float) -> float:
    """First derivative ``w'(k) = b (rho + (k - m) / sqrt((k - m)^2 + sigma^2))``."""
    x = k - p.m
    return p.b * (p.rho + x / math.sqrt(x * x + p.sigma * p.sigma))


def svi_w2(p: SVIParams, k: float) -> float:
    """Second derivative ``w''(k) = b sigma^2 / ((k - m)^2 + sigma^2)^(3/2)``."""
    x = k - p.m
    return p.b * p.sigma**2 / (x * x + p.sigma * p.sigma) ** 1.5


# ----------------------------------------------------------------------------- Durrleman g
def _g(w: float, w1: float, w2: float, k: float) -> float:
    if w <= 0.0:
        return -math.inf
    return (1.0 - k * w1 / (2.0 * w)) ** 2 - 0.25 * w1 * w1 * (1.0 / w + 0.25) + 0.5 * w2


def svi_butterfly_g(p: SVIParams, k: float) -> float:
    """Durrleman's ``g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2``.

    ``g >= 0`` for all ``k`` (and ``w > 0``) is equivalent to the absence of butterfly
    arbitrage in the slice: the risk-neutral density is ``g / sqrt(2 pi w) exp(-d_-^2 / 2)``.
    Returns ``-inf`` where ``w <= 0``.
    """
    return _g(svi_total_variance(p, k), svi_w1(p, k), svi_w2(p, k), k)


def _grid(k_min: float, k_max: float, n: int) -> list[float]:
    if not (math.isfinite(k_min) and math.isfinite(k_max)) or k_min >= k_max:
        raise ValueError("need finite k_min < k_max")
    if n < 3:
        raise ValueError("grid needs at least 3 points")
    return [k_min + (k_max - k_min) * i / (n - 1) for i in range(n)]


@dataclass(frozen=True, slots=True)
class SVIArbitrageReport:
    """Result of :func:`svi_arbitrage_report` for one slice.

    ``butterfly_free`` is true when ``g >= -tol`` at every grid point, ``w > 0`` everywhere and
    the wing slopes satisfy Lee's bound ``b (1 + |rho|) <= 2`` (otherwise ``g < 0`` in the far
    wing).  ``violations`` lists the grid points with ``g < -tol``.
    """

    butterfly_free: bool
    min_g: float
    k_at_min_g: float
    min_w: float
    wing_slope: float
    wing_ok: bool
    violations: tuple[tuple[float, float], ...]
    grid_points: int


def svi_arbitrage_report(
    p: SVIParams,
    *,
    k_min: float = -3.0,
    k_max: float = 3.0,
    points: int = 1201,
    tol: float = 1e-10,
) -> SVIArbitrageReport:
    """Scan ``g(k)`` on a uniform grid and check positivity and the wing slope bound.

    A grid scan cannot prove absence of arbitrage between grid points or beyond
    ``[k_min, k_max]`` (the wing condition covers the latter asymptotically).
    """
    ks = _grid(k_min, k_max, points)
    gs = [svi_butterfly_g(p, k) for k in ks]
    ws = [svi_total_variance(p, k) for k in ks]
    j = min(range(len(ks)), key=lambda i: gs[i])
    viol = tuple((k, g) for k, g in zip(ks, gs, strict=True) if g < -tol)
    slope = p.b * (1.0 + abs(p.rho))
    wing_ok = slope <= 2.0 + 1e-12
    return SVIArbitrageReport(
        butterfly_free=not viol and min(ws) > 0.0 and wing_ok,
        min_g=gs[j],
        k_at_min_g=ks[j],
        min_w=min(ws),
        wing_slope=slope,
        wing_ok=wing_ok,
        violations=viol,
        grid_points=points,
    )


@dataclass(frozen=True, slots=True)
class SVICalendarReport:
    """Result of :func:`svi_calendar_check`: ``w(k, T_j) >= w(k, T_i)`` for ``T_j > T_i``."""

    calendar_free: bool
    worst_gap: float
    worst_k: float
    worst_pair: tuple[float, float]
    violations: tuple[tuple[float, float, float, float], ...]  # (k, T_short, T_long, gap)


def svi_calendar_check(
    slices: Sequence[tuple[float, SVIParams]],
    *,
    k_min: float = -3.0,
    k_max: float = 3.0,
    points: int = 601,
    tol: float = 1e-10,
) -> SVICalendarReport:
    """Check that total variance is non-decreasing in maturity at fixed ``k`` on a grid.

    ``slices`` is a sequence of ``(T, params)``; they are sorted by ``T``.  ``worst_gap`` is the
    smallest value of ``w(k, T_long) - w(k, T_short)`` over adjacent slices and grid points
    (negative means a calendar-spread arbitrage).
    """
    if len(slices) < 2:
        raise ValueError("need at least two slices")
    ordered = sorted(slices, key=lambda s: s[0])
    if any(t <= 0.0 for t, _ in ordered) or len({t for t, _ in ordered}) != len(ordered):
        raise ValueError("maturities must be positive and distinct")
    ks = _grid(k_min, k_max, points)
    worst = math.inf
    worst_k = ks[0]
    worst_pair = (ordered[0][0], ordered[1][0])
    viol: list[tuple[float, float, float, float]] = []
    for (t0, p0), (t1, p1) in zip(ordered, ordered[1:], strict=False):
        for k in ks:
            gap = svi_total_variance(p1, k) - svi_total_variance(p0, k)
            if gap < worst:
                worst, worst_k, worst_pair = gap, k, (t0, t1)
            if gap < -tol:
                viol.append((k, t0, t1, gap))
    return SVICalendarReport(not viol, worst, worst_k, worst_pair, tuple(viol))


# ----------------------------------------------------------------------------- parameter maps
@dataclass(frozen=True, slots=True)
class NaturalParams:
    """Natural SVI.

    ``w = delta + omega/2 (1 + zeta rho (k - mu) + sqrt((zeta (k - mu) + rho)^2 + 1 - rho^2))``.
    """

    delta: float
    mu: float
    rho: float
    omega: float
    zeta: float


@dataclass(frozen=True, slots=True)
class JumpWingsParams:
    """Jump-wings parameters of a slice with maturity ``t`` (Gatheral 2004).

    ``v`` ATM variance ``w(0)/t``; ``psi`` ATM skew ``w'(0)/(2 sqrt(w(0)))``; ``p`` and ``c``
    left and right wing slopes of the implied volatility in ``k``; ``v_tilde`` minimum
    implied variance ``min w / t``.
    """

    v: float
    psi: float
    p: float
    c: float
    v_tilde: float
    t: float


def raw_to_natural(p: SVIParams) -> NaturalParams:
    """Raw ``(a, b, rho, m, sigma)`` to natural ``(delta, mu, rho, omega, zeta)``.

    ``omega = 2 b sigma / sqrt(1 - rho^2)``, ``zeta = sqrt(1 - rho^2)/sigma``,
    ``mu = m + rho sigma / sqrt(1 - rho^2)``, ``delta = a - omega (1 - rho^2) / 2``.
    """
    s = math.sqrt(1.0 - p.rho**2)
    omega = 2.0 * p.b * p.sigma / s
    return NaturalParams(
        delta=p.a - 0.5 * omega * s * s,
        mu=p.m + p.rho * p.sigma / s,
        rho=p.rho,
        omega=omega,
        zeta=s / p.sigma,
    )


def natural_to_raw(n: NaturalParams) -> SVIParams:
    """Inverse of :func:`raw_to_natural` (requires ``omega >= 0``, ``zeta > 0``)."""
    if n.zeta <= 0.0 or n.omega < 0.0 or not -1.0 < n.rho < 1.0:
        raise ValueError("natural SVI needs zeta > 0, omega >= 0 and |rho| < 1")
    s = math.sqrt(1.0 - n.rho**2)
    return SVIParams(
        a=n.delta + 0.5 * n.omega * s * s,
        b=0.5 * n.omega * n.zeta,
        rho=n.rho,
        m=n.mu - n.rho / n.zeta,
        sigma=s / n.zeta,
    )


def raw_to_jump_wings(p: SVIParams, t: float) -> JumpWingsParams:
    """Raw SVI of maturity ``t`` (years) to jump-wings (Gatheral & Jacquier 2014, eq. 3.1)."""
    if t <= 0.0:
        raise ValueError("t must be positive")
    r = math.sqrt(p.m * p.m + p.sigma * p.sigma)
    w_atm = p.a + p.b * (-p.rho * p.m + r)
    if w_atm <= 0.0:
        raise ValueError("ATM total variance must be positive")
    sw = math.sqrt(w_atm)
    return JumpWingsParams(
        v=w_atm / t,
        psi=0.5 * p.b / sw * (-p.m / r + p.rho),
        p=p.b * (1.0 - p.rho) / sw,
        c=p.b * (1.0 + p.rho) / sw,
        v_tilde=p.min_variance() / t,
        t=t,
    )


def jump_wings_to_raw(j: JumpWingsParams) -> SVIParams:
    """Jump-wings to raw SVI (Gatheral & Jacquier 2014, Lemma 3.1 inverse).

    Requires ``v, v_tilde, t > 0``, ``p, c >= 0`` and a consistent set (``|beta| <= 1``).
    Raises ``ValueError`` for symmetric slices (``rho = 0`` and ``m = 0``, i.e. ``p = c`` and
    ``psi = 0``), where ``a`` and ``sigma`` are not separately identified.
    """
    if j.t <= 0.0 or j.v <= 0.0 or j.v_tilde <= 0.0 or j.p < 0.0 or j.c < 0.0:
        raise ValueError("jump-wings need t, v, v_tilde > 0 and p, c >= 0")
    t = j.t
    sw = math.sqrt(j.v * t)
    b = 0.5 * sw * (j.c + j.p)
    if b <= 0.0:
        raise ValueError("jump-wings with p + c = 0 describe a flat slice")
    rho = 1.0 - j.p * sw / b
    beta = rho - 2.0 * j.psi * sw / b
    if abs(rho) >= 1.0 or abs(beta) > 1.0 + 1e-12:
        raise ValueError("inconsistent jump-wings parameters (|rho| >= 1 or |beta| > 1)")
    beta = max(-1.0, min(1.0, beta))
    root = math.sqrt(1.0 - rho * rho)
    if abs(beta) < 1e-14:  # m = 0
        m = 0.0
        if 1.0 - root < 1e-12:
            raise ValueError(
                "jump-wings of a symmetric slice (rho = 0, m = 0) do not identify a and sigma "
                "separately (only a + b sigma is fixed by v and v_tilde); use raw SVI"
            )
        sigma = (j.v - j.v_tilde) * t / (b * (1.0 - root))
    else:
        alpha = math.copysign(math.sqrt(max(1.0 / (beta * beta) - 1.0, 0.0)), beta)
        denom = b * (
            -rho + math.copysign(1.0, alpha) * math.sqrt(1.0 + alpha * alpha) - alpha * root
        )
        m = (j.v - j.v_tilde) * t / denom
        sigma = alpha * m
    a = j.v_tilde * t - b * sigma * root
    return SVIParams(a=a, b=b, rho=rho, m=m, sigma=sigma)


# ----------------------------------------------------------------------------- density
def slice_density(w: float, w1: float, w2: float, k: float) -> float:
    """Risk-neutral density of ``X = ln(S_T/F)`` at ``k`` from ``w, w', w''`` of a slice.

    ``p(k) = g(k) / sqrt(2 pi w) * exp(-d_-^2 / 2)`` with ``d_- = -k / sqrt(w) - sqrt(w) / 2``
    (Gatheral & Jacquier 2014, eq. 2.1).  The density of the strike ``K = F e^k`` is ``p / K``.
    Negative where the slice has butterfly arbitrage.
    """
    if w <= 0.0:
        raise ValueError("total variance must be positive")
    sw = math.sqrt(w)
    dm = -k / sw - 0.5 * sw
    return _g(w, w1, w2, k) / math.sqrt(2.0 * math.pi * w) * math.exp(-0.5 * dm * dm)


def svi_density(p: SVIParams, k: float) -> float:
    """Risk-neutral density of ``ln(S_T/F)`` implied by the raw SVI slice ``p`` at ``k``."""
    return slice_density(svi_total_variance(p, k), svi_w1(p, k), svi_w2(p, k), k)


# ----------------------------------------------------------------------------- calibration
@dataclass(frozen=True, slots=True)
class SVIFit:
    """Result of :func:`svi_fit`: fitted parameters and the (weighted) residual summary."""

    params: SVIParams
    rss: float
    rmse: float
    converged: bool
    evaluations: int


# constraints a . x >= rhs on x = (a, d, c) with d = rho b sigma, c = b sigma; "wing" = bound
def _constraints(
    wing: float, sigma: float, wmax: float
) -> list[tuple[tuple[float, float, float], float]]:
    lim = wing * sigma
    return [
        ((-1.0, 0.0, 0.0), -wmax),  # a <= max w
        ((0.0, 0.0, 1.0), 0.0),  # c >= 0
        ((0.0, 0.0, -1.0), -lim),  # c <= wing sigma
        ((0.0, -1.0, 1.0), 0.0),  # d <= c
        ((0.0, 1.0, 1.0), 0.0),  # -d <= c
        ((0.0, -1.0, -1.0), -lim),  # c + d <= wing sigma
        ((0.0, 1.0, -1.0), -lim),  # c - d <= wing sigma
        ((1.0, -1.0, 1.0), 0.0),  # a + c - d >= 0  (=> min w >= 0)
        ((1.0, 1.0, 1.0), 0.0),  # a + c + d >= 0
    ]


def _inner_solve(
    s: list[list[float]],
    g: list[float],
    cons: list[tuple[tuple[float, float, float], float]],
    tol: float = 1e-12,
) -> list[float] | None:
    """Minimise ``x'Sx - 2 g'x`` over the polytope by enumerating active sets of size <= 3."""

    def feasible(x: list[float]) -> bool:
        return all(sum(ai * xi for ai, xi in zip(a, x, strict=True)) >= r - tol for a, r in cons)

    def cost(x: list[float]) -> float:
        return sum(x[i] * sum(s[i][j] * x[j] for j in range(3)) for i in range(3)) - 2.0 * sum(
            g[i] * x[i] for i in range(3)
        )

    try:
        x0 = solve(s, g)
        if feasible(x0):
            return x0
    except LinAlgError:
        pass
    best: list[float] | None = None
    best_cost = math.inf
    for size in (1, 2, 3):
        for idx in combinations(range(len(cons)), size):
            n = 3 + size
            mat = [[0.0] * n for _ in range(n)]
            rhs = [0.0] * n
            for i in range(3):
                for j in range(3):
                    mat[i][j] = s[i][j]
                rhs[i] = g[i]
            for q, ci in enumerate(idx):
                a, r = cons[ci]
                for i in range(3):
                    mat[i][3 + q] = a[i]
                    mat[3 + q][i] = a[i]
                rhs[3 + q] = r
            try:
                sol = solve(mat, rhs)[:3]
            except LinAlgError:
                continue
            if feasible(sol):
                c = cost(sol)
                if c < best_cost:
                    best, best_cost = sol, c
    return best


def _svi_from_acd(a: float, d: float, c: float, m: float, sigma: float) -> SVIParams:
    b = c / sigma
    rho = d / c if c > 1e-14 else 0.0
    rho = max(-0.999999, min(0.999999, rho))
    return SVIParams(a=a, b=b, rho=rho, m=m, sigma=sigma)


def _rss(p: SVIParams, ks: Sequence[float], ws: Sequence[float], om: Sequence[float]) -> float:
    return math.fsum(
        o * (svi_total_variance(p, k) - w) ** 2 for k, w, o in zip(ks, ws, om, strict=True)
    )


def svi_fit(
    ks: Sequence[float],
    ws: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    wing_bound: float = 2.0,
    polish: bool = True,
) -> SVIFit:
    """Quasi-explicit SVI slice calibration to total variances ``ws`` at log-moneyness ``ks``.

    Zeliade (2009): for fixed ``(m, sigma)`` the model is linear in ``(a, d, c)``, solved
    exactly under linear constraints ``0 <= c <= wing sigma``, ``|d| <= c``,
    ``|d| <= wing sigma - c``, ``a <= max w`` and ``a + c - |d| >= 0`` (sufficient for a
    non-negative minimum variance; weaker than Zeliade's ``a >= 0``).  ``wing_bound = 2`` is
    Lee's moment bound ``b (1 + |rho|) <= 2`` (the butterfly-wing condition); Zeliade's paper
    uses 4.  The outer ``(m, ln sigma)`` search is Nelder-Mead from several starts, then
    ``polish`` refines all five raw parameters with Levenberg-Marquardt inside the same
    bounds.  The calibrated slice may still contain butterfly arbitrage between quotes: run
    :func:`svi_arbitrage_report`.

    Needs at least 5 distinct log-moneyness values and positive ``ws``.  Deterministic.
    """
    ks = [float(k) for k in ks]
    ws = [float(w) for w in ws]
    n = len(ks)
    if n != len(ws) or n < 5:
        raise ValueError("need at least 5 matching (k, w) quotes")
    if len(set(ks)) < 5:
        raise ValueError("need at least 5 distinct log-moneyness values")
    if any(not math.isfinite(v) for v in ks + ws) or min(ws) <= 0.0:
        raise ValueError("quotes must be finite with positive total variance")
    om = [1.0] * n if weights is None else [float(x) for x in weights]
    if len(om) != n or min(om) < 0.0 or sum(om) <= 0.0:
        raise ValueError("weights must be non-negative, match the quotes and not all be zero")
    if wing_bound <= 0.0:
        raise ValueError("wing_bound must be positive")
    wmax = max(ws)
    k_lo, k_hi = min(ks), max(ks)
    span = k_hi - k_lo
    evals = 0

    def inner(m: float, sigma: float) -> tuple[float, SVIParams | None]:
        nonlocal evals
        evals += 1
        s = [[0.0] * 3 for _ in range(3)]
        g = [0.0] * 3
        for k, w, o in zip(ks, ws, om, strict=True):
            y = (k - m) / sigma
            z = math.sqrt(y * y + 1.0)
            v = (1.0, y, z)
            for i in range(3):
                g[i] += o * w * v[i]
                for j in range(3):
                    s[i][j] += o * v[i] * v[j]
        x = _inner_solve(s, g, _constraints(wing_bound, sigma, wmax))
        if x is None:
            return math.inf, None
        try:
            p = _svi_from_acd(x[0], x[1], x[2], m, sigma)
        except ValueError:
            return math.inf, None
        return _rss(p, ks, ws, om), p

    def outer(x: list[float]) -> float:
        return inner(x[0], math.exp(max(min(x[1], 5.0), -12.0)))[0]

    m_min = ks[min(range(n), key=lambda i: ws[i])]
    best: tuple[float, SVIParams] | None = None
    for m0 in (m_min, 0.5 * (k_lo + k_hi)):
        for s0 in (0.05 * span, 0.2 * span, 0.6 * span):
            x, fx = nelder_mead(outer, [m0, math.log(s0)], step=0.3, tol=1e-14, max_iter=400)
            if math.isfinite(fx) and (best is None or fx < best[0]):
                _, p = inner(x[0], math.exp(max(min(x[1], 5.0), -12.0)))
                if p is not None:
                    best = (fx, p)
    if best is None:
        raise ValueError("SVI calibration found no feasible parameters")
    rss, p = best
    converged = True
    if polish:
        lim = wing_bound

        def resid(x: list[float]) -> list[float]:
            a, b, rho, m, sg = x
            return [
                math.sqrt(o) * (a + b * (rho * (k - m) + math.sqrt((k - m) ** 2 + sg * sg)) - w)
                for k, w, o in zip(ks, ws, om, strict=True)
            ]

        res = levenberg_marquardt(
            resid,
            [p.a, p.b, p.rho, p.m, p.sigma],
            lower=[-math.inf, 0.0, -0.999, -math.inf, 1e-6],
            upper=[math.inf, lim, 0.999, math.inf, math.inf],
        )
        try:
            q = SVIParams(*(res.x[0], res.x[1], res.x[2], res.x[3], res.x[4]))
            if q.b * (1.0 + abs(q.rho)) <= lim + 1e-9:
                r2 = _rss(q, ks, ws, om)
                if r2 <= rss:
                    p, rss = q, r2
            converged = res.converged
        except ValueError:
            converged = False
    wsum = sum(om)
    return SVIFit(p, rss, math.sqrt(rss / wsum), converged, evals)


# ----------------------------------------------------------------------------- SVI surface
@dataclass(frozen=True)
class SVISurface:
    """Total-variance surface from calibrated slices, linear in ``T`` at fixed ``k``.

    Between two slices ``w(k, T)`` interpolates linearly in ``T`` (preserves calendar
    ordering of ordered slices).  Below the first slice ``w = w_1(k) T / T_1``; beyond the last
    slice it is extrapolated with the same proportional rule from the last slice.
    """

    maturities: tuple[float, ...]
    slices: tuple[SVIParams, ...]

    def __post_init__(self) -> None:
        if len(self.maturities) != len(self.slices) or not self.slices:
            raise ValueError("need matching, non-empty maturities and slices")
        if min(self.maturities) <= 0.0 or any(
            b <= a for a, b in zip(self.maturities, self.maturities[1:], strict=False)
        ):
            raise ValueError("maturities must be positive and strictly increasing")

    def w(self, k: float, t: float) -> float:
        """Total variance ``w(k, t)``."""
        ts = self.maturities
        if t <= ts[0]:
            return svi_total_variance(self.slices[0], k) * t / ts[0]
        if t >= ts[-1]:
            return svi_total_variance(self.slices[-1], k) * t / ts[-1]
        j = max(i for i in range(len(ts)) if ts[i] <= t)
        lam = (t - ts[j]) / (ts[j + 1] - ts[j])
        return (1.0 - lam) * svi_total_variance(self.slices[j], k) + lam * svi_total_variance(
            self.slices[j + 1], k
        )

    __call__ = w


# ----------------------------------------------------------------------------- SSVI
@dataclass(frozen=True, slots=True)
class PowerLawPhi:
    """Power-law ``phi(theta) = eta theta^(-gamma)`` with ``eta > 0`` and ``0 < gamma < 1``."""

    eta: float
    gamma: float

    def __post_init__(self) -> None:
        if not (self.eta > 0.0 and 0.0 < self.gamma < 1.0):
            raise ValueError("power-law phi needs eta > 0 and 0 < gamma < 1")

    def __call__(self, theta: float) -> float:
        return self.eta * theta ** (-self.gamma)

    def theta_phi_slope(self, theta: float) -> float:
        """``d(theta phi(theta)) / d theta``."""
        return self.eta * (1.0 - self.gamma) * theta ** (-self.gamma)


@dataclass(frozen=True, slots=True)
class HestonLikePhi:
    """Heston-like ``phi(theta) = (1 - (1 - e^(-lam theta)) / (lam theta)) / (lam theta)``."""

    lam: float

    def __post_init__(self) -> None:
        if not self.lam > 0.0:
            raise ValueError("Heston-like phi needs lam > 0")

    def __call__(self, theta: float) -> float:
        x = self.lam * theta
        if x < 1e-2:
            return 0.5 - x / 6.0 + x * x / 24.0 - x**3 / 120.0 + x**4 / 720.0
        return (1.0 + math.expm1(-x) / x) / x

    def theta_phi_slope(self, theta: float) -> float:
        """``d(theta phi(theta)) / d theta = (1 - e^-x - x e^-x) / x^2`` with ``x = lam theta``."""
        x = self.lam * theta
        if x < 1e-3:
            return 0.5 - x / 3.0 + x * x / 8.0 - x**3 / 30.0
        return (-math.expm1(-x) - x * math.exp(-x)) / (x * x)


Phi = PowerLawPhi | HestonLikePhi


def ssvi_total_variance(k: float, theta: float, rho: float, phi_value: float) -> float:
    """SSVI total variance ``theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))``.

    ``theta`` is the ATM total variance of the slice and ``phi_value = phi(theta)``.
    """
    if theta < 0.0 or phi_value < 0.0 or not -1.0 < rho < 1.0:
        raise ValueError("SSVI needs theta >= 0, phi >= 0 and |rho| < 1")
    u = phi_value * k
    return 0.5 * theta * (1.0 + rho * u + math.sqrt((u + rho) ** 2 + 1.0 - rho * rho))


@dataclass(frozen=True, slots=True)
class SSVIConditions:
    """Gatheral-Jacquier (2014) no-arbitrage conditions evaluated on a set of ``theta``.

    ``butterfly_ok``: ``theta phi (1 + |rho|) < 4`` and ``theta phi^2 (1 + |rho|) <= 4`` at every
    ``theta`` (Theorem 4.2).  ``calendar_ok``: ``theta`` non-decreasing and
    ``0 <= d(theta phi)/d theta <= (1 + sqrt(1 - rho^2)) phi / rho^2`` (Theorem 4.1, checked on
    the given ``theta`` and a geometric grid between them).
    """

    butterfly_ok: bool
    calendar_ok: bool
    max_butterfly_1: float  # max theta phi (1 + |rho|)  (must be < 4)
    max_butterfly_2: float  # max theta phi^2 (1 + |rho|)  (must be <= 4)
    min_calendar_margin: float  # min of the two slack terms of the calendar condition

    @property
    def arbitrage_free(self) -> bool:
        return self.butterfly_ok and self.calendar_ok


def ssvi_conditions(rho: float, phi: Phi, thetas: Sequence[float]) -> SSVIConditions:
    """Evaluate the closed-form SSVI conditions for ``(rho, phi)`` on maturities' ``thetas``."""
    if not -1.0 < rho < 1.0:
        raise ValueError("|rho| must be < 1")
    th = [float(t) for t in thetas]
    if not th or min(th) <= 0.0:
        raise ValueError("thetas must be positive and non-empty")
    mono = all(b >= a for a, b in zip(th, th[1:], strict=False))
    lo, hi = min(th), max(th)
    dense = list(th)
    if hi > lo:
        dense += [lo * (hi / lo) ** (i / 50.0) for i in range(51)]
    b1 = b2 = 0.0
    margin = math.inf
    for t in dense:
        f = phi(t)
        b1 = max(b1, t * f * (1.0 + abs(rho)))
        b2 = max(b2, t * f * f * (1.0 + abs(rho)))
        slope = phi.theta_phi_slope(t)
        upper = math.inf if rho == 0.0 else (1.0 + math.sqrt(1.0 - rho * rho)) * f / (rho * rho)
        margin = min(margin, slope, upper - slope)
    return SSVIConditions(
        butterfly_ok=b1 < 4.0 and b2 <= 4.0,
        calendar_ok=mono and margin >= 0.0,
        max_butterfly_1=b1,
        max_butterfly_2=b2,
        min_calendar_margin=margin,
    )


@dataclass(frozen=True)
class SSVISurface:
    """SSVI surface: ``theta(T)`` is piecewise linear through ``(0, 0)`` and the maturities."""

    rho: float
    phi: Phi
    maturities: tuple[float, ...]
    thetas: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.maturities) != len(self.thetas) or not self.thetas:
            raise ValueError("need matching, non-empty maturities and thetas")
        if min(self.maturities) <= 0.0 or any(
            b <= a for a, b in zip(self.maturities, self.maturities[1:], strict=False)
        ):
            raise ValueError("maturities must be positive and strictly increasing")
        if min(self.thetas) <= 0.0 or any(
            b < a for a, b in zip(self.thetas, self.thetas[1:], strict=False)
        ):
            raise ValueError("thetas must be positive and non-decreasing")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("|rho| must be < 1")

    def theta(self, t: float) -> float:
        """ATM total variance at maturity ``t`` (linear interpolation, proportional beyond)."""
        ts, th = self.maturities, self.thetas
        if t <= ts[0]:
            return th[0] * t / ts[0]
        if t >= ts[-1]:
            return (
                th[-1] * t / ts[-1]
                if len(ts) == 1
                else th[-1] + (t - ts[-1]) * ((th[-1] - th[-2]) / (ts[-1] - ts[-2]))
            )
        j = max(i for i in range(len(ts)) if ts[i] <= t)
        return th[j] + (th[j + 1] - th[j]) * (t - ts[j]) / (ts[j + 1] - ts[j])

    def w(self, k: float, t: float) -> float:
        """Total variance ``w(k, t)``."""
        th = self.theta(t)
        if th <= 0.0:
            return 0.0
        return ssvi_total_variance(k, th, self.rho, self.phi(th))

    __call__ = w

    def slice_params(self, t: float) -> SVIParams:
        """Raw SVI parameters of the maturity-``t`` slice (natural ``delta = mu = 0``)."""
        th = self.theta(t)
        return natural_to_raw(NaturalParams(0.0, 0.0, self.rho, th, self.phi(th)))


@dataclass(frozen=True)
class SSVIFit:
    """Result of :func:`ssvi_fit`."""

    surface: SSVISurface
    rmse: float
    converged: bool
    conditions: SSVIConditions = field(compare=False)


def ssvi_fit(
    slices: Sequence[tuple[float, Sequence[float], Sequence[float]]],
    *,
    family: str = "power_law",
    enforce_no_arbitrage: bool = True,
    penalty: float = 1e3,
) -> SSVIFit:
    """Fit an SSVI surface to ``slices = [(T, ks, ws), ...]`` (log-moneyness, total variance).

    Free parameters: ``rho`` and the ``phi`` parameters (``eta, gamma`` for ``"power_law"``,
    ``lam`` for ``"heston"``) plus one ATM total variance ``theta_i`` per slice, by
    Levenberg-Marquardt with residuals ``w_model - w_market``.  With
    ``enforce_no_arbitrage`` the residuals carry penalties (weight ``penalty``) on violations
    of the Theorem 4.2 butterfly conditions and of ``theta`` monotonicity, so that the result
    satisfies them up to the penalty's tolerance; the report is in ``conditions``.
    """
    if family not in ("power_law", "heston"):
        raise ValueError("family must be 'power_law' or 'heston'")
    data = sorted(
        ((float(t), [float(k) for k in ks], [float(w) for w in ws]) for t, ks, ws in slices),
        key=lambda s: s[0],
    )
    if not data or any(t <= 0.0 for t, _, _ in data) or len({t for t, _, _ in data}) != len(data):
        raise ValueError("need slices with positive, distinct maturities")
    for _, ks, ws in data:
        if len(ks) != len(ws) or len(ks) < 3:
            raise ValueError("each slice needs at least 3 matching quotes")
        if min(ws) <= 0.0:
            raise ValueError("total variances must be positive")
    n = len(data)
    nphi = 2 if family == "power_law" else 1

    def make_phi(x: Sequence[float]) -> Phi:
        return PowerLawPhi(x[1], x[2]) if family == "power_law" else HestonLikePhi(x[1])

    def residuals(x: list[float]) -> list[float]:
        rho = x[0]
        phi = make_phi(x)
        thetas = x[1 + nphi :]
        out: list[float] = []
        for (_, ks, ws), th in zip(data, thetas, strict=True):
            f = phi(th)
            for k, w in zip(ks, ws, strict=True):
                out.append(ssvi_total_variance(k, th, rho, f) - w)
        if enforce_no_arbitrage:
            ar = abs(rho)
            for th in thetas:
                f = phi(th)
                out.append(penalty * max(0.0, th * f * (1.0 + ar) - 4.0 + 1e-6))
                out.append(penalty * max(0.0, th * f * f * (1.0 + ar) - 4.0))
            for a, b in zip(thetas, thetas[1:], strict=False):
                out.append(penalty * max(0.0, a - b))
        return out

    theta0 = []
    for _, ks, ws in data:
        j = min(range(len(ks)), key=lambda i: abs(ks[i]))
        theta0.append(ws[j])
    best = None
    eps = 1e-6
    if family == "power_law":
        starts = [[r, 1.0, 0.5] for r in (-0.5, 0.3)]
        lower = [-0.999, 1e-4, 1e-4] + [eps] * n
        upper = [0.999, 50.0, 1.0 - 1e-4] + [math.inf] * n
    else:
        starts = [[r, 1.0] for r in (-0.5, 0.3)]
        lower = [-0.999, 1e-4] + [eps] * n
        upper = [0.999, 1e3] + [math.inf] * n
    for s0 in starts:
        res = levenberg_marquardt(residuals, s0 + theta0, lower=lower, upper=upper, max_iter=300)
        if best is None or res.cost < best.cost:
            best = res
    assert best is not None
    x = list(best.x)
    thetas = tuple(x[1 + nphi :])
    surface = SSVISurface(x[0], make_phi(x), tuple(t for t, _, _ in data), thetas)
    count = sum(len(ks) for _, ks, _ in data)
    rmse = math.sqrt(
        math.fsum(
            (ssvi_total_variance(k, th, x[0], surface.phi(th)) - w) ** 2
            for (_, ks, ws), th in zip(data, thetas, strict=True)
            for k, w in zip(ks, ws, strict=True)
        )
        / count
    )
    cond = ssvi_conditions(x[0], surface.phi, list(thetas))
    return SSVIFit(surface, rmse, best.converged, cond)
