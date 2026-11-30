"""Optimal market making with inventory: exact finite-horizon and closed-form solutions.

**Guéant-Lehalle-Fernandez-Tapia (GLFT)** - Guéant, Lehalle and Fernandez-Tapia, "Dealing with
the inventory risk: a solution to the market making problem", *Mathematics and Financial
Economics* 7(4), 477-507 (2013), DOI 10.1007/s11579-012-0087-0.  The mid follows
``dS = sigma dW``; market orders of size ``Delta`` hit a quote at depth ``delta`` at rate
``A exp(-k delta)``; the maker has CARA utility with risk aversion ``gamma`` and inventory
``q = n Delta`` bounded by ``|n| <= N``.  With ``u = -exp(-gamma (x + q s + theta(t, q)))`` and
``v_n(t) = exp((k / Delta) theta(t, n Delta))`` the HJB equation becomes the *linear* system

    dv_n/dt = alpha n^2 v_n - eta (v_{n+1} + v_{n-1}) - k mu n v_n,   v_n(T) = 1,   v_{+-(N+1)} = 0,
    alpha = k gamma sigma^2 Delta / 2,   eta = A (1 + gamma Delta / k)^{-(k / (gamma Delta) + 1)},

so that ``v(t) = exp(-M (T - t)) 1`` with the symmetric tridiagonal ``M`` (diagonal
``alpha n^2 - k mu n``, off-diagonal ``-eta``; ``mu`` is an optional constant drift of the mid).
The optimal depths are

    delta^b(t, q) = (1 / (gamma Delta)) ln(1 + gamma Delta / k) + (1 / k) ln(v_n / v_{n+1}),
    delta^a(t, q) = (1 / (gamma Delta)) ln(1 + gamma Delta / k) + (1 / k) ln(v_n / v_{n-1}),

with no bid at ``n = N`` and no ask at ``n = -N`` (depth ``inf``).  :func:`glft_exact_depths`
evaluates ``exp(-M tau) 1`` either by the entrywise-nonnegative Taylor/scaling-and-squaring
:func:`expm_metzler` (default) or by the eigen-decomposition of ``M`` (``numerics.eigh``).
Because the depths depend on ratios of ``v`` only, a common scale factor is dropped, which
keeps long horizons from overflowing.  :func:`glft_asymptotic` gives the stationary
closed forms of Guéant (2017), "Optimal market making", *Applied Mathematical Finance* 24(2),
arXiv:1605.01862, with the general ``xi`` as used in the hftbacktest GLFT tutorial.

**Cartea-Jaimungal-Penalva** - *Algorithmic and High-Frequency Trading* (Cambridge University
Press, 2015), ch. 10.  A risk-neutral maker with running penalty ``phi q^2`` on inventory, a
terminal penalty ``a q_T^2`` and an optional constant mid drift ``alpha``.  Writing the value
as ``x + q s + h(t, q)`` and ``omega = exp(kappa h)`` gives the linear system

    d omega_q / dt = kappa (phi q^2 - alpha q) omega_q
                     - (lam_plus/e) omega_{q-1} - (lam_minus/e) omega_{q+1},
    omega_q(T) = exp(-kappa a q^2),

with optimal depths ``delta^+ = 1/kappa + ln(omega_q/omega_{q-1})/kappa`` (ask) and
``delta^- = 1/kappa + ln(omega_q/omega_{q+1})/kappa`` (bid) for unit orders.  Depths may be
negative (a quote through the mid) when the inventory penalty is steep.

**Calibration and quoting helpers.**  :func:`fit_intensity` estimates ``A, k`` of
``lambda(delta) = A exp(-k delta)`` from binned fill counts by Poisson maximum likelihood or by
log-linear least squares.  :func:`round_to_tick`, :func:`vn30f_price_limits` and
:func:`quote_around` turn model depths into valid VN30F prices (tick 0.1 index point,
+-7 % band around the reference price).

Units: depths and ``sigma`` are in price units (``sigma`` per square root of the time unit),
``A`` per time unit, ``k`` per price unit, time ``tau = T - t`` in the same time unit.  Every
function is a pure function of its arguments and looks only at the parameters it is given.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.numerics import brentq, eigh, identity, matmul

__all__ = [
    "GLFTAsymptotic",
    "IntensityFit",
    "MMDepths",
    "TickQuote",
    "cjp_depths",
    "expm_metzler",
    "fit_intensity",
    "glft_asymptotic",
    "glft_exact_depths",
    "metzler_exp_scaled",
    "quote_around",
    "round_to_tick",
    "vn30f_price_limits",
]


def _num(name: str, value: object, low: float = -math.inf, *, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out) or out < low or (open_low and out <= low):
        bound = f"> {low:g}" if open_low else f">= {low:g}"
        raise ValueError(f"{name} must be a finite number {bound}")
    return out


def _count(name: str, value: object, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return value


# --------------------------------------------------------------------------------------------
# Matrix exponential for Metzler matrices
# --------------------------------------------------------------------------------------------


def metzler_exp_scaled(
    a: Sequence[Sequence[float]], t: float = 1.0
) -> tuple[list[list[float]], float]:
    """``exp(t A)`` of a Metzler matrix (off-diagonal entries ``>= 0``) as ``(E, log_scale)``.

    ``exp(t A) = E * exp(log_scale)`` with ``max(E) = 1``.  The matrix is shifted so that every
    entry of the exponent is nonnegative, scaled to norm ``<= 1/2``, summed by Taylor series and
    squared back; with only nonnegative terms there is no cancellation, so every entry (also the
    tiny ones) keeps full relative accuracy.  Pure function; no look-ahead.
    """
    n = len(a)
    if n == 0 or any(len(row) != n for row in a):
        raise ValueError("a must be a non-empty square matrix")
    t = _num("t", t, 0.0)
    for i in range(n):
        for j in range(n):
            if not math.isfinite(a[i][j]):
                raise ValueError("a must be finite")
            if i != j and a[i][j] < 0.0:
                raise ValueError("a must have nonnegative off-diagonal entries (Metzler matrix)")
    shift = -min(a[i][i] for i in range(n))
    x = [[t * (a[i][j] + (shift if i == j else 0.0)) for j in range(n)] for i in range(n)]
    norm = max(sum(row) for row in x)
    squarings = 0
    while norm > 0.5:
        norm *= 0.5
        squarings += 1
    if squarings:
        f = 0.5**squarings
        x = [[v * f for v in row] for row in x]
    term = identity(n)
    total = identity(n)
    for k in range(1, 80):
        term = [[v / k for v in row] for row in matmul(term, x)]
        total = [[total[i][j] + term[i][j] for j in range(n)] for i in range(n)]
        if max(max(row) for row in term) < 1e-18:
            break
    log_scale = 0.0
    for _ in range(squarings):
        total = matmul(total, total)
        peak = max(max(row) for row in total)
        total = [[v / peak for v in row] for row in total]
        log_scale = 2.0 * log_scale + math.log(peak)
    peak = max(max(row) for row in total)
    total = [[v / peak for v in row] for row in total]
    log_scale += math.log(peak) - shift * t
    return total, log_scale


def expm_metzler(a: Sequence[Sequence[float]], t: float = 1.0) -> list[list[float]]:
    """``exp(t A)`` for a Metzler matrix ``A``; see :func:`metzler_exp_scaled`.

    Raises ``ValueError`` if an entry overflows (use :func:`metzler_exp_scaled` then).
    """
    e, log_scale = metzler_exp_scaled(a, t)
    if log_scale > 700.0:
        raise ValueError("expm_metzler: result overflows; use metzler_exp_scaled")
    f = math.exp(log_scale)
    return [[v * f for v in row] for row in e]


def _log_ratio(num: float, den: float) -> float:
    """``ln(num / den)`` for nonnegative scaled solution entries (``den == 0`` gives ``inf``)."""
    if num <= 0.0:
        raise ValueError("market-making solution underflowed at the centre inventory")
    if den <= 0.0:
        return math.inf
    return math.log(num / den)


# --------------------------------------------------------------------------------------------
# Depth containers
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MMDepths:
    """Optimal quote depths per inventory at one time to maturity.

    ``inventory[i]`` is the signed inventory in quantity units, ``bid[i]`` and ``ask[i]`` the
    depths (price units, measured from the mid) of the buy and sell quotes there; ``inf`` means
    no quote (inventory bound reached).
    """

    tau: float
    inventory: tuple[float, ...]
    bid: tuple[float, ...]
    ask: tuple[float, ...]

    def at(self, inventory: float) -> tuple[float, float]:
        """``(bid_depth, ask_depth)`` at an inventory on the grid."""
        for i, q in enumerate(self.inventory):
            if abs(q - inventory) <= 1e-9 * (1.0 + abs(q)):
                return self.bid[i], self.ask[i]
        raise ValueError(f"inventory {inventory!r} is not on the solution grid")


# --------------------------------------------------------------------------------------------
# GLFT
# --------------------------------------------------------------------------------------------


def _glft_constants(a: float, k: float, gamma: float, delta: float) -> tuple[float, float]:
    base = 1.0 + gamma * delta / k
    c1 = math.log(base) / (gamma * delta)
    eta = a * base ** (-(k / (gamma * delta) + 1.0))
    return c1, eta


def glft_exact_depths(
    tau: float,
    *,
    a: float,
    k: float,
    gamma: float,
    sigma: float,
    max_inventory: int,
    delta: float = 1.0,
    mu: float = 0.0,
    method: str = "expm",
) -> MMDepths:
    """Exact GLFT (2013) bid/ask depths for inventories ``-N Delta ... N Delta``.

    ``tau = T - t`` is the time to maturity, ``max_inventory = N`` the bound in lots of size
    ``delta``, ``mu`` an optional constant drift of the mid (price per time).  ``method`` is
    ``"expm"`` (nonnegative Taylor / scaling-and-squaring, any ``mu``) or ``"eigh"`` (Jacobi
    eigen-decomposition of the symmetric ``M``).  Depths are measured from the mid in price
    units.  As ``tau`` grows they converge to :func:`glft_asymptotic` away from the bounds.
    """
    tau = _num("tau", tau, 0.0)
    a = _num("a", a, 0.0, open_low=True)
    k = _num("k", k, 0.0, open_low=True)
    gamma = _num("gamma", gamma, 0.0, open_low=True)
    sigma = _num("sigma", sigma, 0.0)
    delta = _num("delta", delta, 0.0, open_low=True)
    mu = _num("mu", mu)
    big_n = _count("max_inventory", max_inventory, 1)
    if method not in ("expm", "eigh"):
        raise ValueError("method must be 'expm' or 'eigh'")
    c1, eta = _glft_constants(a, k, gamma, delta)
    alpha = 0.5 * k * gamma * sigma * sigma * delta
    ns = list(range(-big_n, big_n + 1))
    m = len(ns)
    diag = [alpha * n * n - k * mu * n for n in ns]
    ones = [1.0] * m
    if method == "eigh":
        vals, vecs = eigh(_tridiag_matrix(diag, -eta))
        low = vals[0]
        proj = [sum(vecs[i][j] for i in range(m)) for j in range(m)]
        w = [math.exp(-(vals[j] - low) * tau) * proj[j] for j in range(m)]
        v = [sum(vecs[i][j] * w[j] for j in range(m)) for i in range(m)]
    else:
        gen = [[0.0] * m for _ in range(m)]
        for i in range(m):
            gen[i][i] = -diag[i]
            if i > 0:
                gen[i][i - 1] = eta
            if i < m - 1:
                gen[i][i + 1] = eta
        e, _ = metzler_exp_scaled(gen, tau)
        v = [sum(e[i][j] * ones[j] for j in range(m)) for i in range(m)]
    bid: list[float] = []
    ask: list[float] = []
    for i in range(m):
        bid.append(c1 + _log_ratio(v[i], v[i + 1]) / k if i < m - 1 else math.inf)
        ask.append(c1 + _log_ratio(v[i], v[i - 1]) / k if i > 0 else math.inf)
    return MMDepths(tau, tuple(n * delta for n in ns), tuple(bid), tuple(ask))


def _tridiag_matrix(diag: Sequence[float], off: float) -> list[list[float]]:
    m = len(diag)
    out = [[0.0] * m for _ in range(m)]
    for i in range(m):
        out[i][i] = diag[i]
        if i > 0:
            out[i][i - 1] = off
        if i < m - 1:
            out[i][i + 1] = off
    return out


@dataclass(frozen=True, slots=True)
class GLFTAsymptotic:
    """Stationary GLFT quotes: depths ``half_spread +- skew q`` (bid ``+``, ask ``-``).

    ``q`` is the signed inventory in quantity units; ``c1 = ln(1 + xi Delta / k) / (xi Delta)``,
    ``half_spread = c1 + Delta sigma c2 / 2`` and ``skew = sigma c2``.
    """

    c1: float
    c2: float
    half_spread: float
    skew: float

    def depths(self, inventory: float) -> tuple[float, float]:
        """``(bid_depth, ask_depth)`` in price units for the signed ``inventory``."""
        q = _num("inventory", inventory)
        return self.half_spread + self.skew * q, self.half_spread - self.skew * q

    def quotes(self, fair: float, inventory: float) -> tuple[float, float]:
        """``(bid, ask)`` prices around ``fair`` (not rounded to the tick grid)."""
        f = _num("fair", fair)
        bid_depth, ask_depth = self.depths(inventory)
        return f - bid_depth, f + ask_depth


def glft_asymptotic(
    *,
    a: float,
    k: float,
    gamma: float,
    sigma: float,
    delta: float = 1.0,
    xi: float | None = None,
) -> GLFTAsymptotic:
    """Closed-form long-horizon GLFT / Guéant (2017) quotes (hftbacktest tutorial form).

    ``c1 = ln(1 + xi Delta/k) / (xi Delta)`` and
    ``c2 = sqrt(gamma / (2 A Delta k) * (1 + xi Delta/k)^(k/(xi Delta) + 1))``.
    ``xi`` defaults to ``gamma`` (CARA).  Units as in the module docstring.
    """
    a = _num("a", a, 0.0, open_low=True)
    k = _num("k", k, 0.0, open_low=True)
    gamma = _num("gamma", gamma, 0.0, open_low=True)
    sigma = _num("sigma", sigma, 0.0)
    delta = _num("delta", delta, 0.0, open_low=True)
    xi_v = gamma if xi is None else _num("xi", xi, 0.0, open_low=True)
    c1 = math.log1p(xi_v * delta / k) / (xi_v * delta)
    base = 1.0 + xi_v * delta / k
    c2 = math.sqrt(gamma / (2.0 * a * delta * k) * base ** (k / (xi_v * delta) + 1.0))
    return GLFTAsymptotic(c1, c2, c1 + 0.5 * delta * sigma * c2, sigma * c2)


# --------------------------------------------------------------------------------------------
# Cartea-Jaimungal-Penalva
# --------------------------------------------------------------------------------------------


def cjp_depths(
    tau: float,
    *,
    kappa: float,
    lam_plus: float,
    lam_minus: float | None = None,
    phi: float = 0.0,
    terminal_penalty: float = 0.0,
    alpha: float = 0.0,
    max_inventory: int = 10,
) -> MMDepths:
    """Cartea-Jaimungal-Penalva market-making depths with inventory penalties (unit orders).

    ``lam_plus`` / ``lam_minus`` are the arrival rates of market buy / sell orders (they hit the
    ask / bid), ``kappa`` the exponential decay of fill probability with depth, ``phi >= 0`` the
    running inventory penalty rate, ``terminal_penalty >= 0`` the terminal penalty ``a q_T^2`` and
    ``alpha`` an optional constant drift of the mid (price per time; positive drift makes the
    maker want to be long).  Inventories ``-N ... N`` (units); depths are measured from the mid,
    ``inf`` where the bound forbids the trade.  ``lam_minus`` defaults to ``lam_plus``.
    """
    tau = _num("tau", tau, 0.0)
    kappa = _num("kappa", kappa, 0.0, open_low=True)
    lp = _num("lam_plus", lam_plus, 0.0, open_low=True)
    lm = lp if lam_minus is None else _num("lam_minus", lam_minus, 0.0, open_low=True)
    phi = _num("phi", phi, 0.0)
    pen = _num("terminal_penalty", terminal_penalty, 0.0)
    alpha = _num("alpha", alpha)
    big_n = _count("max_inventory", max_inventory, 1)
    ns = list(range(-big_n, big_n + 1))
    m = len(ns)
    gen = [[0.0] * m for _ in range(m)]
    for i, q in enumerate(ns):
        gen[i][i] = -kappa * (phi * q * q - alpha * q)
        if i > 0:
            gen[i][i - 1] = lp / math.e
        if i < m - 1:
            gen[i][i + 1] = lm / math.e
    e, _ = metzler_exp_scaled(gen, tau)
    omega0 = [math.exp(-kappa * pen * q * q) for q in ns]
    w = [sum(e[i][j] * omega0[j] for j in range(m)) for i in range(m)]
    bid: list[float] = []
    ask: list[float] = []
    for i in range(m):
        bid.append(1.0 / kappa + _log_ratio(w[i], w[i + 1]) / kappa if i < m - 1 else math.inf)
        ask.append(1.0 / kappa + _log_ratio(w[i], w[i - 1]) / kappa if i > 0 else math.inf)
    return MMDepths(tau, tuple(float(n) for n in ns), tuple(bid), tuple(ask))


# --------------------------------------------------------------------------------------------
# Intensity calibration
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IntensityFit:
    """Fitted ``lambda(delta) = a exp(-k delta)`` with the Poisson log-likelihood at the fit."""

    a: float
    k: float
    method: str
    log_likelihood: float
    n_bins: int


def _poisson_loglik(
    depths: Sequence[float], counts: Sequence[float], dur: Sequence[float], a: float, k: float
) -> float:
    out = 0.0
    for d, n, t in zip(depths, counts, dur, strict=True):
        mean = t * a * math.exp(-k * d)
        out += n * math.log(mean) - mean - math.lgamma(n + 1.0)
    return out


def fit_intensity(
    depths: Sequence[float],
    counts: Sequence[float],
    durations: float | Sequence[float],
    *,
    method: str = "mle",
    weighted: bool = False,
) -> IntensityFit:
    """Fit ``lambda(delta) = A exp(-k delta)`` to fill counts per depth bin.

    ``counts[i]`` market orders reached depth ``depths[i]`` (price units) during ``durations[i]``
    time units of exposure (a scalar applies to all bins).  ``method="mle"`` maximises the
    Poisson likelihood ``N_i ~ Poisson(T_i A e^{-k delta_i})`` (``A`` profiled out, ``k`` by Brent
    on the score; consistent for sparse bins); ``method="ols"`` regresses ``ln(N_i / T_i)`` on
    ``delta_i`` over bins with ``N_i > 0`` (``weighted=True`` weights by ``N_i``, the inverse
    variance of the log rate).  Raises ``ValueError`` unless the fitted ``k`` is positive.
    """
    n_bins = len(depths)
    if n_bins < 2 or len(counts) != n_bins:
        raise ValueError("depths and counts must have the same length >= 2")
    d = [_num("depth", x) for x in depths]
    n = [_num("count", x, 0.0) for x in counts]
    if isinstance(durations, (int, float)) and not isinstance(durations, bool):
        t = [_num("duration", durations, 0.0, open_low=True)] * n_bins
    else:
        if len(durations) != n_bins:
            raise ValueError("durations must be a scalar or match depths")
        t = [_num("duration", x, 0.0, open_low=True) for x in durations]
    if method not in ("mle", "ols"):
        raise ValueError("method must be 'mle' or 'ols'")
    if len({round(x, 12) for x, c in zip(d, n, strict=True) if c > 0}) < 2:
        raise ValueError("need positive counts at two or more distinct depths")
    total = sum(n)
    d0 = min(d)
    if method == "mle":
        mean_n = sum(c * x for c, x in zip(n, d, strict=True)) / total

        def score(kk: float) -> float:
            w = [ti * math.exp(-kk * (x - d0)) for ti, x in zip(t, d, strict=True)]
            return mean_n - sum(wi * x for wi, x in zip(w, d, strict=True)) / sum(w)

        if score(0.0) >= 0.0:
            raise ValueError("counts do not decay with depth (fitted k <= 0)")
        hi = 1.0 / max(max(d) - d0, 1e-300)
        for _ in range(200):
            if score(hi) > 0.0:
                break
            hi *= 2.0
        else:
            raise ValueError("could not bracket k")
        k = brentq(score, 0.0, hi, xtol=1e-14)
        denom = sum(ti * math.exp(-k * (x - d0)) for ti, x in zip(t, d, strict=True))
        a = total * math.exp(k * d0) / denom
    else:
        pts = [
            (x, math.log(c / ti), c if weighted else 1.0)
            for x, c, ti in zip(d, n, t, strict=True)
            if c > 0
        ]
        sw = sum(p[2] for p in pts)
        mx = sum(p[2] * p[0] for p in pts) / sw
        my = sum(p[2] * p[1] for p in pts) / sw
        sxx = sum(p[2] * (p[0] - mx) ** 2 for p in pts)
        slope = sum(p[2] * (p[0] - mx) * (p[1] - my) for p in pts) / sxx
        if slope >= 0.0:
            raise ValueError("log counts do not decay with depth (fitted k <= 0)")
        k = -slope
        a = math.exp(my + k * mx)
    return IntensityFit(a, k, method, _poisson_loglik(d, n, t, a, k), n_bins)


# --------------------------------------------------------------------------------------------
# Tick grid and VN30F price band
# --------------------------------------------------------------------------------------------


def round_to_tick(price: float, tick: float = 0.1, mode: str = "nearest") -> float:
    """Round ``price`` to a multiple of ``tick`` (``mode``: ``"down"``, ``"up"`` or ``"nearest"``).

    Values within ``1e-9`` ticks of a grid point count as on the grid, so rounding ``0.3`` down
    to tick ``0.1`` does not lose a tick to floating-point error.  An exact half tick may round
    either way in ``"nearest"`` mode (floating point).
    """
    p = _num("price", price)
    tk = _num("tick", tick, 0.0, open_low=True)
    if mode not in ("down", "up", "nearest"):
        raise ValueError("mode must be 'down', 'up' or 'nearest'")
    x = p / tk
    r = round(x)
    if abs(x - r) < 1e-9:
        n = r
    elif mode == "down":
        n = math.floor(x)
    elif mode == "up":
        n = math.ceil(x)
    else:
        n = math.floor(x + 0.5)
    return round(n * tk, 10)


def vn30f_price_limits(
    reference: float, *, tick: float = 0.1, band: float = 0.07
) -> tuple[float, float]:
    """``(floor, ceiling)`` of the daily price band: ``reference (1 -+ band)`` on the tick grid.

    The floor is rounded up and the ceiling down so both stay inside the band (VN30F: tick 0.1
    index point, +-7 % of the reference price).  Check the exchange rule for other products.
    """
    ref = _num("reference", reference, 0.0, open_low=True)
    b = _num("band", band, 0.0, open_low=True)
    if b >= 1.0:
        raise ValueError("band must be < 1")
    return (
        round_to_tick(ref * (1.0 - b), tick, "up"),
        round_to_tick(ref * (1.0 + b), tick, "down"),
    )


@dataclass(frozen=True, slots=True)
class TickQuote:
    """Valid quote prices; ``None`` means do not quote that side."""

    bid: float | None
    ask: float | None


def quote_around(
    fair: float,
    bid_depth: float,
    ask_depth: float,
    *,
    tick: float = 0.1,
    floor: float | None = None,
    ceiling: float | None = None,
    best_bid: float | None = None,
    best_ask: float | None = None,
    post_only: bool = True,
) -> TickQuote:
    """Turn model depths into tick-grid prices inside the price band.

    The bid is ``fair - bid_depth`` rounded down and the ask ``fair + ask_depth`` rounded up
    (never more aggressive than the model).  An infinite depth (inventory bound) gives ``None``.
    With ``post_only`` and a known book the bid is capped at ``best_ask - tick`` and the ask
    floored at ``best_bid + tick`` so the quote cannot cross.  Prices are clipped to
    ``[floor, ceiling]`` (e.g. from :func:`vn30f_price_limits`), and the quote pair is kept
    uncrossed by at least one tick.
    """
    f = _num("fair", fair)
    tk = _num("tick", tick, 0.0, open_low=True)
    if isinstance(bid_depth, bool) or math.isnan(bid_depth) or math.isnan(ask_depth):
        raise ValueError("depths must not be NaN")
    lo = None if floor is None else _num("floor", floor)
    hi = None if ceiling is None else _num("ceiling", ceiling)
    if lo is not None and hi is not None and lo > hi:
        raise ValueError("floor must not exceed ceiling")
    bid = None if math.isinf(bid_depth) else round_to_tick(f - bid_depth, tk, "down")
    ask = None if math.isinf(ask_depth) else round_to_tick(f + ask_depth, tk, "up")
    if post_only:
        if bid is not None and best_ask is not None:
            bid = min(bid, round_to_tick(best_ask - tk, tk, "down"))
        if ask is not None and best_bid is not None:
            ask = max(ask, round_to_tick(best_bid + tk, tk, "up"))
    if bid is not None:
        if hi is not None:
            bid = min(bid, hi)
        if lo is not None:
            bid = max(bid, lo)
    if ask is not None:
        if hi is not None:
            ask = min(ask, hi)
        if lo is not None:
            ask = max(ask, lo)
    if bid is not None and ask is not None and bid >= ask:
        ask = round_to_tick(bid + tk, tk, "up")
        if hi is not None and ask > hi:
            ask = hi
            bid = round_to_tick(ask - tk, tk, "down")
    return TickQuote(bid, ask)
