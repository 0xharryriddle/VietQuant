"""Rough volatility: rough Bergomi paths and a roughness (Hurst) estimator (stdlib only).

Gatheral, Jaisson and Rosenbaum, "Volatility is rough", *Quantitative Finance* 18(6), 2018:
log-volatility behaves like a fractional Brownian motion with Hurst exponent ``H ≈ 0.1``.
The rough Bergomi model (Bayer, Friz and Gatheral, "Pricing under rough volatility",
*Quantitative Finance* 16(6), 2016) writes the variance as

    V_t = ξ₀ exp(η Y_t − η² t^{2H} / 2),   Y_t = √(2H) ∫₀ᵗ (t − s)^{H − 1/2} dW_s

and the price as ``dS/S = √V dB`` with ``dB = ρ dW + √(1 − ρ²) dW⊥``.

:func:`rough_bergomi_paths` simulates ``Y`` with the hybrid scheme of Bennedsen, Lunde and
Pakkanen ("Hybrid scheme for Brownian semistationary processes", *Finance and Stochastics*
21, 2017) with ``κ = 1``: the first lag uses the exact Wiener integral (drawn jointly with the
Brownian increment), older lags a Riemann sum at the optimal points ``b_k``.  This mirrors
the reference implementation of McCrickerd and Pakkanen (2018).  The convolution is
``O(n²)`` per path in pure Python: a few hundred steps and paths are fine, a daily path over
decades is slow.  The price uses the left-point (non-anticipative) Euler step on ``log S``.

:func:`roughness_exponent` estimates ``H`` from a log-volatility series as Gatheral, Jaisson
and Rosenbaum do: ``m(q, Δ) = mean |log σ_{t+Δ} − log σ_t|^q ∝ Δ^{ζ_q}`` and ``ζ_q = q H``.
With daily realised volatility from daily returns (rather than intraday realised variance) the
proxy is noisy and measurement error biases ``H`` downwards (see Fukasawa, Takabatake and
Westphal, "Is volatility rough?", for the debate), so treat estimates as descriptive.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.tables import Table

Paths = list[list[float]]


def _number(value: object, name: str, low: float, high: float, *, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    v = float(value)
    if v < low or v > high or (open_low and v == low):
        raise ValueError(f"{name} must be in {'(' if open_low else '['}{low}, {high}]")
    return v


def rough_bergomi_paths(
    n_steps: int,
    n_paths: int,
    rng: random.Random,
    *,
    dt: float = 1.0 / 252.0,
    hurst: float = 0.1,
    eta: float = 1.9,
    rho: float = -0.9,
    xi0: float | Sequence[float] = 0.04,
    s0: float = 100.0,
) -> tuple[Paths, Paths]:
    """Rough Bergomi prices and variances, each ``n_paths`` paths of ``n_steps + 1`` values.

    ``xi0`` is the forward variance curve: one number (flat) or ``n_steps + 1`` values on the
    grid ``t_i = i · dt``.  ``hurst`` in ``(0, 0.5)``; ``rho`` is the spot–vol correlation (the
    skew needs ``rho < 0``).  ``V_0 = ξ₀(0)``.
    """
    for name, value in (("n_steps", n_steps), ("n_paths", n_paths)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    dt = _number(dt, "dt", 0.0, 1e6, open_low=True)
    h = _number(hurst, "hurst", 0.0, 0.5, open_low=True)
    if h == 0.5:
        raise ValueError("hurst must be strictly below 0.5 (use heston_paths for H = 0.5)")
    eta = _number(eta, "eta", 0.0, 100.0)
    rho = _number(rho, "rho", -1.0, 1.0)
    s0 = _number(s0, "s0", 0.0, 1e15, open_low=True)
    if isinstance(xi0, int | float) and not isinstance(xi0, bool):
        curve = [_number(xi0, "xi0", 0.0, 1e6, open_low=True)] * (n_steps + 1)
    else:
        curve = [_number(v, "xi0 entry", 0.0, 1e6, open_low=True) for v in xi0]  # type: ignore[union-attr]
        if len(curve) != n_steps + 1:
            raise ValueError("xi0 must be a number or n_steps + 1 values")
    a = h - 0.5
    # joint law of (ΔW, ∫ (t_{i+1} − s)^a dW over one step)
    c00 = dt
    c01 = dt ** (a + 1.0) / (a + 1.0)
    c11 = dt ** (2.0 * a + 1.0) / (2.0 * a + 1.0)
    l00 = math.sqrt(c00)
    l10 = c01 / l00
    l11 = math.sqrt(max(c11 - l10 * l10, 0.0))
    gamma = [0.0, 0.0] + [
        ((((k ** (a + 1.0) - (k - 1) ** (a + 1.0)) / (a + 1.0)) ** (1.0 / a)) * dt) ** a
        for k in range(2, n_steps + 1)
    ]
    scale = math.sqrt(2.0 * h)
    side = math.sqrt(max(1.0 - rho * rho, 0.0))
    prices: Paths = []
    variances: Paths = []
    for _ in range(n_paths):
        dw: list[float] = []
        exact: list[float] = []
        for _ in range(n_steps):
            z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
            dw.append(l00 * z1)
            exact.append(l10 * z1 + l11 * z2)
        var = [curve[0]]
        for i in range(1, n_steps + 1):
            riemann = math.fsum(gamma[k] * dw[i - k] for k in range(2, i + 1))
            y = scale * (exact[i - 1] + riemann)
            t = i * dt
            var.append(curve[i] * math.exp(eta * y - 0.5 * eta * eta * t ** (2.0 * h)))
        log_s, path = math.log(s0), [s0]
        for i in range(n_steps):
            db = rho * dw[i] + side * math.sqrt(dt) * rng.gauss(0.0, 1.0)
            log_s += math.sqrt(var[i]) * db - 0.5 * var[i] * dt
            path.append(math.exp(log_s))
        prices.append(path)
        variances.append(var)
    return prices, variances


@dataclass(frozen=True, slots=True)
class Roughness:
    """``hurst`` = slope of ``ζ_q`` on ``q``; ``table``: per ``q`` the slope ``ζ_q`` and R²."""

    hurst: float
    table: Table
    lags: tuple[int, ...]


def _slope(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float]:
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    syy = math.fsum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else 1.0
    return slope, r2


def roughness_exponent(
    log_vol: Sequence[float],
    *,
    lags: Sequence[int] = tuple(range(1, 31)),
    qs: Sequence[float] = (0.5, 1.0, 1.5, 2.0, 3.0),
) -> Roughness:
    """Estimate ``H`` from a log-volatility series by the scaling of absolute moments.

    For each ``q`` the slope ``ζ_q`` of ``log m(q, Δ)`` on ``log Δ`` over ``lags``; ``H`` is
    the least-squares slope of ``ζ_q = q H`` (a line through the origin).
    """
    xs = [float(v) for v in log_vol]
    if not all(math.isfinite(v) for v in xs):
        raise ValueError("log_vol must be finite")
    lag_list = tuple(int(v) for v in lags)
    if len(lag_list) < 2 or len(set(lag_list)) != len(lag_list) or min(lag_list) < 1:
        raise ValueError("lags must be at least two distinct positive integers")
    if len(xs) <= max(lag_list) + 2:
        raise ValueError("log_vol is too short for the largest lag")
    q_list = [float(q) for q in qs]
    if len(q_list) < 2 or any(q <= 0 for q in q_list):
        raise ValueError("qs must be at least two positive numbers")
    log_lags = [math.log(d) for d in lag_list]
    zetas: list[float] = []
    r2s: list[float] = []
    for q in q_list:
        moments = []
        for d in lag_list:
            diffs = [abs(xs[t + d] - xs[t]) ** q for t in range(len(xs) - d)]
            m = math.fsum(diffs) / len(diffs)
            if m <= 0:
                raise ValueError("log_vol is constant over a lag; roughness is undefined")
            moments.append(math.log(m))
        zeta, r2 = _slope(log_lags, moments)
        zetas.append(zeta)
        r2s.append(r2)
    hurst = math.fsum(q * z for q, z in zip(q_list, zetas, strict=True)) / math.fsum(
        q * q for q in q_list
    )
    table = Table({"q": q_list, "zeta": zetas, "r2": r2s}, name="roughness")
    return Roughness(hurst, table, lag_list)


__all__ = ["Roughness", "rough_bergomi_paths", "roughness_exponent"]
