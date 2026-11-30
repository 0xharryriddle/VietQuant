"""Dupire local volatility from an implied total-variance surface.

Given ``w(k, T) = sigma_BS(k, T)^2 T`` as a function of forward log-moneyness
``k = ln(K / F_T)`` and maturity ``T``, the local variance is (Gatheral 2006, eq. 1.10, valid
with deterministic rates and dividends because ``k`` is measured against the forward)::

    sigma_loc^2(k, T) = dw/dT / (1 - k/w dw/dk + (1/4)(-1/4 - 1/w + k^2/w^2)(dw/dk)^2
                                   + (1/2) d2w/dk2)

The denominator equals Durrleman's ``g(k)``: it is positive iff the slice has no butterfly
arbitrage, and the numerator is non-negative iff the surface has no calendar arbitrage.
Derivatives are central finite differences of the surface callable (one-sided in ``T`` close
to ``T = 0``).  Use :func:`local_vol_function` to obtain ``sigma(t, x)`` for
:func:`vietquant.numerics.pde.pde_price` (``x = ln S``).

References:
    Dupire, B. (1994), "Pricing with a smile", Risk 7(1) (January 1994 issue).
    Gatheral, J. (2006), "The Volatility Surface: A Practitioner's Guide", Wiley, ch. 1.
    Gatheral, J. and Jacquier, A. (2014), "Arbitrage-free SVI volatility surfaces",
    Quantitative Finance 14(1), 59-71, arXiv:1204.0646.

All inputs are known at the valuation date; nothing looks ahead.  Local volatilities are
annualised decimals.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

__all__ = [
    "dupire_local_variance",
    "dupire_local_vol",
    "local_vol_function",
    "local_vol_grid",
]

TotalVariance = Callable[[float, float], float]


def dupire_local_variance(
    w: TotalVariance,
    k: float,
    t: float,
    *,
    dk: float = 1e-3,
    dt: float = 1e-4,
) -> float:
    """Dupire local variance at forward log-moneyness ``k`` and maturity ``t`` (years).

    ``w(k, T)`` is the total implied variance surface.  Raises ``ValueError`` when the
    denominator is non-positive (butterfly arbitrage), ``dw/dT < 0`` (calendar arbitrage) or
    ``w <= 0``.  ``dk`` and ``dt`` are the finite-difference steps; ``dt`` is shrunk to
    ``t / 2`` for short maturities.
    """
    if not (math.isfinite(k) and math.isfinite(t)) or t <= 0.0:
        raise ValueError("need finite k and positive t")
    if dk <= 0.0 or dt <= 0.0:
        raise ValueError("finite-difference steps must be positive")
    w0 = w(k, t)
    if not w0 > 0.0:
        raise ValueError(f"total variance must be positive, got {w0} at k={k}, t={t}")
    wp = w(k + dk, t)
    wm = w(k - dk, t)
    w1 = (wp - wm) / (2.0 * dk)
    w2 = (wp - 2.0 * w0 + wm) / (dk * dk)
    h = min(dt, 0.5 * t)
    wt = (w(k, t + h) - w(k, t - h)) / (2.0 * h)
    denom = 1.0 - k / w0 * w1 + 0.25 * (-0.25 - 1.0 / w0 + k * k / (w0 * w0)) * w1 * w1 + 0.5 * w2
    if wt < 0.0:
        raise ValueError(f"calendar arbitrage: dw/dT = {wt} < 0 at k={k}, t={t}")
    if denom <= 0.0:
        raise ValueError(f"butterfly arbitrage: Dupire denominator {denom} <= 0 at k={k}, t={t}")
    return wt / denom


def dupire_local_vol(
    w: TotalVariance, k: float, t: float, *, dk: float = 1e-3, dt: float = 1e-4
) -> float:
    """Local volatility ``sqrt(sigma_loc^2)``; see :func:`dupire_local_variance`."""
    return math.sqrt(dupire_local_variance(w, k, t, dk=dk, dt=dt))


def local_vol_grid(
    w: TotalVariance,
    ks: Sequence[float],
    ts: Sequence[float],
    *,
    dk: float = 1e-3,
    dt: float = 1e-4,
) -> list[list[float]]:
    """Local volatility on the grid ``ts x ks``: ``out[i][j] = sigma_loc(ks[j], ts[i])``."""
    return [[dupire_local_vol(w, k, t, dk=dk, dt=dt) for k in ks] for t in ts]


def local_vol_function(
    w: TotalVariance,
    spot: float,
    rate: float = 0.0,
    dividend: float = 0.0,
    *,
    t_min: float = 1e-3,
    floor: float = 1e-4,
    cap: float = 10.0,
    dk: float = 1e-3,
    dt: float = 1e-4,
) -> Callable[[float, float], float]:
    """Return ``sigma(t, x)`` (``x = ln S``) for the PDE solver from a total-variance surface.

    The forward is ``F_t = spot exp((rate - dividend) t)``, so ``k = x - ln spot - (rate -
    dividend) t``.  Times below ``t_min`` use ``t_min`` (the surface is singular at ``T = 0``)
    and the result is clipped to ``[floor, cap]``, which only matters where the surface is
    degenerate (deep wings).  Arbitrage in the surface still raises ``ValueError``.
    """
    if spot <= 0.0 or not math.isfinite(spot):
        raise ValueError("spot must be positive and finite")
    if t_min <= 0.0 or not 0.0 < floor < cap:
        raise ValueError("need t_min > 0 and 0 < floor < cap")
    x0 = math.log(spot)
    carry = rate - dividend

    def sigma(t: float, x: float) -> float:
        tt = max(t, t_min)
        k = x - x0 - carry * tt
        return min(max(dupire_local_vol(w, k, tt, dk=dk, dt=dt), floor), cap)

    return sigma
