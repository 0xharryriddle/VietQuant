"""Special functions missing from :mod:`math` (standard library only).

The normal CDF uses :func:`math.erfc`; its inverse is Acklam's rational approximation polished
by one Halley step (``vietquant.stats.distributions`` re-exports both).  Dawson's
integral uses its Maclaurin series near zero and Rybicki's exponentially convergent sum
elsewhere (Rybicki 1989; Press et al., *Numerical Recipes*, 3rd ed., §6.9), with a step
small enough that the discretisation error is below double precision.
"""

from __future__ import annotations

import math


def normal_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def normal_sf(x: float) -> float:
    """Standard normal survival function ``1 - cdf``."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def normal_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation + one Halley step)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be strictly between 0 and 1, got {p!r}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    low = 0.02425
    if p < low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p > 1.0 - low:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    else:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    e = normal_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


__all__ = ["dawson", "erfi", "normal_cdf", "normal_pdf", "normal_ppf", "normal_sf"]


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
# Rybicki's sum: error ~ exp(-(pi / (2 h))^2); h = 0.1 puts it far below double precision.
_H = 0.1
_SPAN = 7.0  # exp(-49) ~ 5e-22: terms farther than this from x are negligible


def normal_pdf(x: float) -> float:
    """Standard normal density."""
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def dawson(x: float) -> float:
    """Dawson's integral ``F(x) = exp(-x^2) * integral_0^x exp(t^2) dt``.

    Odd, maximal at ``x ~ 0.9241`` (``F ~ 0.5410``) and ``F(x) ~ 1 / (2x)`` for large ``x``.
    """
    if not math.isfinite(x):
        if math.isnan(x):
            raise ValueError("dawson: x is NaN")
        return 0.0
    sign = -1.0 if x < 0.0 else 1.0
    ax = abs(x)
    if ax < 0.2:
        # F(x) = sum_n (-1)^n 2^n x^(2n+1) / (1 * 3 * ... * (2n+1))
        term = ax
        total = ax
        x2 = ax * ax
        n = 0
        while abs(term) > 1e-18 * total:
            n += 1
            term *= -2.0 * x2 / (2 * n + 1)
            total += term
        return sign * total
    # Rybicki: F(x) = lim_{h->0} pi^{-1/2} sum_{n odd} exp(-(x - n h)^2) / n
    lo = math.floor((ax - _SPAN) / _H)
    hi = math.ceil((ax + _SPAN) / _H)
    total = 0.0
    for n in range(lo, hi + 1):
        if n % 2 == 0:
            continue
        d = ax - n * _H
        total += math.exp(-d * d) / n
    return sign * _INV_SQRT_PI * total


def erfi(x: float) -> float:
    """Imaginary error function ``erfi(x) = -i erf(ix) = 2/sqrt(pi) * exp(x^2) * F(x)``.

    Overflows to ``inf`` for ``|x| > ~26.6``.
    """
    if abs(x) > 26.6:
        return math.copysign(math.inf, x)
    return 2.0 * _INV_SQRT_PI * math.exp(x * x) * dawson(x)
