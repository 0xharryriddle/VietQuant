"""Scalar root finding (standard library only).

:func:`brentq` is Brent's bracketing method (Brent 1973, *Algorithms for Minimization without
Derivatives*, ch. 4), the same algorithm as ``scipy.optimize.brentq``.  :func:`newton` is a
safeguarded Newton step that falls back to bisection whenever a step leaves the bracket.
"""

from __future__ import annotations

import math
from collections.abc import Callable

__all__ = ["RootError", "bracket_root", "brentq", "newton"]

_EPS = 2.220446049250313e-16


class RootError(ValueError):
    """No sign change, or no convergence within the iteration budget."""


def brentq(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    xtol: float = 2e-12,
    rtol: float = 4 * _EPS,
    maxiter: int = 200,
) -> float:
    """Root of ``f`` in ``[a, b]``; ``f(a)`` and ``f(b)`` must have opposite signs (or be 0)."""
    fa, fb = f(a), f(b)
    if math.isnan(fa) or math.isnan(fb):
        raise RootError("brentq: f is NaN at a bracket end")
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if (fa > 0.0) == (fb > 0.0):
        raise RootError(f"brentq: f({a!r}) and f({b!r}) have the same sign")
    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if (fb > 0.0) == (fc > 0.0):
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * rtol * abs(b) + 0.5 * xtol
        m = 0.5 * (c - b)
        if abs(m) <= tol or fb == 0.0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            else:
                p = -p
            if 2.0 * p < min(3.0 * m * q - abs(tol * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = e = m
        else:
            d = e = m
        a, fa = b, fb
        b += d if abs(d) > tol else math.copysign(tol, m)
        fb = f(b)
        if math.isnan(fb):
            raise RootError("brentq: f returned NaN")
    raise RootError(f"brentq: no convergence in {maxiter} iterations")


def bracket_root(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    factor: float = 1.6,
    maxiter: int = 60,
    lower: float = -math.inf,
    upper: float = math.inf,
) -> tuple[float, float]:
    """Expand ``[a, b]`` geometrically (clipped to ``[lower, upper]``) until ``f`` changes sign."""
    if not a < b:
        raise ValueError("bracket_root: need a < b")
    fa, fb = f(a), f(b)
    for _ in range(maxiter):
        if (fa > 0.0) != (fb > 0.0) or fa == 0.0 or fb == 0.0:
            return a, b
        if abs(fa) < abs(fb):
            a = max(lower, a + factor * (a - b))
            fa = f(a)
        else:
            b = min(upper, b + factor * (b - a))
            fb = f(b)
    raise RootError("bracket_root: no sign change found")


def newton(
    f: Callable[[float], float],
    fprime: Callable[[float], float],
    x0: float,
    *,
    bracket: tuple[float, float] | None = None,
    tol: float = 1e-12,
    maxiter: int = 100,
) -> float:
    """Newton's method; with ``bracket`` every step is safeguarded by bisection."""
    x = x0
    lo, hi = bracket if bracket is not None else (-math.inf, math.inf)
    if bracket is not None:
        flo = f(lo)
        if (flo > 0.0) == (f(hi) > 0.0) and flo != 0.0:
            raise RootError("newton: bracket has no sign change")
        lo_positive = flo > 0.0
        if not lo < x < hi:
            x = 0.5 * (lo + hi)
    for _ in range(maxiter):
        fx = f(x)
        if fx == 0.0:
            return x
        if bracket is not None:
            if (fx > 0.0) == lo_positive:
                lo = x
            else:
                hi = x
        dfx = fprime(x)
        step = fx / dfx if dfx != 0.0 and math.isfinite(dfx) else math.nan
        nxt = x - step
        if bracket is not None and not (lo < nxt < hi and math.isfinite(nxt)):
            nxt = 0.5 * (lo + hi)
        elif not math.isfinite(nxt):
            raise RootError("newton: derivative vanished without a bracket")
        if abs(nxt - x) <= tol * (1.0 + abs(x)):
            return nxt
        x = nxt
    raise RootError(f"newton: no convergence in {maxiter} iterations")
