"""Numerical integration (standard library only).

:func:`gauss_legendre` computes nodes and weights by Newton iteration on the Legendre
recurrence (Golub–Welsch accuracy for ``n`` up to a few hundred).  :func:`quad` is adaptive
Gauss–Kronrod 7–15 (Piessens et al., *QUADPACK*, 1983) on a finite interval; infinite limits
are mapped to ``(-1, 1)`` with ``x = t / (1 - t^2)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

__all__ = ["QuadratureError", "gauss_legendre", "quad"]


class QuadratureError(ValueError):
    """The requested accuracy was not reached within the subdivision budget."""


@lru_cache(maxsize=64)
def _legendre(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    nodes = [0.0] * n
    weights = [0.0] * n
    for i in range((n + 1) // 2):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1.0) if n > 1 else 1.0
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1.0) if n > 1 else 1.0
        w = 2.0 / ((1.0 - x * x) * dp * dp)
        nodes[i], nodes[n - 1 - i] = x, -x
        weights[i] = weights[n - 1 - i] = w
    if n % 2 == 1:
        nodes[n // 2] = 0.0
    return tuple(sorted(nodes)), tuple(w for _, w in sorted(zip(nodes, weights, strict=True)))


def gauss_legendre(n: int, a: float = -1.0, b: float = 1.0) -> tuple[list[float], list[float]]:
    """``n``-point Gauss–Legendre nodes and weights on ``[a, b]`` (exact for degree ``2n-1``)."""
    if n < 1:
        raise ValueError("gauss_legendre: n must be >= 1")
    x, w = _legendre(n)
    half, mid = 0.5 * (b - a), 0.5 * (a + b)
    return [mid + half * xi for xi in x], [half * wi for wi in w]


# Gauss–Kronrod 7–15 (QUADPACK qk15): Kronrod nodes on [0, 1); index 1, 3, 5 are Gauss nodes.
_XGK = (
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144845693013,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
    0.000000000000000000000000000000000,
)
_WGK = (
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
)
_WG = (
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
)


def _gk15(f: Callable[[float], float], a: float, b: float) -> tuple[float, float]:
    mid, half = 0.5 * (a + b), 0.5 * (b - a)
    fc = f(mid)
    kronrod = fc * _WGK[7]
    gauss = fc * _WG[3]
    for j in range(7):
        dx = half * _XGK[j]
        s = f(mid - dx) + f(mid + dx)
        kronrod += _WGK[j] * s
        if j % 2 == 1:
            gauss += _WG[j // 2] * s
    if not (math.isfinite(kronrod) and math.isfinite(gauss)):
        raise QuadratureError(f"quad: the integrand is not finite on [{a!r}, {b!r}]")
    return kronrod * half, abs((kronrod - gauss) * half)


def quad(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    abs_tol: float = 1e-12,
    rel_tol: float = 1e-10,
    max_intervals: int = 2000,
) -> float:
    """Adaptive Gauss–Kronrod integral of ``f`` over ``[a, b]`` (limits may be infinite).

    Raises :class:`QuadratureError` when the tolerance is not met within ``max_intervals``
    intervals, or when ``f`` returns ``nan`` or an infinity at a node (on an infinite range the
    interval is reported in the mapped variable).
    """
    if a == b:
        return 0.0
    if a > b:
        return -quad(f, b, a, abs_tol=abs_tol, rel_tol=rel_tol, max_intervals=max_intervals)
    g: Callable[[float], float]
    if math.isinf(a) or math.isinf(b):
        if math.isinf(a) and math.isinf(b):
            lo, hi = -1.0, 1.0

            def both(t: float) -> float:
                d = 1.0 - t * t
                return f(t / d) * (1.0 + t * t) / (d * d)

            g = both
        elif math.isinf(b):
            lo, hi = 0.0, 1.0

            def upper(t: float) -> float:
                d = 1.0 - t
                return f(a + t / d) / (d * d)

            g = upper
        else:
            lo, hi = 0.0, 1.0

            def lower(t: float) -> float:
                d = 1.0 - t
                return f(b - t / d) / (d * d)

            g = lower
    else:
        lo, hi, g = a, b, f
    value, err = _gk15(g, lo, hi)
    intervals = [(err, lo, hi, value)]
    total, total_err = value, err
    while total_err > max(abs_tol, rel_tol * abs(total)):
        if len(intervals) >= max_intervals:
            raise QuadratureError(f"quad: error {total_err:.3g} after {max_intervals} intervals")
        k = max(range(len(intervals)), key=lambda i: intervals[i][0])
        e0, x0, x1, v0 = intervals.pop(k)
        xm = 0.5 * (x0 + x1)
        v1, e1 = _gk15(g, x0, xm)
        v2, e2 = _gk15(g, xm, x1)
        intervals += [(e1, x0, xm, v1), (e2, xm, x1, v2)]
        total += v1 + v2 - v0
        total_err += e1 + e2 - e0
    return math.fsum(iv[3] for iv in intervals)
