"""Discrete Fourier transforms (standard library only).

Iterative radix-2 Cooley–Tukey for power-of-two lengths and Bluestein's chirp-z algorithm for
every other length, so any ``n`` costs O(n log n).  Convention as in ``numpy.fft``:
``X_k = sum_j x_j exp(-2 pi i j k / n)``; :func:`ifft` divides by ``n``.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence

__all__ = ["fft", "ifft"]


def _radix2(x: list[complex], inverse: bool) -> list[complex]:
    n = len(x)
    a = list(x)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    sign = 1.0 if inverse else -1.0
    size = 2
    while size <= n:
        half = size >> 1
        w_step = cmath.exp(sign * 2j * math.pi / size)
        twiddles = [1.0 + 0.0j] * half
        for k in range(1, half):
            twiddles[k] = (
                twiddles[k - 1] * w_step if k % 64 else cmath.exp(sign * 2j * math.pi * k / size)
            )
        for start in range(0, n, size):
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * twiddles[k]
                a[start + k] = u + v
                a[start + k + half] = u - v
        size <<= 1
    return a


def _bluestein(x: list[complex], inverse: bool) -> list[complex]:
    n = len(x)
    sign = 1.0 if inverse else -1.0
    # k^2 mod 2n keeps the chirp argument small and exact
    chirp = [cmath.exp(sign * 1j * math.pi * ((k * k) % (2 * n)) / n) for k in range(n)]
    m = 1
    while m < 2 * n - 1:
        m <<= 1
    a = [x[k] * chirp[k] for k in range(n)] + [0j] * (m - n)
    b = [0j] * m
    b[0] = chirp[0].conjugate()
    for k in range(1, n):
        b[k] = b[m - k] = chirp[k].conjugate()
    fa = _radix2(a, False)
    fb = _radix2(b, False)
    conv = _radix2([fa[i] * fb[i] for i in range(m)], True)
    return [conv[k] / m * chirp[k] for k in range(n)]


def _transform(x: Sequence[complex | float], inverse: bool) -> list[complex]:
    data = [complex(v) for v in x]
    n = len(data)
    if n == 0:
        raise ValueError("fft: empty input")
    if n & (n - 1) == 0:
        return _radix2(data, inverse)
    return _bluestein(data, inverse)


def fft(x: Sequence[complex | float]) -> list[complex]:
    """Forward DFT of ``x`` (any length)."""
    return _transform(x, False)


def ifft(x: Sequence[complex | float]) -> list[complex]:
    """Inverse DFT, normalised by ``1/n`` so that ``ifft(fft(x)) == x``."""
    n = len(x)
    return [v / n for v in _transform(x, True)]
