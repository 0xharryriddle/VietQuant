"""Causal pattern search: find the past windows of a series that look like a query.

Four distances compare equal-length windows (:func:`distance`):

* ``euclidean``: Euclidean distance between the z-normalised windows (shape match, invariant to
  level and scale);
* ``pearson``: ``1 - r`` with ``r`` the Pearson correlation (0 = identical shape, 2 = mirror);
* ``cosine``: ``1 - cos`` of the *raw* vectors (level matters);
* ``dtw``: dynamic time warping of the z-normalised windows with squared point cost, optionally
  restricted to a Sakoe-Chiba band; the distance is the square root of the cheapest path cost,
  so ``band=0`` equals ``euclidean``.

A constant window has no shape: its z-norm is all zeros and its Pearson distance is 1.

Causality: :func:`find_similar` only ever returns windows that end at or before ``as_of`` (and,
when the query is taken from the series itself, windows that end before the query begins).
:func:`analog_forecast` additionally requires the analog's *outcome* to be known at the decision
bar, so it can be used as a feature without leakage.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "METRICS",
    "Match",
    "analog_forecast",
    "distance",
    "dtw_distance",
    "find_similar",
    "znorm",
]

METRICS = ("euclidean", "pearson", "cosine", "dtw")


def znorm(values: Sequence[float]) -> list[float]:
    """Subtract the mean and divide by the population std; a constant input gives zeros."""
    n = len(values)
    if n == 0:
        return []
    mean = math.fsum(values) / n
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / n)
    if std == 0.0:
        return [0.0] * n
    return [(v - mean) / std for v in values]


def dtw_distance(a: Sequence[float], b: Sequence[float], band: int | None = None) -> float:
    """DTW distance ``sqrt(min path sum of (a_i - b_j)^2)`` with an optional Sakoe-Chiba ``band``.

    ``band`` is the maximum ``|i - j|`` of a cell on the path (``None`` = unconstrained, ``0`` =
    lock-step).  Sequences of different length need ``band >= |len(a) - len(b)|``.
    Returns ``inf`` when the band admits no path.
    """
    if not a or not b:
        raise ValueError("sequences must not be empty")
    if band is not None and (isinstance(band, bool) or not isinstance(band, int) or band < 0):
        raise ValueError(f"band must be a non-negative integer or None, got {band!r}")
    n, m = len(a), len(b)
    w = max(n, m) if band is None else band
    inf = math.inf
    previous = [inf] * (m + 1)
    previous[0] = 0.0
    for i in range(1, n + 1):
        current = [inf] * (m + 1)
        lo, hi = max(1, i - w), min(m, i + w)
        for j in range(lo, hi + 1):
            cost = (a[i - 1] - b[j - 1]) ** 2
            best = min(previous[j], previous[j - 1], current[j - 1])
            if best < inf:
                current[j] = cost + best
        previous = current
    return math.sqrt(previous[m]) if previous[m] < inf else inf


def distance(
    a: Sequence[float], b: Sequence[float], metric: str = "euclidean", band: int | None = None
) -> float:
    """Distance between two windows under ``metric`` (see the module docstring)."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {', '.join(METRICS)}")
    if metric != "dtw" and len(a) != len(b):
        raise ValueError("windows must have equal length (only dtw accepts different lengths)")
    if not a or not b:
        raise ValueError("windows must not be empty")
    if metric == "cosine":
        na, nb = math.sqrt(math.fsum(x * x for x in a)), math.sqrt(math.fsum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 1.0
        return 1.0 - math.fsum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)
    za, zb = znorm(a), znorm(b)
    if metric == "euclidean":
        return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(za, zb, strict=True)))
    if metric == "pearson":
        if not any(za) or not any(zb):
            return 1.0
        r = math.fsum(x * y for x, y in zip(za, zb, strict=True)) / len(a)
        return 1.0 - max(-1.0, min(1.0, r))
    return dtw_distance(za, zb, band)


@dataclass(frozen=True, slots=True)
class Match:
    """A window ``series[start : end + 1]`` and its distance to the query."""

    start: int
    end: int
    distance: float


def _check_series(series: Sequence[float]) -> None:
    for v in series:
        if v is None or not math.isfinite(v):
            raise ValueError("series must contain only finite numbers")


def _pick(scored: list[Match], k: int, spacing: int) -> list[Match]:
    scored.sort(key=lambda m: (m.distance, m.start))
    chosen: list[Match] = []
    for m in scored:
        if all(abs(m.start - c.start) >= spacing for c in chosen):
            chosen.append(m)
            if len(chosen) == k:
                break
    return chosen


def find_similar(
    series: Sequence[float],
    query: Sequence[float] | None = None,
    *,
    window: int | None = None,
    k: int = 5,
    metric: str = "euclidean",
    band: int | None = None,
    as_of: int | None = None,
    step: int = 1,
    non_overlapping: bool = True,
) -> list[Match]:
    """Top-``k`` windows of ``series`` most similar to the query, nearest first.

    ``query`` given: compare it with every window of its length ending at or before ``as_of``
    (default: the last index).  ``query`` omitted: the query is the ``window`` bars ending at
    ``as_of`` and candidates must end before the query starts, so a bar is never compared with
    itself or with the present.  ``step`` strides the candidate starts; ``non_overlapping``
    keeps selected windows at least a window apart (otherwise near-duplicates shifted by one bar
    crowd out the list).  Fewer than ``k`` matches may be returned.
    """
    _check_series(series)
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")
    n = len(series)
    last = n - 1 if as_of is None else as_of
    if not 0 <= last < n:
        raise ValueError("as_of must be a valid index of the series")
    if query is None:
        if window is None or isinstance(window, bool) or window < 2:
            raise ValueError("give a query or a window >= 2")
        if last - window + 1 < 0:
            raise ValueError("series is shorter than the window")
        query = series[last - window + 1 : last + 1]
        newest_end = last - window
    else:
        _check_series(query)
        window = len(query)
        if window < 2:
            raise ValueError("query must have at least two values")
        newest_end = last
    scored: list[Match] = []
    for start in range(0, newest_end - window + 2, step):
        end = start + window - 1
        d = distance(query, series[start : end + 1], metric, band)
        scored.append(Match(start, end, d))
    return _pick(scored, k, window if non_overlapping else 1)


def analog_forecast(
    prices: Sequence[float],
    window: int = 20,
    horizon: int = 5,
    k: int = 5,
    metric: str = "euclidean",
    band: int | None = None,
    step: int = 1,
) -> list[float | None]:
    """Mean forward return of the ``k`` most similar past windows, as a leakage-free feature.

    At bar ``t`` the query is ``prices[t - window + 1 : t + 1]``; candidates are windows ending
    at ``e`` with ``e + horizon <= t`` (their outcome ``prices[e + horizon] / prices[e] - 1``
    is already known at ``t``) and ``e <= t - window`` (no overlap with the query).  ``None`` until
    ``k`` candidates exist.  Cost is quadratic in the series length: use ``step`` on long series.
    """
    _check_series(prices)
    if any(p <= 0.0 for p in prices):
        raise ValueError("prices must be positive")
    for name, value in (("window", window), ("horizon", horizon), ("k", k), ("step", step)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if window < 2:
        raise ValueError("window must be at least 2")
    n = len(prices)
    out: list[float | None] = [None] * n
    for t in range(window - 1, n):
        newest_end = min(t - window, t - horizon)
        query = prices[t - window + 1 : t + 1]
        scored = [
            Match(s, s + window - 1, distance(query, prices[s : s + window], metric, band))
            for s in range(0, newest_end - window + 2, step)
        ]
        top = _pick(scored, k, window)
        if len(top) == k:
            out[t] = math.fsum(prices[m.end + horizon] / prices[m.end] - 1.0 for m in top) / k
    return out
