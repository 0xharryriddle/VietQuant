"""Causal rolling / expanding percentile ranks.

``rank[i]`` uses only ``x[0..i]`` — the building block for look-ahead-free regime thresholds
(compare with a *full-sample* quantile, which uses the future and is therefore forbidden for
decisions).  ``None`` entries in ``x`` (indicator warm-up) are skipped and yield ``None``; a NaN
raises ``ValueError`` (it has no rank and would corrupt every rank after it), so mark missing
values with ``None``.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections.abc import Sequence

from vietquant.stats._validate import int_at_least


def _no_nan(v: float) -> None:
    if v != v:
        raise ValueError("x contains NaN; mark missing values with None")


def rolling_percentile_rank(
    x: Sequence[float | None], window: int, *, min_periods: int | None = None
) -> list[float | None]:
    """Fraction of the trailing ``window`` bars whose value is ``<=`` the current one.

    The current bar is included, so the result lies in ``(0, 1]``.  ``None`` values do not
    count towards ``min_periods`` (default ``window``: emit only once the window is full of
    defined values).  Causal.
    """
    int_at_least(window, "window")
    need = window if min_periods is None else int_at_least(min_periods, "min_periods")
    if need > window:
        raise ValueError("min_periods must be <= window")
    out: list[float | None] = []
    ordered: list[float] = []
    for i, v in enumerate(x):
        if v is not None:
            _no_nan(v)
            insort(ordered, v)
        if i >= window:
            old = x[i - window]
            if old is not None:
                del ordered[bisect_left(ordered, old)]
        if v is None or len(ordered) < need:
            out.append(None)
        else:
            out.append(bisect_right(ordered, v) / len(ordered))
    return out


def expanding_percentile_rank(x: Sequence[float | None], *, min_periods: int) -> list[float | None]:
    """Fraction of all values seen so far (current included) that are ``<=`` the current."""
    int_at_least(min_periods, "min_periods")
    out: list[float | None] = []
    ordered: list[float] = []
    for v in x:
        if v is None:
            out.append(None)
            continue
        _no_nan(v)
        insort(ordered, v)
        out.append(bisect_right(ordered, v) / len(ordered) if len(ordered) >= min_periods else None)
    return out
