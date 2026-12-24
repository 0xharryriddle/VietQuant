"""Shared argument validation for the stats toolkit (internal)."""

from __future__ import annotations

import math
from collections.abc import Sequence


def int_at_least(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def finite_series(values: Sequence[float], name: str, *, minimum: int = 1) -> list[float]:
    """Return ``values`` as a list of floats, rejecting ``None``/NaN/inf and short input."""
    out: list[float] = []
    for v in values:
        if v is None or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{name} must contain only finite numbers")
        out.append(float(v))
    if len(out) < minimum:
        raise ValueError(f"{name} needs at least {minimum} observations, got {len(out)}")
    return out


# values whose range is at most this fraction of their largest magnitude are constant up to
# rounding.  Computing a constant leaves noise relative to its operands, not to the result:
# daily returns of a 5% deposit index (about 2e-4) spread over 4.4e-16, 2.2e-12 of their size;
# real data never agrees to nine significant digits across a column.
FLAT_TOLERANCE = 1e-9


def is_flat(values: Sequence[float]) -> bool:
    """True when ``values`` are constant up to rounding: ``max - min <= FLAT_TOLERANCE * max|x|``.

    The test is relative, so a column in very small units still varies and an all-zero column is
    flat; standardising a flat column would blow its rounding noise up to unit variance.
    """
    lo, hi = min(values), max(values)
    return hi - lo <= FLAT_TOLERANCE * max(abs(lo), abs(hi))


def same_length(**series: Sequence[object]) -> int:
    lengths = {k: len(v) for k, v in series.items()}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in lengths.items())
        raise ValueError(f"series must have equal length ({detail})")
    return next(iter(lengths.values()))


def open_unit(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {value!r}")
    return float(value)


def table_from_tuples(rows: Sequence[Sequence[object]], columns: Sequence[str], name: str):
    """Build a :class:`~vietquant.tables.Table` from positional row tuples."""
    from vietquant.tables import Table

    return Table({c: [row[i] for row in rows] for i, c in enumerate(columns)}, name=name)
