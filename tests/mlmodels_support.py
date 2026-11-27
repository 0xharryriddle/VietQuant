"""Shared fixtures for the tests/test_mlmodels_*.py files (not a test module)."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

from vietquant.tables import Table

START = datetime(2020, 1, 1, tzinfo=UTC)
H = 5


def make_panel(
    n: int = 160, symbols: int = 4, seed: int = 1, extra: int = 0, noise: float = 0.01
) -> Table:
    """x1 drives fwd_ret_5 (plus noise); x2 and ``extra`` more columns x3.. are noise."""
    rng = random.Random(seed)
    names = ["x1", "x2", *[f"x{k + 3}" for k in range(extra)]]
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], f"fwd_ret_{H}": []}
    cols.update({name: [] for name in names})
    for s in range(symbols):
        for i in range(n):
            xs = [rng.gauss(0, 1) for _ in names]
            cols["symbol"].append(f"S{s}")
            cols["ts"].append(START + timedelta(days=i))
            for name, x in zip(names, xs, strict=True):
                cols[name].append(x)
            cols[f"fwd_ret_{H}"].append(0.02 * xs[0] + rng.gauss(0, noise))
    return Table(cols)


def rows_of(table: Table, *columns: str) -> list[tuple[object, ...]]:
    return list(zip(*(table[c] for c in columns), strict=True))
