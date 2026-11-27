"""Shared inputs of the stop/bracket benchmarks (``bench_stops_*.py``): data and signals.

Imports only the standard library and NumPy, so both the repository environment and the external
environment can use it.  Signals are computed once here, outside every timed region, and handed to
every framework, so all of them trade exactly the same entries and exits.
"""

from __future__ import annotations

import numpy as np
from bench_vietquant import read_csv

FAST, SLOW = 10, 50
SIZE = 100  # fixed shares per entry (no equity-based sizing: every framework sizes identically)
CASH = 1_000_000_000.0  # cash never binds
DATASET = "sweep_5000"
BARS = 5_000
SL, TP, TSL = 0.03, 0.05, 0.04
SL_GRID = (0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.08)
TP_GRID = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)  # 10 x 10 = 100 sets


GRID_LARGE = (
    tuple(float(x) for x in np.round(np.linspace(0.01, 0.10, 25), 4)),
    tuple(float(x) for x in np.round(np.linspace(0.02, 0.20, 40), 4)),
)  # 25 x 40 = 1,000 sets
GRID_HEAVY = (
    tuple(float(x) for x in np.round(np.linspace(0.01, 0.08, 6), 4)),
    tuple(float(x) for x in np.round(np.linspace(0.02, 0.20, 8), 4)),
)  # 6 x 8 = 48 sets
#: sweep scenarios: (name, dataset stem, (sl grid, tp grid))
SWEEPS = (
    ("sweep_100x1x5000", DATASET, (SL_GRID, TP_GRID)),
    ("sweep_1000x1x5000", DATASET, GRID_LARGE),
    ("sweep_48x50x2520", "multi_50x2520", GRID_HEAVY),
)


def load(stem: str = DATASET) -> dict[str, np.ndarray]:
    """``{"open"|"high"|"low"|"close": (T, N) float array}``; symbols are the columns."""
    per_symbol = list(read_csv(stem).values())
    return {
        k: np.column_stack([np.asarray(cols[k], dtype=float) for cols in per_symbol])
        for k in ("open", "high", "low", "close")
    }


def levels(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Absolute ``(stop, target)`` price levels from each bar's close, on the 0.01 price grid.

    The event frameworks cannot express "3% below the *fill* price" for a bracket created before
    the fill, so all of them use these decision-close levels (same numbers, same order of
    magnitude as the percent stops of the vectorised comparison)."""
    return np.round(close * (1 - SL), 2), np.round(close * (1 + TP), 2)


def signals(close: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decision-bar ``entries, exits`` as ``(T, N)`` boolean arrays (columns are independent)."""
    pairs = [sma_cross(close[:, j]) for j in range(close.shape[1])]
    return np.column_stack([p[0] for p in pairs]), np.column_stack([p[1] for p in pairs])


def sma_cross(
    close: np.ndarray, fast_window: int = FAST, slow_window: int = SLOW
) -> tuple[np.ndarray, np.ndarray]:
    """Decision-bar entries/exits of SMA(fast) > SMA(slow) turning on/off (decided at the close)."""
    csum = np.concatenate([[0.0], np.cumsum(close)])
    n = len(close)
    fast = np.full(n, np.nan)
    slow = np.full(n, np.nan)
    fast[fast_window - 1 :] = (csum[fast_window:] - csum[:-fast_window]) / fast_window
    slow[slow_window - 1 :] = (csum[slow_window:] - csum[:-slow_window]) / slow_window
    state = np.zeros(n, dtype=bool)
    ok = ~np.isnan(slow)
    state[ok] = fast[ok] > slow[ok]
    prev = np.concatenate([[False], state[:-1]])
    return state & ~prev, ~state & prev


def shift(signal: np.ndarray) -> np.ndarray:
    """Move decision-bar signals to the bar whose open fills them (vectorbt convention)."""
    return np.concatenate([np.zeros((1, *signal.shape[1:]), dtype=bool), signal[:-1]])
