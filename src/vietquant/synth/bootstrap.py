"""Block bootstrap resampling of return series (preserves short-range dependence).

References: Künsch (1989) moving blocks; Politis & Romano (1992) circular blocks;
Politis & Romano (1994) stationary bootstrap.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def _check(returns: Sequence[float], block: int, n_steps: int, n_paths: int) -> None:
    if len(returns) < 2:
        raise ValueError("returns needs at least 2 observations")
    if not isinstance(block, int) or isinstance(block, bool) or block < 1:
        raise ValueError("block must be an integer >= 1")
    if block > len(returns):
        raise ValueError("block must not exceed len(returns)")
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be >= 1")
    if any(not math.isfinite(x) for x in returns):
        raise ValueError("returns must be finite")


def block_bootstrap(
    returns: Sequence[float],
    block: int,
    n_steps: int,
    n_paths: int,
    rng: random.Random,
    circular: bool = True,
) -> list[list[float]]:
    """Fixed-length block bootstrap: ``n_paths`` resampled series of ``n_steps`` returns.

    ``circular=True`` (Politis–Romano 1992) draws block starts uniformly on the cycle so
    every observation is equally likely in every position (the resample mean is
    unbiased); ``circular=False`` is Künsch's moving-block bootstrap (starts restricted
    to ``0 .. n - block``).  Blocks are concatenated and trimmed to ``n_steps``.
    """
    _check(returns, block, n_steps, n_paths)
    n = len(returns)
    starts = n if circular else n - block + 1
    out: list[list[float]] = []
    for _ in range(n_paths):
        path: list[float] = []
        while len(path) < n_steps:
            s = rng.randrange(starts)
            path.extend(returns[(s + j) % n] for j in range(block))
        out.append(path[:n_steps])
    return out


def stationary_bootstrap(
    returns: Sequence[float], mean_block: float, n_steps: int, n_paths: int, rng: random.Random
) -> list[list[float]]:
    """Stationary bootstrap (Politis & Romano 1994): geometric block lengths, mean ``mean_block``.

    At each step, with probability ``1/mean_block`` a new uniformly random start is drawn,
    otherwise the next observation (cyclically) is taken; the resample is stationary.
    """
    if not mean_block >= 1.0 or not math.isfinite(mean_block):
        raise ValueError("mean_block must be >= 1")
    _check(returns, 1, n_steps, n_paths)
    n, p = len(returns), 1.0 / mean_block
    out: list[list[float]] = []
    for _ in range(n_paths):
        i = rng.randrange(n)
        path = [returns[i]]
        for _ in range(n_steps - 1):
            i = rng.randrange(n) if rng.random() < p else (i + 1) % n
            path.append(returns[i])
        out.append(path)
    return out
