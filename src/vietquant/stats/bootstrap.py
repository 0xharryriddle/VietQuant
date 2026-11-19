"""Bootstrap confidence intervals / p-values and multiple-testing control.

All resampling is driven by ``random.Random(seed)``: identical inputs and seed give identical
output.  ``block`` switches from the iid bootstrap to the moving-block bootstrap, which
preserves serial dependence (use it for time-ordered returns).
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence

from vietquant.stats._validate import finite_series, int_at_least, open_unit

Statistic = str | Callable[[Sequence[float]], float]

_NAMED: dict[str, Callable[[Sequence[float]], float]] = {
    "mean": lambda v: sum(v) / len(v),
    "median": lambda v: statistics.median(v),
    "std": lambda v: statistics.stdev(v) if len(v) > 1 else 0.0,
}


def _resolve(statistic: Statistic) -> Callable[[Sequence[float]], float]:
    if callable(statistic):
        return statistic
    if statistic not in _NAMED:
        raise ValueError(f"statistic must be one of {sorted(_NAMED)} or a callable")
    return _NAMED[statistic]


def _resamples(values: list[float], n_boot: int, seed: int, block: int | None):  # noqa: ANN202
    n = len(values)
    rng = random.Random(seed)
    if block is None:
        for _ in range(n_boot):
            yield rng.choices(values, k=n)
        return
    if block > n:
        raise ValueError(f"block must be <= number of observations ({n})")
    starts = n - block + 1
    pieces = -(-n // block)
    for _ in range(n_boot):
        sample: list[float] = []
        for _ in range(pieces):
            s = rng.randrange(starts)
            sample.extend(values[s : s + block])
        yield sample[:n]


def _boot_stats(
    values: Sequence[float], statistic: Statistic, n_boot: int, seed: int, block: int | None
) -> tuple[float, list[float]]:
    int_at_least(n_boot, "n_boot", 10)
    if block is not None:
        int_at_least(block, "block")
    data = finite_series(values, "values", minimum=2)
    fn = _resolve(statistic)
    observed = float(fn(data))
    return observed, [float(fn(s)) for s in _resamples(data, n_boot, seed, block)]


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def bootstrap_ci(
    values: Sequence[float],
    statistic: Statistic = "mean",
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    block: int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap ``(1 - alpha)`` confidence interval of ``statistic``.

    ``statistic`` is ``"mean"``, ``"median"``, ``"std"`` or a callable on a sample.
    """
    open_unit(alpha, "alpha")
    _, stats = _boot_stats(values, statistic, n_boot, seed, block)
    stats.sort()
    return _quantile(stats, alpha / 2.0), _quantile(stats, 1.0 - alpha / 2.0)


def bootstrap_pvalue(
    values: Sequence[float],
    *,
    null: float = 0.0,
    statistic: Statistic = "mean",
    n_boot: int = 2000,
    seed: int = 0,
    block: int | None = None,
) -> float:
    """Two-sided bootstrap p-value for ``statistic(values) == null``.

    Test-inversion form, consistent with :func:`bootstrap_ci`: twice the smaller tail of the
    bootstrap distribution beyond ``null``, with the ``(count + 1) / (n_boot + 1)`` correction
    so the p-value is never exactly 0.
    """
    _, stats = _boot_stats(values, statistic, n_boot, seed, block)
    below = sum(1 for s in stats if s <= null)
    above = sum(1 for s in stats if s >= null)
    tail = (min(below, above) + 1) / (n_boot + 1)
    return min(1.0, 2.0 * tail)


def benjamini_hochberg(pvalues: Sequence[float], q: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg step-up: ``True`` where the hypothesis is rejected at FDR ``q``."""
    open_unit(q, "q")
    ps = [float(p) for p in pvalues]
    if any(not 0.0 <= p <= 1.0 for p in ps):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(ps)
    order = sorted(range(m), key=ps.__getitem__)
    cutoff = -1
    for rank, i in enumerate(order, start=1):
        if ps[i] <= q * rank / m:
            cutoff = rank
    rejected = [False] * m
    for rank, i in enumerate(order, start=1):
        if rank <= cutoff:
            rejected[i] = True
    return rejected
