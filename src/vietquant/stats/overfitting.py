"""Combinatorially Symmetric Cross-Validation and the Probability of Backtest Overfitting.

Bailey, Borwein, López de Prado & Zhu, "The probability of backtest overfitting", *Journal of
Computational Finance* 20(4), 2017.  Pure stdlib; callers supply the return series of N
configurations over the same T periods.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["CSCVResult", "cscv"]


def _int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


@dataclass(slots=True)
class CSCVResult:
    """Output of :func:`cscv`.

    ``logits`` are the ``lambda`` of each combination; ``is_best`` and ``oos_of_best`` the
    in-sample performance of the selected configuration and its out-of-sample performance;
    ``selected`` how often each configuration (index) was chosen; ``degradation`` the
    regression ``oos = intercept + slope * is`` with ``r_squared`` and ``prob_oos_loss``.
    """

    pbo: float
    logits: list[float]
    is_best: list[float]
    oos_of_best: list[float]
    selected: list[int]
    n_configs: int
    n_splits: int
    n_combinations: int
    degradation: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pbo": self.pbo,
            "n_configs": self.n_configs,
            "n_splits": self.n_splits,
            "n_combinations": self.n_combinations,
            "degradation": self.degradation,
            "mean_logit": statistics.fmean(self.logits),
            "selected": self.selected,
        }


def _block_stats(column: Sequence[float]) -> tuple[float, float, int]:
    return math.fsum(column), math.fsum(x * x for x in column), len(column)


def _metric_from_sums(kind: str, total: float, total_sq: float, n: int) -> float:
    mean = total / n
    if kind == "mean":
        return mean
    var = (total_sq - n * mean * mean) / (n - 1)
    return mean / math.sqrt(var) if var > 1e-24 else 0.0


def _regress(x: Sequence[float], y: Sequence[float]) -> dict[str, float | None]:
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = math.fsum((a - mx) ** 2 for a in x)
    syy = math.fsum((b - my) ** 2 for b in y)
    prob_loss = sum(v < 0 for v in y) / len(y)
    if sxx <= 1e-24:
        return {"slope": None, "intercept": None, "r_squared": None, "prob_oos_loss": prob_loss}
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    slope = sxy / sxx
    r2 = sxy * sxy / (sxx * syy) if syy > 1e-24 else None
    return {
        "slope": slope,
        "intercept": my - slope * mx,
        "r_squared": r2,
        "prob_oos_loss": prob_loss,
    }


def cscv(
    returns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    *,
    n_splits: int = 16,
    metric: str | Callable[[Sequence[float]], float] = "sharpe",
    max_combinations: int | None = 20_000,
    seed: int = 0,
) -> CSCVResult:
    """Combinatorially Symmetric Cross-Validation and PBO (Bailey et al. 2017, section 2).

    ``returns`` holds one return series per configuration, all of equal length ``T``.  Time is
    cut into ``n_splits`` (even) consecutive blocks of ``T // n_splits`` rows (a remainder is
    dropped from the start).  Every way of choosing half the blocks as in-sample is a
    combination; if there are more than ``max_combinations`` a seeded random subset is used
    (``None`` forces all).  ``metric`` is ``"sharpe"`` (non-annualised mean / sample std),
    ``"mean"`` or a callable on a list of returns.  Needs at least 2 configurations.
    """
    series = list(returns.values()) if isinstance(returns, Mapping) else list(returns)
    n_configs = len(series)
    if n_configs < 2:
        raise ValueError("need at least 2 configurations")
    _int("n_splits", n_splits, 2)
    if n_splits % 2:
        raise ValueError("n_splits must be even")
    length = len(series[0])
    if any(len(s) != length for s in series):
        raise ValueError("all return series must have the same length")
    if any(not math.isfinite(x) for s in series for x in s):
        raise ValueError("returns must be finite")
    block = length // n_splits
    if block < 2:
        raise ValueError(f"{length} observations are too few for n_splits={n_splits}")
    if not callable(metric) and metric not in ("sharpe", "mean"):
        raise ValueError("metric must be 'sharpe', 'mean' or a callable")
    offset = length - block * n_splits
    slices = [slice(offset + j * block, offset + (j + 1) * block) for j in range(n_splits)]
    sums = [[_block_stats(s[sl]) for sl in slices] for s in series]

    def performance(blocks: Sequence[int]) -> list[float]:
        if callable(metric):
            return [float(metric([x for j in blocks for x in s[slices[j]]])) for s in series]
        out = []
        for n in range(n_configs):
            total = math.fsum(sums[n][j][0] for j in blocks)
            total_sq = math.fsum(sums[n][j][1] for j in blocks)
            out.append(_metric_from_sums(metric, total, total_sq, block * len(blocks)))
        return out

    half = n_splits // 2
    count = math.comb(n_splits, half)
    if max_combinations is not None and count > _int("max_combinations", max_combinations, 1):
        rng = random.Random(seed)
        chosen = {tuple(sorted(rng.sample(range(n_splits), half))) for _ in range(max_combinations)}
        combos: list[tuple[int, ...]] = sorted(chosen)
    else:
        combos = list(itertools.combinations(range(n_splits), half))

    logits: list[float] = []
    is_best: list[float] = []
    oos_best: list[float] = []
    selected = [0] * n_configs
    for combo in combos:
        inside = set(combo)
        outside = [j for j in range(n_splits) if j not in inside]
        perf_is = performance(combo)
        perf_oos = performance(outside)
        star = max(range(n_configs), key=lambda n: (perf_is[n], -n))
        target = perf_oos[star]
        below = sum(v < target for v in perf_oos)
        ties = sum(v == target for v in perf_oos) - 1
        rank = 1.0 + below + 0.5 * ties
        omega = rank / (n_configs + 1)
        logits.append(math.log(omega / (1.0 - omega)))
        is_best.append(perf_is[star])
        oos_best.append(target)
        selected[star] += 1
    return CSCVResult(
        pbo=sum(x <= 0.0 for x in logits) / len(logits),
        logits=logits,
        is_best=is_best,
        oos_of_best=oos_best,
        selected=selected,
        n_configs=n_configs,
        n_splits=n_splits,
        n_combinations=len(combos),
        degradation=_regress(is_best, oos_best),
    )
