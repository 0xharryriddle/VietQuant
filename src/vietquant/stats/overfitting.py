"""Backtest-overfitting and data-snooping tests: CSCV/PBO, Reality Check, SPA and StepM.

* :func:`cscv`: Combinatorially Symmetric Cross-Validation and the Probability of Backtest
  Overfitting, Bailey, Borwein, López de Prado & Zhu, "The probability of backtest
  overfitting", *Journal of Computational Finance* 20(4), 2017.
* :func:`reality_check`, :func:`spa_test`, :func:`stepm_test`, :func:`snooping_tests`:
  tests that the best of many strategies beats a benchmark by more than the search itself
  explains.  White (2000) Reality Check, Hansen (2005) Superior Predictive Ability (studentized,
  lower / consistent / upper p-values) and Romano & Wolf (2005) StepM, all on the Politis &
  Romano (1994) stationary bootstrap.
* :func:`sharpe_difference_test`: studentised paired block bootstrap test that two strategies
  have equal Sharpe ratios, Ledoit & Wolf, "Robust performance hypothesis testing with the
  Sharpe ratio", *Journal of Empirical Finance* 15(5), 2008.

Pure stdlib; callers supply the return series of N configurations over the same T periods.
"""

from __future__ import annotations

import itertools
import math
import operator
import random
import statistics
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.analytics import NEAR_CONSTANT

__all__ = [
    "CSCVResult",
    "SharpeDifference",
    "SnoopingResult",
    "cscv",
    "reality_check",
    "sharpe_difference_test",
    "snooping_tests",
    "spa_test",
    "stepm_test",
]


# Standard error of a per-period Sharpe difference below which two series are the same up to a
# positive factor: a real one is about sqrt(2 (1 - correlation) / T), and rounding leaves ~1e-17.
_SAME_SHARPE_SE = 1e-9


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
    regression ``oos = intercept + slope * is`` with ``r_squared`` and ``prob_oos_loss`` (the
    share of combinations in which the in-sample winner loses out of sample).  ``pbo_se`` is the
    Monte Carlo standard error of ``pbo`` that comes from using a random subset of the
    combinations: ``0.0`` when all of them were enumerated, ``None`` when fewer than two
    complementary pairs were drawn.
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
    pbo_se: float | None = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pbo": self.pbo,
            "pbo_se": self.pbo_se,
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


def _pbo_se(
    combos: Sequence[tuple[int, ...]], logits: Sequence[float], n_splits: int, total: int
) -> float | None:
    """Monte Carlo standard error of PBO over a random subset of complementary pairs.

    A pair (a combination and its complement) is the sampling unit; ``total`` combinations
    exist, so ``total / 2`` pairs.  The finite-population correction makes it ``0`` when every
    pair was drawn.
    """
    everything = frozenset(range(n_splits))
    below = {combo: float(x <= 0.0) for combo, x in zip(combos, logits, strict=True)}
    pairs = [
        (hit + below[tuple(sorted(everything.difference(combo)))]) / 2.0
        for combo, hit in below.items()
        if combo < tuple(sorted(everything.difference(combo)))
    ]
    if len(pairs) < 2:
        return None
    share = len(pairs) / (total / 2)
    return math.sqrt(statistics.variance(pairs) / len(pairs) * max(0.0, 1.0 - share))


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
    (``None`` forces all).  The subset is closed under complement (each sampled in-sample set
    also appears as an out-of-sample set); exact enumeration is unchanged.  ``metric`` is
    ``"sharpe"`` (non-annualised mean / sample std), ``"mean"`` or a callable on a list of
    returns.  Needs at least 2 configurations.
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
    pairs = None  # drawn at random when every combination is too many
    if max_combinations is not None and count > _int("max_combinations", max_combinations, 1):
        pairs = max(1, max_combinations // 2)
    if pairs is not None:
        # Sample complementary pairs: the CSCV set is closed under swapping in- and
        # out-of-sample, which the logit distribution (symmetric by construction when
        # enumerated in full) relies on.  ``max_combinations`` is a ceiling on the total, so
        # ``max_combinations // 2`` pairs are drawn (at least one pair).
        rng = random.Random(seed)
        everything = frozenset(range(n_splits))
        chosen: set[tuple[int, ...]] = set()
        for _ in range(pairs):
            picked = tuple(sorted(rng.sample(range(n_splits), half)))
            chosen.add(picked)
            chosen.add(tuple(sorted(everything.difference(picked))))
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
        pbo_se=_pbo_se(combos, logits, n_splits, count) if pairs is not None else 0.0,
    )


# ---------------------------------------------------------------------------- data snooping

_EPS = 2.220446049250313e-16


@dataclass(frozen=True, slots=True)
class SnoopingResult:
    """Output of :func:`snooping_tests` (and its building blocks).

    ``means`` are the mean excess returns over the benchmark per model (input order),
    ``t_stats`` the studentized means ``sqrt(T) * mean / omega`` with ``omega`` the stationary-
    bootstrap long-run standard deviation.  ``rc_pvalue`` is White's Reality Check p-value,
    ``spa_pvalues`` Hansen's ``lower`` / ``consistent`` / ``upper`` p-values, ``stepm_pvalues``
    the Romano-Wolf step-down adjusted p-values (one per model, FWER-controlling) and
    ``superior`` the indices of the models whose adjusted p-value is at most ``size``.
    """

    n_models: int
    n_obs: int
    n_boot: int
    block_size: int
    best_index: int
    means: list[float]
    t_stats: list[float]
    rc_statistic: float
    rc_pvalue: float
    spa_statistic: float
    spa_pvalues: dict[str, float]
    stepm_pvalues: list[float]
    superior: list[int]
    size: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_models": self.n_models,
            "n_obs": self.n_obs,
            "n_boot": self.n_boot,
            "block_size": self.block_size,
            "best_index": self.best_index,
            "best_mean": self.means[self.best_index],
            "best_t_stat": self.t_stats[self.best_index],
            "rc_pvalue": self.rc_pvalue,
            "spa_statistic": self.spa_statistic,
            "spa_pvalues": dict(self.spa_pvalues),
            "stepm_pvalues": list(self.stepm_pvalues),
            "superior": list(self.superior),
            "size": self.size,
        }


@dataclass(slots=True)
class _Prep:
    """Mean differentials, their studentizing scale and the bootstrap distribution of the means.

    ``boot_se[b][k]`` is the standard error of the mean of strategy ``k`` re-estimated on
    bootstrap draw ``b`` (bootstrap-t).
    """

    t: int
    block: int
    dbar: list[float]
    scale: list[float]  # standard error of the mean, floored above zero
    boot: list[list[float]]  # n_boot x K bootstrap means
    boot_se: list[list[float]]  # n_boot x K bootstrap standard errors


def _differentials(
    returns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    benchmark: Sequence[float] | None,
) -> list[list[float]]:
    series = list(returns.values()) if isinstance(returns, Mapping) else list(returns)
    if not series:
        raise ValueError("need at least 1 strategy")
    length = len(series[0])
    if any(len(s) != length for s in series):
        raise ValueError("all return series must have the same length")
    if length < 10:
        raise ValueError("need at least 10 observations")
    if benchmark is not None and len(benchmark) != length:
        raise ValueError("benchmark must have the same length as the strategies")
    base = [0.0] * length if benchmark is None else [float(b) for b in benchmark]
    cols = [[float(x) - b for x, b in zip(s, base, strict=True)] for s in series]
    if any(not math.isfinite(x) for c in cols for x in c) or any(
        not math.isfinite(b) for b in base
    ):
        raise ValueError("returns must be finite")
    return cols


def _long_run_sd(col: Sequence[float], block: int) -> float:
    """Exact stationary-bootstrap standard deviation of ``sqrt(T) * mean``.

    Politis & Romano (1994): ``C0 + 2 sum_i (1 - i/T) rho^i C_i`` with ``rho = 1 - 1/block`` and
    circular autocovariances ``C_i``; terms are dropped once their weight falls below 1e-7.
    """
    t = len(col)
    mean = math.fsum(col) / t
    x = [v - mean for v in col]
    total = math.fsum(v * v for v in x) / t
    rho = 1.0 - 1.0 / block
    weight = 1.0
    for lag in range(1, t):
        weight *= rho
        factor = (1.0 - lag / t) * weight
        if factor < 1e-7:
            break
        shifted = x[lag:] + x[:lag]
        total += 2.0 * factor * sum(map(operator.mul, x, shifted)) / t
    return math.sqrt(max(total, 0.0))


def _stationary_draws(
    t: int, block: int, n_boot: int, seed: int
) -> Iterable[tuple[list[int], list[int]]]:
    """Politis-Romano stationary bootstrap: ``(indices, block start positions)`` per draw."""
    rng = random.Random(seed)
    restart = 1.0 / block
    for _ in range(n_boot):
        index = rng.randrange(t)
        draw: list[int] = []
        starts = [0]
        for pos in range(t):
            draw.append(index)
            if rng.random() < restart:
                index = rng.randrange(t)
                starts.append(pos + 1)
            else:
                index = (index + 1) % t
        if starts[-1] == t:
            starts.pop()
        yield draw, starts


def _boot_stats(
    cols: Sequence[Sequence[float]],
    draws: Iterable[tuple[Sequence[int], Sequence[int]]],
    fallback: Sequence[float],
) -> tuple[list[list[float]], list[list[float]]]:
    """Bootstrap means and standard errors of every column for each draw.

    The resample of a stationary bootstrap is a concatenation of independent blocks, so the
    variance of its mean is estimated from those blocks: ``sum_j (S_j - n_j * mean)^2 / T^2`` times
    ``J / (J - 1)`` for ``J`` blocks with sums ``S_j`` and lengths ``n_j``.  Draws with a single
    block (or a flat column) use ``fallback``, the full-sample standard error.

    Within a block the drawn indices are consecutive (modulo ``T``), so each block sum is a
    difference of the column's circular prefix sums: the cost per draw and column is the number
    of blocks, not ``T``.
    """
    t = len(cols[0])
    prefixes = [list(itertools.accumulate([*c, *c], initial=0.0)) for c in cols]
    means: list[list[float]] = []
    errors: list[list[float]] = []
    for draw, starts in draws:
        n = len(draw)
        edges = [*starts, n]
        nb = len(starts)
        blocks = []
        for a, b in itertools.pairwise(edges):
            full, rest = divmod(b - a, t)
            blocks.append((draw[a], rest, full, b - a))
        row_m, row_s = [], []
        for prefix, default in zip(prefixes, fallback, strict=True):
            whole = prefix[t]
            sums = [full * whole + prefix[s + rest] - prefix[s] for s, rest, full, _ in blocks]
            mean = sum(sums) / n
            row_m.append(mean)
            if nb < 2:
                row_s.append(default)
                continue
            ss = sum(
                (s - size * mean) ** 2 for s, (_, _, _, size) in zip(sums, blocks, strict=True)
            )
            se = math.sqrt(ss * nb / (nb - 1)) / n
            row_s.append(se if se > 1e-12 * default else default)
        means.append(row_m)
        errors.append(row_s)
    return means, errors


def _prepare(
    returns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    benchmark: Sequence[float] | None,
    block_size: int | None,
    n_boot: int,
    seed: int,
) -> _Prep:
    cols = _differentials(returns, benchmark)
    t = len(cols[0])
    block = max(1, int(math.sqrt(t))) if block_size is None else _int("block_size", block_size, 1)
    _int("n_boot", n_boot, 10)
    dbar = [math.fsum(c) / t for c in cols]
    scale = [max(_long_run_sd(c, block) / math.sqrt(t), _EPS) for c in cols]
    boot, boot_se = _boot_stats(cols, _stationary_draws(t, block, n_boot, seed), scale)
    return _Prep(t, block, dbar, scale, boot, boot_se)


def _rc(prep: _Prep) -> tuple[float, float]:
    root = math.sqrt(prep.t)
    stat = max(root * m for m in prep.dbar)
    hits = sum(
        max(root * (b - m) for b, m in zip(row, prep.dbar, strict=True)) > stat for row in prep.boot
    )
    return stat, hits / len(prep.boot)


def _spa(prep: _Prep) -> tuple[float, dict[str, float]]:
    if prep.t < 5:
        raise ValueError("need at least 5 observations")
    stat = max(max(m / s for m, s in zip(prep.dbar, prep.scale, strict=True)), 0.0)
    cutoff = math.sqrt(2.0 * math.log(math.log(prep.t)))
    upper = prep.dbar
    lower = [max(m, 0.0) for m in upper]
    consistent = [
        m if m >= -s * cutoff else 0.0 for m, s in zip(upper, prep.scale, strict=True)
    ]  # ``s`` is the standard error of the mean, so this is Hansen's -sqrt(2 loglog T) rule
    pvalues = {}
    for name, centre in (("lower", lower), ("consistent", consistent), ("upper", upper)):
        hits = 0
        for row, err in zip(prep.boot, prep.boot_se, strict=True):
            top = max(max((b - c) / s for b, c, s in zip(row, centre, err, strict=True)), 0.0)
            hits += top > stat
        pvalues[name] = hits / len(prep.boot)
    return stat, pvalues


def _stepm(prep: _Prep) -> list[float]:
    k = len(prep.dbar)
    tstat = [m / s for m, s in zip(prep.dbar, prep.scale, strict=True)]
    order = sorted(range(k), key=lambda i: -tstat[i])
    hits = [0] * k
    for row, err in zip(prep.boot, prep.boot_se, strict=True):
        dev = [(row[i] - prep.dbar[i]) / err[i] for i in order]
        running = -math.inf
        for rank in range(k - 1, -1, -1):  # max over the hypotheses still standing at this step
            running = max(running, dev[rank])
            hits[rank] += running > tstat[order[rank]]
    adjusted = [0.0] * k
    previous = 0.0
    for rank, i in enumerate(order):
        previous = max(previous, hits[rank] / len(prep.boot))
        adjusted[i] = previous
    return adjusted


def reality_check(
    returns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    benchmark: Sequence[float] | None = None,
    *,
    block_size: int | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """White (2000) Reality Check: ``(statistic, p-value)`` of "no strategy beats the benchmark".

    ``returns`` holds one return series per strategy (higher is better), all of length ``T``;
    ``benchmark`` (default zero returns) is subtracted from each.  The statistic is
    ``max_k sqrt(T) * mean_k``; the null distribution recentres a stationary bootstrap (mean
    block ``block_size``, default ``int(sqrt(T))``) at the sample means.  The p-value is
    ``#(bootstrap max > statistic) / n_boot``.  Not studentized, so noisy strategies dominate
    the maximum; prefer :func:`spa_test`.  Seeded and deterministic.
    """
    return _rc(_prepare(returns, benchmark, block_size, n_boot, seed))


def spa_test(
    returns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    benchmark: Sequence[float] | None = None,
    *,
    block_size: int | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, dict[str, float]]:
    """Hansen (2005) Superior Predictive Ability test: ``(statistic, {lower, consistent, upper})``.

    The statistic is ``max(0, max_k sqrt(T) * mean_k / omega_k)`` with ``omega_k`` the exact
    stationary-bootstrap long-run standard deviation of strategy ``k``'s excess return.  The three
    p-values use Hansen's recentrings of the bootstrap: ``upper`` recentres every strategy at its
    mean (White's null, conservative when many are poor), ``lower`` leaves strategies with a
    negative mean unadjusted (liberal) and ``consistent`` drops those that are poor beyond
    ``sqrt(2 log log T)`` standard errors.  ``lower <= consistent <= upper``; report
    ``consistent``.  ``omega`` for the sample statistic is the exact stationary-bootstrap value;
    inside each bootstrap draw the standard error is re-estimated from that draw's blocks
    (bootstrap-t).
    With a studentization fixed at the sample value, the test rejected 22-25% of pure-noise
    searches at the 5% level in simulation (heavy-tailed returns, 20-50 strategies); ``arch`` 9
    also re-studentizes per draw (with a kernel estimator, which is O(T * lags) per draw and too
    slow for pure Python) while this block estimator is O(T) and somewhat more conservative.
    """
    return _spa(_prepare(returns, benchmark, block_size, n_boot, seed))


def stepm_test(
    returns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    benchmark: Sequence[float] | None = None,
    *,
    size: float = 0.05,
    block_size: int | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[list[float], list[int]]:
    """Romano & Wolf (2005) StepM: ``(adjusted p-values, indices of superior strategies)``.

    Studentized step-down test of every strategy against the benchmark with strong control of
    the family-wise error rate at ``size``.  The adjusted p-value of the strategy ranked ``j`` by
    its t statistic is the bootstrap probability that the maximum over ranks ``j..K`` of the
    recentred studentized statistics exceeds its t statistic, made monotone down the ranks.
    ``arch.bootstrap.StepM`` recentres with the SPA ``consistent`` rule instead; the two agree
    unless a strategy is far below the benchmark.
    """
    if not 0.0 < size < 1.0:
        raise ValueError("size must be in (0, 1)")
    adjusted = _stepm(_prepare(returns, benchmark, block_size, n_boot, seed))
    return adjusted, [i for i, p in enumerate(adjusted) if p <= size]


def snooping_tests(
    returns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    benchmark: Sequence[float] | None = None,
    *,
    size: float = 0.05,
    block_size: int | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> SnoopingResult:
    """Reality Check, SPA and StepM from one set of bootstrap draws (see the single tests)."""
    if not 0.0 < size < 1.0:
        raise ValueError("size must be in (0, 1)")
    prep = _prepare(returns, benchmark, block_size, n_boot, seed)
    rc_stat, rc_p = _rc(prep)
    spa_stat, spa_p = _spa(prep)
    adjusted = _stepm(prep)
    tstat = [m / s for m, s in zip(prep.dbar, prep.scale, strict=True)]
    return SnoopingResult(
        n_models=len(prep.dbar),
        n_obs=prep.t,
        n_boot=len(prep.boot),
        block_size=prep.block,
        best_index=max(range(len(tstat)), key=tstat.__getitem__),
        means=prep.dbar,
        t_stats=tstat,
        rc_statistic=rc_stat,
        rc_pvalue=rc_p,
        spa_statistic=spa_stat,
        spa_pvalues=spa_p,
        stepm_pvalues=adjusted,
        superior=[i for i, p in enumerate(adjusted) if p <= size],
        size=size,
    )


# ---------------------------------------------------------------------------- Sharpe difference


def _circular_block_starts(n: int, block: int, n_boot: int, seed: int) -> Iterator[list[int]]:
    """Start positions of a circular block bootstrap: ``ceil(n / block)`` per draw.

    Draw ``b`` is the indices ``(s + j) % n`` for each start ``s`` and ``j < block``, cut to
    ``n``.  Feeding the same starts to two series keeps them paired.
    """
    rng = random.Random(seed)
    pieces = -(-n // block)
    for _ in range(n_boot):
        yield [rng.randrange(n) for _ in range(pieces)]


@dataclass(frozen=True, slots=True)
class SharpeDifference:
    """Output of :func:`sharpe_difference_test`.

    Sharpe ratios are per period (mean over standard deviation, divisor ``T``); multiply by
    ``sqrt(periods_per_year)`` to annualise.  ``difference`` is ``sharpe_a - sharpe_b`` and
    ``std_error`` its delta-method standard error from block sums; ``statistic`` their ratio.
    ``p_value`` is two-sided (equal Sharpe ratios), ``p_greater`` one-sided (``a`` higher).
    ``n_boot`` is the number of bootstrap draws made: ``0`` when the series are equal up to a
    positive factor (``statistic`` ``0.0``, both p-values ``1.0``).
    """

    sharpe_a: float
    sharpe_b: float
    difference: float
    std_error: float
    statistic: float
    p_value: float
    p_greater: float
    n_obs: int
    n_boot: int
    block_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpe_a": self.sharpe_a,
            "sharpe_b": self.sharpe_b,
            "difference": self.difference,
            "std_error": self.std_error,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "p_greater": self.p_greater,
            "n_obs": self.n_obs,
            "n_boot": self.n_boot,
            "block_size": self.block_size,
        }


def _difference_and_error(
    chunks: Sequence[tuple[float, float, float, float, int]],
) -> tuple[float, float] | None:
    """Sharpe difference and its standard error from per-chunk sums ``(a, b, a^2, b^2, size)``.

    ``Delta = mu_a / s_a - mu_b / s_b`` is a function of the four means; its influence on the
    chunk sums is ``g . (sums - size * means)`` with ``g`` the gradient, and the batch-means
    variance of the difference is ``sum_j (g . y_j)^2 / T^2``.  ``None`` when either series is
    practically constant (see :func:`_flat`).
    """
    t = sum(c[4] for c in chunks)
    ma, qa = _chunk_moments(chunks, 0, t)
    mb, qb = _chunk_moments(chunks, 1, t)
    va, vb = qa - ma * ma, qb - mb * mb
    if _flat(ma, va) or _flat(mb, vb):
        return None
    sa, sb = math.sqrt(va), math.sqrt(vb)
    ga, gb = qa / (va * sa), -qb / (vb * sb)
    ha, hb = -ma / (2.0 * va * sa), mb / (2.0 * vb * sb)
    total = math.fsum(
        (ga * (a - n * ma) + gb * (b - n * mb) + ha * (a2 - n * qa) + hb * (b2 - n * qb)) ** 2
        for a, b, a2, b2, n in chunks
    )
    return ma / sa - mb / sb, math.sqrt(total) / t


def _chunk_moments(
    chunks: Sequence[tuple[float, float, float, float, int]], column: int, t: int
) -> tuple[float, float]:
    """Mean and mean square of series ``column`` (0: ``a``, 1: ``b``) from the chunk sums."""
    return (
        math.fsum(c[column] for c in chunks) / t,
        math.fsum(c[column + 2] for c in chunks) / t,
    )


def _flat(mean: float, variance: float) -> bool:
    """Whether a series is constant or practically so: its standard deviation is at most
    :data:`vietquant.analytics.NEAR_CONSTANT` times its absolute mean.  The bound is relative,
    so it does not depend on the scale of the returns, and it lies far above the rounding left
    in the variance of a constant series."""
    return variance <= (NEAR_CONSTANT * mean) ** 2


def sharpe_difference_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    block_size: int = 10,
    n_boot: int = 1000,
    seed: int = 0,
) -> SharpeDifference:
    """Studentised paired block bootstrap test of equal Sharpe ratios (Ledoit & Wolf 2008).

    ``a`` and ``b`` are the per-period returns of two strategies over the same ``T`` periods.
    The standard error of ``Delta = SR_a - SR_b`` comes from the delta method with batch means
    over consecutive blocks of ``block_size`` periods, so serial dependence, fat tails and the
    correlation between the two strategies all enter.  Each draw resamples both series with the
    same circular blocks (the paired bootstrap behind ``vietquant ask`` comparisons) and
    recomputes the error from the drawn blocks; the p-value counts the draws whose
    ``|Delta* - Delta| / se*`` reaches ``|Delta| / se``.  A draw with a practically constant
    series counts as reaching it.  Seeded and deterministic.

    A series whose standard deviation is at most
    :data:`vietquant.analytics.NEAR_CONSTANT` times its absolute mean has no Sharpe ratio and
    raises :class:`ValueError`.  Two series equal up to a positive factor (identical ones
    included) have the same Sharpe ratio by construction: the standard error is below
    ``1e-9``, so no draws are made and the result has ``statistic`` ``0.0`` and both p-values
    ``1.0``.
    """
    t = len(a)
    if len(b) != t:
        raise ValueError("a and b must have the same length")
    block = _int("block_size", block_size, 1)
    if t < 2 * block:
        raise ValueError(f"need at least 2 blocks: {t} observations for block_size={block}")
    _int("n_boot", n_boot, 10)
    xa, xb = [float(v) for v in a], [float(v) for v in b]
    if any(not math.isfinite(v) for v in (*xa, *xb)):
        raise ValueError("returns must be finite")
    prefixes = [
        list(itertools.accumulate([*col, *col], initial=0.0))
        for col in (xa, xb, [v * v for v in xa], [v * v for v in xb])
    ]

    def chunk(start: int, size: int) -> tuple[float, float, float, float, int]:
        pa, pb, qa, qb = (p[start + size] - p[start] for p in prefixes)
        return pa, pb, qa, qb, size

    chunks = [chunk(s, min(block, t - s)) for s in range(0, t, block)]
    for name, column in (("a", 0), ("b", 1)):
        mean, square = _chunk_moments(chunks, column, t)
        if _flat(mean, square - mean * mean):
            raise ValueError(
                f"series {name} is constant or practically constant (standard deviation at most "
                f"{NEAR_CONSTANT:g} times its mean): its Sharpe ratio is undefined"
            )
    sample = _difference_and_error(chunks)
    assert sample is not None  # neither series is flat
    delta, se = sample
    ma, mb = math.fsum(xa) / t, math.fsum(xb) / t
    sharpe_a = ma / math.sqrt(math.fsum((v - ma) ** 2 for v in xa) / t)
    sharpe_b = mb / math.sqrt(math.fsum((v - mb) ** 2 for v in xb) / t)
    if se < _SAME_SHARPE_SE:
        return SharpeDifference(
            sharpe_a=sharpe_a,
            sharpe_b=sharpe_b,
            difference=delta,
            std_error=se,
            statistic=0.0,
            p_value=1.0,
            p_greater=1.0,
            n_obs=t,
            n_boot=0,
            block_size=block,
        )
    stat = delta / se
    two = greater = 0
    for starts in _circular_block_starts(t, block, n_boot, seed):
        sizes = [block] * (len(starts) - 1) + [t - block * (len(starts) - 1)]
        drawn = _difference_and_error([chunk(s, n) for s, n in zip(starts, sizes, strict=True)])
        if drawn is None or drawn[1] <= 0.0:
            two += 1
            greater += 1
            continue
        boot = (drawn[0] - delta) / drawn[1]
        two += abs(boot) >= abs(stat)
        greater += boot >= stat
    return SharpeDifference(
        sharpe_a=sharpe_a,
        sharpe_b=sharpe_b,
        difference=delta,
        std_error=se,
        statistic=stat,
        p_value=(two + 1) / (n_boot + 1),
        p_greater=(greater + 1) / (n_boot + 1),
        n_obs=t,
        n_boot=n_boot,
        block_size=block,
    )
