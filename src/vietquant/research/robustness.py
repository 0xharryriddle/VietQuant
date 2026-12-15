"""Robustness checks for a backtest or a parameter search: nulls built from the data itself.

Everything is seeded and returns plain dataclasses or :class:`~vietquant.tables.Table` objects.
The functions never import an engine: the *user* supplies a ``run`` callable that maps bars (or
execution settings, or enabled filters) to a number or to ``{candidate: number}``.  Higher is
better.  Wrap your backtest or ``fast`` sweep in a few lines of glue.

Bars are ``{"open": [...], "high": [...], "low": [...], "close": [...], <other columns>}``; only
``close`` is required.  Resampling works on **whole bars relative to the previous close**, so
intrabar structure survives, every resampled bar keeps a realistic range, and daily price-band
limits (for example HOSE +-7%) are respected because no return larger than one already in the
data is ever created.  Non-price columns (volume) are carried along with their bar.

* :func:`permutation_search_test`: how often does the *best of the whole search* on resampled
  data beat the best on the real data (shuffle, block or mirror).
* :func:`execution_sensitivity`: a delay x fee-scale grid.
* :func:`random_signal_baseline`: random entries with the same trade count and holding periods.
* :func:`ablate`: drop or isolate filters one at a time.
* :func:`perturb_ohlc`, :func:`mirror_ohlc`, :func:`ohlc_robustness`: noisy and mirrored bars.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.analytics import sharpe_ratio
from vietquant.tables import Table

__all__ = [
    "BaselineResult",
    "PermutationResult",
    "ablate",
    "execution_sensitivity",
    "mirror_ohlc",
    "ohlc_robustness",
    "perturb_ohlc",
    "permutation_search_test",
    "random_signal_baseline",
    "resample_bars",
]

Bars = Mapping[str, Sequence[float]]
_PRICE = ("open", "high", "low", "close")
SCHEMES = ("shuffle", "block", "mirror")


# --------------------------------------------------------------------------- bar transforms


def _check_bars(bars: Bars) -> tuple[int, list[str]]:
    if "close" not in bars:
        raise ValueError("bars needs a 'close' column")
    n = len(bars["close"])
    if n < 3:
        raise ValueError("need at least 3 bars")
    for name, col in bars.items():
        if len(col) != n:
            raise ValueError(f"column {name!r} has {len(col)} values, expected {n}")
    if any(c <= 0.0 for c in bars["close"]):
        raise ValueError("close prices must be positive")
    present = [c for c in _PRICE if c in bars]
    return n, present


def _relative(bars: Bars, present: Sequence[str]) -> list[dict[str, float]]:
    """Per-bar price columns divided by the previous close (index ``t - 1`` holds bar ``t``)."""
    close = bars["close"]
    return [{c: bars[c][t] / close[t - 1] for c in present} for t in range(1, len(close))]


def _rebuild(
    bars: Bars, present: Sequence[str], rel: Sequence[dict[str, float]], order: Sequence[int]
) -> dict[str, list[float]]:
    """Chain relative bars ``rel[order[k]]`` onto bar 0; other columns follow ``order``."""
    out: dict[str, list[float]] = {c: [float(bars[c][0])] for c in bars}
    prev = float(bars["close"][0])
    for j in order:
        for c in present:
            out[c].append(prev * rel[j][c])
        prev = out["close"][-1]
        for c in bars:
            if c not in present:
                out[c].append(float(bars[c][j + 1]))
    return out


def resample_bars(
    bars: Bars, scheme: str = "shuffle", *, block: int | None = None, seed: int = 0
) -> dict[str, list[float]]:
    """One resampled copy of ``bars`` (first bar unchanged, same length).

    ``"shuffle"`` permutes bars 1.. without replacement (keeps the distribution and the total
    compounded return, destroys serial structure); ``"block"`` concatenates random circular
    blocks of ``block`` consecutive bars (default ``round(sqrt(n))``), keeping short-range
    structure; ``"mirror"`` is :func:`mirror_ohlc` (seed ignored).
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    if scheme == "mirror":
        return mirror_ohlc(bars)
    n, present = _check_bars(bars)
    rel = _relative(bars, present)
    m = len(rel)
    rng = random.Random(seed)
    if scheme == "shuffle":
        order = list(range(m))
        rng.shuffle(order)
    else:
        length = max(1, round(math.sqrt(m))) if block is None else block
        if not 1 <= length <= m:
            raise ValueError("block must be between 1 and the number of bars - 1")
        order = []
        while len(order) < m:
            start = rng.randrange(m)
            order.extend((start + k) % m for k in range(length))
        del order[m:]
    return _rebuild(bars, present, rel, order)


def mirror_ohlc(bars: Bars) -> dict[str, list[float]]:
    """Mirror every bar's simple return: ``r' = -r`` exactly, with ranges flipped (``H' <-> L'``).

    Each price relative to the previous close, ``x``, becomes ``2 - x`` (high and low swap), so a
    buy-and-hold on the mirrored bars has exactly the negated mean return and the negated Sharpe
    ratio of the original.  A strategy that only works on the original and not on the mirror
    depends on drift or direction, not on timing.  Raises if a bar rose by 100% or more.
    """
    n, present = _check_bars(bars)
    rel = _relative(bars, present)
    swap = {"high": "low", "low": "high"}
    mirrored = []
    for row in rel:
        new = {c: 2.0 - row[swap.get(c, c)] for c in present}
        if any(v <= 0.0 for v in new.values()):
            raise ValueError("cannot mirror a bar that rose by 100% or more")
        mirrored.append(new)
    return _rebuild(bars, present, mirrored, range(len(mirrored)))


def perturb_ohlc(
    bars: Bars, noise: float = 0.1, kind: str = "range", seed: int = 0
) -> dict[str, list[float]]:
    """Add Gaussian noise to opens and closes while keeping each bar a valid OHLC bar.

    ``kind="range"``: noise scaled by the bar's own range, ``N(0, noise * (high - low))``, with
    the result clamped into ``[low, high]`` (highs and lows are untouched).  ``kind="pct"``:
    relative noise ``N(0, noise)`` on open and close, then the high and low are widened to
    contain them.  Requires ``open``, ``high``, ``low`` and ``close``.
    """
    if kind not in ("range", "pct"):
        raise ValueError("kind must be 'range' or 'pct'")
    if noise < 0.0:
        raise ValueError("noise must be non-negative")
    n, present = _check_bars(bars)
    if len(present) != 4:
        raise ValueError("perturb_ohlc needs open, high, low and close columns")
    rng = random.Random(seed)
    out: dict[str, list[float]] = {c: list(map(float, v)) for c, v in bars.items()}
    for t in range(n):
        hi, lo = out["high"][t], out["low"][t]
        for c in ("open", "close"):
            base = out[c][t]
            shift = rng.gauss(0.0, noise * (hi - lo) if kind == "range" else noise * base)
            out[c][t] = min(max(base + shift, lo), hi) if kind == "range" else base + shift
        if kind == "pct":
            out["high"][t] = max(hi, out["open"][t], out["close"][t])
            out["low"][t] = min(lo, out["open"][t], out["close"][t])
    if any(v <= 0.0 for v in out["close"]):
        raise ValueError("noise produced a non-positive price; use a smaller noise")
    return out


# --------------------------------------------------------------------------- run results


def _candidates(result: object) -> dict[str, float]:
    """Normalise a run result to ``{candidate: value}``; NaN/None candidates are dropped."""
    if isinstance(result, Mapping):
        items = [(str(k), v) for k, v in result.items()]
    elif isinstance(result, int | float) and not isinstance(result, bool):
        items = [("run", result)]
    elif isinstance(result, Sequence) and not isinstance(result, str):
        items = [(str(i), v) for i, v in enumerate(result)]
    else:
        raise TypeError("run must return a number, a sequence of numbers or {candidate: number}")
    out = {k: float(v) for k, v in items if v is not None and not math.isnan(float(v))}
    if not out:
        raise ValueError("run returned no valid candidate")
    return out


def _scalar(result: object, metric: str | None) -> float:
    cand = _candidates(result)
    if metric is not None:
        if metric not in cand:
            raise ValueError(f"run result has no key {metric!r}")
        return cand[metric]
    return max(cand.values())


# --------------------------------------------------------------------------- permutation test


@dataclass(frozen=True, slots=True)
class PermutationResult:
    """Result of :func:`permutation_search_test`.

    ``observed`` is the best objective of the search on the real bars (``observed_key`` the
    winning candidate), ``p_value = (1 + #{null >= observed}) / (n_perm + 1)``, and ``null`` is a
    table ``perm, best, best_key`` with the best objective of each resampled search.
    """

    observed: float
    observed_key: str
    p_value: float
    null: Table
    n_perm: int
    scheme: str


def permutation_search_test(
    run: Callable[[dict[str, list[float]]], object],
    bars: Bars,
    *,
    n_perm: int = 200,
    scheme: str = "shuffle",
    block: int | None = None,
    seed: int = 0,
) -> PermutationResult:
    """Is the best of the search better than the best of the *same search* on resampled data?

    ``run(bars)`` evaluates the whole search (every parameter set) and returns
    ``{candidate: objective}`` (or one number); higher is better.  The best objective on the
    real bars is compared with the best on ``n_perm`` resampled copies (see
    :func:`resample_bars`).  Because the null takes the maximum over the same grid, the test
    accounts for the search itself: with no edge, the p-value is uniform on ``(0, 1)``.

    ``"shuffle"`` and ``"block"`` keep the drift and return distribution and destroy (some of)
    the serial structure a timing rule needs.  ``"mirror"`` has a single deterministic
    alternative, so ``n_perm`` is ignored and only a direction check is meaningful (its p-value
    is ``1 / 2`` or ``1``).
    """
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    observed = _candidates(run({c: list(map(float, v)) for c, v in bars.items()}))
    best_key = max(observed, key=observed.__getitem__)
    best = observed[best_key]
    rng = random.Random(seed)
    count = 1 if scheme == "mirror" else n_perm
    perms: list[int] = []
    bests: list[float] = []
    keys: list[str] = []
    for k in range(count):
        copy = resample_bars(bars, scheme, block=block, seed=rng.getrandbits(63))
        cand = _candidates(run(copy))
        key = max(cand, key=cand.__getitem__)
        perms.append(k)
        bests.append(cand[key])
        keys.append(key)
    exceed = sum(1 for b in bests if b >= best)
    return PermutationResult(
        observed=best,
        observed_key=best_key,
        p_value=(1 + exceed) / (count + 1),
        null=Table({"perm": perms, "best": bests, "best_key": keys}, name="permutation_null"),
        n_perm=count,
        scheme=scheme,
    )


# --------------------------------------------------------------------------- execution grid


def _metric_columns(results: Sequence[Mapping[str, float]]) -> list[str]:
    names: list[str] = []
    for r in results:
        for k in r:
            if k not in names:
                names.append(k)
    return names


def execution_sensitivity(
    run: Callable[..., object],
    delays: Sequence[int] = (0, 1, 2),
    fee_scales: Sequence[float] = (1.0, 2.0, 5.0),
) -> Table:
    """Evaluate ``run(delay=d, fee_scale=s)`` over every delay and fee-scale combination.

    ``delay`` is the extra bars between signal and fill; ``fee_scale`` multiplies the fee and
    slippage model.  ``run`` returns a number or ``{metric: number}``.  The table has columns
    ``delay, fee_scale`` and one column per metric (``value`` for a bare number), so a fragile
    strategy shows up as a row that collapses as costs or latency grow.
    """
    if not delays or not fee_scales:
        raise ValueError("delays and fee_scales must not be empty")
    if any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in delays):
        raise ValueError("delays must be non-negative integers")
    if any(s < 0.0 for s in fee_scales):
        raise ValueError("fee_scales must be non-negative")
    cells: list[tuple[int, float, dict[str, float]]] = []
    for d in delays:
        for s in fee_scales:
            raw = run(delay=d, fee_scale=float(s))
            cand = _candidates(raw)
            if not isinstance(raw, Mapping) and "run" in cand:
                cand = {"value": cand["run"]}
            cells.append((d, float(s), cand))
    names = _metric_columns([c[2] for c in cells])
    cols: dict[str, list[object]] = {"delay": [], "fee_scale": [], **{m: [] for m in names}}
    for d, s, cand in cells:
        cols["delay"].append(d)
        cols["fee_scale"].append(s)
        for m in names:
            cols[m].append(cand.get(m))
    return Table(cols, name="execution_sensitivity")


# --------------------------------------------------------------------------- random baselines


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """Result of :func:`random_signal_baseline`.

    ``null`` is a table ``sim, value``.  ``p_value`` (``None`` without ``observed``) is
    ``(1 + #{null >= observed}) / (n + 1)``: the chance that random timing of the same trade
    count and holding periods does at least as well.
    """

    null: Table
    observed: float | None
    p_value: float | None
    mean: float
    std: float


def _statistic(
    name: str | Callable[[list[float]], float], ppy: int
) -> Callable[[list[float]], float]:
    if callable(name):
        return name
    if name == "total_return":
        return lambda r: math.prod(1.0 + x for x in r) - 1.0
    if name == "mean":
        return lambda r: math.fsum(r) / len(r)
    if name == "sharpe":

        def sharpe(r: list[float]) -> float:
            # A flat simulated series has no Sharpe; in the null distribution it counts as 0.0.
            value = sharpe_ratio(r, ppy)
            return 0.0 if value is None else value

        return sharpe
    raise ValueError("statistic must be 'total_return', 'mean', 'sharpe' or a callable")


def random_signal_baseline(
    returns: Sequence[float],
    n_trades: int,
    holding: int | Sequence[int],
    *,
    n: int = 1000,
    observed: float | None = None,
    statistic: str | Callable[[list[float]], float] = "total_return",
    cost: float = 0.0,
    side: int | str = 1,
    periods_per_year: int = 252,
    seed: int = 0,
) -> BaselineResult:
    """Distribution of a statistic for random, non-overlapping trades of matched size.

    ``returns`` are the per-bar returns of the traded asset.  Each simulation places
    ``n_trades`` trades uniformly at random (every non-overlapping placement equally likely),
    with the given ``holding`` periods (one int for all, or one per trade), earning
    ``side * returns`` while held (``side`` is ``1``, ``-1`` or ``"random"`` for a fair coin
    per trade) and paying ``cost`` (fraction) on entry and on exit.  The per-bar strategy
    return series (zero when flat) is summarised by ``statistic``; ``"sharpe"`` is
    :func:`vietquant.analytics.sharpe_ratio`, and a simulated series with no variance counts as
    0.0 in the null distribution.  Compare your strategy's value as ``observed``.
    """
    if n < 1 or n_trades < 1:
        raise ValueError("n and n_trades must be positive")
    holds = [holding] * n_trades if isinstance(holding, int) else list(holding)
    if len(holds) != n_trades or any(h < 1 for h in holds):
        raise ValueError("holding must be a positive int or one positive int per trade")
    total = len(returns)
    free = total - sum(holds)
    if free < 0:
        raise ValueError("trades do not fit: sum(holding) exceeds the number of bars")
    if side not in (1, -1, "random"):
        raise ValueError("side must be 1, -1 or 'random'")
    if cost < 0.0:
        raise ValueError("cost must be non-negative")
    stat = _statistic(statistic, periods_per_year)
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(n):
        order = holds[:]
        rng.shuffle(order)
        # n distinct slots out of free + n, minus their rank = a uniform non-decreasing gap
        # sequence in [0, free], i.e. every non-overlapping placement is equally likely (sorted
        # i.i.d. draws would under-weight adjacent trades).
        cuts = [p - k for k, p in enumerate(sorted(rng.sample(range(free + n_trades), n_trades)))]
        series = [0.0] * total
        used = 0
        for cut, length in zip(cuts, order, strict=True):
            start = cut + used
            sign = rng.choice((1, -1)) if side == "random" else side
            for i in range(start, start + length):
                series[i] = sign * returns[i]
            series[start] -= cost
            series[start + length - 1] -= cost
            used += length
        values.append(float(stat(series)))
    mean = math.fsum(values) / n
    std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    p_value = None
    if observed is not None:
        p_value = (1 + sum(1 for v in values if v >= observed)) / (n + 1)
    return BaselineResult(
        null=Table({"sim": list(range(n)), "value": values}, name="random_signal_baseline"),
        observed=observed,
        p_value=p_value,
        mean=mean,
        std=std,
    )


# --------------------------------------------------------------------------- filter ablation


def ablate(
    run: Callable[[tuple[str, ...]], object],
    filters: Sequence[str],
    *,
    include_only: bool = False,
) -> Table:
    """Measure what each filter contributes by switching them off one at a time.

    ``run(active)`` receives the tuple of enabled filter names and returns a number or
    ``{metric: number}``.  Rows: ``all`` (everything on), ``without:<f>`` for each filter and,
    with ``include_only=True``, ``only:<f>`` for each filter and ``none``.  Columns:
    ``variant, active`` (comma-joined), the metric columns, and ``<metric>_delta`` versus
    ``all`` (negative means the filter helped).
    """
    names = list(filters)
    if not names or len(set(names)) != len(names):
        raise ValueError("filters must be a non-empty list of unique names")
    variants: list[tuple[str, tuple[str, ...]]] = [("all", tuple(names))]
    variants += [(f"without:{f}", tuple(x for x in names if x != f)) for f in names]
    if include_only:
        variants += [(f"only:{f}", (f,)) for f in names] + [("none", ())]
    results: list[dict[str, float]] = []
    for _, active in variants:
        raw = run(active)
        cand = _candidates(raw)
        results.append({"value": cand["run"]} if not isinstance(raw, Mapping) else cand)
    metrics = _metric_columns(results)
    cols: dict[str, list[object]] = {"variant": [], "active": [], **{m: [] for m in metrics}}
    cols.update({f"{m}_delta": [] for m in metrics})
    base = results[0]
    for (label, active), res in zip(variants, results, strict=True):
        cols["variant"].append(label)
        cols["active"].append(",".join(active))
        for m in metrics:
            value = res.get(m)
            cols[m].append(value)
            cols[f"{m}_delta"].append(None if value is None or m not in base else value - base[m])
    return Table(cols, name="ablation")


# --------------------------------------------------------------------------- OHLC noise table


def ohlc_robustness(
    run: Callable[[dict[str, list[float]]], object],
    bars: Bars,
    *,
    noises: Sequence[float] = (0.05, 0.1),
    n: int = 20,
    kind: str = "range",
    mirror: bool = True,
    metric: str | None = None,
    seed: int = 0,
) -> Table:
    """Score ``run`` on the original bars, the mirror and ``n`` noisy copies per noise level.

    ``run(bars)`` returns a number or ``{candidate: number}``; with several candidates the best
    one is scored unless ``metric`` names one.  Columns: ``scenario`` (``original``, ``mirror``,
    ``noise:<level>``), ``n``, ``mean, std, min, p05, p50, p95, max`` of the score.
    """
    if n < 1:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    rows: list[tuple[str, list[float]]] = [
        ("original", [_scalar(run({c: list(map(float, v)) for c, v in bars.items()}), metric)])
    ]
    if mirror:
        rows.append(("mirror", [_scalar(run(mirror_ohlc(bars)), metric)]))
    for level in noises:
        scores = [
            _scalar(run(perturb_ohlc(bars, level, kind, rng.getrandbits(63))), metric)
            for _ in range(n)
        ]
        rows.append((f"noise:{level:g}", scores))
    out: list[dict[str, Any]] = []
    for name, scores in rows:
        ordered = sorted(scores)
        mean = math.fsum(ordered) / len(ordered)
        std = (
            math.sqrt(math.fsum((v - mean) ** 2 for v in ordered) / (len(ordered) - 1))
            if len(ordered) > 1
            else 0.0
        )
        out.append(
            {
                "scenario": name,
                "n": len(ordered),
                "mean": mean,
                "std": std,
                "min": ordered[0],
                "p05": _quantile(ordered, 0.05),
                "p50": _quantile(ordered, 0.5),
                "p95": _quantile(ordered, 0.95),
                "max": ordered[-1],
            }
        )
    return Table.from_rows(
        out,
        ["scenario", "n", "mean", "std", "min", "p05", "p50", "p95", "max"],
        name="ohlc_robustness",
    )


def _quantile(ordered: Sequence[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])
