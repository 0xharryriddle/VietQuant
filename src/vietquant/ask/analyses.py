"""Built-in statistical analyses of the ask engine (stdlib only, deterministic).

These cover the questions that are not strategy backtests: calendar seasonality, return
autocorrelation, volatility regimes, price-band limit hits and Kelly sizing, plus the paired
block bootstrap used to compare two strategies.  Every function takes plain floats and returns
plain JSON-safe dicts; the executor decides what a result means for the verdict.

Honest limits: p-values use the normal approximation (to Welch's t for group comparisons, fine
from about 30 observations per group); price-band events count once per event day, against the
names that did not hit that day; classifying a day as high or low volatility uses the sample
median, which is descriptive and not a tradable rule.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from statistics import NormalDist

from vietquant import analytics
from vietquant.data.bars import MarketData
from vietquant.stats.overfitting import _circular_block_starts

_N = NormalDist()
DOW = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
MIN_GROUP = 10


def _date(ts_ns: int) -> datetime:
    return datetime.fromtimestamp(ts_ns / 1e9, UTC)


def symbol_returns(data: MarketData, symbol: str) -> tuple[list[int], list[float]]:
    """Close-to-close simple returns of ``symbol`` and the timestamps they belong to."""
    stamps, closes = data.series(symbol, "close")
    out: list[float] = []
    for prev, cur in zip(closes, closes[1:], strict=False):
        out.append(float(cur / prev - 1) if prev > 0 else 0.0)
    return stamps[1:], out


def market_returns(data: MarketData) -> tuple[list[int], list[float]]:
    """Equal-weight mean daily return across symbols, by timestamp."""
    by_ts: dict[int, list[float]] = {}
    for symbol in data.symbols:
        stamps, rets = symbol_returns(data, symbol)
        for ts, r in zip(stamps, rets, strict=True):
            by_ts.setdefault(ts, []).append(r)
    stamps = sorted(by_ts)
    return stamps, [sum(by_ts[t]) / len(by_ts[t]) for t in stamps]


def welch(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """``(t, p_one_sided_greater)`` for mean(a) > mean(b); ``(0, 1)`` when undefined."""
    if len(a) < 2 or len(b) < 2:
        return 0.0, 1.0
    va, vb = statistics.variance(a), statistics.variance(b)
    se = math.sqrt(va / len(a) + vb / len(b))
    if se == 0:
        return 0.0, 1.0
    t = (statistics.fmean(a) - statistics.fmean(b)) / se
    return t, 1.0 - _N.cdf(t)


def _timed(
    stamps: Sequence[int], rets: Sequence[float], inside: Sequence[bool]
) -> tuple[list[float], list[int]]:
    """Long-only series holding the market only inside the bucket (trial-record form)."""
    return [r if k else 0.0 for r, k in zip(rets, inside, strict=True)], list(stamps)


# ------------------------------------------------------------------------- seasonality


def _bucket_flags(stamps: Sequence[int], effect: str, value: int | None) -> dict[str, list[bool]]:
    dates = [_date(t) for t in stamps]
    months = [d.month for d in dates]
    if effect == "day_of_week":
        weekdays = [d.weekday() for d in dates]
        picks = range(5) if value is None else [value]
        return {DOW[w]: [x == w for x in weekdays] for w in picks}
    if effect == "month":
        picks = range(1, 13) if value is None else [value]
        return {f"month {m:02d}": [x == m for x in months] for m in picks}
    if effect == "turn_of_month":
        flags = [False] * len(dates)
        month_idx: dict[tuple[int, int], list[int]] = {}
        for i, d in enumerate(dates):
            month_idx.setdefault((d.year, d.month), []).append(i)
        for idx in month_idx.values():
            for i in [idx[-1], *idx[:3]]:
                flags[i] = True
        return {"turn of month": flags}
    if effect == "half_year":
        return {"Nov-Apr": [m in (11, 12, 1, 2, 3, 4) for m in months]}
    if effect == "quarter_end":
        return {"quarter-end months": [m in (3, 6, 9, 12) for m in months]}
    raise ValueError(f"unknown seasonality effect {effect!r}")


def seasonality(
    stamps: Sequence[int],
    rets: Sequence[float],
    *,
    effect: str,
    value: int | None,
    named: bool,
    side: str | None = None,
    against: int | None = None,
) -> dict:
    """Mean return inside each bucket versus all other days.

    ``named`` tests one pre-stated bucket one-sided: higher inside, or lower with
    ``side="lower"``; ``against`` compares it with one other bucket of the effect instead of all
    other days.  Otherwise the strongest of ``k`` buckets is tested two-sided and its p-value is
    multiplied by ``k`` (Bonferroni); with a ``side`` that is the strongest in this direction, and
    the test is one-sided.
    """
    if side not in (None, "higher", "lower"):
        raise ValueError(f"side must be 'higher' or 'lower', not {side!r}")
    if against is not None and (value is None or value == against):
        raise ValueError("against needs a bucket to compare, other than itself")
    flags = _bucket_flags(stamps, effect, value)
    other = None
    if against is not None:
        (other,) = _bucket_flags(stamps, effect, against).values()
    rows, series = [], {}
    for label, inside in flags.items():
        a = [r for r, k in zip(rets, inside, strict=True) if k]
        rest = other if other is not None else [not k for k in inside]
        b = [r for r, k in zip(rets, rest, strict=True) if k]
        t, higher = welch(a, b)
        # an undefined t (too few days, or no spread) supports neither side
        lower = 1.0 if (t, higher) == (0.0, 1.0) else 1.0 - higher
        rows.append(
            {
                "bucket": label,
                "n": len(a),
                "n_rest": len(b),
                "mean": statistics.fmean(a) if a else 0.0,
                "rest_mean": statistics.fmean(b) if b else 0.0,
                "t": t,
                "p_one_sided": lower if side == "lower" else higher,
                "p_two_sided": min(1.0, 2 * min(higher, lower)),
            }
        )
        series[label] = _timed(stamps, rets, inside)
    k = len(rows)
    if side is None and not named:
        best = max(rows, key=lambda r: abs(r["t"]))
        p = min(1.0, k * best["p_two_sided"])
    else:
        best = max(rows, key=lambda r: -r["t"] if side == "lower" else r["t"])
        p = min(1.0, k * best["p_one_sided"])
    return {
        "effect": effect,
        "named": named,
        "side": side,
        "k": k,
        "buckets": rows,
        "best": best,
        "p_adjusted": p,
        "min_group": min(min(r["n"], r["n_rest"]) for r in rows),
        "n_obs": len(rets),
        "series": series,
    }


# ------------------------------------------------------------------------- regimes


def vol_regime_flags(rets: Sequence[float], window: int = 20) -> list[bool | None]:
    """True when the trailing volatility (previous ``window`` returns) is above its median."""
    vols: list[float | None] = [None] * len(rets)
    for i in range(window, len(rets)):
        vols[i] = statistics.pstdev(rets[i - window : i])
    known = [v for v in vols if v is not None]
    if not known:
        return [None] * len(rets)
    cut = statistics.median(known)
    return [None if v is None else v > cut for v in vols]


def regime_split(
    series_ts: Sequence[int],
    series: Sequence[float],
    market_ts: Sequence[int],
    market: Sequence[float],
    *,
    better: str,
) -> dict:
    """Mean of ``series`` on high- versus low-volatility days of the market.

    ``better`` is ``low`` (the hypothesis says the series earns more in calm markets) or
    ``high``.
    """
    flags = dict(zip(market_ts, vol_regime_flags(market), strict=True))
    hi = [r for t, r in zip(series_ts, series, strict=True) if flags.get(t) is True]
    lo = [r for t, r in zip(series_ts, series, strict=True) if flags.get(t) is False]
    t_stat, p = welch(lo, hi) if better == "low" else welch(hi, lo)
    return {
        "better": better,
        "n_high": len(hi),
        "n_low": len(lo),
        "mean_high": statistics.fmean(hi) if hi else 0.0,
        "mean_low": statistics.fmean(lo) if lo else 0.0,
        "t": t_stat,
        "p_one_sided": p,
        "min_group": min(len(hi), len(lo)),
        "n_obs": len(series),
    }


# ------------------------------------------------------------------------- autocorrelation


def autocorr(rets: Sequence[float], *, transform: str, lag: int) -> dict:
    """Autocorrelation of ``rets`` (or its absolute value / square) at ``lag``.

    ``rho`` is the sample autocorrelation.  The test statistic is robust to volatility
    clustering: with ``p_t = (x_t - m)(x_{t-lag} - m)``, ``t = sum p_t / sqrt(sum p_t^2)``
    (normal approximation), so a few large moves next to each other do not count as evidence
    the way they would with ``t = rho * sqrt(n)``.
    """
    if transform == "abs":
        x = [abs(r) for r in rets]
    elif transform == "square":
        x = [r * r for r in rets]
    elif transform == "level":
        x = list(rets)
    else:
        raise ValueError(f"unknown transform {transform!r}")
    n = len(x)
    if n <= lag + 2:
        return {"rho": 0.0, "t": 0.0, "p_two_sided": 1.0, "n_obs": n, "lag": lag}
    m = statistics.fmean(x)
    den = math.fsum((v - m) ** 2 for v in x)
    products = [(x[i] - m) * (x[i - lag] - m) for i in range(lag, n)]
    num = math.fsum(products)
    rho = num / den if den > 0 else 0.0
    scale = math.sqrt(math.fsum(p * p for p in products))
    t = num / scale if scale > 0 else 0.0
    return {
        "rho": rho,
        "t": t,
        "p_two_sided": min(1.0, 2 * (1 - _N.cdf(abs(t)))),
        "n_obs": n,
        "lag": lag,
        "transform": transform,
    }


# ------------------------------------------------------------------------- limit hits


def _bartlett_mean_se(values: Sequence[float], positions: Sequence[int], horizon: int) -> float:
    """Standard error of the mean of ``values`` observed at bar ``positions`` (increasing).

    Observations whose ``horizon``-bar windows overlap are correlated, so pairs ``d`` bars apart
    get the Bartlett weight ``1 - d / horizon`` (zero from ``horizon`` bars on).  The triangular
    kernel is positive definite, so the variance is never negative.
    """
    n = len(values)
    m = statistics.fmean(values)
    dev = [v - m for v in values]
    total = math.fsum(d * d for d in dev)
    for i in range(n):
        for j in range(i + 1, n):
            gap = positions[j] - positions[i]
            if gap >= horizon:
                break
            total += 2.0 * (1.0 - gap / horizon) * dev[i] * dev[j]
    return math.sqrt(max(total, 0.0) / (n * (n - 1)))


def limit_hits(
    data: MarketData, *, band: float, side: str, horizon: int, reversal: bool = False
) -> dict:
    """Forward ``horizon``-day return after a close within 2% of the daily price band.

    A hit is a close-to-close move of at least ``0.98 * band`` in ``side`` (up or down).  Names
    that hit on the same day share that day's news, so each event day is one observation: the
    mean forward return of the names that hit minus the mean of the names that did not hit that
    day.  A day on which every name hit has no same-day comparison and is left out, so at least
    two symbols are needed.  The mean difference is tested one-sided in the continuation
    direction (higher after up hits, lower after down hits), or with ``reversal`` in the other
    one, with a Bartlett standard error over ``horizon`` bars, because the forward windows of
    event days less than ``horizon`` bars apart overlap.  ``n_hit_days`` counts the days with a
    hit, ``n_event_days`` (and ``min_group``) those of them with a comparison.  ``mean_after`` and
    ``mean_other`` are ``None`` without an event day; ``t`` and ``p_one_sided`` are ``None`` with
    fewer than two event days or no spread between them.
    """
    threshold = 0.98 * band
    by_day: dict[int, tuple[list[float], list[float]]] = {}
    n_events = 0
    for symbol in data.symbols:
        stamps, closes = data.series(symbol, "close")
        for i in range(1, len(closes) - horizon):
            ret = float(closes[i] / closes[i - 1] - 1)
            fwd = float(closes[i + horizon] / closes[i] - 1)
            hit = ret >= threshold if side == "up" else ret <= -threshold
            n_events += hit
            by_day.setdefault(stamps[i], ([], []))[0 if hit else 1].append(fwd)
    position = {ts: k for k, ts in enumerate(sorted(by_day))}
    days = sorted(ts for ts, (hits, rest) in by_day.items() if hits and rest)
    after = [statistics.fmean(by_day[ts][0]) for ts in days]
    other = [statistics.fmean(by_day[ts][1]) for ts in days]
    excess = [a - b for a, b in zip(after, other, strict=True)]
    t: float | None = None
    p: float | None = None
    if len(excess) >= 2:
        se = _bartlett_mean_se(excess, [position[ts] for ts in days], horizon)
        if se > 0:
            t = statistics.fmean(excess) / se * (1.0 if (side == "up") != reversal else -1.0)
            p = 1.0 - _N.cdf(t)
    return {
        "side": side,
        "horizon": horizon,
        "band": band,
        "n_events": n_events,
        "n_hit_days": sum(1 for hits, _ in by_day.values() if hits),
        "n_event_days": len(days),
        "mean_after": statistics.fmean(after) if after else None,
        "mean_other": statistics.fmean(other) if other else None,
        "t": t,
        "p_one_sided": p,
        "min_group": len(days),
    }


# ------------------------------------------------------------------------- kelly


def kelly(rets: Sequence[float], periods_per_year: int) -> dict:
    """Kelly fraction of a return series and the annualised log growth at fractions of it."""
    mu = statistics.fmean(rets)
    var = statistics.pvariance(rets)
    f_star = mu / var if var > 0 else 0.0
    rows = []
    for mult in (0.5, 1.0, 2.0):
        f = f_star * mult
        growth = [math.log(max(1e-12, 1 + f * r)) for r in rets]
        rows.append(
            {"multiple": mult, "fraction": f, "growth": statistics.fmean(growth) * periods_per_year}
        )
    return {"f_star": f_star, "mean": mu, "variance": var, "rows": rows, "n_obs": len(rets)}


# ------------------------------------------------------------------------- bootstrap compare


def sharpe(r: Sequence[float], periods_per_year: int) -> float | None:
    """Annualised Sharpe of :func:`vietquant.analytics.sharpe_ratio` (``None`` if undefined)."""
    return analytics.sharpe_ratio(r, periods_per_year)


def volatility(r: Sequence[float], periods_per_year: int) -> float | None:
    """Annualised sample volatility (``None`` if undefined or flat)."""
    return analytics.annualized_volatility(r, periods_per_year)


def max_drawdown(r: Sequence[float], periods_per_year: int = 1) -> float:
    """Depth of the compounded path (non-positive fraction); ``periods_per_year`` is unused."""
    return analytics.max_drawdown(analytics.equity_from_returns(r))[0]


def total_return(r: Sequence[float], periods_per_year: int = 1) -> float:
    return analytics.equity_from_returns(r)[-1] - 1.0


# metric -> (function(returns, periods_per_year), higher_is_better).  A statistic that is
# undefined on a bootstrap resample (a flat series) counts as 0.0 in the comparison only.
METRICS: dict[str, tuple[Callable[[Sequence[float], int], float | None], bool]] = {
    "sharpe": (sharpe, True),
    "volatility": (volatility, False),
    "max_drawdown": (max_drawdown, True),  # negative numbers: closer to zero is better
    "total_return": (total_return, True),
}


def paired_bootstrap(
    base: Sequence[float],
    treat: Sequence[float],
    *,
    metric: str,
    seed: int,
    periods_per_year: int,
    n_boot: int = 400,
    block: int = 10,
) -> dict:
    """Probability that ``treat`` beats ``base`` on ``metric`` under a paired block bootstrap.

    ``periods_per_year`` annualises Sharpe and volatility; take it from the trials being
    compared (:func:`vietquant.analytics.infer_periods_per_year`), not from a constant.  The
    resampling is the circular block bootstrap of
    :func:`vietquant.stats.overfitting.sharpe_difference_test`, which gives a studentised p-value
    for a Sharpe difference.
    """
    metric_fn, higher = METRICS[metric]

    def fn(r: Sequence[float]) -> float:
        value = metric_fn(r, periods_per_year)
        return 0.0 if value is None else value

    n = len(base)
    wins = 0
    diffs: list[float] = []
    for starts in _circular_block_starts(n, block, n_boot, seed):
        idx = [(start + j) % n for start in starts for j in range(block)][:n]
        a = fn([base[i] for i in idx])
        b = fn([treat[i] for i in idx])
        diffs.append(b - a)
        wins += (b > a) if higher else (b < a)
    base_v, treat_v = fn(base), fn(treat)
    diffs.sort()
    return {
        "metric": metric,
        "base": base_v,
        "treat": treat_v,
        "diff": treat_v - base_v,
        "p_better": wins / n_boot,
        "ci_low": diffs[int(0.025 * n_boot)],
        "ci_high": diffs[int(0.975 * n_boot) - 1],
        "n_boot": n_boot,
        "n_obs": n,
    }
