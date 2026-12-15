"""Built-in statistical analyses of the ask engine (stdlib only, deterministic).

These cover the questions that are not strategy backtests: calendar seasonality, return
autocorrelation, volatility regimes, price-band limit hits and Kelly sizing, plus the paired
block bootstrap used to compare two strategies.  Every function takes plain floats and returns
plain JSON-safe dicts; the executor decides what a result means for the verdict.

Honest limits: p-values use the normal approximation to Welch's t (fine from about 30
observations per group); events from different symbols on the same day are pooled, so they are
not independent; classifying a day as high or low volatility uses the sample median, which is
descriptive and not a tradable rule.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from statistics import NormalDist

from vietquant import analytics
from vietquant.data.bars import MarketData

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
    stamps: Sequence[int], rets: Sequence[float], *, effect: str, value: int | None, named: bool
) -> dict:
    """Mean return inside each bucket versus all other days.

    ``named`` tests one pre-stated bucket one-sided (higher inside); otherwise the strongest of
    ``k`` buckets is tested two-sided and its p-value is multiplied by ``k`` (Bonferroni).
    """
    flags = _bucket_flags(stamps, effect, value)
    rows, series = [], {}
    for label, inside in flags.items():
        a = [r for r, k in zip(rets, inside, strict=True) if k]
        b = [r for r, k in zip(rets, inside, strict=True) if not k]
        t, p1 = welch(a, b)
        rows.append(
            {
                "bucket": label,
                "n": len(a),
                "mean": statistics.fmean(a) if a else 0.0,
                "rest_mean": statistics.fmean(b) if b else 0.0,
                "t": t,
                "p_one_sided": p1,
                "p_two_sided": min(1.0, 2 * min(p1, 1 - p1)),
            }
        )
        series[label] = _timed(stamps, rets, inside)
    k = len(rows)
    best = max(rows, key=lambda r: abs(r["t"]) if not named else r["t"])
    p = best["p_one_sided"] if named else min(1.0, k * best["p_two_sided"])
    return {
        "effect": effect,
        "named": named,
        "k": k,
        "buckets": rows,
        "best": best,
        "p_adjusted": p,
        "min_group": min(r["n"] for r in rows),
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
    """Autocorrelation of ``rets`` (or its absolute value / square) at ``lag``."""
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
    den = sum((v - m) ** 2 for v in x)
    num = sum((x[i] - m) * (x[i - lag] - m) for i in range(lag, n))
    rho = num / den if den > 0 else 0.0
    t = rho * math.sqrt(n)
    return {
        "rho": rho,
        "t": t,
        "p_two_sided": min(1.0, 2 * (1 - _N.cdf(abs(t)))),
        "n_obs": n,
        "lag": lag,
        "transform": transform,
    }


# ------------------------------------------------------------------------- limit hits


def limit_hits(data: MarketData, *, band: float, side: str, horizon: int) -> dict:
    """Forward ``horizon``-day return after a close within 2% of the daily price band.

    A hit is a close-to-close move of at least ``0.98 * band`` in ``side`` (up or down).
    Compared with the forward return on all other symbol-days (Welch, one-sided in the
    continuation direction: higher after up hits, lower after down hits).
    """
    after: list[float] = []
    other: list[float] = []
    timed: dict[int, list[float]] = {}
    threshold = 0.98 * band
    for symbol in data.symbols:
        stamps, closes = data.series(symbol, "close")
        for i in range(1, len(closes) - horizon):
            ret = float(closes[i] / closes[i - 1] - 1)
            fwd = float(closes[i + horizon] / closes[i] - 1)
            hit = ret >= threshold if side == "up" else ret <= -threshold
            if hit:
                after.append(fwd)
                timed.setdefault(stamps[i + 1], []).append(fwd / horizon)
            else:
                other.append(fwd)
    if side == "up":
        t, p = welch(after, other)
    else:
        t, p = welch(other, after)
    return {
        "side": side,
        "horizon": horizon,
        "band": band,
        "n_events": len(after),
        "mean_after": statistics.fmean(after) if after else 0.0,
        "mean_other": statistics.fmean(other) if other else 0.0,
        "t": t,
        "p_one_sided": p,
        "min_group": len(after),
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
    compared (:func:`vietquant.analytics.infer_periods_per_year`), not from a constant.
    """
    metric_fn, higher = METRICS[metric]

    def fn(r: Sequence[float]) -> float:
        value = metric_fn(r, periods_per_year)
        return 0.0 if value is None else value

    n = len(base)
    rng = random.Random(seed)
    wins = 0
    diffs: list[float] = []
    for _ in range(n_boot):
        idx: list[int] = []
        while len(idx) < n:
            start = rng.randrange(n)
            idx.extend((start + j) % n for j in range(block))
        idx = idx[:n]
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
