"""Event study: average and cumulative abnormal returns around dated events.

For each event the first bar at or after the event timestamp is offset 0 (so an announcement made
after the close should be stamped with the next session's date).  Returns are simple
close-to-close returns.  Abnormal return ``AR_k`` at offset ``k`` is the stock's return minus an
expected return from one of three models:

* ``"market_adjusted"``: the benchmark's return (no estimation window);
* ``"mean_adjusted"``: the stock's own mean return over the estimation window;
* ``"market_model"``: ``alpha + beta * benchmark`` fitted by OLS over the estimation window.

``CAR_k`` is the sum of ``AR_j`` from the first window offset through ``k``.  Standard errors and
t-statistics are cross-sectional (across events); confidence intervals are percentile bootstrap
intervals of the mean CAR from resampling whole events, seeded for reproducibility.

Vietnam: the HOSE/HNX daily price band truncates the day-0 reaction, so prefer windows that
extend a few sessions after the event.  Pass price series that already contain only trading
sessions (offsets count bars) and skip suspended days upstream.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from vietquant.core.domain import to_ns
from vietquant.features.panel import average_ranks
from vietquant.stats import t_sf
from vietquant.tables import Table

__all__ = ["EventStudyResult", "event_study"]

_MODELS = ("market_adjusted", "mean_adjusted", "market_model")
_MIN_ESTIMATION = 5
Prices = Mapping[str, tuple[Sequence[int], Sequence[float]]]


@dataclass(frozen=True, slots=True)
class EventStudyResult:
    """Result of :func:`event_study`.

    ``table``: ``group, offset, avg_ar, ar_t_stat, car, se, t_stat, p_value, ci_low, ci_high,
    n`` (one row per group and offset; ``car`` is the mean cumulative abnormal return).
    ``events``: ``symbol, ts, group, car`` for every event used (``car`` over the whole window).
    ``skipped``: ``[(symbol, ts, reason)]`` for events that could not be measured.
    """

    table: Table
    events: Table
    skipped: tuple[tuple[str, object, str], ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (timestamps as ISO text)."""

        def plain(table: Table) -> dict[str, list[object]]:
            return {
                k: [v.isoformat() if isinstance(v, datetime) else v for v in col]
                for k, col in table.to_dict().items()
            }

        return {
            "table": plain(self.table),
            "events": plain(self.events),
            "skipped": [
                [s, t.isoformat() if isinstance(t, datetime) else t, r] for s, t, r in self.skipped
            ],
        }


def _ns(value: object) -> int:
    if isinstance(value, datetime):
        return to_ns(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError(f"event timestamps must be aware datetimes or integer ns, got {value!r}")


def _returns(prices: Sequence[float]) -> list[float | None]:
    out: list[float | None] = [None]
    for a, b in zip(prices, prices[1:], strict=False):
        out.append(b / a - 1.0 if a > 0.0 else None)
    return out


def _ols(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float] | None:
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return None
    beta = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
    return my - beta * mx, beta


def _mean_se(values: Sequence[float]) -> tuple[float, float | None]:
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return mean, None
    se = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1) / n)
    # returns that agree up to rounding have no spread to test: 1e-17 is not a standard error
    return mean, 0.0 if se <= max(1e-12, 1e-9 * abs(mean)) else se


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def _abnormal(
    returns: Sequence[float | None],
    bench: Sequence[float | None] | None,
    i0: int,
    window: tuple[int, int],
    estimation: tuple[int, int],
    model: str,
) -> list[float] | str:
    """Abnormal returns for offsets ``window[0]..window[1]`` or a reason string."""
    lo, hi = window
    if i0 + lo < 1 or i0 + hi >= len(returns):
        return "window outside the price history"
    rets = returns[i0 + lo : i0 + hi + 1]
    if any(r is None for r in rets):
        return "missing price in the window"
    stock = [float(r) for r in rets]  # type: ignore[arg-type]
    expected: list[float]
    if model == "mean_adjusted" or model == "market_model":
        e0, e1 = estimation
        if i0 + e0 < 1:
            return "estimation window outside the price history"
        est = returns[i0 + e0 : i0 + e1 + 1]
        if len(est) < _MIN_ESTIMATION or any(r is None for r in est):
            return "estimation window too short or incomplete"
        est_f = [float(r) for r in est]  # type: ignore[arg-type]
        if model == "mean_adjusted":
            expected = [math.fsum(est_f) / len(est_f)] * len(stock)
            return [s - e for s, e in zip(stock, expected, strict=True)]
    if bench is None:
        return "no benchmark"
    brets = bench[i0 + lo : i0 + hi + 1]
    if any(b is None for b in brets):
        return "benchmark missing on a window date"
    b_win = [float(b) for b in brets]  # type: ignore[arg-type]
    if model == "market_adjusted":
        return [s - b for s, b in zip(stock, b_win, strict=True)]
    b_est = bench[i0 + estimation[0] : i0 + estimation[1] + 1]
    if any(b is None for b in b_est):
        return "benchmark missing in the estimation window"
    fit = _ols([float(b) for b in b_est], est_f)  # type: ignore[arg-type]
    if fit is None:
        return "benchmark is constant in the estimation window"
    alpha, beta = fit
    return [s - alpha - beta * b for s, b in zip(stock, b_win, strict=True)]


def event_study(
    events: Table,
    prices: Prices,
    *,
    window: tuple[int, int] = (-5, 20),
    benchmark: tuple[Sequence[int], Sequence[float]] | None = None,
    model: str = "market_adjusted",
    estimation: tuple[int, int] = (-130, -31),
    by_quantile: str | None = None,
    quantiles: int = 3,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
) -> EventStudyResult:
    """Average abnormal return (AR) and cumulative abnormal return (CAR) around events.

    ``events`` has columns ``symbol`` and ``ts`` (aware datetime or integer ns).  ``prices`` is
    ``{symbol: (timestamps_ns, closes)}`` as for :func:`vietquant.analytics.forward_returns`;
    ``benchmark`` is one such ``(timestamps_ns, closes)`` pair, aligned to each stock by
    timestamp.  ``window=(a, b)`` measures offsets ``a..b`` inclusive around offset 0;
    ``estimation=(e0, e1)`` is the estimation window for ``mean_adjusted`` and ``market_model``
    (it must end before ``a``).  ``by_quantile`` names an events column; events are split into
    ``quantiles`` buckets of that value (``q1`` = lowest) in addition to the ``all`` group.

    ``table`` has one row per group and offset with the mean AR, its t-statistic, the mean CAR,
    its cross-sectional standard error, t-statistic, two-sided p-value (``n - 1`` degrees of
    freedom), the bootstrap ``1 - alpha`` percentile interval (``n_boot`` resamples of whole
    events, seeded) and ``n``.  Events that cannot be measured are listed in ``skipped``; when
    none can be measured the ``ValueError`` names the first five reasons.
    """
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}")
    if "symbol" not in events or "ts" not in events:
        raise ValueError("events needs columns 'symbol' and 'ts'")
    lo, hi = window
    if lo > hi:
        raise ValueError("window must be (start, end) with start <= end")
    if model != "mean_adjusted" and benchmark is None:
        raise ValueError(f"model {model!r} needs a benchmark")
    if model != "market_adjusted" and not estimation[0] <= estimation[1] < lo:
        raise ValueError("estimation must be (e0, e1) with e0 <= e1 < window start")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_boot < 10:
        raise ValueError("n_boot must be at least 10")
    if by_quantile is not None:
        if by_quantile not in events:
            raise ValueError(f"events has no column {by_quantile!r}")
        if isinstance(quantiles, bool) or not isinstance(quantiles, int) or quantiles < 2:
            raise ValueError("quantiles must be an integer >= 2")

    bench_by_ts: dict[int, float | None] | None = None
    bench_stamps: Sequence[int] = ()
    if benchmark is not None:
        bench_stamps = benchmark[0]
        bench_by_ts = dict(zip(bench_stamps, _returns(benchmark[1]), strict=True))
    cache: dict[str, tuple[Sequence[int], list[float | None], list[float | None] | None]] = {}

    def series(symbol: str):
        if symbol not in cache:
            stamps, closes = prices[symbol]
            if len(stamps) != len(closes):
                raise ValueError(f"prices for {symbol!r}: timestamps and closes differ in length")
            rets = _returns(closes)
            bench = None if bench_by_ts is None else [bench_by_ts.get(t) for t in stamps]
            cache[symbol] = (stamps, rets, bench)
        return cache[symbol]

    sort_values = list(events[by_quantile]) if by_quantile else [None] * len(events)
    rows: list[tuple[str, object, Any, list[float]]] = []
    skipped: list[tuple[str, object, str]] = []
    for symbol, ts, value in zip(events["symbol"], events["ts"], sort_values, strict=True):
        symbol = str(symbol)
        if symbol not in prices:
            skipped.append((symbol, ts, "no prices for symbol"))
            continue
        stamps, rets, bench = series(symbol)
        i0 = bisect_left(stamps, _ns(ts))
        if i0 >= len(stamps):
            skipped.append((symbol, ts, "event after the last bar"))
            continue
        result = _abnormal(rets, bench, i0, (lo, hi), estimation, model)
        if isinstance(result, str):
            skipped.append((symbol, ts, result))
            continue
        rows.append((symbol, ts, value, result))
    if not rows:
        reasons = "; ".join(
            f"{s} at {t.isoformat() if isinstance(t, datetime) else t}: {r}"
            for s, t, r in skipped[:5]
        )
        more = f"; and {len(skipped) - 5} more" if len(skipped) > 5 else ""
        raise ValueError(f"no event could be measured: {reasons or 'no events given'}{more}")

    groups: list[tuple[str, list[int]]] = [("all", list(range(len(rows))))]
    if by_quantile is not None:
        usable = [k for k, r in enumerate(rows) if isinstance(r[2], int | float) and r[2] == r[2]]
        ranks = average_ranks([float(rows[k][2]) for k in usable])
        buckets: dict[int, list[int]] = {q: [] for q in range(1, quantiles + 1)}
        for k, rank in zip(usable, ranks, strict=True):
            buckets[min(quantiles, int((rank - 1.0) / len(usable) * quantiles) + 1)].append(k)
        groups += [(f"q{q}", members) for q, members in buckets.items() if members]

    ars = [r[3] for r in rows]
    cars = [[*_cumsum(a)] for a in ars]
    rng = random.Random(seed)
    table_rows: list[dict[str, object]] = []
    group_of: dict[int, str] = {}
    for name, members in groups:
        if name != "all":
            for k in members:
                group_of[k] = name
        table_rows.extend(_group_rows(name, members, ars, cars, lo, alpha, n_boot, rng))
    columns = [
        "group", "offset", "avg_ar", "ar_t_stat", "car", "se", "t_stat", "p_value",
        "ci_low", "ci_high", "n",
    ]  # fmt: skip
    events_table = Table(
        {
            "symbol": [r[0] for r in rows],
            "ts": [r[1] for r in rows],
            "group": [group_of.get(k, "all") for k in range(len(rows))],
            "car": [c[-1] for c in cars],
        },
        name="event_study_events",
    )
    return EventStudyResult(
        table=Table.from_rows(table_rows, columns, name="event_study"),
        events=events_table,
        skipped=tuple(skipped),
    )


def _cumsum(values: Sequence[float]) -> list[float]:
    out: list[float] = []
    total = 0.0
    for v in values:
        total += v
        out.append(total)
    return out


def _group_rows(
    name: str,
    members: Sequence[int],
    ars: Sequence[Sequence[float]],
    cars: Sequence[Sequence[float]],
    first_offset: int,
    alpha: float,
    n_boot: int,
    rng: random.Random,
) -> list[dict[str, object]]:
    n = len(members)
    width = len(ars[0])
    boot_means: list[list[float]] = []
    if n >= 2:
        for _ in range(n_boot):
            picks = rng.choices(members, k=n)
            sums = [0.0] * width
            for k in picks:
                sums = [s + c for s, c in zip(sums, cars[k], strict=True)]
            boot_means.append([s / n for s in sums])
    out: list[dict[str, object]] = []
    for j in range(width):
        ar_mean, ar_se = _mean_se([ars[k][j] for k in members])
        car_mean, car_se = _mean_se([cars[k][j] for k in members])
        row: dict[str, object] = {
            "group": name,
            "offset": first_offset + j,
            "avg_ar": ar_mean,
            "ar_t_stat": ar_mean / ar_se if ar_se else None,
            "car": car_mean,
            "se": car_se,
            "t_stat": None,
            "p_value": None,
            "ci_low": None,
            "ci_high": None,
            "n": n,
        }
        if car_se:
            t = car_mean / car_se
            row["t_stat"] = t
            row["p_value"] = min(1.0, 2.0 * t_sf(abs(t), n - 1))
        if boot_means:
            draws = sorted(b[j] for b in boot_means)
            row["ci_low"] = _quantile(draws, alpha / 2.0)
            row["ci_high"] = _quantile(draws, 1.0 - alpha / 2.0)
        out.append(row)
    return out
