"""Chart-ready series derived from runs: pure functions on plain numbers and lists.

These feed the dashboard payloads (:mod:`vietquant.lab`) and the static SVG charts
(:mod:`vietquant.viz.svg`).  Timestamps in are integer UTC nanoseconds; timestamps out are
epoch milliseconds, the resolution used by browser charts.  Nothing here knows about the
backtest engine, so every function can be checked against hand-built inputs.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from statistics import NormalDist
from typing import Any

from vietquant import analytics as va

__all__ = [
    "allocation",
    "annual_returns",
    "cost_series",
    "maker_decomposition",
    "qq_points",
    "rolling_beta_correlation",
    "spread_histogram",
    "symbol_contribution",
    "trade_table",
    "volume_profile",
    "worst_drawdowns",
]

_NS_PER_MS = 1_000_000
_NS_PER_DAY = 86_400 * 1_000_000_000
MAX_TRADES = 5_000


def _ms(ts_ns: int) -> int:
    return ts_ns // _NS_PER_MS


# --------------------------------------------------------------------------- drawdowns


def worst_drawdowns(ts_ns: Sequence[int], equity: Sequence[float], n: int = 5) -> list[dict]:
    """The ``n`` deepest drawdown episodes, deepest first.

    An episode starts at the last peak before equity falls below it and ends at the first
    sample back at or above that peak (``recovery`` is ``None`` while still under water).
    ``depth`` is the non-positive fall from the peak to the trough; ``length`` counts
    samples from the peak to the recovery (or to the last sample if unrecovered).
    """
    if len(ts_ns) != len(equity):
        raise ValueError("timestamps and equity must have equal length")
    episodes: list[dict] = []
    peak_index = 0
    trough_index = 0
    under = False
    for i, value in enumerate(equity):
        if value >= equity[peak_index]:
            if under:
                episodes.append(_episode(ts_ns, equity, peak_index, trough_index, i))
                under = False
            peak_index = trough_index = i
        else:
            if not under:
                under = True
                trough_index = i
            elif value < equity[trough_index]:
                trough_index = i
    if under:
        episodes.append(_episode(ts_ns, equity, peak_index, trough_index, None))
    episodes.sort(key=lambda e: (e["depth"], e["start"]))
    return episodes[: max(0, n)]


def _episode(
    ts_ns: Sequence[int], equity: Sequence[float], peak: int, trough: int, recovery: int | None
) -> dict:
    top = equity[peak]
    end = len(equity) - 1 if recovery is None else recovery
    return {
        "start": _ms(ts_ns[peak]),
        "trough": _ms(ts_ns[trough]),
        "recovery": None if recovery is None else _ms(ts_ns[recovery]),
        "depth": equity[trough] / top - 1.0 if top > 0.0 else -1.0,
        "length": end - peak,
    }


# --------------------------------------------------------------------------- annual returns


def annual_returns(
    ts_ns: Sequence[int],
    equity: Sequence[float],
    benchmark: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Calendar-year (UTC) returns from year-end values; the first year starts at ``[0]``.

    Years with a non-positive base value have a ``None`` return.
    """
    if len(ts_ns) != len(equity) or (benchmark is not None and len(benchmark) != len(equity)):
        raise ValueError("timestamps, equity and benchmark must have equal length")
    years: list[int] = []
    last_index: list[int] = []
    for i, stamp in enumerate(ts_ns):
        year = datetime.fromtimestamp(stamp // 1_000_000_000, UTC).year
        if years and years[-1] == year:
            last_index[-1] = i
        else:
            years.append(year)
            last_index.append(i)

    def returns(values: Sequence[float]) -> list[float | None]:
        out: list[float | None] = []
        base = values[0] if values else 0.0
        for index in last_index:
            end = values[index]
            out.append(end / base - 1.0 if base > 0.0 else None)
            base = end
        return out

    return {
        "years": years,
        "strategy": returns(equity),
        "benchmark": None if benchmark is None else returns(benchmark),
    }


# --------------------------------------------------------------------------- rolling stats


def rolling_beta_correlation(
    returns: Sequence[float], benchmark: Sequence[float], window: int
) -> tuple[list[float | None], list[float | None]]:
    """Rolling OLS beta and Pearson correlation of ``returns`` to ``benchmark``.

    The result is aligned to a series one sample longer than the returns (a leading
    ``None``), and is ``None`` until ``window`` returns exist or where a variance is zero.
    """
    if len(returns) != len(benchmark):
        raise ValueError("returns and benchmark must have equal length")
    if window < 2:
        raise ValueError("window must be at least 2")

    def prefix(values: list[float]) -> list[float]:
        out = [0.0]
        for value in values:
            out.append(out[-1] + value)
        return out

    sx = prefix(list(benchmark))
    sy = prefix(list(returns))
    sxx = prefix([x * x for x in benchmark])
    syy = prefix([y * y for y in returns])
    sxy = prefix([x * y for x, y in zip(benchmark, returns, strict=True)])
    beta: list[float | None] = [None]
    corr: list[float | None] = [None]
    for end in range(1, len(returns) + 1):
        start = end - window
        if start < 0:
            beta.append(None)
            corr.append(None)
            continue
        mx = (sx[end] - sx[start]) / window
        my = (sy[end] - sy[start]) / window
        var_x = (sxx[end] - sxx[start]) / window - mx * mx
        var_y = (syy[end] - syy[start]) / window - my * my
        cov = (sxy[end] - sxy[start]) / window - mx * my
        scale = max(sxx[end] - sxx[start], 1e-300) / window
        if var_x <= 1e-12 * scale:
            beta.append(None)
            corr.append(None)
            continue
        beta.append(cov / var_x)
        corr.append(max(-1.0, min(1.0, cov / math.sqrt(var_x * var_y))) if var_y > 0.0 else None)
    return beta, corr


# --------------------------------------------------------------------------- allocation


def allocation(
    times: Sequence[int],
    symbols: Sequence[str],
    values: Sequence[Sequence[float]],
    top: int = 8,
) -> dict[str, Any]:
    """Weights of the ``top`` symbols by mean absolute weight, the rest summed as ``Other``.

    ``values`` is time-major like the ``weights`` payload section.
    """
    if top < 1:
        raise ValueError("top must be positive")
    if len(values) != len(times) or any(len(row) != len(symbols) for row in values):
        raise ValueError("values must be time-major with one column per symbol")
    mean_abs = [
        math.fsum(abs(row[k]) for row in values) / max(1, len(values)) for k in range(len(symbols))
    ]
    order = sorted(range(len(symbols)), key=lambda k: (-mean_abs[k], symbols[k]))
    keep = order[:top]
    rest = order[top:]
    names = [symbols[k] for k in keep]
    rows = [[row[k] for k in keep] for row in values]
    if rest:
        names.append("Other")
        for row, source in zip(rows, values, strict=True):
            row.append(math.fsum(source[k] for k in rest))
    return {"t": list(times), "symbols": names, "values": rows}


# --------------------------------------------------------------------------- trades


def symbol_contribution(
    fills: Sequence[Mapping[str, Any]], last_prices: Mapping[str, float]
) -> dict[str, list]:
    """Profit and loss per symbol, largest first: cash flow net of fees, open size marked.

    ``fills`` carry ``symbol, side, quantity, price, fee`` and an optional ``multiplier``.
    ``last_prices`` marks whatever quantity is still open at the end.
    """
    cash: dict[str, float] = {}
    held: dict[str, float] = {}
    multipliers: dict[str, float] = {}
    for fill in fills:
        symbol = str(fill["symbol"])
        multiplier = float(fill.get("multiplier", 1.0))
        sign = 1.0 if str(getattr(fill["side"], "value", fill["side"])).lower() == "buy" else -1.0
        quantity = float(fill["quantity"])
        cash[symbol] = (
            cash.get(symbol, 0.0)
            - sign * quantity * float(fill["price"]) * multiplier
            - float(fill.get("fee", 0.0))
        )
        held[symbol] = held.get(symbol, 0.0) + sign * quantity
        multipliers[symbol] = multiplier
    pnl = {
        symbol: cash[symbol]
        + held[symbol] * float(last_prices.get(symbol, 0.0)) * multipliers[symbol]
        for symbol in cash
    }
    order = sorted(pnl, key=lambda s: (-pnl[s], s))
    return {"symbols": order, "pnl": [pnl[s] for s in order]}


def trade_table(fills: Sequence[Mapping[str, Any]], limit: int = MAX_TRADES) -> dict[str, list]:
    """Closed round trips as parallel columns (the most recent ``limit``, by exit time)."""
    trips = va.round_trips(fills)
    trips.sort(key=lambda t: (t["exit_ts_ns"], t["entry_ts_ns"], t["symbol"]))
    trips = trips[-limit:] if limit else []
    return {
        "symbol": [str(t["symbol"]) for t in trips],
        "direction": [str(t["direction"]) for t in trips],
        "entry": [_ms(int(t["entry_ts_ns"])) for t in trips],  # type: ignore[call-overload]
        "exit": [_ms(int(t["exit_ts_ns"])) for t in trips],  # type: ignore[call-overload]
        "holding": [
            (int(t["exit_ts_ns"]) - int(t["entry_ts_ns"])) / _NS_PER_DAY  # type: ignore[call-overload]
            for t in trips
        ],
        "pnl": [float(t["pnl"]) for t in trips],  # type: ignore[arg-type]
        "ret": [float(t["return"]) for t in trips],  # type: ignore[arg-type]
    }


def cost_series(
    ts_ns: Sequence[int], equity: Sequence[float], fills: Sequence[Mapping[str, Any]]
) -> tuple[list[float], list[float]]:
    """Per-sample traded notional over equity, and cumulative fees, aligned to ``ts_ns``.

    A fill belongs to the first sample at or after its timestamp; fills after the last
    sample are counted in the last one.
    """
    if len(ts_ns) != len(equity):
        raise ValueError("timestamps and equity must have equal length")
    notional = [0.0] * len(ts_ns)
    fees = [0.0] * len(ts_ns)
    if ts_ns:
        for fill in fills:
            i = min(bisect_left(ts_ns, int(fill["ts_ns"])), len(ts_ns) - 1)
            notional[i] += (
                abs(float(fill["quantity"]))
                * float(fill["price"])
                * float(fill.get("multiplier", 1.0))
            )
            fees[i] += float(fill.get("fee", 0.0))
    turnover = [n / e if e > 0.0 else 0.0 for n, e in zip(notional, equity, strict=True)]
    cumulative: list[float] = []
    total = 0.0
    for fee in fees:
        total += fee
        cumulative.append(total)
    return turnover, cumulative


# --------------------------------------------------------------------------- distributions


def qq_points(returns: Sequence[float], max_points: int = 200) -> dict[str, list[float]] | None:
    """Standardised sample quantiles against normal quantiles, for a QQ plot.

    ``None`` when there are fewer than 3 returns or no dispersion.
    """
    n = len(returns)
    if n < 3:
        return None
    mean = math.fsum(returns) / n
    sd = math.sqrt(math.fsum((r - mean) ** 2 for r in returns) / (n - 1))
    if sd <= 1e-12 * (abs(mean) + 1e-300):
        return None
    ordered = sorted(returns)
    normal = NormalDist()
    count = min(n, max_points)
    picks = sorted({round(k * (n - 1) / (count - 1)) for k in range(count)}) if count > 1 else [0]
    return {
        "theoretical": [normal.inv_cdf((i + 0.5) / n) for i in picks],
        "sample": [(ordered[i] - mean) / sd for i in picks],
    }


# --------------------------------------------------------------------------- order book


def volume_profile(
    trades: Sequence[Mapping[str, Any]], tick: float, max_bins: int = 80
) -> dict[str, list[float]]:
    """Traded quantity by price bucket, split by aggressor side.

    Buckets are whole multiples of ``tick`` (widened to keep at most ``max_bins``); the
    reported ``price`` is the bucket's lower edge.
    """
    if not tick > 0.0:
        raise ValueError("tick must be positive")
    if not trades:
        return {"price": [], "buy": [], "sell": []}
    lo = min(float(t["price"]) for t in trades)
    hi = max(float(t["price"]) for t in trades)
    span = round((hi - lo) / tick) + 1
    width = max(1, math.ceil(span / max_bins))
    origin = math.floor(lo / tick + 1e-9)
    buy: dict[int, float] = {}
    sell: dict[int, float] = {}
    for trade in trades:
        bucket = (math.floor(float(trade["price"]) / tick + 1e-9) - origin) // width
        side = buy if trade["side"] == "buy" else sell
        side[bucket] = side.get(bucket, 0.0) + float(trade["qty"])
    last = max([*buy, *sell])
    return {
        "price": [round((origin + k * width) * tick, 10) for k in range(last + 1)],
        "buy": [buy.get(k, 0.0) for k in range(last + 1)],
        "sell": [sell.get(k, 0.0) for k in range(last + 1)],
    }


def spread_histogram(spreads: Sequence[float | None], tick: float) -> dict[str, list]:
    """Distribution of the quoted spread in whole ticks (the top bucket is open ended)."""
    if not tick > 0.0:
        raise ValueError("tick must be positive")
    counts: dict[int, int] = {}
    for spread in spreads:
        if spread is None or not math.isfinite(spread) or spread < 0.0:
            continue
        key = max(1, round(spread / tick))
        counts[min(key, 20)] = counts.get(min(key, 20), 0) + 1
    if not counts:
        return {"ticks": [], "count": []}
    ticks = list(range(1, max(counts) + 1))
    return {"ticks": ticks, "count": [counts.get(k, 0) for k in ticks]}


def maker_decomposition(
    report_ns: Sequence[int],
    pnl: Sequence[float],
    fills: Sequence[Mapping[str, Any]],
    snapshot_ns: Sequence[int],
    snapshot_mid: Sequence[float | None],
) -> tuple[list[float], list[float]]:
    """Cumulative spread capture and the inventory / mark-to-market remainder.

    Each fill earns ``±(mid - price) * qty`` (``+`` for a maker buy) against the mid of the
    latest snapshot at or before it; the remainder ``pnl - spread capture`` is what
    inventory carried through price moves earned.  Both are aligned to ``report_ns``.
    """
    if len(report_ns) != len(pnl) or len(snapshot_ns) != len(snapshot_mid):
        raise ValueError("report and snapshot columns must have equal length")
    events: list[tuple[int, float]] = []
    for fill in fills:
        stamp = int(fill["ts_ns"])
        index = bisect_right(snapshot_ns, stamp) - 1
        mid = None
        while index >= 0 and mid is None:
            mid = snapshot_mid[index]
            index -= 1
        if mid is None:
            continue
        sign = 1.0 if fill["side"] == "buy" else -1.0
        events.append((stamp, sign * (mid - float(fill["price"])) * float(fill["qty"])))
    events.sort()
    capture: list[float] = []
    total = 0.0
    cursor = 0
    for stamp in report_ns:
        while cursor < len(events) and events[cursor][0] <= stamp:
            total += events[cursor][1]
            cursor += 1
        capture.append(total)
    return capture, [p - c for p, c in zip(pnl, capture, strict=True)]
