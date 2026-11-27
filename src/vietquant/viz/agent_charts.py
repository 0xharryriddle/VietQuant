"""Chart builders for AI agents: runs, datasets, macro series and inline data -> ``SvgChart``.

Every builder is a pure function that returns an :class:`AgentChart` (the chart plus a short
alt text with the numbers a model needs: period, first/last/min/max) and raises ``ValueError``
with an actionable message on bad input.  Output is deterministic (no clock, no randomness).
Titles and axis labels carry units; labels are English.  Only :mod:`vietquant.viz.svg`
primitives are used, so PNG output is the job of :meth:`SvgChart.png`.

Callers pass the *research view* of a dataset (never the sealed segment); these functions draw
whatever they are given.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from vietquant.viz import svg
from vietquant.viz.svg import SvgChart

__all__ = [
    "DATA_KINDS",
    "MAX_HEATMAP_CELLS",
    "MAX_HEATMAP_SIDE",
    "MAX_PNG_PIXELS",
    "MAX_POINTS",
    "MAX_SERIES",
    "RUN_CHARTS",
    "AgentChart",
    "RunSeries",
    "check_png_budget",
    "data_chart",
    "dataset_chart",
    "dataset_chart_names",
    "macro_chart",
    "payload_chart",
    "run_chart",
    "run_chart_names",
    "run_series_from_payload",
    "run_series_from_record",
]

DATA_KINDS = ("line", "area", "bar", "histogram", "scatter", "heatmap")
RUN_CHARTS = ("equity", "drawdown", "returns", "monthly", "exposure", "trades")
MAX_SERIES = 20
MAX_POINTS = 10_000
MAX_HEATMAP_SIDE = 200
MAX_HEATMAP_CELLS = 10_000
MAX_PNG_PIXELS = 6_000_000
MAX_PRICE_SYMBOLS = 8
MAX_CORRELATION_SYMBOLS = 40
_MAX_TEXT = 200
_DRAW_POINTS = 1_500
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_SIDE_COLORS = {
    "light": ("#1a9e5c", "#d6384a", "#aab4bf"),
    "dark": ("#26d07c", "#ff4d5e", "#4a5868"),
}


@dataclass(frozen=True, slots=True)
class AgentChart:
    """A finished chart and a text description a model can read instead of the picture."""

    chart: SvgChart
    alt: str


@dataclass(frozen=True, slots=True)
class RunSeries:
    """The few columns of a backtest the run charts need (from a record or a dashboard payload).

    Times are epoch milliseconds; ``prices`` maps a symbol to ``(times_ms, closes)``;
    ``fills`` are ``(time_ms, symbol, side, price)``; ``monthly`` rows are
    ``{"year", "month", "value"}``.
    """

    label: str
    t: list[int]
    equity: list[float]
    benchmark: list[float] | None
    gross: list[float]
    net: list[float]
    returns: list[float]
    monthly: list[dict[str, float]]
    fills: list[tuple[int, str, str, float]]
    prices: dict[str, tuple[list[int], list[float]]]


# --------------------------------------------------------------------------- small helpers


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _when(ms: float) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, UTC)


def _day(ms: float) -> str:
    return _when(ms).strftime("%Y-%m-%d")


def _num(value: float) -> str:
    a = abs(value)
    if a >= 1000:
        return f"{value:,.0f}"
    if a >= 1:
        return f"{value:.2f}"
    if a == 0:
        return "0"
    return f"{value:.4g}"


def _pct(value: float) -> str:
    return f"{value * 100:+.2f}%"


def _clip_title(text: str, width: int) -> str:
    limit = max(12, (width - 90) // 7)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


def _check_size(width: int, height: int) -> None:
    for name, value, lo, hi in (("width", width, 240, 2000), ("height", height, 160, 1500)):
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")


def check_png_budget(width: int, height: int, scale: float) -> None:
    """Refuse a PNG of more than :data:`MAX_PNG_PIXELS` pixels (``ValueError``)."""
    if isinstance(scale, bool) or not isinstance(scale, int | float) or not 1 <= scale <= 3:
        raise ValueError("scale must be a number in [1, 3]")
    if width * height * scale * scale > MAX_PNG_PIXELS:
        raise ValueError(
            f"a {width}x{height} PNG at scale {scale:g} has more than {MAX_PNG_PIXELS:,} pixels; "
            "lower scale, width or height"
        )


def _check_theme(theme: str) -> None:
    if theme not in ("light", "dark"):
        raise ValueError("theme must be 'light' or 'dark'")


def _describe(
    name: str, labels: Sequence[str], values: Sequence[float | None], fmt: Any = _num
) -> str:
    """``name: first, last, min (at), max (at)`` over the finite values."""
    found = [(i, v) for i, v in enumerate(values) if v is not None and _finite(v)]
    if not found:
        return f"{name}: no finite values."
    lo = min(found, key=lambda p: p[1])
    hi = max(found, key=lambda p: p[1])
    return (
        f"{name}: first {fmt(found[0][1])}, last {fmt(found[-1][1])}, "
        f"min {fmt(lo[1])} ({labels[lo[0]]}), max {fmt(hi[1])} ({labels[hi[0]]})."
    )


def _decimate(columns: Sequence[Sequence[float | None]], limit: int = _DRAW_POINTS) -> list[int]:
    """Indices to draw: every point when short, else per-bucket extremes of every column."""
    n = len(columns[0]) if columns else 0
    if n <= limit:
        return list(range(n))
    size = math.ceil(n / (limit // 2))
    keep = {0, n - 1}
    for start in range(0, n, size):
        stop = min(n, start + size)
        keep.add(start)
        for column in columns:
            window = [(column[i], i) for i in range(start, stop) if column[i] is not None]
            if window:
                keep.add(min(window)[1])
                keep.add(max(window)[1])
    return sorted(keep)


def _pick(values: Sequence[Any], index: Sequence[int]) -> list[Any]:
    return [values[i] for i in index]


# --------------------------------------------------------------------------- run charts


def run_series_from_record(record: Any) -> RunSeries:
    """Columns of a :class:`~vietquant.mcp.registry.RunRecord` (research view prices only)."""
    result = record.result
    t = [ts // 1_000_000 for ts in result.timestamps]
    equity = [float(v) for v in result.equity]
    from vietquant import analytics

    prices: dict[str, tuple[list[int], list[float]]] = {}
    view = record.view
    wanted = {fill.symbol for fill in result.fills}
    for symbol in sorted(wanted):
        if symbol in view.symbols:
            stamps, closes = view.series(symbol, "close")
            prices[symbol] = ([s // 1_000_000 for s in stamps], [float(c) for c in closes])
    return RunSeries(
        label=record.label or record.trial_id,
        t=t,
        equity=equity,
        benchmark=None
        if result.benchmark_equity is None
        else [float(v) for v in result.benchmark_equity],
        gross=[float(v) for v in result.gross_exposure],
        net=[float(v) for v in result.net_exposure],
        returns=list(result.returns()),
        monthly=analytics.monthly_returns(list(result.timestamps), equity) if equity else [],
        fills=[
            (fill.ts_ns // 1_000_000, fill.symbol, fill.side.value, float(fill.price))
            for fill in result.fills
        ],
        prices=prices,
    )


def run_series_from_payload(payload: Mapping[str, Any]) -> RunSeries:
    """Columns of a ``kind = "backtest"`` payload (``vietquant lab backtest --payload``)."""
    if payload.get("kind") != "backtest":
        raise ValueError('payload must be a dashboard payload with kind "backtest"')
    try:
        series = payload["series"]
        t = [int(v) for v in series["t"]]
        equity = [float(v) for v in series["equity"]]
        bench = series.get("benchmark")
        prices = {
            symbol: ([int(v) for v in col["t"]], [float(v) for v in col["c"]])
            for symbol, col in (payload.get("prices") or {}).items()
        }
        return RunSeries(
            label=str(payload.get("title") or "backtest"),
            t=t,
            equity=equity,
            benchmark=None if bench is None else [float(v) for v in bench],
            gross=[float(v) for v in series.get("gross_exposure") or []],
            net=[float(v) for v in series.get("net_exposure") or []],
            returns=[float(v) for v in payload.get("returns") or []],
            monthly=[dict(row) for row in payload.get("monthly_returns") or []],
            fills=[
                (int(f["t"]), str(f["symbol"]), str(f["side"]), float(f["price"]))
                for f in payload.get("fills") or []
            ],
            prices=prices,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"payload is not a backtest dashboard payload: {exc}") from None


def run_chart_names(series: RunSeries) -> list[str]:
    """The run chart names that can be drawn for ``series``."""
    names = ["equity", "drawdown"]
    if len(series.returns) >= 2:
        names.append("returns")
    if series.monthly:
        names.append("monthly")
    if len(series.gross) == len(series.t) and series.t:
        names.append("exposure")
    if _trade_symbol(series) is not None:
        names.append("trades")
    return names


def _trade_symbol(series: RunSeries) -> str | None:
    counts: dict[str, int] = {}
    for _t, symbol, _side, _price in series.fills:
        if symbol in series.prices:
            counts[symbol] = counts.get(symbol, 0) + 1
    if not counts:
        return None
    return min(counts, key=lambda s: (-counts[s], s))


def run_chart(
    record: Any,
    name: str,
    *,
    width: int = 800,
    height: int = 420,
    theme: str = "light",
    title: str | None = None,
) -> AgentChart:
    """Draw ``name`` (one of :data:`RUN_CHARTS`) for a recorded run."""
    return _run_chart(run_series_from_record(record), name, width, height, theme, title)


def payload_chart(
    payload: Mapping[str, Any],
    name: str,
    *,
    width: int = 800,
    height: int = 420,
    theme: str = "light",
    title: str | None = None,
) -> AgentChart:
    """Draw a run chart from a ``kind = "backtest"`` dashboard payload."""
    return _run_chart(run_series_from_payload(payload), name, width, height, theme, title)


def _run_chart(
    s: RunSeries, name: str, width: int, height: int, theme: str, title: str | None
) -> AgentChart:
    _check_size(width, height)
    _check_theme(theme)
    if name not in RUN_CHARTS:
        raise ValueError(f"unknown run chart {name!r}; choose one of {list(RUN_CHARTS)}")
    available = run_chart_names(s)
    if name not in available:
        raise ValueError(f"run chart {name!r} is not available for this run; have {available}")
    if not s.t or len(s.equity) != len(s.t):
        raise ValueError("the run has no equity curve to draw")
    days = [_day(ms) for ms in s.t]
    span = f"{days[0]} to {days[-1]}, {len(s.t)} bars"
    kw = {"width": width, "height": height, "theme": theme}

    def heading(default: str) -> str:
        return _clip_title(title if title else f"{s.label} \u2014 {default}", width)

    if name == "equity":
        columns: dict[str, list[float | None]] = {"strategy": list(s.equity)}
        if s.benchmark is not None and len(s.benchmark) == len(s.t):
            columns["benchmark"] = list(s.benchmark)
        index = _decimate(list(columns.values()))
        chart = svg.line_chart(
            {k: _pick(v, index) for k, v in columns.items()},
            [_when(s.t[i]) for i in index],
            title=heading("equity (account currency)"),
            y_label="equity",
            **kw,
        )
        alt = [f"Equity curve, {span}."]
        alt.append(_describe("Strategy equity", days, s.equity))
        if s.equity[0]:
            alt.append(f"Total return {_pct(s.equity[-1] / s.equity[0] - 1.0)}.")
        if "benchmark" in columns:
            alt.append(_describe("Benchmark equity", days, columns["benchmark"]))
        return AgentChart(chart, " ".join(alt))

    if name == "drawdown":
        from vietquant import analytics

        dd = [v * 100.0 for v in analytics.drawdown_series(s.equity)]
        index = _decimate([dd])
        chart = svg.area_chart(
            {"drawdown": _pick(dd, index)},
            [_when(s.t[i]) for i in index],
            title=heading("drawdown (% below peak)"),
            y_label="% below peak",
            y_format="{:.0f}%",
            colors=[_SIDE_COLORS[theme][1]],
            **kw,
        )
        low = min(range(len(dd)), key=lambda i: dd[i])
        alt = (
            f"Drawdown below the running equity peak, {span}. Maximum drawdown "
            f"{dd[low]:.2f}% on {days[low]}; last {dd[-1]:.2f}%."
        )
        return AgentChart(chart, alt)

    if name == "returns":
        pct = [v * 100.0 for v in s.returns if _finite(v)]
        bins = max(8, min(40, int(math.sqrt(len(pct)) * 1.5)))
        chart = svg.histogram(
            pct,
            bins,
            title=heading("per-bar returns (%)"),
            x_label="return per bar (%)",
            x_format="{:.2f}%",
            **kw,
        )
        mean = sum(pct) / len(pct)
        alt = (
            f"Histogram of {len(pct)} per-bar returns, {span}. Mean {mean:+.3f}%, "
            f"min {min(pct):+.2f}%, max {max(pct):+.2f}%."
        )
        return AgentChart(chart, alt)

    if name == "monthly":
        years = sorted({int(r["year"]) for r in s.monthly})
        cells: dict[tuple[int, int], float] = {
            (int(r["year"]), int(r["month"])): float(r["value"]) for r in s.monthly
        }
        matrix = [[cells.get((y, m)) for m in range(1, 13)] for y in years]
        chart = svg.heatmap(
            matrix,
            [str(y) for y in years],
            list(_MONTHS),
            title=heading("monthly returns (%)"),
            width=width,
            height=max(160, min(height, 70 + 44 * len(years))),
            value_format="{:.1%}",
            theme=theme,
        )
        known = [(k, v) for k, v in cells.items() if _finite(v)]
        best = max(known, key=lambda kv: kv[1])
        worst = min(known, key=lambda kv: kv[1])
        alt = (
            f"Monthly returns heatmap, {years[0]} to {years[-1]}, {len(known)} months. "
            f"Best {_pct(best[1])} ({best[0][0]}-{best[0][1]:02d}), "
            f"worst {_pct(worst[1])} ({worst[0][0]}-{worst[0][1]:02d}); "
            f"{sum(v > 0 for _k, v in known)} up months."
        )
        return AgentChart(chart, alt)

    if name == "exposure":
        gross = [g / e * 100.0 if e else None for g, e in zip(s.gross, s.equity, strict=True)]
        net = [n / e * 100.0 if e else None for n, e in zip(s.net, s.equity, strict=True)]
        index = _decimate([gross, net])
        chart = svg.line_chart(
            {"gross": _pick(gross, index), "net": _pick(net, index)},
            [_when(s.t[i]) for i in index],
            title=heading("exposure (% of equity)"),
            y_label="% of equity",
            y_format="{:.0f}%",
            **kw,
        )
        alt = (
            f"Exposure as % of equity, {span}. "
            + _describe("Gross exposure", days, gross, lambda v: f"{v:.1f}%")
            + " "
            + _describe("Net exposure", days, net, lambda v: f"{v:.1f}%")
        )
        return AgentChart(chart, alt)

    symbol = _trade_symbol(s)
    assert symbol is not None
    stamps, closes = s.prices[symbol]
    marks = [f for f in s.fills if f[1] == symbol]
    buy, sell, grey = _SIDE_COLORS[theme]
    row = {stamp: i for i, stamp in enumerate(stamps)}
    hits: dict[str, dict[int, float]] = {"buy": {}, "sell": {}}
    for ms, _sym, side, price in marks:
        if ms in row and side in hits:
            hits[side][row[ms]] = price
    index = sorted(set(_decimate([closes], 800)) | set(hits["buy"]) | set(hits["sell"]))
    chart = svg.line_chart(
        {
            "close": _pick(closes, index),
            "buy": [hits["buy"].get(i) for i in index],
            "sell": [hits["sell"].get(i) for i in index],
        },
        [_when(stamps[i]) for i in index],
        colors=[grey, buy, sell],
        title=heading(f"{symbol} trades (dots mark buys and sells)"),
        y_label=f"{symbol} price",
        **kw,
    )
    buys = sum(1 for f in marks if f[2] == "buy")
    alt = (
        f"{symbol} close price (line) with {buys} buy and {len(marks) - buys} sell fills, "
        f"{_day(stamps[0])} to {_day(stamps[-1])}. "
        + _describe(f"{symbol} close", [_day(m) for m in stamps], closes)
    )
    return AgentChart(chart, alt)


# --------------------------------------------------------------------------- dataset charts


def dataset_chart_names(view: Any) -> list[str]:
    """``prices``, ``correlation`` (two or more symbols) and one name per symbol."""
    names = ["prices"]
    if len(view.symbols) >= 2:
        names.append("correlation")
    return names + list(view.symbols)


def dataset_chart(
    view: Any,
    name: str,
    *,
    width: int = 800,
    height: int = 420,
    theme: str = "light",
    title: str | None = None,
) -> AgentChart:
    """Draw ``prices`` (rebased close lines), ``correlation`` or one symbol's close.

    ``view`` is a :class:`~vietquant.data.bars.MarketData`; pass the research view.
    """
    _check_size(width, height)
    _check_theme(theme)
    symbols = list(view.symbols)
    timeline = list(view.timeline)
    if not symbols or not timeline:
        raise ValueError("the dataset has no bars to draw")
    kw = {"width": width, "height": height, "theme": theme}
    span = f"{_day(timeline[0] // 1_000_000)} to {_day(timeline[-1] // 1_000_000)}"

    def heading(default: str) -> str:
        return _clip_title(title if title else default, width)

    if name == "prices":
        shown = symbols[:MAX_PRICE_SYMBOLS]
        columns: dict[str, list[float | None]] = {}
        for symbol in shown:
            stamps, closes = view.series(symbol, "close")
            lookup = dict(zip(stamps, (float(c) for c in closes), strict=True))
            base = float(closes[0])
            columns[symbol] = [lookup[t] / base * 100.0 if t in lookup else None for t in timeline]
        index = _decimate(list(columns.values()))
        chart = svg.line_chart(
            {k: _pick(v, index) for k, v in columns.items()},
            [_when(timeline[i] // 1_000_000) for i in index],
            title=heading("close prices rebased to 100"),
            y_label="close, first bar = 100",
            **kw,
        )
        days = [_day(t // 1_000_000) for t in timeline]
        alt = [
            f"Close prices rebased to 100 at each symbol's first bar, {span}, {len(timeline)} bars."
        ]
        alt += [_describe(sym, days, col) for sym, col in columns.items()]
        if len(symbols) > len(shown):
            alt.append(f"{len(symbols) - len(shown)} more symbols not drawn (limit {len(shown)}).")
        return AgentChart(chart, " ".join(alt))

    if name == "correlation":
        if len(symbols) < 2:
            raise ValueError("correlation needs at least two symbols")
        shown = symbols[:MAX_CORRELATION_SYMBOLS]
        returns: dict[str, dict[int, float]] = {}
        for symbol in shown:
            stamps, closes = view.series(symbol, "close")
            values = [float(c) for c in closes]
            returns[symbol] = {
                stamps[i]: values[i] / values[i - 1] - 1.0 for i in range(1, len(values))
            }
        matrix = [[_corr(returns[a], returns[b]) for b in shown] for a in shown]
        side = max(width, 60 + 26 * len(shown))
        chart = svg.heatmap(
            matrix,
            shown,
            shown,
            title=heading("return correlation (per-bar returns)"),
            width=min(side, 2000),
            height=min(max(height, 70 + 26 * len(shown)), 1500),
            value_format="{:.2f}",
            theme=theme,
        )
        pairs = [
            (matrix[i][j], shown[i], shown[j])
            for i in range(len(shown))
            for j in range(i + 1, len(shown))
            if matrix[i][j] is not None
        ]
        alt = f"Correlation of per-bar returns between {len(shown)} symbols, {span}."
        if pairs:
            hi, lo = max(pairs), min(pairs)
            alt += (
                f" Highest {hi[0]:.2f} ({hi[1]}/{hi[2]}), lowest {lo[0]:.2f} ({lo[1]}/{lo[2]}),"
                f" mean {sum(p[0] for p in pairs) / len(pairs):.2f}."
            )
        return AgentChart(chart, alt)

    if name not in symbols:
        raise ValueError(
            f"unknown dataset chart {name!r}; choose one of {dataset_chart_names(view)}"
        )
    stamps, closes = view.series(name, "close")
    values = [float(c) for c in closes]
    index = _decimate([values])
    chart = svg.line_chart(
        {name: _pick(values, index)},
        [_when(stamps[i] // 1_000_000) for i in index],
        title=heading(f"{name} close (price)"),
        y_label="close price",
        **kw,
    )
    days = [_day(t // 1_000_000) for t in stamps]
    alt = f"{name} close price, {days[0]} to {days[-1]}, {len(values)} bars. " + _describe(
        name, days, values
    )
    return AgentChart(chart, alt)


def _corr(a: Mapping[int, float], b: Mapping[int, float]) -> float | None:
    common = [t for t in a if t in b]
    n = len(common)
    if n < 3:
        return None
    xs = [a[t] for t in common]
    ys = [b[t] for t in common]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


# --------------------------------------------------------------------------- macro chart


def macro_chart(
    meta: Mapping[str, Any],
    points: Sequence[tuple[str, float]],
    *,
    as_of: str | None = None,
    width: int = 800,
    height: int = 420,
    theme: str = "light",
    title: str | None = None,
) -> AgentChart:
    """A line over ``(period-end ISO date, value)`` points; title carries the unit and as-of."""
    _check_size(width, height)
    _check_theme(theme)
    clean = [(d, float(v)) for d, v in points if _finite(v)]
    if not clean:
        raise ValueError("the series has no points to draw (check the period range and as-of)")
    try:
        when = [
            datetime.combine(date.fromisoformat(d[:10]), datetime.min.time(), UTC) for d, _ in clean
        ]
    except ValueError:
        raise ValueError("macro points must be (ISO date, value) pairs") from None
    values = [v for _, v in clean]
    unit = str(meta.get("unit") or "").strip()
    name = str(meta.get("title") or meta.get("id") or "series")
    knowledge = f"as of {as_of}" if as_of else "latest knowledge"
    head = title or f"{name} ({unit or 'no unit'}) \u2014 {knowledge}"
    chart = svg.line_chart(
        {name: values},
        when,
        title=_clip_title(head, width),
        y_label=unit or "value",
        width=width,
        height=height,
        theme=theme,
    )
    labels = [d[:10] for d, _ in clean]
    freq = meta.get("frequency")
    alt = (
        f"{name}, {len(clean)} observations{f' ({freq})' if freq else ''}, "
        f"{labels[0]} to {labels[-1]}, {knowledge}. Unit: {unit or 'none stated'}. "
        + _describe("Values", labels, values)
    )
    return AgentChart(chart, alt)


# --------------------------------------------------------------------------- inline data


def _text(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string")
    if len(value) > _MAX_TEXT:
        raise ValueError(f"{what} must be at most {_MAX_TEXT} characters")
    return value


def _numbers(values: Any, what: str, *, nulls: bool = True) -> list[float | None]:
    if not isinstance(values, list) or not values:
        raise ValueError(f"{what} must be a non-empty list of numbers")
    out: list[float | None] = []
    for v in values:
        if v is None and nulls:
            out.append(None)
        elif _finite(v):
            out.append(float(v))
        else:
            raise ValueError(
                f"{what} must contain only finite numbers" + (" or null" if nulls else "")
            )
    return out


def _axis(x: Any, n: int) -> list[Any] | None:
    """x values: numbers, or ISO dates/datetimes (strings) which become datetimes."""
    if x is None:
        return None
    if not isinstance(x, list) or len(x) != n:
        raise ValueError(f"x must be a list with one entry per point ({n})")
    if all(isinstance(v, str) for v in x):
        out = []
        for v in x:
            try:
                moment = datetime.fromisoformat(v.replace("Z", "+00:00"))
            except ValueError:
                raise ValueError(f"x entry {v!r} is not an ISO date or datetime") from None
            out.append(moment if moment.tzinfo else moment.replace(tzinfo=UTC))
        return out
    if all(_finite(v) for v in x):
        return [float(v) for v in x]
    raise ValueError("x must be all numbers or all ISO date strings")


def _series_map(data: Mapping[str, Any]) -> dict[str, list[float | None]]:
    raw = data.get("series")
    if isinstance(raw, list):
        raw = {"series": raw}
    if not isinstance(raw, dict) or not raw:
        raise ValueError('data.series must be an object {"name": [values...]} (or a list)')
    if len(raw) > MAX_SERIES:
        raise ValueError(f"at most {MAX_SERIES} series are allowed, got {len(raw)}")
    named = {_text(k, "series name"): _numbers(v, f"series {k!r}") for k, v in raw.items()}
    if len({len(v) for v in named.values()}) != 1:
        raise ValueError("all series must have the same length")
    return named


def _check_budget(count: int) -> None:
    if count > MAX_POINTS:
        raise ValueError(f"at most {MAX_POINTS:,} points are allowed in total, got {count:,}")


def data_chart(
    kind: str,
    data: Any,
    *,
    width: int = 800,
    height: int = 420,
    theme: str = "light",
    title: str | None = None,
) -> AgentChart:
    """Draw agent-supplied data.  ``data`` shapes by ``kind`` (all keys but the first optional
    ones are listed in brackets):

    - ``line`` / ``area``: ``{"series": {name: [v, ...]}, ["x": [...]]}``; ``x`` is numbers or
      ISO date strings; ``null`` values leave gaps.
    - ``bar``: ``{"categories": [...], "values": [...]}`` or ``{"categories": [...],
      "series": {...}}``.
    - ``histogram``: ``{"values": [...], ["bins": 1-200]}``.
    - ``scatter``: ``{"x": [...], "y": [...]}``.
    - ``heatmap``: ``{"matrix": [[...]], ["labels": [...] | "rows": [...], "cols": [...]]}``.

    Optional text keys on every kind: ``title``, ``x_label``, ``y_label``.  Limits: at most
    20 series, 10,000 points in total, heatmaps at most 200 per side and 10,000 cells.
    """
    _check_size(width, height)
    _check_theme(theme)
    if kind not in DATA_KINDS:
        raise ValueError(f"kind must be one of {list(DATA_KINDS)}")
    if not isinstance(data, dict):
        raise ValueError("data must be an object")
    heading = _text(title if title is not None else data.get("title", ""), "title")
    x_label = _text(data.get("x_label", ""), "x_label")
    y_label = _text(data.get("y_label", ""), "y_label")
    heading = _clip_title(heading, width) if heading else ""
    kw: dict[str, Any] = {"width": width, "height": height, "theme": theme}
    label = heading or kind

    if kind in ("line", "area"):
        named = _series_map(data)
        n = len(next(iter(named.values())))
        _check_budget(n * len(named))
        x = _axis(data.get("x"), n)
        draw = svg.line_chart if kind == "line" else svg.area_chart
        chart = draw(named, x, title=heading, x_label=x_label, y_label=y_label, **kw)
        marks = (
            [v.strftime("%Y-%m-%d") for v in x]
            if x and isinstance(x[0], datetime)
            else [f"{v:g}" for v in x]
            if x
            else [str(i + 1) for i in range(n)]
        )
        alt = [f"{label}: {kind} chart, {len(named)} series, {n} points per series."]
        alt += [_describe(k, marks, v) for k, v in named.items()]
        return AgentChart(chart, " ".join(alt))

    if kind == "bar":
        cats = data.get("categories")
        if not isinstance(cats, list) or not cats:
            raise ValueError("data.categories must be a non-empty list of labels")
        labels = [_text(str(c), "category") for c in cats]
        if "values" in data and "series" not in data:
            named = {"values": _numbers(data["values"], "values")}
        else:
            named = _series_map(data)
        if len(next(iter(named.values()))) != len(labels):
            raise ValueError("categories and values must have the same length")
        _check_budget(len(labels) * len(named))
        chart = svg.bar_chart(named, labels, title=heading, y_label=y_label, **kw)
        alt = [f"{label}: bar chart, {len(labels)} categories, {len(named)} series."]
        for k, v in named.items():
            alt.append(_describe(k, labels, v))
        return AgentChart(chart, " ".join(alt))

    if kind == "histogram":
        values = [v for v in _numbers(data.get("values"), "values", nulls=False) if v is not None]
        _check_budget(len(values))
        bins = data.get("bins", min(30, max(5, int(math.sqrt(len(values))))))
        if isinstance(bins, bool) or not isinstance(bins, int) or not 1 <= bins <= 200:
            raise ValueError("bins must be an integer in [1, 200]")
        chart = svg.histogram(values, bins, title=heading, x_label=x_label, **kw)
        mean = sum(values) / len(values)
        alt = (
            f"{label}: histogram of {len(values)} values in {bins} bins. Mean {_num(mean)}, "
            f"min {_num(min(values))}, max {_num(max(values))}."
        )
        return AgentChart(chart, alt)

    if kind == "scatter":
        xs = _numbers(data.get("x"), "x", nulls=False)
        ys = _numbers(data.get("y"), "y", nulls=False)
        if len(xs) != len(ys):
            raise ValueError("x and y must have the same length")
        _check_budget(len(xs))
        chart = svg.scatter(
            [v for v in xs if v is not None],
            [v for v in ys if v is not None],
            title=heading,
            x_label=x_label,
            y_label=y_label,
            **kw,
        )
        alt = (
            f"{label}: scatter of {len(xs)} points. x from {_num(min(xs))} to {_num(max(xs))}; "
            f"y from {_num(min(ys))} to {_num(max(ys))}."
        )
        return AgentChart(chart, alt)

    matrix = data.get("matrix")
    if (
        not isinstance(matrix, list)
        or not matrix
        or not all(isinstance(r, list) and r for r in matrix)
    ):
        raise ValueError("data.matrix must be a non-empty list of equal-length rows")
    n_rows, n_cols = len(matrix), len(matrix[0])
    if any(len(r) != n_cols for r in matrix):
        raise ValueError("data.matrix rows must all have the same length")
    if n_rows > MAX_HEATMAP_SIDE or n_cols > MAX_HEATMAP_SIDE:
        raise ValueError(f"heatmaps are limited to {MAX_HEATMAP_SIDE}x{MAX_HEATMAP_SIDE} cells")
    if n_rows * n_cols > MAX_HEATMAP_CELLS:
        raise ValueError(f"heatmaps are limited to {MAX_HEATMAP_CELLS:,} cells in total")
    grid = [_numbers(r, "data.matrix row") for r in matrix]
    _check_budget(n_rows * n_cols)
    rows = data.get("rows", data.get("labels"))
    cols = data.get("cols", data.get("labels"))
    row_names = None if rows is None else [_text(str(v), "row label") for v in rows]
    col_names = None if cols is None else [_text(str(v), "column label") for v in cols]
    if (row_names is not None and len(row_names) != n_rows) or (
        col_names is not None and len(col_names) != n_cols
    ):
        raise ValueError("labels must match the matrix shape")
    flat = [v for r in grid for v in r if v is not None]
    if not flat:
        raise ValueError("data.matrix has no numbers")
    diverging = min(flat) < 0 < max(flat) or min(flat) < 0
    chart = svg.heatmap(
        grid,
        row_names,
        col_names,
        title=heading,
        value_format="{:.3g}",
        diverging=diverging,
        **kw,
    )
    alt = (
        f"{label}: heatmap {n_rows} rows by {n_cols} columns. min {_num(min(flat))}, "
        f"max {_num(max(flat))}, mean {_num(sum(flat) / len(flat))}."
    )
    return AgentChart(chart, alt)
