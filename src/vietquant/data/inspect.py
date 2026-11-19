"""Data-quality inspection of OHLCV bars, tolerant of rows that :class:`Bar` would reject.

``inspect_bars`` accepts :class:`MarketData`, a sequence of :class:`Bar`, or a raw table
(:class:`Table`, pandas/polars/Arrow frame, mapping of columns).  Raw rows are never turned
into ``Bar`` objects, so bad rows (high below low, zero prices, text in a price cell) are
reported as issues instead of raising.  Everything is standard library.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from vietquant.core.domain import Bar, from_ns
from vietquant.data.bars import MarketData
from vietquant.data.frames import DataError, _column, _moment, _names, _timestamp_column
from vietquant.data.io import parse_rule
from vietquant.tables import Table

KINDS = (
    "duplicate",
    "invalid_ohlc",
    "nonpositive_price",
    "negative_volume",
    "zero_volume",
    "gap",
    "outlier_return",
    "stale_price",
    "unsorted",
)
SEVERITY = {
    "duplicate": "error",
    "invalid_ohlc": "error",
    "nonpositive_price": "error",
    "negative_volume": "error",
    "zero_volume": "info",
    "gap": "warning",
    "outlier_return": "warning",
    "stale_price": "warning",
    "unsorted": "warning",
}
# Score points lost per 1% of rows affected.  ``gap`` is counted in missing bars.
_WEIGHTS = {
    "duplicate": 2.0,
    "invalid_ohlc": 5.0,
    "nonpositive_price": 5.0,
    "negative_volume": 3.0,
    "zero_volume": 0.25,
    "gap": 2.0,
    "outlier_return": 2.0,
    "stale_price": 1.0,
    "unsorted": 1.0,
}
_US_PER_SECOND = 1_000_000
_DAY = timedelta(days=1)
_UNIT_SECONDS = {"s": 1, "min": 60, "h": 3600, "d": 86_400, "w": 7 * 86_400}
_STALE_RUN = 5
_OUTLIER_Z = 8.0
_OUTLIER_MOVE = 0.5
_OUTLIER_MIN_RETURNS = 10
_MICRO = timedelta(microseconds=1)

# raw row: (timestamp, open, high, low, close, volume); numbers are floats or None
_Row = tuple[datetime, float | None, float | None, float | None, float | None, float | None]


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Result of :func:`inspect_bars`.

    ``summary`` is JSON-safe; ``symbols``, ``issues`` and ``coverage`` are tables;
    ``ok`` is true when no issue has severity ``error``.
    """

    summary: dict[str, Any]
    symbols: Table
    issues: Table
    coverage: Table
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (timestamps as ISO-8601 strings ending in ``Z``)."""
        return {
            "summary": self.summary,
            "symbols": _json_table(self.symbols),
            "issues": _json_table(self.issues),
            "coverage": _json_table(self.coverage),
            "ok": self.ok,
        }


def inspect_bars(
    data: MarketData | Sequence[Bar] | Table | Any, *, frequency: str | None = None
) -> QualityReport:
    """Audit bars and return a :class:`QualityReport`.

    Checks, per symbol: ``duplicate`` timestamps, ``unsorted`` rows (a timestamp earlier than
    the row before it), ``nonpositive_price`` (missing, non-numeric or <= 0 open/high/low/
    close), ``invalid_ohlc`` (high below open/close/low, or low above open/close),
    ``negative_volume``, ``zero_volume``, ``gap``, ``outlier_return`` and ``stale_price``.

    ``frequency`` is a rule such as ``"1d"``, ``"5min"`` or ``"1h"``; by default it is the
    most common positive timestamp step of each symbol.  Gaps: for daily data a missing
    *trading* day, where weekends are non-trading unless the symbol trades on weekends
    (at least 10% of its bars fall on Saturday/Sunday, then every day is expected); for
    intraday data a step above 1.5x the frequency between two bars of the same UTC day;
    for longer steps any step above 1.5x the frequency.  ``outlier_return`` flags a close-to-
    close log return whose robust z-score (median/MAD, 1.4826 scale, needs 10+ returns and
    a nonzero MAD) exceeds 8, or a simple move beyond 50%.  ``stale_price`` flags runs of at
    least 5 bars with an identical close where every bar has zero volume or open == high ==
    low == close.  Duplicates keep the first row; analysis uses valid rows in time order.
    Naive timestamps in raw tables are read as UTC.

    ``score`` is ``100 - 100 * sum(weight[k] * n[k]) / rows``, clamped to [0, 100], where
    ``n[k]`` is the issue count (missing bars for ``gap``) and the weights are
    invalid_ohlc/nonpositive_price 5, negative_volume 3, duplicate/gap/outlier_return 2,
    stale_price/unsorted 1 and zero_volume 0.25.  A clean set scores 100.
    """
    step_override = _frequency_us(frequency) if frequency is not None else None
    series = _collect(data)
    if not any(series.values()):
        raise DataError("no rows to inspect")

    issues: list[tuple[str, datetime, str]] = []
    symbol_rows: list[dict[str, object]] = []
    coverage_rows: list[dict[str, object]] = []
    totals: Counter[str] = Counter()
    steps: Counter[int] = Counter()
    for symbol in sorted(series):
        rows = series[symbol]
        found, stats, step, months = _inspect_symbol(rows, step_override)
        issues.extend((symbol, ts, kind, detail) for ts, kind, detail in found)  # type: ignore[misc]
        counts = Counter(kind for _, kind, _ in found)
        totals.update(counts)
        totals["missing_bars"] += stats["missing"]
        if step is not None:
            steps[step] += 1
        present = stats["present"]
        symbol_rows.append(
            {
                "symbol": symbol,
                "rows": len(rows),
                "first": min(r[0] for r in rows),
                "last": max(r[0] for r in rows),
                "missing": stats["missing"],
                "duplicates": counts["duplicate"],
                "invalid_ohlc": counts["invalid_ohlc"] + counts["nonpositive_price"],
                "zero_volume": counts["zero_volume"],
                "outliers": counts["outlier_return"],
                "stale": counts["stale_price"],
                "coverage": round(present / (present + stats["missing"]), 6) if present else 1.0,
            }
        )
        for period in sorted(months):
            present_n, missing_n = months[period]
            coverage_rows.append(
                {
                    "symbol": symbol,
                    "period": period,
                    "expected": present_n + missing_n,
                    "present": present_n,
                }
            )

    issues.sort(key=lambda item: (item[0], item[1], KINDS.index(item[2])))
    issue_table = Table.from_rows(
        [
            {
                "symbol": s,
                "ts": ts,
                "kind": kind,
                "severity": SEVERITY[kind],
                "detail": detail,
            }
            for s, ts, kind, detail in issues  # type: ignore[misc]
        ],
        ("symbol", "ts", "kind", "severity", "detail"),
        name="issues",
    )
    total_rows = sum(len(r) for r in series.values())
    penalty = 100.0 * sum(
        _WEIGHTS[k] * (totals["missing_bars"] if k == "gap" else totals[k]) for k in KINDS
    )
    score = round(min(100.0, max(0.0, 100.0 - penalty / total_rows)), 2)
    by_severity = Counter(SEVERITY[kind] for _, _, kind, _ in issues)  # type: ignore[misc]
    label = _label(steps.most_common(1)[0][0]) if frequency is None and steps else frequency
    ok = by_severity["error"] == 0
    all_ts = [r[0] for rows in series.values() for r in rows]
    summary = {
        "symbols": sorted(series),
        "rows": total_rows,
        "start": _iso(min(all_ts)),
        "end": _iso(max(all_ts)),
        "frequency": _label(step_override) if step_override is not None else label,
        "issues": {kind: totals[kind] for kind in KINDS},
        "severities": {k: by_severity[k] for k in ("error", "warning", "info")},
        "missing_bars": totals["missing_bars"],
        "score": score,
        "ok": ok,
    }
    return QualityReport(
        summary=summary,
        symbols=Table.from_rows(
            symbol_rows,
            (
                "symbol",
                "rows",
                "first",
                "last",
                "missing",
                "duplicates",
                "invalid_ohlc",
                "zero_volume",
                "outliers",
                "stale",
                "coverage",
            ),
            name="symbols",
        ),
        issues=issue_table,
        coverage=Table.from_rows(
            coverage_rows, ("symbol", "period", "expected", "present"), name="coverage"
        ),
        ok=ok,
    )


# ------------------------------------------------------------------------------ per symbol
def _inspect_symbol(
    rows: list[_Row], step_override: int | None
) -> tuple[list[tuple[datetime, str, str]], dict[str, int], int | None, dict[str, list[int]]]:
    found: list[tuple[datetime, str, str]] = []
    seen: set[datetime] = set()
    clean: list[_Row] = []
    previous: datetime | None = None
    for ts, o, h, low, c, v in rows:
        if previous is not None and ts < previous:
            found.append(
                (ts, "unsorted", f"timestamp precedes the previous row ({_iso(previous)})")
            )
        previous = ts
        if ts in seen:
            found.append((ts, "duplicate", "timestamp already present; first row kept"))
            continue
        seen.add(ts)
        clean.append((ts, o, h, low, c, v))
        prices = {"open": o, "high": h, "low": low, "close": c}
        bad = [name for name, value in prices.items() if value is None or value <= 0.0]
        if bad:
            found.append((ts, "nonpositive_price", f"missing or non-positive {', '.join(bad)}"))
        elif h < max(o, c, low) or low > min(o, c):  # type: ignore[operator,type-var]
            found.append((ts, "invalid_ohlc", f"inconsistent OHLC o={o} h={h} l={low} c={c}"))
        if v is not None and v < 0.0:
            found.append((ts, "negative_volume", f"volume {v:g} is negative"))
        elif v == 0.0:
            found.append((ts, "zero_volume", "volume is zero"))
    clean.sort(key=lambda r: r[0])
    stamps = [r[0] for r in clean]
    step = step_override if step_override is not None else _modal_step(stamps)
    missing_at, gap_issues = _gaps(stamps, step)
    found.extend(gap_issues)
    found.extend(_outliers(clean))
    found.extend(_stale(clean))
    months: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ts in stamps:
        months[ts.strftime("%Y-%m")][0] += 1
    for ts in missing_at:
        months[ts.strftime("%Y-%m")][1] += 1
    return found, {"present": len(stamps), "missing": len(missing_at)}, step, dict(months)


def _modal_step(stamps: list[datetime]) -> int | None:
    deltas = Counter((b - a) // _MICRO for a, b in zip(stamps, stamps[1:], strict=False))
    return max(deltas.items(), key=lambda item: (item[1], -item[0]))[0] if deltas else None


def _session_date(ts: datetime) -> date:
    """The day a bar covers: bars closing at 00:00 UTC belong to the previous day."""
    return (ts - _MICRO).date()


def _gaps(
    stamps: list[datetime], step: int | None
) -> tuple[list[datetime], list[tuple[datetime, str, str]]]:
    if step is None or len(stamps) < 2:
        return [], []
    missing: list[datetime] = []
    issues: list[tuple[datetime, str, str]] = []
    daily = step == 86_400 * _US_PER_SECOND
    weekends = sum(_session_date(t).weekday() >= 5 for t in stamps) >= 0.1 * len(stamps)
    for a, b in zip(stamps, stamps[1:], strict=False):
        lost: list[datetime] = []
        if daily:
            day = _session_date(a) + _DAY
            while day < _session_date(b):
                if weekends or day.weekday() < 5:
                    lost.append(datetime(day.year, day.month, day.day, tzinfo=UTC))
                day += _DAY
        elif (b - a) // _MICRO > 1.5 * step:
            if step < 86_400 * _US_PER_SECOND and a.date() != b.date():
                continue
            count = round((b - a) // _MICRO / step) - 1
            lost = [a + timedelta(microseconds=step * k) for k in range(1, count + 1)]
        if lost:
            missing.extend(lost)
            issues.append((b, "gap", f"{len(lost)} missing bar(s) between {_iso(a)} and {_iso(b)}"))
    return missing, issues


def _outliers(rows: list[_Row]) -> list[tuple[datetime, str, str]]:
    closes = [(r[0], r[4]) for r in rows if r[4] is not None and r[4] > 0.0]
    if len(closes) < 2:
        return []
    moves = [
        (b[0], math.log(b[1] / a[1]), b[1] / a[1] - 1.0)  # type: ignore[operator]
        for a, b in zip(closes, closes[1:], strict=False)
    ]
    logs = [m[1] for m in moves]
    center = statistics.median(logs)
    scale = 1.4826 * statistics.median(abs(x - center) for x in logs)
    use_z = len(logs) >= _OUTLIER_MIN_RETURNS and scale > 0.0
    found = []
    for ts, log_return, simple in moves:
        z = (log_return - center) / scale if use_z else 0.0
        if abs(z) > _OUTLIER_Z or abs(simple) > _OUTLIER_MOVE:
            tail = f", robust z {z:.1f}" if use_z else ""
            found.append((ts, "outlier_return", f"close-to-close move {simple:+.1%}{tail}"))
    return found


def _stale(rows: list[_Row]) -> list[tuple[datetime, str, str]]:
    found = []
    run: list[_Row] = []

    def flush() -> None:
        if len(run) >= _STALE_RUN:
            found.append(
                (
                    run[0][0],
                    "stale_price",
                    f"{len(run)} consecutive bars at close {run[0][4]:g} until {_iso(run[-1][0])}",
                )
            )

    for row in rows:
        _, o, h, low, c, v = row
        candidate = c is not None and c > 0.0 and (v == 0.0 or o == h == low == c)
        if candidate and run and run[-1][4] == c:
            run.append(row)
            continue
        flush()
        run = [row] if candidate else []
    flush()
    return found


# ------------------------------------------------------------------------------ input
def _collect(data: Any) -> dict[str, list[_Row]]:
    series: dict[str, list[_Row]] = defaultdict(list)
    if isinstance(data, MarketData):
        for symbol in data.symbols:
            ts, _ = data.series(symbol, "close")
            cols = [data.series(symbol, f)[1] for f in ("open", "high", "low", "close", "volume")]
            series[symbol] = [
                (from_ns(t), *(float(col[i]) for col in cols)) for i, t in enumerate(ts)
            ]  # type: ignore[misc]
        return dict(series)
    if (
        isinstance(data, Sequence)
        and not isinstance(data, str | bytes)
        and all(isinstance(b, Bar) for b in data)
    ):
        for b in data:
            series[b.symbol].append(
                (from_ns(b.ts_ns), *(float(x) for x in (b.open, b.high, b.low, b.close, b.volume)))  # type: ignore[arg-type]
            )
        return dict(series)
    names = _names(data)
    ts_name = _timestamp_column(names, None)
    for required in ("symbol", "open", "high", "low", "close"):
        if required not in names:
            raise DataError(f"missing column {required!r}")
    symbols = _column(data, "symbol")
    stamps = _column(data, ts_name)
    numbers = [_column(data, f) for f in ("open", "high", "low", "close")]
    volumes = _column(data, "volume") if "volume" in names else None
    for i, symbol in enumerate(symbols):
        if not isinstance(symbol, str) or not symbol:
            raise DataError(f"row {i}: column 'symbol' must be a non-empty string")
        series[symbol].append(
            (
                _moment(stamps[i], i, ts_name, UTC),
                *(_number(col[i]) for col in numbers),
                _number(volumes[i]) if volumes is not None else None,
            )  # type: ignore[arg-type]
        )
    return dict(series)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value) if isinstance(value, str | int | float | Decimal) else math.nan
    except ValueError:
        return None
    return number if math.isfinite(number) else None


# ------------------------------------------------------------------------------ labels
def _frequency_us(rule: str) -> int:
    count, unit = parse_rule(rule)
    if unit == "mo":
        raise DataError("frequency must be a fixed interval (s, min, h, d, w), not months")
    return count * _UNIT_SECONDS[unit] * _US_PER_SECOND


def _label(step_us: int) -> str:
    seconds, remainder = divmod(step_us, _US_PER_SECOND)
    if remainder:
        return f"{step_us}us"
    for unit, size in (("w", 604_800), ("d", 86_400), ("h", 3600), ("min", 60)):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _json_table(table: Table) -> dict[str, list[object]]:
    return {
        name: [_iso(v) if isinstance(v, datetime) else v for v in table[name]]
        for name in table.columns
    }
