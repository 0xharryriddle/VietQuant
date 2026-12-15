"""The ``kind = "dataset"`` dashboard payload of a data-quality report."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from vietquant import analytics as va
from vietquant.core.domain import to_ms
from vietquant.core.payload import metric
from vietquant.data.bars import MarketData
from vietquant.lab.summary import _pairwise_correlation

# --------------------------------------------------------------------------- dataset quality

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_DATASET_ISSUES = 2_000
_MAX_DATASET_POINTS = 3_000
_MAX_DATASET_RETURNS = 20_000
_MAX_DATASET_CORRELATION = 30
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_SYMBOL_STAT_COLUMNS = (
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
)


def _datetime_ms(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise TypeError("quality report timestamps must be datetimes")
    return (value - _EPOCH) // timedelta(milliseconds=1)


def _stride(values: Sequence[Any], limit: int) -> list[Any]:
    """At most ``limit`` evenly spaced items, always keeping the last."""
    if len(values) <= limit:
        return list(values)
    step = math.ceil(len(values) / limit)
    picked = list(values[::step])
    if (len(values) - 1) % step:
        picked.append(values[-1])
    return picked


def dataset_payload(report: Any, data: MarketData | None, *, title: str) -> dict[str, Any]:
    """Map a data-quality report (and optionally its bars) onto the ``kind = "dataset"`` schema.

    ``report`` is a :class:`vietquant.data.inspect.QualityReport`: ``summary`` (dict),
    ``symbols`` / ``issues`` / ``coverage`` (:class:`~vietquant.tables.Table`) and ``ok``.
    ``data`` adds the price, return-distribution and correlation panels; without it only the
    report's own tables are shown.
    """
    summary = report.summary
    stats = report.symbols
    names = [str(s) for s in stats["symbol"]]
    symbol_stats: dict[str, list] = {"symbol": names}
    for column in _SYMBOL_STAT_COLUMNS:
        values = list(stats[column]) if column in stats.columns else [None] * len(names)
        symbol_stats[column] = (
            [_datetime_ms(v) for v in values] if column in ("first", "last") else values
        )

    issues = report.issues
    kinds: dict[str, int] = {}
    severities = {"error": 0, "warning": 0, "info": 0}
    ordered = sorted(
        range(len(issues)), key=lambda i: (_SEVERITY_ORDER.get(issues["severity"][i], 3), i)
    )
    rows = []
    for i in range(len(issues)):
        kind, severity = str(issues["kind"][i]), str(issues["severity"][i])
        kinds[kind] = kinds.get(kind, 0) + 1
        severities[severity] = severities.get(severity, 0) + 1
    for i in ordered[:_MAX_DATASET_ISSUES]:
        rows.append(
            {
                "symbol": str(issues["symbol"][i]),
                "t": _datetime_ms(issues["ts"][i]),
                "kind": str(issues["kind"][i]),
                "severity": str(issues["severity"][i]),
                "detail": str(issues["detail"][i]),
            }
        )

    cov = report.coverage
    periods = sorted({str(p) for p in cov["period"]})
    cov_symbols = sorted({str(s) for s in cov["symbol"]})
    period_index = {p: k for k, p in enumerate(periods)}
    symbol_index = {s: k for k, s in enumerate(cov_symbols)}
    expected = [[0] * len(periods) for _ in cov_symbols]
    present = [[0] * len(periods) for _ in cov_symbols]
    for k in range(len(cov)):
        r, c = symbol_index[str(cov["symbol"][k])], period_index[str(cov["period"][k])]
        expected[r][c] = cov["expected"][k]
        present[r][c] = cov["present"][k]
    total_expected = sum(sum(row) for row in expected)
    total_present = sum(sum(row) for row in present)

    prices: dict[str, dict[str, list]] = {}
    returns: list[float] = []
    by_symbol: dict[str, dict[int, float]] = {}
    if data is not None:
        for symbol in data.symbols:
            stamps, _ = data.series(symbol, "close")
            bars = [data.bar(symbol, t) for t in stamps]
            keep = _stride(list(range(len(bars))), _MAX_DATASET_POINTS)
            prices[symbol] = {
                "t": [to_ms(stamps[i]) for i in keep],
                "o": [float(bars[i].open) for i in keep],
                "h": [float(bars[i].high) for i in keep],
                "l": [float(bars[i].low) for i in keep],
                "c": [float(bars[i].close) for i in keep],
                "v": [float(bars[i].volume) for i in keep],
            }
            closes = [float(b.close) for b in bars]
            if len(closes) > 2:
                symbol_returns = va.simple_returns(closes)
                by_symbol[symbol] = {t: r for t, r in zip(stamps[1:], symbol_returns, strict=True)}
                returns.extend(symbol_returns)
        returns = _stride(returns, _MAX_DATASET_RETURNS)
    corr_names, corr = _pairwise_correlation(
        dict(list(by_symbol.items())[:_MAX_DATASET_CORRELATION])
    )

    score = summary.get("score")
    coverage_value = total_present / total_expected if total_expected else None
    metrics = [
        metric("score", "Quality score", score, "int"),
        metric("symbols", "Symbols", len(names), "int"),
        metric("rows", "Rows", sum(v for v in symbol_stats["rows"] if v is not None), "int"),
        metric("coverage", "Coverage", coverage_value, "pct"),
        metric("errors", "Errors", severities["error"], "int"),
        metric("warnings", "Warnings", severities["warning"], "int"),
        metric("info", "Info", severities["info"], "int"),
    ]
    firsts = [v for v in symbol_stats["first"] if v is not None]
    lasts = [v for v in symbol_stats["last"] if v is not None]
    frequency = summary.get("frequency")
    warnings = [] if report.ok else ["The dataset has quality errors; review the issues table."]
    if len(issues) > _MAX_DATASET_ISSUES:
        warnings.append(f"Showing the {_MAX_DATASET_ISSUES} most severe of {len(issues)} issues.")
    return {
        "kind": "dataset",
        "title": title,
        "subtitle": f"{len(names)} symbols · {frequency or 'unknown'} frequency",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warnings": warnings,
        "metrics": metrics,
        "summary": {
            "ok": bool(report.ok),
            "frequency": None if frequency is None else str(frequency),
            "start": min(firsts) if firsts else None,
            "end": max(lasts) if lasts else None,
        },
        "symbol_stats": symbol_stats,
        "coverage": {
            "symbols": cov_symbols,
            "periods": periods,
            "expected": expected,
            "present": present,
        },
        "issues": {"total": len(issues), "kinds": kinds, "rows": rows},
        "prices": prices,
        "returns": returns,
        "correlation": {"symbols": corr_names, "matrix": corr},
    }
