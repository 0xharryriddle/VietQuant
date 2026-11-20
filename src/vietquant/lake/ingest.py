"""Incremental bar ingestion from any ``DataProvider`` into a :class:`~vietquant.lake.Lake`.

Only the parts of the requested range that were not fetched before are requested: a coverage
log (SQLite, in the lake root) remembers answered ranges, because absent bars (weekends,
holidays, halts) are indistinguishable from bars never fetched.  Every fetch is audited with
:func:`vietquant.data.inspect.inspect_bars` before it is stored.  A failed provider call is
reported, never hidden, and its range is *not* marked covered.  The end of the range is capped
at ``now``, so a later run picks up bars that had not closed yet.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from vietquant.adapters.base import AdapterError
from vietquant.core.domain import from_ns, to_ns
from vietquant.lake.catalog import missing_ranges
from vietquant.lake.store import Lake, LakeError
from vietquant.tables import Table

_COLUMNS = ("symbol", "ts", "open", "high", "low", "close", "volume")
_INTERVAL = re.compile(r"^(\d+)(s|m|min|h|d|w)$")


@dataclass(slots=True)
class SymbolReport:
    """What happened to one symbol: ``status`` is ``fetched``, ``up_to_date``, ``rejected``
    (strict quality gate) or ``failed`` (provider error, see ``error``)."""

    instrument: str
    status: str
    ranges: list[tuple[datetime, datetime]] = field(default_factory=list)
    fetched_rows: int = 0
    added_rows: int = 0
    quality: dict[str, Any] | None = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument,
            "status": self.status,
            "ranges": [[a.isoformat(), b.isoformat()] for a, b in self.ranges],
            "fetched_rows": self.fetched_rows,
            "added_rows": self.added_rows,
            "quality": self.quality,
            "error": self.error,
        }


@dataclass(slots=True)
class IngestReport:
    provider: str
    interval: str
    start: datetime
    end: datetime
    symbols: list[SymbolReport]

    @property
    def ok(self) -> bool:
        return all(s.status in ("fetched", "up_to_date") for s in self.symbols)

    @property
    def rows_added(self) -> int:
        return sum(s.added_rows for s in self.symbols)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "interval": self.interval,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "ok": self.ok,
            "rows_added": self.rows_added,
            "symbols": [s.to_dict() for s in self.symbols],
        }


def _frequency(interval: str) -> str | None:
    match = _INTERVAL.match(interval)
    if match is None:
        return None
    unit = "min" if match[2] == "m" else match[2]
    return f"{match[1]}{unit}"


def _quality(table: Table, interval: str) -> dict[str, Any]:
    from vietquant.data.inspect import inspect_bars

    summary = inspect_bars(table, frequency=_frequency(interval)).summary
    return {
        "score": summary["score"],
        "ok": summary["ok"],
        "rows": summary["rows"],
        "missing_bars": summary["missing_bars"],
        "issues": {k: v for k, v in summary["issues"].items() if v},
        "severities": summary["severities"],
    }


def ingest_bars(
    provider: Any,
    symbols: list[str] | tuple[str, ...],
    interval: str,
    start: datetime,
    end: datetime,
    lake: Lake,
    *,
    venue: str | None = None,
    strict: bool = False,
    refetch: bool = False,
    now: datetime | None = None,
) -> IngestReport:
    """Fetch ``[start, end]`` bars of ``symbols`` that the lake does not cover yet.

    ``symbols`` are ``"VENUE:SYMBOL"`` or bare symbols stored under ``venue`` (default: the
    provider's registry name upper-cased, e.g. ``BINANCE``); the provider is always asked for
    the bare symbol.  ``start``/``end`` are timezone-aware.  With ``strict=True`` a fetch whose
    quality report has an error-severity issue is not stored and its range stays uncovered;
    otherwise it is stored and the findings are in the report.  ``refetch=True`` ignores the
    coverage log (upserts make that safe).  ``now`` is injectable for deterministic tests.
    """
    for label, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise LakeError(f"{label}: expected a timezone-aware datetime")
    if end < start:
        raise LakeError("end precedes start")
    if not symbols:
        raise LakeError("symbols: give at least one symbol")
    start_ns = to_ns(start)
    stamp = now or datetime.now(UTC)
    end_ns = min(to_ns(end), to_ns(stamp))
    source = str(provider.info.name)
    default_venue = venue or source.upper()
    reports: list[SymbolReport] = []
    for raw in symbols:
        v, sep, symbol = raw.partition(":")
        if not sep:
            v, symbol = default_venue, raw
        instrument = f"{v}:{symbol}"
        report = SymbolReport(instrument, "up_to_date")
        reports.append(report)
        covered = [] if refetch else lake.coverage_log.covered("bars", interval, instrument)
        gaps = missing_ranges(start_ns, end_ns, covered) if start_ns <= end_ns else []
        tables: list[Table] = []
        fetched_gaps: list[tuple[int, int]] = []
        for a, b in gaps:
            try:
                table = provider.bars(symbol, interval, from_ns(a), from_ns(b))
            except AdapterError as exc:
                report.status, report.error = "failed", str(exc)
                break
            if not isinstance(table, Table) or any(c not in table for c in _COLUMNS):
                report.status = "failed"
                report.error = f"provider returned bars without the columns {list(_COLUMNS)}"
                break
            tables.append(table)
            fetched_gaps.append((a, b))
            report.ranges.append((from_ns(a), from_ns(b)))
        rows = sum(len(t) for t in tables)
        if rows:
            merged = Table({c: [x for t in tables for x in t[c]] for c in _COLUMNS})
            report.fetched_rows = rows
            report.quality = _quality(merged, interval)
            if strict and not report.quality["ok"]:
                report.status = "rejected"
                report.error = "quality check found error-severity issues; nothing stored"
                continue
            stored = Table({**merged.to_dict(), "symbol": [symbol] * rows})
            report.added_rows = lake.write_bars(stored, v, interval, source).added
        for a, b in fetched_gaps:
            lake.coverage_log.add(
                "bars", interval, instrument, a, b, source=source, now_ns=to_ns(stamp)
            )
        if report.status == "up_to_date" and fetched_gaps:
            report.status = "fetched"
    return IngestReport(source, interval, start, end, reports)
