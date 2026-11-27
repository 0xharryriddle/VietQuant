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
from vietquant.data.provenance import require_complete
from vietquant.lake.catalog import missing_ranges
from vietquant.lake.store import Lake, LakeError
from vietquant.tables import Table

_COLUMNS = ("symbol", "ts", "open", "high", "low", "close", "volume")
PARTIAL_POLICIES = ("raise", "warn", "drop", "allow")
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
    partial_last_bar: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument,
            "status": self.status,
            "ranges": [[a.isoformat(), b.isoformat()] for a, b in self.ranges],
            "fetched_rows": self.fetched_rows,
            "added_rows": self.added_rows,
            "quality": self.quality,
            "error": self.error,
            "partial_last_bar": self.partial_last_bar,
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
    partial_last_bar: str = "warn",
) -> IngestReport:
    """Fetch ``[start, end]`` bars of ``symbols`` that the lake does not cover yet.

    ``symbols`` are ``"VENUE:SYMBOL"`` or bare symbols stored under ``venue`` (default: the
    provider's registry name upper-cased, e.g. ``BINANCE``); the provider is always asked for
    the bare symbol.  ``start``/``end`` are timezone-aware.  With ``strict=True`` a fetch whose
    quality report has an error-severity issue is not stored and its range stays uncovered;
    otherwise it is stored and the findings are in the report.  ``refetch=True`` ignores the
    coverage log (upserts make that safe).  ``now`` is injectable for deterministic tests.

    ``partial_last_bar`` decides what happens when the provider marks the last bar of a fetch as
    fetched before its session closed (``vietquant.data.provenance``): ``"warn"`` (default)
    stores everything and issues a warning, ``"allow"`` stores silently, ``"drop"`` stores all
    but that bar, ``"raise"`` raises ``PartialBarError`` and stores nothing for that fetch.  In
    every case except ``raise`` the range stays *uncovered* in the coverage log, so the next
    run fetches the bar again once it is final (the stored rows are never altered by policy
    ``warn``/``allow``; a later fetch upserts the final values).
    """
    if partial_last_bar not in PARTIAL_POLICIES:
        raise LakeError(f"partial_last_bar must be one of {list(PARTIAL_POLICIES)}")
    for label, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise LakeError(f"{label}: expected a timezone-aware datetime")
    if end < start:
        raise LakeError("end precedes start")
    if not symbols:
        raise LakeError("symbols: give at least one symbol")
    if not callable(getattr(provider, "bars", None)):
        name = getattr(getattr(provider, "info", None), "name", "provider")
        raise LakeError(f"{name} serves no bars (reference and flow providers cannot be ingested)")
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
        partial_gaps: list[tuple[int, int]] = []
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
            if bool(getattr(getattr(table, "citation", None), "last_bar_partial", False)):
                report.partial_last_bar = True
                if partial_last_bar == "drop":
                    table = Table({c: table[c][:-1] for c in table.columns})
                else:
                    require_complete(table, policy=partial_last_bar)
                partial_gaps.append((a, b))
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
            if (a, b) in partial_gaps:
                continue  # the last bar was still forming: ask again on the next run
            lake.coverage_log.add(
                "bars", interval, instrument, a, b, source=source, now_ns=to_ns(stamp)
            )
        if report.status == "up_to_date" and fetched_gaps:
            report.status = "fetched"
    return IngestReport(source, interval, start, end, reports)
