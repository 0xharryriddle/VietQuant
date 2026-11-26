"""Point-in-time fundamentals: what was *announced* by a decision time, not what is true now.

A fundamental such as ``eps`` is an observation of ``(symbol, field)`` for a fiscal ``period``
(the period end date).  It becomes knowable only at ``available_at``, the announcement instant
(timezone-aware), which is usually weeks after the period ends.  A restatement is another record
for the same period with a later ``available_at`` (and a ``revision`` label); it replaces the
earlier value only from its own ``available_at`` on.

The semantics are those of :func:`vietquant.core.identity.latest_observations`: a record is
visible at ``at`` when ``available_at <= at``; per period the latest visible announcement wins.
:meth:`FundamentalStore.asof` then returns the record of the *latest period* among the visible
ones, so a late restatement of an old period never displaces a newer period's value.

Values are exact ``Decimal`` in the store; feature panels convert to ``float`` at the join.
:func:`audit_lookahead` checks decision rows after the fact: any value whose source
``available_at`` lies after the decision timestamp is flagged.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TextIO

from vietquant.core.identity import _parse_iso_instant


def _aware(value: object, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value


@dataclass(frozen=True, slots=True)
class FundamentalRecord:
    """``field`` of ``symbol`` for fiscal ``period`` (period end), known from ``available_at``."""

    symbol: str
    field: str
    period: date
    value: Decimal
    available_at: datetime
    revision: str = ""

    def __post_init__(self) -> None:
        for name in ("symbol", "field"):
            item = getattr(self, name)
            if not isinstance(item, str) or not item or item.strip() != item:
                raise ValueError(f"{name} must be a non-empty string without edge whitespace")
        if not isinstance(self.period, date) or isinstance(self.period, datetime):
            raise ValueError(f"{self.symbol}/{self.field}: period must be a date")
        if not isinstance(self.value, Decimal) or not self.value.is_finite():
            raise ValueError(f"{self.symbol}/{self.field}: value must be a finite Decimal")
        _aware(self.available_at, "available_at")
        if not isinstance(self.revision, str):
            raise ValueError(f"{self.symbol}/{self.field}: revision must be a string")


class FundamentalStore:
    """Fundamental records queried as of a decision time."""

    def __init__(self, records: Iterable[FundamentalRecord] = ()) -> None:
        grouped: dict[tuple[str, str], list[FundamentalRecord]] = defaultdict(list)
        for record in records:
            if not isinstance(record, FundamentalRecord):
                raise ValueError("records must be FundamentalRecord instances")
            grouped[(record.symbol, record.field)].append(record)
        for (symbol, field), rows in grouped.items():
            rows.sort(key=lambda r: (r.available_at, r.period))
            revisions: set[tuple[date, str]] = set()
            instants: set[tuple[date, datetime]] = set()
            for r in rows:
                if (r.period, r.revision) in revisions:
                    raise ValueError(
                        f"{symbol}/{field} {r.period}: duplicate revision {r.revision!r}"
                    )
                if (r.period, r.available_at) in instants:
                    raise ValueError(
                        f"{symbol}/{field} {r.period}: two records share available_at "
                        f"{r.available_at.isoformat()}"
                    )
                revisions.add((r.period, r.revision))
                instants.add((r.period, r.available_at))
        self._rows = {k: tuple(v) for k, v in sorted(grouped.items())}

    def __len__(self) -> int:
        return sum(len(v) for v in self._rows.values())

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(sorted({s for s, _ in self._rows}))

    @property
    def fields(self) -> tuple[str, ...]:
        return tuple(sorted({f for _, f in self._rows}))

    def history(self, symbol: str, field: str) -> tuple[FundamentalRecord, ...]:
        """Every record of ``(symbol, field)`` in announcement order (restatements included).

        This is the full, hindsight view: use :meth:`asof` for anything a decision may see.
        """
        return self._rows.get((symbol, field), ())

    def asof(self, symbol: str, field: str, at: datetime) -> FundamentalRecord | None:
        """The record of the latest period announced at or before ``at`` (``None`` if none).

        Within that period the latest announcement visible at ``at`` wins, so a restatement
        counts only from its own ``available_at``.
        """
        return self.asof_many(symbol, field, [at])[0]

    def asof_many(
        self, symbol: str, field: str, times: Sequence[datetime]
    ) -> list[FundamentalRecord | None]:
        """:meth:`asof` for each of ``times`` (any order), in one pass over the records."""
        stamps = [_aware(t, "at") for t in times]
        rows = self._rows.get((symbol, field), ())
        out: list[FundamentalRecord | None] = [None] * len(stamps)
        current: dict[date, FundamentalRecord] = {}
        best: date | None = None
        seen = 0
        for i in sorted(range(len(stamps)), key=stamps.__getitem__):
            while seen < len(rows) and rows[seen].available_at <= stamps[i]:
                record = rows[seen]
                current[record.period] = record
                if best is None or record.period > best:
                    best = record.period
                seen += 1
            out[i] = None if best is None else current[best]
        return out

    def describe(self) -> dict[str, object]:
        return {
            "records": len(self),
            "symbols": len(self.symbols),
            "fields": list(self.fields),
            "restated": sum(
                1 for rows in self._rows.values() for n in _period_counts(rows).values() if n > 1
            ),
        }


def _period_counts(rows: Iterable[FundamentalRecord]) -> dict[date, int]:
    counts: dict[date, int] = defaultdict(int)
    for r in rows:
        counts[r.period] += 1
    return counts


_HEADER = ["symbol", "field", "period", "value", "available_at"]


def load_fundamentals_csv(source: TextIO | str | Path) -> FundamentalStore:
    """Parse ``symbol,field,period,value,available_at[,revision]`` rows (header required).

    ``period`` is an ISO date, ``value`` an exact ``Decimal`` and ``available_at`` an ISO
    timestamp *with* a UTC offset (``2024-04-15T09:00:00+07:00``).  Errors name the line.
    """
    if isinstance(source, str | Path):
        with open(source, newline="", encoding="utf-8") as handle:
            return load_fundamentals_csv(handle)
    reader = csv.reader(source)
    header = [h.strip() for h in next(reader, [])]
    if header[:5] != _HEADER or header[5:] not in ([], ["revision"]):
        raise ValueError(
            "fundamentals csv header must be symbol,field,period,value,available_at[,revision]"
        )
    records = []
    for row in reader:
        if not row or all(not cell.strip() for cell in row):
            continue
        line = reader.line_num
        if len(row) != len(header):
            raise ValueError(f"line {line}: expected {len(header)} columns, got {len(row)}")
        cells = dict(zip(header, (c.strip() for c in row), strict=True))
        try:
            period = date.fromisoformat(cells["period"])
        except ValueError:
            raise ValueError(
                f"line {line}: period must be YYYY-MM-DD, got {cells['period']!r}"
            ) from None
        try:
            value = Decimal(cells["value"])
        except InvalidOperation:
            raise ValueError(
                f"line {line}: value must be a decimal number, got {cells['value']!r}"
            ) from None
        try:
            available_at = _parse_iso_instant(cells["available_at"])
        except ValueError:
            raise ValueError(
                f"line {line}: available_at must be an ISO timestamp with offset, "
                f"got {cells['available_at']!r}"
            ) from None
        try:
            records.append(
                FundamentalRecord(
                    cells["symbol"],
                    cells["field"],
                    period,
                    value,
                    available_at,
                    cells.get("revision", ""),
                )
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {line}: {exc}") from None
    try:
        return FundamentalStore(records)
    except ValueError as exc:
        raise ValueError(f"fundamentals csv: {exc}") from None


@dataclass(frozen=True, slots=True)
class LookaheadViolation:
    """One decision row that used a value before it could have been known.

    ``kind`` is ``"lookahead"`` (``available_at`` after ``ts``; ``lead`` is by how much) or
    ``"unsourced"`` (a store was given and holds no such value announced at that instant).
    """

    row: int
    symbol: str
    ts: datetime
    field: str
    value: float | Decimal
    available_at: datetime
    kind: str
    lead: timedelta

    def __str__(self) -> str:
        return (
            f"row {self.row}: {self.symbol}/{self.field} used at {self.ts.isoformat()} "
            f"{self.kind} (available_at {self.available_at.isoformat()})"
        )


def audit_lookahead(
    rows: Iterable[Sequence[object] | Mapping[str, object]],
    *,
    store: FundamentalStore | None = None,
) -> list[LookaheadViolation]:
    """Flag decision rows whose fundamental value was not yet available at decision time.

    Each row is ``(symbol, ts, field, value, available_at)`` or a mapping with those keys, where
    ``ts`` is the decision timestamp and ``available_at`` the announcement instant of the
    source record the value came from.  A row is flagged when ``available_at > ts``.  With
    ``store`` given, a row is also flagged ``"unsourced"`` when no record of ``(symbol, field)``
    carries that ``value`` and ``available_at`` (the claimed provenance is false).
    """
    keys = ("symbol", "ts", "field", "value", "available_at")
    out: list[LookaheadViolation] = []
    for n, row in enumerate(rows):
        if isinstance(row, Mapping):
            missing = [k for k in keys if k not in row]
            if missing:
                raise ValueError(f"row {n}: missing {missing}")
            symbol, ts, field, value, available_at = (row[k] for k in keys)
        else:
            if len(row) != 5:
                raise ValueError(f"row {n}: expected (symbol, ts, field, value, available_at)")
            symbol, ts, field, value, available_at = row
        ts_ = _aware(ts, f"row {n}: ts")
        avail = _aware(available_at, f"row {n}: available_at")
        if avail > ts_:
            kind = "lookahead"
        elif store is not None and not any(
            r.available_at == avail and float(r.value) == float(value)  # type: ignore[arg-type]
            for r in store.history(str(symbol), str(field))
        ):
            kind = "unsourced"
        else:
            continue
        out.append(
            LookaheadViolation(
                n,
                str(symbol),
                ts_,
                str(field),
                value,  # type: ignore[arg-type]
                avail,
                kind,
                max(avail - ts_, timedelta(0)),
            )
        )
    return out


__all__ = [
    "FundamentalRecord",
    "FundamentalStore",
    "LookaheadViolation",
    "audit_lookahead",
    "load_fundamentals_csv",
]
