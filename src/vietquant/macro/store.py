"""A point-in-time SQLite store for macro and micro observations.

Every observation row says *when it became known* (``available_at``, UTC) and *how that
instant was established* (``pit``): ``vintage`` and ``release`` come from the provider,
``captured`` is the time of our own fetch and ``estimated`` is period end plus a publication lag
(see :mod:`vietquant.macro.lags`).  Rows are only ever added: triggers reject ``UPDATE`` and
``DELETE`` on ``observations`` and ``fetches``.  Only the ``series`` table (metadata and fetch
times) is updated in place.

Ingest decision table (:meth:`MacroStore.ingest`), per point of a fetch made at ``fetched_at``:

=================================  ===========================  ============================
point carries ``available_at``?    state of the period          action
=================================  ===========================  ============================
yes (``vintage``/``release``)      no row at that instant       insert as given
yes                                row at that instant, equal   unchanged
yes                                row at that instant, differs ``MacroError`` (nothing stored)
no                                 period never stored          ``estimated`` at
                                                                ``period_end + lag`` if that is
                                                                ``<= fetched_at``, else
                                                                ``captured`` at ``fetched_at``
no                                 latest row has equal value   unchanged
no                                 latest row has another value ``captured`` row at
                                                                ``fetched_at``, revision
                                                                ``captured-<n>``
=================================  ===========================  ============================

Convention for ``estimated``: a value with lag ``L`` days is public from 00:00:00 UTC of the day
``period_end + L + 1`` (that is, once the whole day ``period_end + L`` has passed).  ``n`` in
``captured-<n>`` is the 1-based ordinal of the new row within its period, so the first captured
revision is ``captured-2``.  A provider revision label on the point replaces it.

One ingest is one ``BEGIN IMMEDIATE`` transaction: concurrent writers queue behind the SQLite
write lock (30 s busy timeout) and a failed ingest leaves no trace.  The store follows
:func:`vietquant.core.identity.latest_observations` for visibility: a row is visible at ``at``
when ``available_at <= at`` and the visible row with the greatest ``available_at`` wins.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.macro.lags import default_lag, validate_lag
from vietquant.macro.model import (
    PIT_KINDS,
    FetchResult,
    MacroError,
    SeriesMeta,
    period_end,
    period_frequency,
    period_start,
    split_series_id,
)
from vietquant.tables import Table

__all__ = ["FetchRecord", "IngestReport", "MacroRow", "MacroStore"]

_SCHEMA_VERSION = 1
_TS = "%Y-%m-%dT%H:%M:%S.%fZ"  # fixed width, so text order is time order

_SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    series_id TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    code TEXT NOT NULL,
    title TEXT NOT NULL,
    frequency TEXT NOT NULL,
    unit TEXT NOT NULL,
    area TEXT NOT NULL,
    concept TEXT NOT NULL,
    seasonal TEXT NOT NULL,
    scale INTEGER NOT NULL,
    source_url TEXT NOT NULL,
    license TEXT NOT NULL,
    notes TEXT NOT NULL,
    first_fetched_at TEXT NOT NULL,
    last_fetched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fetches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id TEXT NOT NULL REFERENCES series(series_id),
    fetched_at TEXT NOT NULL,
    citation TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    points INTEGER NOT NULL,
    new_periods INTEGER NOT NULL,
    revisions INTEGER NOT NULL,
    unchanged INTEGER NOT NULL,
    warnings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
    series_id TEXT NOT NULL REFERENCES series(series_id),
    period TEXT NOT NULL,
    period_end TEXT NOT NULL,
    value TEXT NOT NULL,
    available_at TEXT NOT NULL,
    pit TEXT NOT NULL CHECK (pit IN ('vintage', 'release', 'captured', 'estimated')),
    revision TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    fetch_id INTEGER NOT NULL REFERENCES fetches(id),
    UNIQUE (series_id, period, available_at)
);
CREATE INDEX IF NOT EXISTS observations_by_time ON observations (series_id, available_at);
CREATE INDEX IF NOT EXISTS observations_by_end ON observations (series_id, period_end);
CREATE TRIGGER IF NOT EXISTS observations_no_update BEFORE UPDATE ON observations
BEGIN SELECT RAISE(ABORT, 'observations are immutable'); END;
CREATE TRIGGER IF NOT EXISTS observations_no_delete BEFORE DELETE ON observations
BEGIN SELECT RAISE(ABORT, 'observations are immutable'); END;
CREATE TRIGGER IF NOT EXISTS fetches_no_update BEFORE UPDATE ON fetches
BEGIN SELECT RAISE(ABORT, 'fetches are immutable'); END;
CREATE TRIGGER IF NOT EXISTS fetches_no_delete BEFORE DELETE ON fetches
BEGIN SELECT RAISE(ABORT, 'fetches are immutable'); END;
"""


@dataclass(frozen=True, slots=True)
class MacroRow:
    """One stored observation."""

    period: str
    period_end: date
    value: Decimal
    available_at: datetime
    pit: str
    revision: str


@dataclass(frozen=True, slots=True)
class IngestReport:
    """What one :meth:`MacroStore.ingest` did.  ``by_pit`` counts the inserted rows per kind."""

    series_id: str
    fetch_id: int
    points: int
    new_periods: int
    revisions: int
    unchanged: int
    by_pit: Mapping[str, int] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "series_id": self.series_id,
            "fetch_id": self.fetch_id,
            "points": self.points,
            "new_periods": self.new_periods,
            "revisions": self.revisions,
            "unchanged": self.unchanged,
            "by_pit": dict(self.by_pit),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class FetchRecord:
    """One row of the fetch log."""

    id: int
    series_id: str
    fetched_at: datetime
    citation: Mapping[str, Any]
    content_hash: str
    points: int
    new_periods: int
    revisions: int
    unchanged: int
    warnings: tuple[str, ...]


def _iso(moment: datetime, name: str = "instant") -> str:
    if not isinstance(moment, datetime):
        raise MacroError(f"{name} must be a datetime")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise MacroError(f"{name} must be timezone-aware")
    return moment.astimezone(UTC).strftime(_TS)


def _from_iso(text: str) -> datetime:
    return datetime.strptime(text, _TS).replace(tzinfo=UTC)


def _row(record: sqlite3.Row | tuple[Any, ...]) -> MacroRow:
    period, end, value, available, pit, revision = record
    return MacroRow(
        period, date.fromisoformat(end), Decimal(value), _from_iso(available), pit, revision
    )


class MacroStore:
    """An append-only, point-in-time store in one SQLite file (``":memory:"`` for tests).

    Use as a context manager or call :meth:`close`.
    """

    def __init__(self, path: str | Path) -> None:
        if isinstance(path, Path) or (isinstance(path, str) and path):
            target = str(path)
        else:
            raise MacroError("store path must be a non-empty string or Path")
        if target != ":memory:":
            Path(target).expanduser().parent.mkdir(parents=True, exist_ok=True)
            target = str(Path(target).expanduser())
        self.path = target
        self._db = sqlite3.connect(target, timeout=30.0, isolation_level=None)
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA foreign_keys=ON")
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, _SCHEMA_VERSION):
                raise MacroError(f"{target}: unsupported store schema version {version}")
            self._db.executescript(_SCHEMA)  # idempotent: IF NOT EXISTS throughout
            self._db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
        except BaseException:
            with suppress(sqlite3.Error):
                self._db.execute("ROLLBACK")
            self._db.close()
            raise

    @classmethod
    def open_readonly(cls, path: str | Path) -> MacroStore:
        """Open an existing store read-only (SQLite ``mode=ro`` plus ``query_only``).

        Never creates, migrates or writes the file; the connection may be used from other
        threads (callers serialise access).
        """
        target = Path(path).expanduser().resolve()
        if not target.is_file():
            raise MacroError(f"{target}: macro store does not exist")
        db = sqlite3.connect(
            f"{target.as_uri()}?mode=ro",
            uri=True,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            db.execute("PRAGMA query_only=ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version != _SCHEMA_VERSION:
                raise MacroError(f"{target}: unsupported store schema version {version}")
        except sqlite3.Error as exc:
            db.close()
            raise MacroError(f"{target}: not a readable macro store: {exc}") from None
        except BaseException:
            db.close()
            raise
        store = cls.__new__(cls)
        store.path = str(target)
        store._db = db
        return store

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> MacroStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ ingest
    def ingest(
        self,
        result: FetchResult,
        *,
        lag: Mapping[str, int] | None = None,
        fetched_at: datetime | None = None,
    ) -> IngestReport:
        """Store ``result`` following the decision table in the module docstring.

        ``lag`` maps frequency letters to days (a provider's ``publication_lag``); missing
        frequencies use :func:`vietquant.macro.lags.default_lag`.  ``fetched_at`` defaults to
        now (UTC) and must be timezone-aware.  Raises ``MacroError`` for invalid input or a
        conflicting value at an identical instant; the transaction then rolls back.
        """
        if not isinstance(result, FetchResult):
            raise MacroError("ingest needs a FetchResult")
        meta = result.meta
        fetched = datetime.now(UTC) if fetched_at is None else fetched_at
        fetched_text = _iso(fetched, "fetched_at")
        fetched = _from_iso(fetched_text)
        days = (validate_lag(lag) if lag is not None else {}).get(
            meta.frequency, default_lag(meta.frequency)
        )
        undated: set[str] = set()
        for point in result.points:
            if point.available_at is None:
                if point.period in undated:
                    raise MacroError(f"{meta.id}: period {point.period} appears twice in a fetch")
                undated.add(point.period)
        try:
            citation = json.dumps(result.citation.to_dict(), sort_keys=True)
        except (AttributeError, TypeError) as exc:
            raise MacroError(f"{meta.id}: citation is not serialisable: {exc}") from None

        sid = meta.id
        db = self._db
        db.execute("BEGIN IMMEDIATE")
        try:
            stored = db.execute("SELECT frequency FROM series WHERE series_id=?", (sid,)).fetchone()
            if stored is not None and stored[0] != meta.frequency:
                raise MacroError(f"{sid}: frequency changed from {stored[0]} to {meta.frequency}")
            db.execute(
                "INSERT INTO series VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(series_id) DO UPDATE SET title=excluded.title, unit=excluded.unit, "
                "area=excluded.area, concept=excluded.concept, seasonal=excluded.seasonal, "
                "scale=excluded.scale, source_url=excluded.source_url, "
                "license=excluded.license, notes=excluded.notes, "
                "last_fetched_at=excluded.last_fetched_at",
                (
                    sid,
                    meta.provider,
                    meta.code,
                    meta.title,
                    meta.frequency,
                    meta.unit,
                    meta.area,
                    meta.concept,
                    meta.seasonal,
                    meta.scale,
                    meta.source_url,
                    meta.license,
                    json.dumps(list(meta.notes)),
                    fetched_text,
                    fetched_text,
                ),
            )
            known: dict[str, list[tuple[str, Decimal]]] = {}
            for period, available, value in db.execute(
                "SELECT period, available_at, value FROM observations WHERE series_id=? "
                "ORDER BY available_at",
                (sid,),
            ):
                known.setdefault(period, []).append((available, Decimal(value)))

            planned: list[tuple[str, str, Decimal, str, str]] = []
            new_periods = revisions = unchanged = 0
            by_pit: dict[str, int] = dict.fromkeys(PIT_KINDS, 0)

            def plan(period: str, available: str, value: Decimal, pit: str, revision: str) -> None:
                nonlocal new_periods, revisions
                if period in known:
                    revisions += 1
                else:
                    new_periods += 1
                known.setdefault(period, []).append((available, value))
                known[period].sort(key=lambda item: item[0])
                planned.append((period, available, value, pit, revision))
                by_pit[pit] += 1

            for point in result.points:
                rows = known.get(point.period)
                if point.available_at is not None:
                    available = _iso(point.available_at, "available_at")
                    same = next((v for a, v in rows or () if a == available), None)
                    if same is None:
                        plan(point.period, available, point.value, point.pit, point.revision)
                    elif same == point.value:
                        unchanged += 1
                    else:
                        raise MacroError(
                            f"{sid} {point.period}: stored value {same} and fetched value "
                            f"{point.value} share the instant {available}"
                        )
                elif not rows:
                    try:
                        public = datetime.combine(
                            period_end(point.period) + timedelta(days=days + 1),
                            datetime.min.time(),
                            UTC,
                        )
                    except OverflowError:
                        public = datetime.max.replace(tzinfo=UTC)
                    if public <= fetched:
                        plan(point.period, _iso(public), point.value, "estimated", point.revision)
                    else:
                        plan(point.period, fetched_text, point.value, "captured", point.revision)
                elif rows[-1][1] == point.value:
                    unchanged += 1
                else:
                    if fetched_text <= rows[-1][0]:
                        raise MacroError(
                            f"{sid} {point.period}: fetched_at {fetched_text} is not after the "
                            f"latest stored instant {rows[-1][0]}"
                        )
                    plan(
                        point.period,
                        fetched_text,
                        point.value,
                        "captured",
                        point.revision or f"captured-{len(rows) + 1}",
                    )

            cursor = db.execute(
                "INSERT INTO fetches (series_id, fetched_at, citation, content_hash, points, "
                "new_periods, revisions, unchanged, warnings) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    sid,
                    fetched_text,
                    citation,
                    result.citation.content_hash,
                    len(result.points),
                    new_periods,
                    revisions,
                    unchanged,
                    json.dumps(list(result.warnings)),
                ),
            )
            fetch_id = int(cursor.lastrowid or 0)
            db.executemany(
                "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (
                        sid,
                        period,
                        period_end(period).isoformat(),
                        str(value),
                        available,
                        pit,
                        revision,
                        fetched_text,
                        fetch_id,
                    )
                    for period, available, value, pit, revision in planned
                ],
            )
            db.execute("COMMIT")
        except BaseException:
            with suppress(sqlite3.Error):
                db.execute("ROLLBACK")
            raise
        return IngestReport(
            sid,
            fetch_id,
            len(result.points),
            new_periods,
            revisions,
            unchanged,
            by_pit,
            tuple(result.warnings),
        )

    # ------------------------------------------------------------------ queries
    def _require(self, series_id: str) -> str:
        split_series_id(series_id)
        if (
            self._db.execute("SELECT 1 FROM series WHERE series_id=?", (series_id,)).fetchone()
            is None
        ):
            raise MacroError(f"unknown series {series_id!r}")
        return series_id

    def meta(self, series_id: str) -> SeriesMeta:
        """Stored metadata of a series (as of its latest ingest)."""
        self._require(series_id)
        record = self._db.execute(
            "SELECT provider, code, title, frequency, unit, area, concept, seasonal, scale, "
            "source_url, license, notes FROM series WHERE series_id=?",
            (series_id,),
        ).fetchone()
        *head, notes = record
        return SeriesMeta(*head, notes=tuple(json.loads(notes)))

    def list_series(
        self,
        *,
        provider: str | None = None,
        area: str | None = None,
        concept: str | None = None,
        query: str | None = None,
    ) -> list[SeriesMeta]:
        """Stored series, sorted by id; ``query`` is a case-insensitive substring of the id
        or title."""
        clauses, args = [], []
        for column, value in (("provider", provider), ("area", area), ("concept", concept)):
            if value is not None:
                if not isinstance(value, str):
                    raise MacroError(f"{column} must be a string")
                clauses.append(f"{column}=?")
                args.append(value)
        if query is not None:
            if not isinstance(query, str):
                raise MacroError("query must be a string")
            escaped = query.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append(
                "(lower(series_id) LIKE ? ESCAPE '\\' OR lower(title) LIKE ? ESCAPE '\\')"
            )
            args.extend([f"%{escaped}%"] * 2)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        ids = [
            r[0]
            for r in self._db.execute(
                f"SELECT series_id FROM series{where} ORDER BY series_id", args
            )
        ]
        return [self.meta(i) for i in ids]

    def _select(
        self,
        series_id: str,
        at: datetime | None,
        start: str | None,
        end: str | None,
        strict: bool,
    ) -> list[MacroRow]:
        self._require(series_id)
        clauses, args = ["series_id=?"], [series_id]
        if at is not None:
            clauses.append("available_at<=?")
            args.append(_iso(at, "at"))
        if strict:
            clauses.append("pit!='estimated'")
        if start is not None:
            clauses.append("period_end>=?")
            args.append(period_start(start).isoformat())
        if end is not None:
            clauses.append("period_end<=?")
            args.append(period_end(end).isoformat())
        sql = (
            "SELECT period, period_end, value, available_at, pit, revision FROM observations "
            f"WHERE {' AND '.join(clauses)} ORDER BY period, available_at"
        )
        newest: dict[str, MacroRow] = {}
        for record in self._db.execute(sql, args):
            row = _row(record)
            newest[row.period] = row  # ascending available_at: the last row wins
        return sorted(newest.values(), key=lambda r: (r.period_end, r.period))

    def asof(
        self,
        series_id: str,
        at: datetime,
        *,
        start: str | None = None,
        end: str | None = None,
        strict: bool = False,
    ) -> list[MacroRow]:
        """The latest revision of each period visible at ``at`` (``available_at <= at``, so a
        row stamped exactly ``at`` is visible), as :func:`latest_observations` selects them.

        ``start`` and ``end`` are canonical periods bounding the periods returned (a period is
        in range when it ends on or after ``start``'s first day and on or before ``end``'s last
        day).  ``strict=True`` ignores ``estimated`` rows, so only provider-stated or captured
        instants count.  Rows are ordered by period end.
        """
        if at is None:
            raise MacroError("asof needs an instant; use latest() for the look-ahead view")
        return self._select(series_id, at, start, end, strict)

    def latest(
        self,
        series_id: str,
        *,
        start: str | None = None,
        end: str | None = None,
        strict: bool = False,
    ) -> list[MacroRow]:
        """The newest revision of each period, ignoring time.

        This is **look-ahead** for research: it shows values that may not have been public at
        the dates you test.  Use :meth:`asof` with the decision instant instead.
        """
        return self._select(series_id, None, start, end, strict)

    def history(self, series_id: str, *, strict: bool = False) -> list[MacroRow]:
        """Every stored row of a series ordered by ``available_at`` (then period); the input
        for replaying what was known at each instant.  ``strict`` drops ``estimated`` rows."""
        self._require(series_id)
        records = self._db.execute(
            "SELECT period, period_end, value, available_at, pit, revision FROM observations "
            "WHERE series_id=?"
            + (" AND pit!='estimated'" if strict else "")
            + " ORDER BY available_at, period",
            (series_id,),
        )
        return [_row(r) for r in records]

    def revisions(self, series_id: str, period: str) -> list[MacroRow]:
        """Every stored revision of ``period``, oldest first."""
        self._require(series_id)
        period_frequency(period)
        records = self._db.execute(
            "SELECT period, period_end, value, available_at, pit, revision FROM observations "
            "WHERE series_id=? AND period=? ORDER BY available_at",
            (series_id, period),
        )
        return [_row(r) for r in records]

    def fetch_log(self, series_id: str) -> list[FetchRecord]:
        """Fetches of a series, oldest first."""
        self._require(series_id)
        records = self._db.execute(
            "SELECT id, series_id, fetched_at, citation, content_hash, points, new_periods, "
            "revisions, unchanged, warnings FROM fetches WHERE series_id=? ORDER BY id",
            (series_id,),
        ).fetchall()
        return [
            FetchRecord(
                r[0],
                r[1],
                _from_iso(r[2]),
                json.loads(r[3]),
                r[4],
                r[5],
                r[6],
                r[7],
                r[8],
                tuple(json.loads(r[9])),
            )
            for r in records
        ]

    def _view(
        self,
        series_id: str,
        as_of: datetime | None,
        start: str | None,
        end: str | None,
        strict: bool,
        all_revisions: bool,
    ) -> list[MacroRow]:
        if not all_revisions:
            return self._select(series_id, as_of, start, end, strict)
        self._require(series_id)
        rows: list[MacroRow] = []
        for period in sorted({r.period for r in self._select(series_id, None, start, end, False)}):
            for row in self.revisions(series_id, period):
                if (as_of is None or row.available_at <= as_of) and not (
                    strict and row.pit == "estimated"
                ):
                    rows.append(row)
        return sorted(rows, key=lambda r: (r.period_end, r.period, r.available_at))

    def to_table(
        self,
        series_id: str,
        *,
        as_of: datetime | None = None,
        start: str | None = None,
        end: str | None = None,
        strict: bool = False,
        all_revisions: bool = False,
    ) -> Table:
        """A :class:`~vietquant.tables.Table` of one series (``value`` becomes ``float``).

        ``as_of=None`` is the latest, look-ahead view.  ``all_revisions=True`` lists every
        revision visible at ``as_of`` instead of the newest per period.
        """
        rows = self._view(series_id, as_of, start, end, strict, all_revisions)
        return Table(
            {
                "period": [r.period for r in rows],
                "period_end": [r.period_end for r in rows],
                "value": [r.value for r in rows],
                "available_at": [r.available_at for r in rows],
                "pit": [r.pit for r in rows],
                "revision": [r.revision for r in rows],
            },
            name=series_id,
        )

    def export_csv(
        self,
        path: str | Path,
        series_id: str,
        *,
        as_of: datetime | None = None,
        start: str | None = None,
        end: str | None = None,
        strict: bool = False,
        all_revisions: bool = False,
    ) -> Path:
        """Write the same view as :meth:`to_table` to ``path`` with exact decimal text."""
        rows = self._view(series_id, as_of, start, end, strict, all_revisions)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["series_id", "period", "period_end", "value", "available_at", "pit", "revision"]
            )
            for r in rows:
                writer.writerow(
                    [
                        series_id,
                        r.period,
                        r.period_end.isoformat(),
                        str(r.value),
                        r.available_at.isoformat().replace("+00:00", "Z"),
                        r.pit,
                        r.revision,
                    ]
                )
        return target
