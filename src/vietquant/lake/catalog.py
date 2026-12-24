"""Lake layout, dataset schemas and the small SQLite coverage log.

Layout (Hive style, one directory level per ``key=value``; values are percent-encoded so a
symbol such as ``BTC/USDT`` or ``^VNINDEX`` is a safe path component)::

    <root>/kind=bars/interval=1d/venue=HOSE/symbol=HPG/year=2025/part-*.parquet
    <root>/kind=trades/venue=BINANCE/symbol=BTCUSDT/date=2026-11-20/part-*.parquet
    <root>/catalog.sqlite                      # coverage log (statuses, sources, as-of)

This module is pure standard library: it describes datasets and walks directories, and
never imports pyarrow or DuckDB.  Parquet statistics are read by :mod:`vietquant.lake.store`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

_COVERAGE_JOIN_NS = 1_000  # ranges closer than 1 microsecond are one range (datetime precision)


class LakeError(ValueError):
    """The lake refused an invalid request or found unreadable stored data."""


# Column codes: i int64 | b bool | s string | d decimal128(38,10) | e enum value (string) |
# lv list of (price, size) levels | j JSON object; a trailing "?" marks a nullable column.
Column = tuple[str, str]


@dataclass(frozen=True, slots=True)
class Dataset:
    """One kind of record and how it is stored.

    ``bucket`` is the last partition level: ``year`` (of ``ts_event``) for bars, ``date`` (UTC,
    of ``ts_init``) for events.  ``time`` is the column that the bucket and all pruning use.
    ``event`` is the :attr:`vietquant.runtime.events.Event.kind` stored here.
    """

    name: str
    event: str
    columns: tuple[Column, ...]
    bucket: str = "date"
    interval: bool = False
    #: columns added after files were written: a file without one reads as the column's default
    #: (``False``, ``""``, 0, or null for a nullable column)
    added: tuple[str, ...] = ()

    @property
    def time(self) -> str:
        return "ts_event" if self.bucket == "year" else "ts_init"

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.columns)

    @property
    def has_instrument(self) -> bool:
        return "instrument" in self.names

    @property
    def stored_only(self) -> tuple[str, ...]:
        """Stored columns that are not fields of the event class (bar provenance)."""
        return ("source",) if self.interval else ()

    @property
    def order(self) -> tuple[str, ...]:
        """Canonical row order: time first, then ids, then every other column.

        Ties on the time columns are therefore broken deterministically, by instrument and
        sequence number and then by value, not by arrival order.
        """
        head = [self.time, *(c for c in ("ts_event", "ts_init") if c != self.time)]
        head += [c for c in ("instrument", "sequence") if c in self.names]
        return tuple(head + [n for n in self.names if n not in head])


def _event_columns(*rest: Column) -> tuple[Column, ...]:
    return (("ts_event", "i"), ("ts_init", "i"), *rest)


DATASETS: dict[str, Dataset] = {
    ds.name: ds
    for ds in (
        Dataset(
            "bars",
            "bar",
            _event_columns(
                ("instrument", "s"),
                ("open", "d"),
                ("high", "d"),
                ("low", "d"),
                ("close", "d"),
                ("volume", "d"),
                ("source", "s"),
            ),
            bucket="year",
            interval=True,
        ),
        Dataset(
            "trades",
            "trade",
            _event_columns(
                ("instrument", "s"),
                ("price", "d"),
                ("size", "d"),
                ("aggressor", "e?"),
                ("trade_id", "s"),
                ("off_book", "b"),
            ),
            added=("off_book",),
        ),
        Dataset(
            "quotes",
            "quote",
            _event_columns(
                ("instrument", "s"),
                ("bid", "d?"),
                ("bid_size", "d"),
                ("ask", "d?"),
                ("ask_size", "d"),
            ),
        ),
        Dataset(
            "book",
            "book",
            _event_columns(("instrument", "s"), ("sequence", "i"), ("bids", "lv"), ("asks", "lv")),
        ),
        Dataset(
            "book_delta",
            "book_delta",
            _event_columns(
                ("instrument", "s"),
                ("sequence", "i"),
                ("side", "e"),
                ("price", "d"),
                ("size", "d"),
            ),
        ),
        Dataset(
            "funding",
            "funding",
            _event_columns(
                ("instrument", "s"),
                ("rate", "d"),
                ("interval_ns", "i"),
                ("mark_price", "d?"),
                ("index_price", "d?"),
                ("open_interest", "d?"),
                ("next_funding_ns", "i"),
                ("settled", "b"),
            ),
        ),
        Dataset(
            "status",
            "status",
            _event_columns(
                ("instrument", "s"),
                ("status", "e"),
                ("reference", "d?"),
                ("floor", "d?"),
                ("ceiling", "d?"),
                ("detail", "s"),
            ),
        ),
        Dataset(
            "orders",
            "order",
            _event_columns(
                ("client_order_id", "s"),
                ("instrument", "s"),
                ("state", "e"),
                ("side", "e"),
                ("quantity", "d"),
                ("order_type", "s"),
                ("price", "d?"),
                ("filled", "d"),
                ("venue_order_id", "s"),
                ("reason", "s"),
                ("trigger_price", "d?"),
                ("reason_code", "s"),
            ),
            added=("trigger_price", "reason_code"),
        ),
        Dataset(
            "fills",
            "fill",
            _event_columns(
                ("client_order_id", "s"),
                ("instrument", "s"),
                ("side", "e"),
                ("price", "d"),
                ("quantity", "d"),
                ("fee", "d"),
                ("liquidity", "s"),
                ("trade_id", "s"),
                ("fee_instrument", "s"),
                ("fee_quantity", "d"),
            ),
            added=("fee_instrument", "fee_quantity"),
        ),
        Dataset(
            "positions",
            "position",
            _event_columns(
                ("instrument", "s"),
                ("quantity", "d"),
                ("average_price", "d"),
                ("settled", "d"),
                ("realized_pnl", "d"),
            ),
        ),
        Dataset(
            "accounts",
            "account",
            _event_columns(
                ("currency", "s"),
                ("cash", "d"),
                ("equity", "d"),
                ("buying_power", "d"),
                ("margin_used", "d"),
            ),
        ),
        Dataset("timers", "timer", _event_columns(("name", "s"))),
        Dataset(
            "logs",
            "log",
            _event_columns(("level", "s"), ("message", "s"), ("source", "s"), ("data", "j")),
        ),
    )
}
_BY_EVENT = {ds.event: ds for ds in DATASETS.values()}
NO_INSTRUMENT = "_"  # venue and symbol directory of events that carry no instrument


def dataset_for(name: str) -> Dataset:
    """Resolve a dataset by name (``"trades"``) or event kind (``"trade"``)."""
    found = DATASETS.get(name) or _BY_EVENT.get(name)
    if found is None:
        raise LakeError(f"unknown kind {name!r}; choose from {sorted(DATASETS)}")
    return found


def encode(value: str) -> str:
    """Percent-encode one path component (never empty, never contains a separator)."""
    if not value:
        raise ValueError("partition values must be nonempty")
    return quote(value, safe="")


@dataclass(frozen=True, slots=True)
class Partition:
    """One leaf directory of the lake."""

    dataset: str
    interval: str | None
    venue: str
    symbol: str
    bucket: str  # "2025" for bars, "2026-11-20" for events
    path: Path

    def files(self) -> list[Path]:
        return sorted(self.path.glob("part-*.parquet"))

    @property
    def instrument(self) -> str | None:
        return None if self.venue == NO_INSTRUMENT else f"{self.venue}:{self.symbol}"


def partition_dir(
    root: Path, ds: Dataset, interval: str | None, venue: str, symbol: str, bucket: str
) -> Path:
    path = root / f"kind={ds.name}"
    if ds.interval:
        if not interval:
            raise ValueError("bars need an interval")
        path = path / f"interval={encode(interval)}"
    return (
        path
        / f"venue={encode(venue)}"
        / f"symbol={encode(symbol)}"
        / (f"{ds.bucket}={encode(bucket)}")
    )


def _children(path: Path, key: str) -> Iterator[tuple[str, Path]]:
    if not path.is_dir():
        return
    prefix = f"{key}="
    for child in sorted(path.iterdir()):
        if child.is_dir() and child.name.startswith(prefix):
            yield unquote(child.name[len(prefix) :]), child


def list_partitions(
    root: Path,
    dataset: str | None = None,
    *,
    interval: str | None = None,
    venue: str | None = None,
    symbol: str | None = None,
    instruments: set[tuple[str, str]] | None = None,
    bucket_ok: object = None,
) -> Iterator[Partition]:
    """Walk the lake, pruning directories by name before descending.

    ``instruments`` is a set of ``(venue, symbol)`` pairs; ``bucket_ok`` is an optional
    ``str -> bool`` predicate on the year/date directory.  Only partitions that exist and hold
    at least one parquet file are yielded.
    """
    for ds in DATASETS.values():
        if dataset is not None and ds.name != dataset:
            continue
        levels: Iterator[tuple[str | None, Path]] = iter([(None, root / f"kind={ds.name}")])
        if ds.interval:
            levels = (
                (iv, p)
                for _, base in levels
                for iv, p in _children(base, "interval")
                if interval is None or iv == interval
            )
        for iv, base in levels:
            for v, vpath in _children(base, "venue"):
                if venue is not None and v != venue:
                    continue
                for s, spath in _children(vpath, "symbol"):
                    if symbol is not None and s != symbol:
                        continue
                    if instruments is not None and (v, s) not in instruments:
                        continue
                    for b, bpath in _children(spath, ds.bucket):
                        if callable(bucket_ok) and not bucket_ok(b):
                            continue
                        part = Partition(ds.name, iv, v, s, b, bpath)
                        if any(bpath.glob("part-*.parquet")):
                            yield part


def ns_to_date(ts_ns: int) -> str:
    """UTC calendar date (``YYYY-MM-DD``) of a nanosecond timestamp."""
    return datetime.fromtimestamp(ts_ns // 1_000_000_000, UTC).strftime("%Y-%m-%d")


def ns_to_year(ts_ns: int) -> str:
    return str(datetime.fromtimestamp(ts_ns // 1_000_000_000, UTC).year)


# ------------------------------------------------------------------------- coverage log
#: What a recorded range is evidence of.  ``complete``: an answer with bars in which every
#: session the trading calendar expects (wholly inside the range) has at least one bar.
#: ``partial``: the same, but some expected sessions have no bar (a halt, a vendor hole, days
#: before a listing).  ``unchecked``: an answer with bars, no calendar given, so completeness
#: was not checked.  ``closed``: no bar can exist in the range, by a trading calendar
#: (``basis`` ``"calendar <name>"``) or by a person's declaration (``basis`` is their reason).
#: ``unknown``: recorded before statuses existed, possibly an empty answer; refetch to verify.
#: ``conflict``: a trading day holds more than one stored daily bar, the trace of two timestamp
#: conventions (17:00Z and 08:00Z for one Vietnamese session); nothing was removed, rebuild it.
#: An empty answer over a range in which a bar could exist is never recorded.
COVERAGE_STATUSES = ("complete", "partial", "unchecked", "closed", "unknown", "conflict")
#: Columns added to the log after its first release: (name, declaration).  Older rows get
#: status ``unknown`` and an ``as_of_ns`` equal to their last update.
_ADDED_COLUMNS = (
    ("status", "TEXT NOT NULL DEFAULT 'unknown'"),
    ("licence_ref", "TEXT NOT NULL DEFAULT ''"),
    ("basis", "TEXT NOT NULL DEFAULT ''"),
    ("as_of_ns", "INTEGER NOT NULL DEFAULT 0"),
)
_COLUMNS = (
    "dataset", "interval", "instrument", "start_ns", "end_ns", "source", "updated_ns",
    *(name for name, _ in _ADDED_COLUMNS),
)  # fmt: skip


def _merged_status(a: str, b: str) -> str | None:
    """The status of two touching ranges recorded as one, or ``None`` if they stay apart.

    A closed stretch holds no expected session, so it joins a complete or partial neighbour
    without changing what that neighbour says.
    """
    if a == b:
        return a
    pair = {a, b}
    if pair == {"closed", "complete"}:
        return "complete"
    if pair == {"closed", "partial"}:
        return "partial"
    return None


class CoverageLog:
    """Which time ranges of which bar series the lake holds evidence for, and of what.

    Bars are not present on weekends, holidays or lunch breaks, so "no rows" is not "not
    fetched"; and an empty answer is not proof of a closed market either (an outage, a rate
    limit or a vendor that has not published yet answers with no rows too).  Each range
    therefore carries a ``status`` (:data:`COVERAGE_STATUSES`), the ``source`` that answered
    it, the catalog key of that source's terms (``licence_ref``), the ``basis`` of a calendar or
    declared verdict, ``as_of_ns`` (the earliest fetch still represented in the range) and
    ``updated_ns`` (the latest).  Ranges are inclusive nanosecond intervals; a new record
    replaces what it overlaps, and touching ranges that say the same thing are kept merged.
    """

    def __init__(self, root: Path) -> None:
        self.path = root / "catalog.sqlite"

    def _connect(self, *, create: bool) -> sqlite3.Connection | None:
        if not create and not self.path.exists():
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS coverage (dataset TEXT NOT NULL, interval TEXT NOT NULL,"
            " instrument TEXT NOT NULL, start_ns INTEGER NOT NULL, end_ns INTEGER NOT NULL,"
            " source TEXT NOT NULL, updated_ns INTEGER NOT NULL, "
            + ", ".join(f"{name} {decl}" for name, decl in _ADDED_COLUMNS)
            + ")"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS coverage_key ON coverage (dataset, interval, instrument)"
        )
        self._migrate(conn)
        return conn

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Add the columns a log written by an older version lacks (once, under a lock)."""
        if {r[1] for r in conn.execute("PRAGMA table_info(coverage)")} >= set(_COLUMNS):
            return
        conn.execute("BEGIN IMMEDIATE")
        try:
            have = {r[1] for r in conn.execute("PRAGMA table_info(coverage)")}
            for name, decl in _ADDED_COLUMNS:
                if name not in have:
                    conn.execute(f"ALTER TABLE coverage ADD COLUMN {name} {decl}")
            if "as_of_ns" not in have:
                conn.execute("UPDATE coverage SET as_of_ns = updated_ns")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    def ranges(self, dataset: str, interval: str, instrument: str) -> list[tuple[int, int, str]]:
        """``(start_ns, end_ns, status)`` of every recorded range of one series, oldest first."""
        conn = self._connect(create=False)
        if conn is None:
            return []
        try:
            rows = conn.execute(
                "SELECT start_ns, end_ns, status FROM coverage WHERE dataset=? AND interval=?"
                " AND instrument=? ORDER BY start_ns",
                (dataset, interval, instrument),
            ).fetchall()
        finally:
            conn.close()
        return [(int(a), int(b), str(s)) for a, b, s in rows]

    def covered(
        self,
        dataset: str,
        interval: str,
        instrument: str,
        *,
        fetched_since: int | None = None,
    ) -> list[tuple[int, int]]:
        """Recorded ranges of one series; with ``fetched_since`` only those whose earliest
        fetch (``as_of_ns``) is at or after it, so older ones are fetched again."""
        conn = self._connect(create=False)
        if conn is None:
            return []
        since = -(2**63) if fetched_since is None else fetched_since
        try:
            rows = conn.execute(
                "SELECT start_ns, end_ns FROM coverage WHERE dataset=? AND interval=? AND"
                " instrument=? AND as_of_ns>=? ORDER BY start_ns",
                (dataset, interval, instrument, since),
            ).fetchall()
        finally:
            conn.close()
        return [(int(a), int(b)) for a, b in rows]

    def add(
        self,
        dataset: str,
        interval: str,
        instrument: str,
        start_ns: int,
        end_ns: int,
        *,
        source: str,
        now_ns: int,
        status: str = "unknown",
        licence_ref: str = "",
        basis: str = "",
    ) -> None:
        """Record ``[start_ns, end_ns]`` as ``status`` evidence fetched at ``now_ns``.

        The new range replaces the parts of older ranges it overlaps (the latest answer is
        what the lake holds); touching ranges with the same source, licence and basis whose
        statuses agree (see :func:`_merged_status`) are merged.  ``closed`` needs a ``basis``.
        """
        if end_ns < start_ns:
            raise ValueError("coverage end precedes start")
        if status not in COVERAGE_STATUSES:
            raise ValueError(f"coverage status must be one of {list(COVERAGE_STATUSES)}")
        if status == "closed" and not basis.strip():
            raise ValueError("a closed range needs its basis (a calendar or a stated reason)")
        conn = self._connect(create=True)
        assert conn is not None
        key = (dataset, interval, instrument)
        as_of, updated = now_ns, now_ns
        try:
            with conn:
                rows = conn.execute(
                    "SELECT rowid, start_ns, end_ns, status, source, licence_ref, basis,"
                    " as_of_ns, updated_ns FROM coverage WHERE dataset=? AND interval=?"
                    " AND instrument=? AND start_ns<=? AND end_ns>=? ORDER BY start_ns",
                    (*key, end_ns + _COVERAGE_JOIN_NS, start_ns - _COVERAGE_JOIN_NS),
                ).fetchall()
                keep: list[tuple[Any, ...]] = []
                for rowid, a, b, r_status, r_source, r_ref, r_basis, r_as_of, r_upd in rows:
                    conn.execute("DELETE FROM coverage WHERE rowid=?", (rowid,))
                    left = (a, min(b, start_ns - _COVERAGE_JOIN_NS))
                    right = (max(a, end_ns + _COVERAGE_JOIN_NS), b)
                    pieces = [p for p in (left, right) if p[0] <= p[1]]
                    if not pieces:
                        continue  # wholly replaced by the new answer
                    merged = None
                    if (r_source, r_ref, r_basis) == (source, licence_ref, basis):
                        merged = _merged_status(status, r_status)
                    if merged is not None:
                        status = merged
                        start_ns = min(start_ns, pieces[0][0])
                        end_ns = max(end_ns, pieces[-1][1])
                        as_of, updated = min(as_of, r_as_of), max(updated, r_upd)
                        continue
                    keep.extend(
                        (*key, lo, hi, r_source, r_upd, r_status, r_ref, r_basis, r_as_of)
                        for lo, hi in pieces
                    )
                keep.append(
                    (*key, start_ns, end_ns, source, updated, status, licence_ref, basis, as_of)
                )
                conn.executemany(
                    f"INSERT INTO coverage ({', '.join(_COLUMNS)}) VALUES"
                    f" ({', '.join('?' * len(_COLUMNS))})",
                    keep,
                )
        finally:
            conn.close()

    def rows(self) -> list[dict[str, object]]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        try:
            cur = conn.execute(
                "SELECT dataset, interval, instrument, start_ns, end_ns, status, source,"
                " licence_ref, basis, as_of_ns, updated_ns FROM coverage"
                " ORDER BY dataset, interval, instrument, start_ns"
            )
            names = [d[0] for d in cur.description]
            return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]
        finally:
            conn.close()


def missing_ranges(
    start_ns: int, end_ns: int, covered: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Sub-ranges of ``[start_ns, end_ns]`` (inclusive) not inside any ``covered`` range."""
    gaps: list[tuple[int, int]] = []
    cursor = start_ns
    for a, b in sorted(covered):
        if b < cursor:
            continue
        if a > end_ns:
            break
        if a - _COVERAGE_JOIN_NS >= cursor:
            gaps.append((cursor, a - _COVERAGE_JOIN_NS))
        cursor = max(cursor, b + _COVERAGE_JOIN_NS)
        if cursor > end_ns:
            break
    if cursor <= end_ns:
        gaps.append((cursor, end_ns))
    return gaps
