"""Lake layout, dataset schemas and the small SQLite coverage log.

Layout (Hive style, one directory level per ``key=value``; values are percent-encoded so a
symbol such as ``BTC/USDT`` or ``^VNINDEX`` is a safe path component)::

    <root>/kind=bars/interval=1d/venue=HOSE/symbol=HPG/year=2025/part-*.parquet
    <root>/kind=trades/venue=BINANCE/symbol=BTCUSDT/date=2026-11-20/part-*.parquet
    <root>/catalog.sqlite                      # coverage log written by ``ingest_bars``

This module is pure standard library: it describes datasets and walks directories, and
never imports pyarrow or DuckDB.  Parquet statistics are read by :mod:`vietquant.lake.store`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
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
            ),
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
            ),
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
            ),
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
class CoverageLog:
    """Which time ranges of which bar series were fetched successfully.

    Bars are not present on weekends or holidays, so "no rows" is not "not fetched"; the
    incremental ingest therefore records the *requested and answered* ranges here and only
    asks the provider for the gaps.  Ranges are inclusive nanosecond intervals, kept merged.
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
            " source TEXT NOT NULL, updated_ns INTEGER NOT NULL)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS coverage_key ON coverage (dataset, interval, instrument)"
        )
        return conn

    def covered(self, dataset: str, interval: str, instrument: str) -> list[tuple[int, int]]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        try:
            rows = conn.execute(
                "SELECT start_ns, end_ns FROM coverage WHERE dataset=? AND interval=? AND"
                " instrument=? ORDER BY start_ns",
                (dataset, interval, instrument),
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
    ) -> None:
        """Record ``[start_ns, end_ns]`` as fetched, merging with touching ranges."""
        if end_ns < start_ns:
            raise ValueError("coverage end precedes start")
        conn = self._connect(create=True)
        assert conn is not None
        try:
            with conn:
                rows = conn.execute(
                    "SELECT rowid, start_ns, end_ns FROM coverage WHERE dataset=? AND interval=?"
                    " AND instrument=? AND start_ns<=? AND end_ns>=?",
                    (
                        dataset,
                        interval,
                        instrument,
                        end_ns + _COVERAGE_JOIN_NS,
                        start_ns - _COVERAGE_JOIN_NS,
                    ),
                ).fetchall()
                for rowid, a, b in rows:
                    start_ns, end_ns = min(start_ns, a), max(end_ns, b)
                    conn.execute("DELETE FROM coverage WHERE rowid=?", (rowid,))
                conn.execute(
                    "INSERT INTO coverage VALUES (?,?,?,?,?,?,?)",
                    (dataset, interval, instrument, start_ns, end_ns, source, now_ns),
                )
        finally:
            conn.close()

    def rows(self) -> list[dict[str, object]]:
        conn = self._connect(create=False)
        if conn is None:
            return []
        try:
            cur = conn.execute(
                "SELECT dataset, interval, instrument, start_ns, end_ns, source FROM coverage"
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
