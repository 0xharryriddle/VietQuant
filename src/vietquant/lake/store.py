"""The data lake: Hive-partitioned Parquet on local disk, read and queried through DuckDB.

Storage model
    * Prices, sizes and amounts are stored as ``decimal128(38, 10)``: exact, 16 bytes, native
      in DuckDB arithmetic and Parquet statistics, and Decimal in -> Decimal out.  A value that
      needs more than 10 fractional digits (or 28 integer digits) is *rejected* with the column
      named, never rounded.  Strings would round-trip too but cost more space and need a cast
      in every query; floats are not exact.  Decimals read back are trimmed (``100`` not
      ``100.0000000000``) and compare equal to what was written.
    * Timestamps are ``int64`` UTC nanoseconds (``ts_event``, ``ts_init``) exactly as in
      :mod:`vietquant.runtime.events`; SQL views add a ``ts`` TIMESTAMP column.
    * Every partition holds the rows of one instrument for one year (bars) or one UTC day of
      ``ts_init`` (events).  Writes never modify a file in place: new rows are merged with the
      files whose time range overlaps them, the result is written to a new file, and the old
      files are removed.  Bars are upserted by ``(instrument, ts_event)`` (the newest write
      wins); events are de-duplicated by whole-row equality.  Rows are stored in canonical
      order (see :attr:`Dataset.order`), so ties on the clock are broken deterministically,
      not by arrival.
    * A partition's *content hash* is an order-independent digest of its logical rows, so it
      is unchanged by compaction or by how rows were split across files.

Limits: one writer at a time per lake (an advisory ``flock`` serialises processes on POSIX);
a crash between writing a merged file and deleting the files it replaces leaves duplicate rows
that the next write or ``compact()`` removes.  The lake is not encrypted and not a backup.
"""

from __future__ import annotations

import heapq
import json
import os
import uuid
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from decimal import Context, Decimal
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vietquant.core.domain import NS_PER_DAY, Bar, Side, from_ns, to_ns
from vietquant.lake.catalog import (
    DATASETS,
    NO_INSTRUMENT,
    CoverageLog,
    Dataset,
    LakeError,
    Partition,
    dataset_for,
    list_partitions,
    ns_to_date,
    partition_dir,
)
from vietquant.runtime.events import (
    EVENT_TYPES,
    BookLevel,
    Event,
    InstrumentStatus,
    OrderState,
    split_instrument,
)
from vietquant.tables import Table, require

try:  # POSIX advisory locking; absent on Windows, where writers must be coordinated by the caller
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from vietquant.data.bars import MarketData

_DECIMAL_PRECISION = 38
_DECIMAL_SCALE = 10
_CTX = Context(prec=_DECIMAL_PRECISION + 2)
_ONE = Decimal(1)
_ROW_GROUP = 250_000
_READ_BATCH = 50_000
_ENUMS = {"aggressor": Side, "side": Side, "state": OrderState, "status": InstrumentStatus}
_BAR_COLUMNS = ("symbol", "ts", "open", "high", "low", "close", "volume")
_TOKEN_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
_GLOB_CHARS = frozenset("*?[]")


@dataclass(frozen=True, slots=True)
class WriteSummary:
    """Outcome of a write: ``rows`` offered, ``added`` net new rows after upsert/dedup,
    ``changed`` stored bars whose values or source an upsert replaced (superseded rows)."""

    rows: int = 0
    added: int = 0
    partitions: int = 0
    files: int = 0
    changed: int = 0

    def __add__(self, other: WriteSummary) -> WriteSummary:
        return WriteSummary(
            self.rows + other.rows,
            self.added + other.added,
            self.partitions + other.partitions,
            self.files + other.files,
            self.changed + other.changed,
        )


@dataclass(frozen=True, slots=True)
class CompactSummary:
    partitions: int
    files_before: int
    files_after: int
    rows: int
    duplicates_removed: int


def default_root() -> Path:
    """``$VIETQUANT_LAKE`` or ``~/.vietquant/lake``."""
    return Path(os.environ.get("VIETQUANT_LAKE") or Path.home() / ".vietquant" / "lake")


# ----------------------------------------------------------------------------- arrow codecs
def _arrow_type(code: str) -> Any:
    pa = require("pyarrow")
    dec = pa.decimal128(_DECIMAL_PRECISION, _DECIMAL_SCALE)
    base = code.rstrip("?")
    return {
        "i": pa.int64(),
        "b": pa.bool_(),
        "s": pa.string(),
        "d": dec,
        "e": pa.string(),
        "j": pa.string(),
        "lv": pa.list_(pa.struct([("price", dec), ("size", dec)])),
    }[base]


def arrow_schema(ds: Dataset) -> Any:
    pa = require("pyarrow")
    return pa.schema([pa.field(name, _arrow_type(code)) for name, code in ds.columns])


def _column(ds: Dataset, name: str, code: str, values: list[Any]) -> Any:
    """Encode one column; ``LakeError`` names ``dataset.column`` on any bad value."""
    pa = require("pyarrow")
    base = code.rstrip("?")
    try:
        if base == "e":
            values = [None if v is None else v.value for v in values]
        elif base == "lv":
            values = [[{"price": lv.price, "size": lv.size} for lv in level] for level in values]
        elif base == "j":
            values = [json.dumps(v, sort_keys=True, separators=(",", ":")) for v in values]
        array = pa.array(values, _arrow_type(code))
    except (pa.ArrowException, TypeError, ValueError, OverflowError, AttributeError) as exc:
        raise LakeError(
            f"{ds.name}.{name}: value not storable as decimal({_DECIMAL_PRECISION},"
            f"{_DECIMAL_SCALE}) / expected type: {exc}"
            if base in ("d", "lv")
            else f"{ds.name}.{name}: {exc}"
        ) from exc
    if not code.endswith("?") and array.null_count:
        raise LakeError(f"{ds.name}.{name}: missing value")
    return array


def _trim(value: Decimal) -> Decimal:
    out = value.normalize(_CTX)
    return out if out.as_tuple().exponent <= 0 else out.quantize(_ONE, context=_CTX)  # type: ignore[operator]


def _decode(name: str, code: str, array: Any) -> list[Any]:
    base = code.rstrip("?")
    values = array.to_pylist()
    if base == "d":
        return [None if v is None else _trim(v) for v in values]
    if base == "e":
        enum = _ENUMS[name]
        return [None if v is None else enum(v) for v in values]
    if base == "lv":
        return [
            tuple(BookLevel(price=_trim(x["price"]), size=_trim(x["size"])) for x in level)
            for level in values
        ]
    if base == "j":
        return [json.loads(v) for v in values]
    return values


def _to_ns(value: datetime | int | None, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise LakeError(f"{field}: expected a datetime or integer nanoseconds")
    if isinstance(value, int):
        return value
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise LakeError(f"{field}: datetimes must be timezone-aware")
        return to_ns(value)
    raise LakeError(f"{field}: expected a datetime or integer nanoseconds")


def _token(value: str, field: str) -> str:
    if not isinstance(value, str) or not value or ":" in value:
        raise LakeError(f"{field}: must be a nonempty string without ':'")
    return value


def _interval(value: str) -> str:
    if not isinstance(value, str) or not value or not set(value) <= _TOKEN_CHARS:
        raise LakeError("interval: use letters, digits, '_', '.', '-' only, e.g. '1d'")
    return value


def _sql_str(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _files_sql(files: Sequence[Path], ds: Dataset) -> str:
    return _with_added(ds, "read_parquet([" + ", ".join(_sql_str(str(f)) for f in files) + "]", "")


def _added(ds: Dataset) -> dict[str, tuple[str, str]]:
    """DuckDB type and default of every column of ``ds`` added after files were written."""
    decimal = f"DECIMAL({_DECIMAL_PRECISION},{_DECIMAL_SCALE})"
    kinds = {"b": ("BOOLEAN", "false"), "s": ("VARCHAR", "''"), "d": (decimal, f"0::{decimal}")}
    codes = dict(ds.columns)
    out = {}
    for name in ds.added:
        kind, default = kinds[codes[name].rstrip("?")]
        out[name] = kind, "NULL" if codes[name].endswith("?") else default
    return out


def _with_added(ds: Dataset, scan: str, extra: str) -> str:
    """The table of ``scan`` (an open ``read_parquet(`` call) with every column of ``ds``: one
    added after a file was written reads as its default."""
    if not ds.added:
        return f"{scan}{extra})"
    added = _added(ds)
    null = ", ".join(f"NULL::{kind} AS {_qi(n)}" for n, (kind, _) in added.items())
    fill = ", ".join(
        f"coalesce({_qi(n)}, {default}) AS {_qi(n)}" for n, (_, default) in added.items()
    )
    return (
        f"(SELECT * REPLACE ({fill}) FROM (SELECT * FROM {scan}{extra}, union_by_name = true) "
        f"UNION ALL BY NAME SELECT {null} WHERE false))"
    )


def _latest_copies(ds: Dataset, rows: str) -> str:
    """``rows`` (a query of distinct rows) without the copies an older version stored: a row with
    only defaults in the added columns gives way to one that is equal in all the others."""
    known = " OR ".join(
        f"{_qi(n)} IS DISTINCT FROM {default}" for n, (_, default) in _added(ds).items()
    )
    same = " AND ".join(
        f"f.{_qi(n)} IS NOT DISTINCT FROM d.{_qi(n)}" for n in ds.names if n not in ds.added
    )
    return (
        f"SELECT * FROM (WITH d AS MATERIALIZED ({rows}), f AS (SELECT * FROM d WHERE {known}) "
        f"SELECT * FROM d WHERE {known} OR NOT EXISTS (SELECT 1 FROM f WHERE {same}))"
    )


def _qi(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _decimal(value: object, field: str) -> Decimal:
    """Exact Decimal from a Table cell (floats use their shortest repr, i.e. what was printed)."""
    if isinstance(value, Decimal):
        out = value
    elif isinstance(value, bool) or value is None:
        raise LakeError(f"bars.{field}: missing or non-numeric value {value!r}")
    elif isinstance(value, int | float):
        out = Decimal(repr(value))
    else:
        raise LakeError(f"bars.{field}: non-numeric value {value!r}")
    if not out.is_finite():
        raise LakeError(f"bars.{field}: non-finite value {value!r}")
    return out


# ----------------------------------------------------------------------------------- Lake
class Lake:
    """A local data lake.  See the module docstring for the storage model.

    ``last_scan`` lists the parquet files the most recent read touched (diagnostics and
    partition-pruning tests).  Requires the ``vietquant[data]`` extra.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root).expanduser() if root is not None else default_root()
        if _GLOB_CHARS & set(str(self.root)):
            raise LakeError("lake root must not contain glob characters (* ? [ ])")
        self.last_scan: tuple[Path, ...] = ()
        self._lock_depth = 0
        self._coverage = CoverageLog(self.root)

    def __repr__(self) -> str:
        return f"Lake({str(self.root)!r})"

    @property
    def coverage_log(self) -> CoverageLog:
        return self._coverage

    # ----------------------------------------------------------------------- plumbing
    @staticmethod
    def _duck() -> Any:
        return require("duckdb").connect()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        if self._lock_depth:
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".lock").open("a") as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            self._lock_depth = 1
            try:
                yield
            finally:
                self._lock_depth = 0
                if fcntl is not None:
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def _stats(self, ds: Dataset, path: Path) -> tuple[int, int | None, int | None]:
        """``(rows, min_time, max_time)`` of one file from its Parquet footer."""
        pq = require("pyarrow.parquet")
        meta = pq.ParquetFile(path).metadata
        if meta.num_rows == 0:
            return 0, None, None
        leaves = [meta.schema.column(i).name for i in range(meta.num_columns)]
        idx = leaves.index(ds.time)
        lows: list[int] = []
        highs: list[int] = []
        for group in range(meta.num_row_groups):
            st = meta.row_group(group).column(idx).statistics
            if st is None or not st.has_min_max:
                column = pq.read_table(path, columns=[ds.time])[ds.time].combine_chunks()
                pc = require("pyarrow.compute")
                bounds = pc.min_max(column).as_py()
                return meta.num_rows, bounds["min"], bounds["max"]
            lows.append(st.min)
            highs.append(st.max)
        return meta.num_rows, min(lows), max(highs)

    def _query(self, conn: Any, sql: str, **tables: Any) -> Any:
        for name, table in tables.items():
            conn.register(name, table)
        return conn.execute(sql).to_arrow_table()

    def _merged_sql(self, ds: Dataset, files: Sequence[Path], new: bool) -> str:
        cols = ", ".join(_qi(n) for n in ds.names)
        order = ", ".join(_qi(n) for n in ds.order)
        parts = []
        if files:
            parts.append(
                f"SELECT {cols}, 0 AS _pri, 0::BIGINT AS _pos FROM {_files_sql(files, ds)}"
            )
        if new:
            pos = "_pos" if ds.interval else "0::BIGINT"
            parts.append(f"SELECT {cols}, 1 AS _pri, {pos} AS _pos FROM new_rows")
        union = " UNION ALL ".join(parts)
        if ds.interval:  # bars: upsert by (instrument, ts_event), newest write wins
            return (
                f"SELECT {cols} FROM (SELECT {cols}, row_number() OVER (PARTITION BY "
                f"instrument, ts_event ORDER BY _pri DESC, _pos DESC) AS _rn FROM ({union})) "
                f"WHERE _rn = 1 ORDER BY {order}"
            )
        rows = f"SELECT DISTINCT {cols} FROM ({union})"
        return f"{_latest_copies(ds, rows) if ds.added else rows} ORDER BY {order}"

    def _changed_sql(self, ds: Dataset, files: Sequence[Path]) -> str:
        """Count stored bars whose key ``new_rows`` repeats with other values or source."""
        cols = ", ".join(_qi(n) for n in ds.names)
        differ = " OR ".join(
            f"o.{_qi(n)} IS DISTINCT FROM n.{_qi(n)}"
            for n in ds.names
            if n not in ("instrument", "ts_event")
        )
        return (
            f"SELECT count(*) FROM (SELECT DISTINCT o.instrument, o.ts_event FROM "
            f"(SELECT DISTINCT {cols} FROM {_files_sql(files, ds)}) AS o JOIN (SELECT {cols} FROM "
            f"(SELECT {cols}, row_number() OVER (PARTITION BY instrument, ts_event ORDER BY "
            f"_pos DESC) AS _rn FROM new_rows) WHERE _rn = 1) AS n ON "
            f"o.instrument = n.instrument AND o.ts_event = n.ts_event WHERE {differ})"
        )

    def _merge_partition(self, ds: Dataset, directory: Path, new: Any) -> tuple[int, int, int]:
        """Merge ``new`` (arrow rows of one partition) in; return ``(added, files_written,
        changed)``, where ``changed`` counts stored bars an upsert replaced with other values."""
        pc = require("pyarrow.compute")
        pq = require("pyarrow.parquet")
        bounds = pc.min_max(new[ds.time]).as_py()
        low, high = bounds["min"], bounds["max"]
        overlap: list[Path] = []
        old_rows = 0
        for path in sorted(directory.glob("part-*.parquet")) if directory.is_dir() else []:
            rows, lo, hi = self._stats(ds, path)
            if lo is None or (hi >= low and lo <= high):
                overlap.append(path)
                old_rows += rows
        if ds.interval:
            new = new.append_column("_pos", require("pyarrow").array(range(len(new))))
        conn = self._duck()
        changed = 0
        try:
            merged = self._query(conn, self._merged_sql(ds, overlap, True), new_rows=new)
            if ds.interval and overlap:
                changed = int(conn.execute(self._changed_sql(ds, overlap)).fetchone()[0])
        finally:
            conn.close()
        merged = merged.select(list(ds.names)).cast(arrow_schema(ds))
        directory.mkdir(parents=True, exist_ok=True)
        name = f"part-{os.getpid():x}-{uuid.uuid4().hex[:12]}.parquet"
        tmp = directory / f".{name}.tmp"
        pq.write_table(merged, tmp, compression="zstd", row_group_size=_ROW_GROUP)
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, directory / name)
        for path in overlap:
            path.unlink()
        return len(merged) - old_rows, 1, changed

    # ------------------------------------------------------------------------ writing
    def write_bars(
        self,
        data: Table | MarketData | Iterable[Bar],
        venue: str,
        interval: str,
        source: str = "",
    ) -> WriteSummary:
        """Upsert bars by ``(instrument, ts_event)``; return what was written.

        ``data`` is a :class:`~vietquant.tables.Table` in the provider layout (``symbol``,
        ``ts`` = bar close, ``open``..``volume``; floats are read through their shortest
        ``repr``), a :class:`~vietquant.data.bars.MarketData` or an iterable of exact
        :class:`~vietquant.core.domain.Bar`.  ``source`` records provenance (the provider).
        """
        venue = _token(venue, "venue")
        interval = _interval(interval)
        ds = DATASETS["bars"]
        rows: list[tuple[str, int, Decimal, Decimal, Decimal, Decimal, Decimal]] = []
        if isinstance(data, Table):
            missing = [c for c in _BAR_COLUMNS if c not in data]
            if missing:
                raise LakeError(f"bars table is missing columns {missing}")
            cols = {c: data[c] for c in _BAR_COLUMNS}
            for i in range(len(data)):
                ts = cols["ts"][i]
                if not isinstance(ts, datetime):
                    raise LakeError("bars.ts: expected timezone-aware datetimes")
                symbol = _token(str(cols["symbol"][i]), "bars.symbol")
                open_, high, low, close = (
                    _decimal(cols[f][i], f) for f in ("open", "high", "low", "close")
                )
                volume = _decimal(cols["volume"][i], "volume")
                rows.append((symbol, to_ns(ts), open_, high, low, close, volume))
        else:
            items = self._iter_bars(data)
            rows = [
                (_token(b.symbol, "bars.symbol"), b.ts_ns, b.open, b.high, b.low, b.close, b.volume)
                for b in items
            ]
        groups: dict[tuple[str, str], list[int]] = {}
        for i, row in enumerate(rows):
            groups.setdefault((row[0], str(from_ns(row[1]).year)), []).append(i)
        summary = WriteSummary(rows=len(rows))
        with self._locked():
            for (symbol, year), index in sorted(groups.items()):
                part = [rows[i] for i in index]
                n = len(part)
                table = require("pyarrow").table(
                    {
                        name: _column(ds, name, code, values)
                        for (name, code), values in zip(
                            ds.columns,
                            [
                                [r[1] for r in part],
                                [r[1] for r in part],
                                [f"{venue}:{symbol}"] * n,
                                *([[r[k] for r in part] for k in range(2, 7)]),
                                [source] * n,
                            ],
                            strict=True,
                        )
                    }
                )
                added, written, changed = self._merge_partition(
                    ds, partition_dir(self.root, ds, interval, venue, symbol, year), table
                )
                summary += WriteSummary(0, added, 1, written, changed)
        return summary

    @staticmethod
    def _iter_bars(data: Any) -> Iterable[Bar]:
        if hasattr(data, "symbols") and hasattr(data, "timeline"):
            return [
                bar
                for symbol in data.symbols
                for ts in data.timeline
                if (bar := data.bar(symbol, ts)) is not None
            ]
        return data

    def write_events(self, events: Iterable[Event], *, batch_size: int = 100_000) -> WriteSummary:
        """Append events, de-duplicating exact repeats; ``events`` may be a generator.

        Events are buffered ``batch_size`` at a time; each batch is merged into the partitions
        it touches (instrument x UTC day of ``ts_init``; ``BarEvent`` goes to ``bars`` by year
        of ``ts_event``).  A batch whose time range does not overlap existing files in a
        partition is appended without rewriting them.
        """
        if batch_size < 1:
            raise LakeError("batch_size must be at least 1")
        summary = WriteSummary()
        groups: dict[tuple[str, str | None, str, str, str], list[Event]] = {}
        split_cache: dict[str, tuple[str, str]] = {}
        day_cache: dict[int, str] = {}
        count = 0
        for event in events:
            ds = _dataset_of(event)
            instrument = getattr(event, "instrument", None)
            if instrument is None:
                venue = symbol = NO_INSTRUMENT
            else:
                pair = split_cache.get(instrument)
                if pair is None:
                    try:
                        pair = split_cache[instrument] = split_instrument(instrument)
                    except ValueError as exc:
                        raise LakeError(f"{ds.name}.instrument: {exc}") from exc
                venue, symbol = pair
            stamp = event.ts_event if ds.bucket == "year" else event.ts_init
            if not isinstance(stamp, int):
                raise LakeError(f"{ds.name}.{ds.time}: expected integer nanoseconds")
            day = stamp // NS_PER_DAY
            date = day_cache.get(day)
            if date is None:
                date = day_cache[day] = ns_to_date(stamp)
            bucket = date[:4] if ds.bucket == "year" else date
            interval = _interval(event.interval) if ds.interval else None  # type: ignore[attr-defined]
            groups.setdefault((ds.name, interval, venue, symbol, bucket), []).append(event)
            count += 1
            if count >= batch_size:
                summary += self._flush_groups(groups)
                groups, count = {}, 0
        if groups:
            summary += self._flush_groups(groups)
        return summary

    def _flush_groups(
        self, groups: dict[tuple[str, str | None, str, str, str], list[Event]]
    ) -> WriteSummary:
        pa = require("pyarrow")
        summary = WriteSummary()
        with self._locked():
            for (name, interval, venue, symbol, bucket), events in sorted(
                groups.items(), key=lambda item: tuple(x or "" for x in item[0])
            ):
                ds = DATASETS[name]
                table = pa.table(
                    {
                        col: _column(
                            ds,
                            col,
                            code,
                            [""] * len(events)
                            if col in ds.stored_only
                            else [getattr(e, col) for e in events],
                        )
                        for col, code in ds.columns
                    }
                )
                directory = partition_dir(self.root, ds, interval, venue, symbol, bucket)
                added, written, changed = self._merge_partition(ds, directory, table)
                summary += WriteSummary(len(events), added, 1, written, changed)
        return summary

    # ------------------------------------------------------------------------ pruning
    def _bucket_filter(self, ds: Dataset, lo: int | None, hi: int | None, slack: int = 0) -> Any:
        if lo is None and hi is None:
            return None
        if ds.bucket == "year":
            first = from_ns(lo).year - slack if lo is not None else None
            last = from_ns(hi).year + slack if hi is not None else None
            return lambda b: (
                b.isdigit()
                and (first is None or int(b) >= first)
                and (last is None or int(b) <= last)
            )
        first_d = ns_to_date(lo) if lo is not None else ""
        last_d = ns_to_date(hi) if hi is not None else "9999-12-31"
        return lambda b: first_d <= b <= last_d

    def _pairs(
        self, instruments: Sequence[str] | None, venue: str | None
    ) -> set[tuple[str, str]] | None:
        if instruments is None:
            return None
        if isinstance(instruments, str):
            instruments = [instruments]
        out: set[tuple[str, str]] = set()
        for item in instruments:
            if ":" in item:
                try:
                    out.add(split_instrument(item))
                except ValueError as exc:
                    raise LakeError(f"instruments: {exc}") from exc
            elif venue:
                out.add((venue, item))
            else:
                raise LakeError(
                    f"instruments: {item!r} has no venue; pass 'VENUE:SYMBOL' or venue="
                )
        return out

    def partitions(
        self,
        dataset: str | None = None,
        *,
        interval: str | None = None,
        venue: str | None = None,
        symbol: str | None = None,
        instruments: Sequence[str] | None = None,
        start: datetime | int | None = None,
        end: datetime | int | None = None,
    ) -> list[Partition]:
        """Partitions that can hold rows matching the filters (directory-level pruning)."""
        ds = dataset_for(dataset) if dataset else None
        lo, hi = _to_ns(start, "start"), _to_ns(end, "end")
        pairs = self._pairs(instruments, venue)
        found: list[Partition] = []
        for d in [ds] if ds else DATASETS.values():
            found.extend(
                list_partitions(
                    self.root,
                    d.name,
                    interval=interval,
                    venue=venue,
                    symbol=symbol,
                    instruments=pairs,
                    bucket_ok=self._bucket_filter(d, lo, hi),
                )
            )
        return found

    def files(self, dataset: str | None = None, **filters: Any) -> list[Path]:
        """Parquet files a read with these filters would scan (see :meth:`partitions`)."""
        return [f for p in self.partitions(dataset, **filters) for f in p.files()]

    # ------------------------------------------------------------------------ reading
    def read_bars(
        self,
        symbols: Sequence[str] | str,
        interval: str,
        *,
        venue: str | None = None,
        start: datetime | int | None = None,
        end: datetime | int | None = None,
        as_: str = "table",
    ) -> Any:
        """Bars with close time in ``[start, end]``, oldest first.

        ``symbols`` are ``"VENUE:SYMBOL"`` or bare symbols plus ``venue``.  ``as_="table"``
        gives a :class:`Table` (``venue, symbol, ts, open..volume``; prices as ``float`` like
        every Table, microsecond ``ts``); ``"market_data"`` gives exact-Decimal
        :class:`~vietquant.data.bars.MarketData` (one venue only); ``"arrow"`` gives the raw
        pyarrow table (decimal128, nanosecond ints).
        """
        if as_ not in ("table", "market_data", "arrow"):
            raise LakeError("as_ must be 'table', 'market_data' or 'arrow'")
        interval = _interval(interval)
        lo, hi = _to_ns(start, "start"), _to_ns(end, "end")
        if isinstance(symbols, str):
            symbols = [symbols]
        parts = self.partitions(
            "bars", interval=interval, instruments=symbols, venue=venue, start=lo, end=hi
        )
        files = [f for p in parts for f in p.files()]
        self.last_scan = tuple(files)
        ds = DATASETS["bars"]
        pa = require("pyarrow")
        pc = require("pyarrow.compute")
        if not files:
            table = arrow_schema(ds).empty_table()
        else:
            where = []
            if lo is not None:
                where.append(f"ts_event >= {lo}")
            if hi is not None:
                where.append(f"ts_event <= {hi}")
            sql = (
                f"SELECT * FROM {_files_sql(files, ds)}"
                + (f" WHERE {' AND '.join(where)}" if where else "")
                + " ORDER BY instrument, ts_event"
            )
            conn = self._duck()
            try:
                table = conn.execute(sql).to_arrow_table()
            finally:
                conn.close()
        if as_ == "arrow":
            return table
        instrument = table["instrument"].to_pylist()
        ts_ns = table["ts_event"].to_pylist()
        if as_ == "market_data":
            from vietquant.data.bars import MarketData

            if len({i.partition(":")[0] for i in instrument}) > 1:
                raise LakeError("market_data output needs a single venue; pass venue=")
            values = {f: _decode(f, "d", table[f]) for f in ("open", "high", "low", "close")}
            volume = _decode("volume", "d", table["volume"])
            if not instrument:
                raise LakeError("no bars found for the request")
            return MarketData.from_bars(
                Bar(
                    symbol=instrument[i].partition(":")[2],
                    ts_ns=ts_ns[i],
                    open=values["open"][i],
                    high=values["high"][i],
                    low=values["low"][i],
                    close=values["close"][i],
                    volume=volume[i],
                )
                for i in range(len(instrument))
            )
        floats = {
            f: pc.cast(table[f], pa.float64()).to_pylist()
            for f in ("open", "high", "low", "close", "volume")
        }
        split = [i.partition(":") for i in instrument]
        return Table(
            {
                "venue": [s[0] for s in split],
                "symbol": [s[2] for s in split],
                "ts": [from_ns(t) for t in ts_ns],
                **floats,
            },
            name="bars",
        )

    def events(
        self,
        instruments: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        start: datetime | int | None = None,
        end: datetime | int | None = None,
    ) -> Iterator[Event]:
        """Stored events in ``ts_init`` order, ready for :mod:`vietquant.runtime` replay.

        ``kinds`` are dataset names or event kinds (default: every kind); ``instruments`` are
        ``"VENUE:SYMBOL"`` ids (default: all, including events without an instrument);
        ``start``/``end`` bound ``ts_init`` inclusively.  Arguments are validated now, the
        scan is lazy and streams in batches.  Ties on ``ts_init`` are ordered by ``ts_event``,
        then dataset order, then the canonical row order (:attr:`Dataset.order`).  Bars
        written by :meth:`write_bars` have ``ts_init == ts_event``.
        """
        lo, hi = _to_ns(start, "start"), _to_ns(end, "end")
        chosen = [dataset_for(k) for k in kinds] if kinds is not None else list(DATASETS.values())
        pairs = self._pairs(instruments, None)
        plans = []
        for ds in chosen:
            parts = list(
                list_partitions(
                    self.root,
                    ds.name,
                    instruments=pairs,
                    bucket_ok=self._bucket_filter(ds, lo, hi, slack=1),
                )
            )
            if parts:
                plans.append((ds, parts))
        self.last_scan = tuple(f for _, parts in plans for p in parts for f in p.files())
        streams = [self._stream(ds, parts, lo, hi) for ds, parts in plans]
        return heapq.merge(*streams, key=lambda e: (e.ts_init, e.ts_event))

    def _stream(
        self, ds: Dataset, parts: list[Partition], lo: int | None, hi: int | None
    ) -> Iterator[Event]:
        cols = ", ".join(_qi(n) for n in ds.names)
        selects = []
        if ds.interval:
            for interval in sorted({p.interval for p in parts}, key=str):
                files = [f for p in parts if p.interval == interval for f in p.files()]
                scan = _files_sql(files, ds)
                selects.append(f"SELECT {cols}, {_sql_str(str(interval))} AS interval FROM {scan}")
        else:
            selects.append(
                f"SELECT {cols} FROM {_files_sql([f for p in parts for f in p.files()], ds)}"
            )
        where = []
        if lo is not None:
            where.append(f"ts_init >= {lo}")
        if hi is not None:
            where.append(f"ts_init <= {hi}")
        order = [*ds.order, *(["interval"] if ds.interval else [])]
        sql = (
            f"SELECT * FROM ({' UNION ALL '.join(selects)})"
            + (f" WHERE {' AND '.join(where)}" if where else "")
            + f" ORDER BY {', '.join(_qi(n) for n in order)}"
        )
        cls = EVENT_TYPES[ds.event]
        columns = [(n, c) for n, c in ds.columns if n not in ds.stored_only]
        conn = self._duck()
        try:
            reader = conn.execute(sql).to_arrow_reader(_READ_BATCH)
            for batch in reader:
                decoded = {n: _decode(n, c, batch.column(n)) for n, c in columns}
                if ds.interval:
                    decoded["interval"] = batch.column("interval").to_pylist()
                keys = list(decoded)
                for row in zip(*decoded.values(), strict=True):
                    yield cls(**dict(zip(keys, row, strict=True)))
        finally:
            conn.close()

    # ------------------------------------------------------------------------ SQL
    def _views(self, conn: Any) -> None:
        pa = require("pyarrow")
        for ds in DATASETS.values():
            base = self.root / f"kind={ds.name}"
            if any(base.glob("**/part-*.parquet")) if base.is_dir() else False:
                glob = f"{base}/**/part-*.parquet"
                types = {"kind": "VARCHAR", "venue": "VARCHAR", "symbol": "VARCHAR"}
                types["year" if ds.bucket == "year" else "date"] = (
                    "BIGINT" if ds.bucket == "year" else "DATE"
                )
                if ds.interval:
                    types["interval"] = "VARCHAR"
                spec = ", ".join(f"{_sql_str(k)}: {_sql_str(v)}" for k, v in types.items())
                scan = _with_added(
                    ds,
                    f"read_parquet({_sql_str(glob)}",
                    f", hive_partitioning = true, hive_types = {{{spec}}}",
                )
                conn.execute(
                    f"CREATE VIEW {_qi(ds.name)} AS SELECT *, "
                    f"make_timestamp(ts_event // 1000) AS ts FROM {scan}"
                )
            else:
                empty = arrow_schema(ds).empty_table()
                extra = ["kind", "venue", "symbol", *(["interval"] if ds.interval else [])]
                for name in extra:
                    empty = empty.append_column(name, pa.array([], pa.string()))
                empty = empty.append_column(
                    "year" if ds.bucket == "year" else "date",
                    pa.array([], pa.int64() if ds.bucket == "year" else pa.date32()),
                )
                empty = empty.append_column("ts", pa.array([], pa.timestamp("us")))
                conn.register(f"_empty_{ds.name}", empty)
                conn.execute(f"CREATE VIEW {_qi(ds.name)} AS SELECT * FROM _empty_{ds.name}")

    def query(self, sql: str, params: Sequence[Any] | None = None, *, as_: str = "table") -> Any:
        """Run SQL (DuckDB dialect) over one view per kind: ``bars``, ``trades``, ``quotes``, ...

        Views expose the stored columns plus the Hive partition columns (``kind``, ``venue``,
        ``symbol``, ``interval`` for bars, ``year`` / ``date``) and ``ts`` (``ts_event`` as a
        TIMESTAMP), so filters on them prune directories.  Decimals are exact in SQL;
        ``as_="table"`` converts them to ``float`` like every Table, ``as_="arrow"`` keeps
        them.  The SQL is trusted: it runs with full DuckDB file access.
        """
        if as_ not in ("table", "arrow"):
            raise LakeError("as_ must be 'table' or 'arrow'")
        conn = self._duck()
        try:
            self._views(conn)
            try:
                result = conn.execute(sql, list(params) if params else None).to_arrow_table()
            except require("duckdb").Error as exc:
                raise LakeError(f"query failed: {exc}") from exc
        finally:
            conn.close()
        return result if as_ == "arrow" else Table.from_frame(result, name="query")

    # ------------------------------------------------------------------ hashes, compaction
    def _hash_files(self, ds: Dataset, files: Sequence[Path] | None, table: Any = None) -> str:
        items = ", ".join(f"CAST({_qi(n)} AS VARCHAR)" for n in ds.names if n not in ds.added)
        # a column added later counts only where it is not its default: digests of old rows stand
        row = f"CAST(list_value({items}) AS VARCHAR)" + "".join(
            f" || CASE WHEN {_qi(n)} IS DISTINCT FROM {default} "
            f"THEN {_sql_str(f'|{n}=')} || CAST({_qi(n)} AS VARCHAR) ELSE '' END"
            for n, (_, default) in _added(ds).items()
        )
        source = "t" if table is not None else _files_sql(files or [], ds)
        if table is None and not files:
            return sha256(f"vq-lake/1|{ds.name}|0|0|0".encode()).hexdigest()
        sql = (
            f"SELECT count(*), bit_xor(md5_number({row})), "
            f"sum(md5_number_lower({row})::HUGEINT) FROM {source}"
        )
        conn = self._duck()
        try:
            if table is not None:
                conn.register("t", table)
            n, x, s = conn.execute(sql).fetchone()
        finally:
            conn.close()
        return sha256(f"vq-lake/1|{ds.name}|{n}|{x or 0}|{s or 0}".encode()).hexdigest()

    def partition_hash(self, partition: Partition) -> str:
        """Order- and layout-independent digest of a partition's rows."""
        return self._hash_files(DATASETS[partition.dataset], partition.files())

    def content_hash(self, dataset: str | None = None, **filters: Any) -> str:
        """Digest over the partition hashes (and paths) matching the filters."""
        digest = sha256()
        for part in sorted(self.partitions(dataset, **filters), key=lambda p: str(p.path)):
            rel = part.path.relative_to(self.root).as_posix()
            digest.update(f"{rel}:{self.partition_hash(part)}\n".encode())
        return digest.hexdigest()

    def compact(self, dataset: str | None = None, *, min_files: int = 2) -> CompactSummary:
        """Merge the files of every partition with at least ``min_files`` into one.

        The merged file is named by its content hash.  The partition's content hash must be
        unchanged (unless crash leftovers contained duplicate rows, which are dropped and
        counted); otherwise the old files are kept and ``LakeError`` is raised.
        """
        pq = require("pyarrow.parquet")
        if min_files < 2:
            raise LakeError("min_files must be at least 2")
        totals = [0, 0, 0, 0, 0]
        with self._locked():
            for part in self.partitions(dataset):
                files = part.files()
                if len(files) < min_files:
                    continue
                ds = DATASETS[part.dataset]
                before_rows = sum(self._stats(ds, f)[0] for f in files)
                before = self._hash_files(ds, files)
                conn = self._duck()
                try:
                    merged = self._query(conn, self._merged_sql(ds, files, False))
                finally:
                    conn.close()
                merged = merged.select(list(ds.names)).cast(arrow_schema(ds))
                after = self._hash_files(ds, None, merged)
                removed = before_rows - len(merged)
                if removed == 0 and after != before:
                    raise LakeError(
                        f"compaction would change the content hash of {part.path}; "
                        "files left untouched"
                    )
                name = f"part-{after[:16]}.parquet"
                tmp = part.path / f".{name}.tmp"
                pq.write_table(merged, tmp, compression="zstd", row_group_size=_ROW_GROUP)
                with tmp.open("rb") as handle:
                    os.fsync(handle.fileno())
                os.replace(tmp, part.path / name)
                for path in files:
                    if path.name != name:
                        path.unlink()
                for slot, value in enumerate((1, len(files), 1, len(merged), removed)):
                    totals[slot] += value
        return CompactSummary(*totals)

    # --------------------------------------------------------------------- catalog
    def catalog(self, *, hashes: bool = False) -> Table:
        """What exists: one row per ``(kind, interval, venue, symbol)``.

        Columns: ``kind, interval, venue, symbol, partitions, files, rows, first, last, bytes``
        (``first``/``last`` are UTC datetimes of ``ts_event`` for bars and ``ts_init`` for
        events; empty ``interval``/``venue``/``symbol`` ``_`` where not applicable) and, with
        ``hashes=True``, ``content_hash``.  Computed from Parquet footers, no data is read.
        """
        groups: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for part in self.partitions():
            ds = DATASETS[part.dataset]
            key = (part.dataset, part.interval or "", part.venue, part.symbol)
            entry = groups.setdefault(
                key,
                {
                    "partitions": 0,
                    "files": 0,
                    "rows": 0,
                    "lo": None,
                    "hi": None,
                    "bytes": 0,
                    "hash": sha256(),
                },
            )
            entry["partitions"] += 1
            for path in part.files():
                rows, lo, hi = self._stats(ds, path)
                entry["files"] += 1
                entry["rows"] += rows
                entry["bytes"] += path.stat().st_size
                if lo is not None:
                    entry["lo"] = lo if entry["lo"] is None else min(entry["lo"], lo)
                    entry["hi"] = hi if entry["hi"] is None else max(entry["hi"], hi)
            if hashes:
                rel = part.path.relative_to(self.root).as_posix()
                entry["hash"].update(f"{rel}:{self.partition_hash(part)}\n".encode())
        rows_out = []
        for (kind, interval, venue, symbol), e in sorted(groups.items()):
            rows_out.append(
                {
                    "kind": kind,
                    "interval": interval,
                    "venue": venue,
                    "symbol": symbol,
                    "partitions": e["partitions"],
                    "files": e["files"],
                    "rows": e["rows"],
                    "first": None if e["lo"] is None else from_ns(e["lo"]),
                    "last": None if e["hi"] is None else from_ns(e["hi"]),
                    "bytes": e["bytes"],
                    **({"content_hash": e["hash"].hexdigest()} if hashes else {}),
                }
            )
        columns = [
            "kind", "interval", "venue", "symbol", "partitions", "files", "rows", "first",
            "last", "bytes",
        ]  # fmt: skip
        if hashes:
            columns.append("content_hash")
        return Table.from_rows(rows_out, columns, name="catalog")

    def coverage(self) -> Table:
        """Recorded ranges of the coverage log (see :class:`~vietquant.lake.catalog.CoverageLog`).

        One row per range: ``status`` (what the range is evidence of), ``source`` (the
        provider that answered, or ``declared``), ``licence_ref`` (the data-catalog key of the
        source's terms, empty when the source is not catalogued), ``basis`` (the calendar or
        the declared reason), ``as_of`` (the earliest fetch still in the range: how stale it
        can be) and ``updated`` (the latest fetch).
        """
        columns = [
            "kind", "interval", "instrument", "start", "end", "status", "source", "licence_ref",
            "basis", "as_of", "updated",
        ]  # fmt: skip
        rows = [
            {
                "kind": r["dataset"],
                "interval": r["interval"],
                "instrument": r["instrument"],
                "start": from_ns(r["start_ns"]),  # type: ignore[arg-type]
                "end": from_ns(r["end_ns"]),  # type: ignore[arg-type]
                "status": r["status"],
                "source": r["source"],
                "licence_ref": r["licence_ref"],
                "basis": r["basis"],
                "as_of": from_ns(r["as_of_ns"]),  # type: ignore[arg-type]
                "updated": from_ns(r["updated_ns"]),  # type: ignore[arg-type]
            }
            for r in self._coverage.rows()
        ]
        return Table.from_rows(rows, columns, name="coverage")

    def info(self) -> dict[str, Any]:
        """Totals for ``vietquant lake info``: root, rows, files, bytes, per-kind rows."""
        cat = self.catalog()
        per_kind: dict[str, int] = {}
        for row in cat.rows():
            per_kind[str(row["kind"])] = per_kind.get(str(row["kind"]), 0) + int(row["rows"])  # type: ignore[call-overload]
        return {
            "root": str(self.root),
            "exists": self.root.is_dir(),
            "series": len(cat),
            "files": sum(cat["files"]),  # type: ignore[arg-type]
            "rows": sum(cat["rows"]),  # type: ignore[arg-type]
            "bytes": sum(cat["bytes"]),  # type: ignore[arg-type]
            "rows_by_kind": per_kind,
        }


def _dataset_of(event: Event) -> Dataset:
    try:
        return dataset_for(type(event).kind)
    except ValueError:
        raise LakeError(f"cannot store {type(event).__name__}: unknown event kind") from None
