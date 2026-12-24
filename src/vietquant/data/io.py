"""Read and write bars as CSV or Parquet, query them with DuckDB SQL, and resample them.

CSV and resampling are standard-library only.  Parquet needs ``pyarrow`` and SQL needs
``duckdb`` (both in the ``vietquant[data]`` extra, imported lazily).
"""

from __future__ import annotations

import contextvars
import csv
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.core.domain import NS_PER_DAY, NS_PER_SECOND, Bar, from_ns
from vietquant.data.bars import MarketData, write_bars_csv
from vietquant.data.frames import DataError, bars_table, market_data_from_frame
from vietquant.tables import Table, require

_FORMATS = {".csv": "csv", ".parquet": "parquet", ".pq": "parquet"}
_RULE = re.compile(r"^(\d*)(s|min|h|d|w|mo)$")
_FIXED_NS = {"s": NS_PER_SECOND, "min": 60 * NS_PER_SECOND, "h": 3600 * NS_PER_SECOND}
_FIRST_MONDAY = datetime(1970, 1, 5, tzinfo=UTC)


def _format_of(path: Path, format: str | None) -> str:
    if format is None:
        format = _FORMATS.get(path.suffix.lower())
    if format not in {"csv", "parquet"}:
        raise DataError("unsupported file format: use a .csv or .parquet path, or format=")
    return format


def _read_parquet(path: Path) -> Any:
    require("pyarrow")  # the submodule import below would otherwise hit the sys.modules cache
    return require("pyarrow.parquet").read_table(str(path))


# ------------------------------------------------------------------------------ files
def read_table(path: str | Path, *, format: str | None = None) -> Table:
    """Read a CSV (all cells as text, empty cells as ``None``) or Parquet file as a table."""
    path = Path(path)
    if _format_of(path, format) == "parquet":
        return Table.from_frame(_read_parquet(path))
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if not header:
            raise DataError("csv file is empty")
        rows: list[list[str]] = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise DataError(f"line {reader.line_num}: expected {len(header)} columns")
            rows.append(row)
    return Table(
        {name: [row[i] if row[i] != "" else None for row in rows] for i, name in enumerate(header)}
    )


def read_bars(
    path: str | Path, *, format: str | None = None, tz: str | tzinfo | None = None
) -> MarketData:
    """Load bars from CSV or Parquet (format by suffix unless ``format`` is given).

    Columns: ``symbol``, ``ts`` or ``timestamp`` (ISO-8601 with offset, the bar close),
    ``open``, ``high``, ``low``, ``close`` and optional ``volume``.  CSV values are parsed
    exactly as decimals; Parquet floats convert through ``Decimal(repr(x))``.  ``tz`` (an IANA
    name or ``tzinfo``) localizes naive timestamps, as in :func:`market_data_from_frame`.
    """
    path = Path(path)
    if _format_of(path, format) == "parquet":
        return market_data_from_frame(_read_parquet(path), tz=tz)
    return market_data_from_frame(read_table(path, format="csv"), tz=tz)


def write_bars(data: MarketData | Table, path: str | Path, *, format: str | None = None) -> Path:
    """Write :class:`MarketData` or a bars :class:`Table` as CSV or Parquet.

    ``MarketData`` CSV uses the lab layout ``symbol,timestamp,...`` with exact decimals;
    Parquet stores float64 prices.  A table is written column for column.
    """
    path = Path(path)
    kind = _format_of(path, format)
    if isinstance(data, MarketData):
        if kind == "csv":
            with path.open("w", encoding="utf-8", newline="") as stream:
                write_bars_csv(_iter_bars(data), stream)
            return path
        data = bars_table(data)
    if kind == "csv":
        data.to_csv(path)
        return path
    return data.to_parquet(path)


def _iter_bars(data: MarketData) -> Iterator[Bar]:
    for symbol in data.symbols:
        for ts in data.series(symbol, "close")[0]:
            bar = data.bar(symbol, ts)
            if bar is not None:
                yield bar


# ------------------------------------------------------------------------------ SQL
_UNTRUSTED_SQL: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "vietquant_untrusted_sql", default=False
)


@contextmanager
def untrusted_sql() -> Iterator[None]:
    """Run SQL for a caller that does not own the machine (a server request, an app client).

    Inside this context DuckDB gets ``enable_external_access=false`` and a locked configuration:
    no ``read_text``/``read_csv``/``read_parquet`` of files or URLs, no ``ATTACH``, no database
    file, and the errors carry no engine text (DuckDB echoes the data it tried to cast or read).
    Trusted callers (the CLI and library use) keep the unrestricted default, because reading
    ``read_parquet('bars.parquet')`` is the point of the SQL form there."""
    token = _UNTRUSTED_SQL.set(True)
    try:
        yield
    finally:
        _UNTRUSTED_SQL.reset(token)


def sql_untrusted() -> bool:
    """Whether the current context runs SQL for an untrusted caller (see :func:`untrusted_sql`)."""
    return _UNTRUSTED_SQL.get()


def _query_arrow(
    query: str, database: str | Path | None, params: Sequence[object] | Mapping[str, object] | None
) -> Any:
    if not isinstance(query, str) or not query.strip():
        raise DataError("query must be a non-empty SQL string")
    if params is not None and (
        isinstance(params, str) or not isinstance(params, Sequence | Mapping)
    ):
        raise DataError("params must be a list or a dict")
    duckdb = require("duckdb")
    require("pyarrow")
    locked = _UNTRUSTED_SQL.get()
    if locked and database is not None:
        raise DataError("SQL database files are not available here")
    connection = duckdb.connect(
        ":memory:" if database is None else str(database),
        read_only=database is not None,
        config={"enable_external_access": False} if locked else {},
    )
    try:
        if locked:
            connection.execute("SET lock_configuration = true")
        try:
            statements = connection.extract_statements(query)
        except duckdb.Error as exc:
            raise DataError("invalid SQL" if locked else f"invalid SQL: {exc}") from None
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise DataError("query must be a single SELECT statement")
        try:
            result = connection.execute(query, params)
            return (getattr(result, "to_arrow_table", None) or result.fetch_arrow_table)()
        except duckdb.Error as exc:
            raise DataError("SQL failed" if locked else f"SQL failed: {exc}") from None
    finally:
        connection.close()


def query_table(
    query: str,
    *,
    database: str | Path | None = None,
    params: Sequence[object] | Mapping[str, object] | None = None,
) -> Table:
    """Run one DuckDB ``SELECT`` and return the result as a table.

    ``database`` opens an existing DuckDB file read-only; without it the query runs against an
    in-memory database, which still reads files directly:
    ``SELECT * FROM read_parquet('bars.parquet')``.  Only a single ``SELECT`` is accepted.
    ``params`` binds ``?`` (list) or ``$name`` (dict) placeholders.
    """
    return Table.from_frame(_query_arrow(query, database, params))


def read_bars_sql(
    query: str,
    *,
    database: str | Path | None = None,
    params: Sequence[object] | Mapping[str, object] | None = None,
) -> MarketData:
    """Run a DuckDB ``SELECT`` whose result has the bar columns and return :class:`MarketData`."""
    return market_data_from_frame(_query_arrow(query, database, params))


# ------------------------------------------------------------------------------ resample
def parse_rule(rule: str) -> tuple[int, str]:
    """Split ``"5min"`` into ``(5, "min")``; units are ``s min h d w mo`` (count defaults to 1)."""
    match = _RULE.match(rule.strip().lower()) if isinstance(rule, str) else None
    if match is None:
        raise DataError(f"invalid rule {rule!r}: use e.g. 5min, 1h, 1d, 1w or 1mo")
    count = int(match.group(1) or 1)
    if count < 1:
        raise DataError(f"invalid rule {rule!r}: count must be positive")
    return count, match.group(2)


def _bucket_close(ts_ns: int, count: int, unit: str) -> int:
    """Close time of the bucket ``(edge_prev, edge]`` containing a bar that closes at ``ts_ns``.

    A bar covers ``[ts - period, ts)``, so the instant ``ts - 1ns`` decides the bucket and a
    bar closing exactly on an edge belongs to the bucket that ends there.
    """
    if unit in _FIXED_NS or unit == "d":
        step = count * (_FIXED_NS.get(unit) or NS_PER_DAY)
        return -(-ts_ns // step) * step
    last = from_ns(ts_ns - 1)
    if unit == "w":
        weeks = (last - _FIRST_MONDAY).days // (7 * count)
        edge = _FIRST_MONDAY + timedelta(days=7 * count * (weeks + 1))
    else:
        month = (last.year - 1970) * 12 + last.month - 1
        edge_month = (month // count + 1) * count
        edge = datetime(1970 + edge_month // 12, edge_month % 12 + 1, 1, tzinfo=UTC)
    return int((edge - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds()) * NS_PER_SECOND


def resample_bars(data: MarketData, rule: str) -> MarketData:
    """Aggregate bars to a coarser interval: first open, max high, min low, last close, sum volume.

    ``rule`` is ``<n><unit>`` with units ``s``, ``min``, ``h``, ``d``, ``w`` (weeks ending
    Monday 00:00 UTC) and ``mo`` (calendar months, UTC).  Result timestamps are bucket *close*
    times, matching ``Bar.ts_ns``: a bar closing exactly on a bucket edge belongs to the bucket
    that ends there, and buckets without bars are omitted.  Use a rule that is a multiple of
    the data frequency; a finer rule only relabels bars to bucket edges.
    """
    count, unit = parse_rule(rule)
    out: list[Bar] = []
    for symbol in data.symbols:
        ts, _ = data.series(symbol, "close")
        columns = {f: data.series(symbol, f)[1] for f in ("open", "high", "low", "close", "volume")}
        start = 0
        while start < len(ts):
            edge = _bucket_close(ts[start], count, unit)
            end = start + 1
            while end < len(ts) and _bucket_close(ts[end], count, unit) == edge:
                end += 1
            out.append(
                Bar(
                    symbol,
                    edge,
                    columns["open"][start],
                    max(columns["high"][start:end]),
                    min(columns["low"][start:end]),
                    columns["close"][end - 1],
                    sum(columns["volume"][start:end], Decimal(0)),
                )
            )
            start = end
    return MarketData.from_bars(out)
