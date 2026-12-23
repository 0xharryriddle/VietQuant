"""Column-oriented tables: the interchange format between VietQuant and data tools.

Every tabular output (bars, equity curves, fills, trades, features, quality findings) is a
:class:`Table`.  A table holds plain Python values only — ``str``, ``int``, ``float``,
``bool``, ``None`` and timezone-aware UTC ``datetime`` — so it works with the standard
library alone and converts losslessly to pandas, polars, Arrow, Parquet, CSV or R
(``reticulate`` turns :meth:`Table.to_dict` into a ``data.frame``).

Monetary values are exact ``Decimal`` inside the engine and become ``float`` here: tables are
for analysis, not accounting.  The optional converters import their library lazily and need
the ``vietquant[data]`` extra.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from html import escape
from importlib import import_module
from io import StringIO
from pathlib import Path
from typing import Any, TextIO

_SCALARS = (str, int, float, bool, datetime, date, type(None))


def require(module: str) -> Any:
    """Import an optional dependency or explain which extra provides it."""
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        parts = module.split(".")
        if exc.name not in {".".join(parts[: i + 1]) for i in range(len(parts))}:
            raise
        from vietquant.distribution import extra_install_command

        raise ModuleNotFoundError(
            f"{module} is required for this feature; {extra_install_command('data')}",
            name=exc.name,
        ) from None


def _plain(value: object) -> object:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("table datetimes must be timezone-aware")
        return value.astimezone(UTC)
    if not isinstance(value, _SCALARS):
        raise TypeError(f"unsupported table value of type {type(value).__name__}")
    return value


class Table:
    """An immutable table of equally long, named columns."""

    __slots__ = ("_columns", "_length", "name")

    def __init__(self, columns: Mapping[str, Sequence[object]], *, name: str = "") -> None:
        lengths = {len(values) for values in columns.values()}
        if len(lengths) > 1:
            raise ValueError("table columns must have equal length")
        for key in columns:
            if not isinstance(key, str) or not key:
                raise ValueError("table column names must be non-empty strings")
        self._columns = {key: tuple(_plain(v) for v in values) for key, values in columns.items()}
        self._length = lengths.pop() if lengths else 0
        self.name = name

    # ------------------------------------------------------------------ access
    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self._columns)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, column: str) -> tuple[object, ...]:
        return self._columns[column]

    def __contains__(self, column: object) -> bool:
        return column in self._columns

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Table) and self._columns == other._columns

    __hash__ = None  # type: ignore[assignment]

    def rows(self) -> Iterator[dict[str, object]]:
        """Yield each row as a dict keyed by column name."""
        for i in range(self._length):
            yield {key: values[i] for key, values in self._columns.items()}

    def to_dict(self) -> dict[str, list[object]]:
        """Columns as lists; the form R's ``reticulate`` converts to a ``data.frame``."""
        return {key: list(values) for key, values in self._columns.items()}

    def head(self, n: int = 5) -> Table:
        return Table({k: v[:n] for k, v in self._columns.items()}, name=self.name)

    def select(self, *columns: str) -> Table:
        return Table({k: self._columns[k] for k in columns}, name=self.name)

    @classmethod
    def from_rows(
        cls, rows: Sequence[Mapping[str, object]], columns: Sequence[str], *, name: str = ""
    ) -> Table:
        """Build a table from row dicts; missing keys become ``None``."""
        return cls({c: [row.get(c) for row in rows] for c in columns}, name=name)

    # ------------------------------------------------------------------ export
    def to_csv(self, target: str | Path | TextIO | None = None) -> str | None:
        """Write RFC 4180 CSV (ISO-8601 timestamps); return the text when ``target`` is None."""
        stream: TextIO = StringIO() if target is None else _open(target)
        try:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(self.columns)
            for row in zip(*self._columns.values(), strict=True):
                writer.writerow(_csv_cell(v) for v in row)
            return stream.getvalue() if target is None else None  # type: ignore[attr-defined]
        finally:
            if isinstance(target, str | Path):
                stream.close()

    def to_pandas(self) -> Any:
        pd = require("pandas")
        frame = pd.DataFrame(self.to_dict(), columns=list(self.columns))
        for key, values in self._columns.items():
            if any(isinstance(v, datetime) for v in values):
                frame[key] = pd.to_datetime(frame[key], utc=True)
        return frame

    def to_polars(self) -> Any:
        return require("polars").from_arrow(self.to_arrow())

    def to_arrow(self) -> Any:
        pa = require("pyarrow")
        return pa.table({key: pa.array(list(values)) for key, values in self._columns.items()})

    def to_parquet(self, path: str | Path) -> Path:
        require("pyarrow.parquet").write_table(self.to_arrow(), str(path))
        return Path(path)

    # ------------------------------------------------------------------ import
    @classmethod
    def from_frame(cls, frame: Any, *, name: str = "") -> Table:
        """Accept a pandas/polars DataFrame, an Arrow table or a mapping of sequences."""
        if isinstance(frame, Table):
            return frame
        if isinstance(frame, Mapping):
            return cls(frame, name=name)
        module = type(frame).__module__.split(".")[0]
        if module == "pandas":
            pa = require("pyarrow")
            frame = pa.Table.from_pandas(frame, preserve_index=False)
        elif module == "polars":
            frame = frame.to_arrow()
        elif module != "pyarrow":
            raise TypeError(f"cannot read a table from {type(frame).__name__}")
        return cls({key: _from_arrow(frame.column(key)) for key in frame.column_names}, name=name)

    # ------------------------------------------------------------------ display
    def __repr__(self) -> str:
        label = f" {self.name!r}" if self.name else ""
        return f"<Table{label} {self._length} rows x {len(self._columns)} columns>"

    def _repr_html_(self) -> str:
        head = "".join(f"<th>{escape(c)}</th>" for c in self.columns)
        body = "".join(
            "<tr>" + "".join(f"<td>{escape(_csv_cell(v))}</td>" for v in row.values()) + "</tr>"
            for row in self.head(10).rows()
        )
        more = f"<p>{self._length} rows</p>" if self._length > 10 else ""
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>{more}"


def _open(target: str | Path | TextIO) -> TextIO:
    if isinstance(target, str | Path):
        return Path(target).open("w", encoding="utf-8", newline="")
    return target


def _csv_cell(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _from_arrow(column: Any) -> list[object]:
    values = column.to_pylist()
    out = []
    for v in values:
        if isinstance(v, datetime) and v.tzinfo is None:
            v = v.replace(tzinfo=UTC)
        elif isinstance(v, float) and math.isnan(v):
            v = None
        out.append(v)
    return out
