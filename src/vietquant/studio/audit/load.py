"""Reading a trade log or a return series into validated tables."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from vietquant.data.io import read_table
from vietquant.studio.panel import check_shares, check_vnd_prices, ungrouped
from vietquant.tables import Table

TRADE_COLUMNS = (
    "symbol",
    "entry_date",
    "exit_date",
    "side",
    "quantity",
    "entry_price",
    "exit_price",
    "fees",
)
RETURN_COLUMNS = ("date", "return", "benchmark")


def _source_table(source: Table | str | Path) -> Table:
    if isinstance(source, Table):
        return source
    if isinstance(source, (str, Path)):
        return read_table(source)
    raise TypeError(f"expected a Table or a CSV path, got {type(source).__name__}")


def _columns(table: Table, required: Sequence[str], optional: Sequence[str], what: str) -> dict:
    """Map canonical column name -> actual (case/space-insensitive) column name."""
    lookup = {str(c).strip().lower(): c for c in table.columns}
    missing = [c for c in required if c not in lookup]
    if missing:
        raise ValueError(
            f"{what}: missing column(s) {', '.join(missing)}; "
            f"found {', '.join(map(str, table.columns)) or 'none'}"
        )
    return {c: lookup[c] for c in (*required, *optional) if c in lookup}


def _parse_date(value: object, where: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = "" if value is None else str(value).strip()
    for pattern in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, pattern).date()
        except ValueError:
            continue
    raise ValueError(f"{where}: invalid date {value!r}; use YYYY-MM-DD or DD/MM/YYYY")


def _parse_float(value: object, where: str, *, percent: bool = False) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{where}: invalid number {value!r}")
    text, scale = value, 1.0
    if isinstance(value, str):
        if percent and "," in value:
            # a return of 1,000 (100,000%) or more is not one: the comma is a decimal comma
            raise ValueError(
                f"{where}: {value!r}: a return takes no comma; write decimals with a point "
                "(0.012, not 0,012)"
            )
        try:
            text = ungrouped(value)
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from None
        if percent and text.endswith("%"):
            text, scale = text[:-1], 100.0
    try:
        number = float(text) / scale  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{where}: invalid number {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{where}: number must be finite, got {value!r}")
    return number


def load_trades(path_or_table: Table | str | Path) -> Table:
    """Validated trade log as a table with :data:`TRADE_COLUMNS` (typed cells).

    Required columns ``symbol, entry_date, exit_date, side, quantity, entry_price, exit_price``;
    optional ``fees`` (VND, entry and exit together; empty cells are ``None``).  Dates are
    ``YYYY-MM-DD`` or ``DD/MM/YYYY``; ``side`` is ``long`` or ``short``; quantities and prices are
    positive; the exit is not before the entry.  Raises ``ValueError`` naming the row and column.
    """
    table = _source_table(path_or_table)
    cols = _columns(table, TRADE_COLUMNS[:-1], ("fees",), "trades")
    rows: list[dict[str, object]] = []
    for i in range(len(table)):
        where = f"trades row {i + 2}"

        def cell(name: str, i: int = i) -> object:
            return table[cols[name]][i]

        symbol = str(cell("symbol") or "").strip().upper()
        if not symbol:
            raise ValueError(f"{where}: symbol is empty")
        entry = _parse_date(cell("entry_date"), f"{where} entry_date")
        exit_ = _parse_date(cell("exit_date"), f"{where} exit_date")
        if exit_ < entry:
            raise ValueError(f"{where}: exit_date {exit_} is before entry_date {entry}")
        side = str(cell("side") or "").strip().lower()
        if side not in ("long", "short"):
            raise ValueError(f"{where}: side must be 'long' or 'short', got {cell('side')!r}")
        numbers = {}
        for name in ("quantity", "entry_price", "exit_price"):
            numbers[name] = _parse_float(cell(name), f"{where} {name}")
            if numbers[name] <= 0:
                raise ValueError(f"{where}: {name} must be positive, got {numbers[name]}")
        fees: float | None = None
        if "fees" in cols and cell("fees") not in (None, ""):
            fees = _parse_float(cell("fees"), f"{where} fees")
            if fees < 0:
                raise ValueError(f"{where}: fees must be non-negative, got {fees}")
        rows.append(
            {
                "symbol": symbol,
                "entry_date": entry,
                "exit_date": exit_,
                "side": side,
                "fees": fees,
                **numbers,
            }
        )
    if not rows:
        raise ValueError("trades: the table has no rows")
    for name in ("quantity", "entry_price", "exit_price"):
        cells, numbers = table[cols[name]], [r[name] for r in rows]
        if name == "quantity":
            check_shares(cells, numbers, f"trades {name!r}")  # type: ignore[arg-type]
        else:
            advice = "a trade log is in VND: write 25500, not 25.500 or 25.5"
            check_vnd_prices(cells, numbers, f"trades {name!r}", advice)  # type: ignore[arg-type]
    return Table.from_rows(rows, TRADE_COLUMNS, name="trades")


def load_returns(path_or_table: Table | str | Path) -> Table:
    """Validated return series: columns ``date, return[, benchmark]`` sorted by date.

    Returns are fractions (``0.012`` or ``1.2%``).  Raises ``ValueError`` for a missing column,
    a bad cell, a duplicate date or fewer than two rows.
    """
    table = _source_table(path_or_table)
    cols = _columns(table, ("date", "return"), ("benchmark",), "returns")
    rows: list[dict[str, object]] = []
    for i in range(len(table)):
        where = f"returns row {i + 2}"
        row: dict[str, object] = {
            "date": _parse_date(table[cols["date"]][i], f"{where} date"),
            "return": _parse_float(table[cols["return"]][i], f"{where} return", percent=True),
        }
        if "benchmark" in cols:
            raw = table[cols["benchmark"]][i]
            row["benchmark"] = (
                None if raw in (None, "") else _parse_float(raw, f"{where} benchmark", percent=True)
            )
        rows.append(row)
    if len(rows) < 2:
        raise ValueError("returns: need at least 2 rows")
    rows.sort(key=lambda r: r["date"])  # type: ignore[arg-type,return-value]
    days = [r["date"] for r in rows]
    if len(set(days)) != len(days):
        raise ValueError("returns: duplicate dates")
    keep = RETURN_COLUMNS if "benchmark" in cols else RETURN_COLUMNS[:2]
    return Table.from_rows(rows, keep, name="returns")
