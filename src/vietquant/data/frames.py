"""Bridge between :class:`MarketData` and tabular data: tables, pandas, polars and Arrow.

``bars_table`` exports bars as a :class:`~vietquant.tables.Table` (floats, UTC ``ts``).
``market_data_from_frame`` goes the other way and is deliberately strict: every row is
validated and a failure names the row index and column, so a bad cell in a million-row frame
is easy to find.  Only the standard library is needed for tables and mappings; pandas, polars
and Arrow frames are read through their own public accessors and never imported here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, time, tzinfo
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from vietquant.core.domain import Bar, from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.sessions import DailyLabel, SessionError, normalize_daily
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules

_PRICES = ("open", "high", "low", "close")


class DataError(ValueError):
    """Tabular input is malformed; the message names the offending row and column."""


def bars_table(data: MarketData) -> Table:
    """All bars as a table ``symbol, ts, open, high, low, close, volume`` (symbol, then time)."""
    symbols: list[str] = []
    stamps: list[datetime] = []
    fields: dict[str, list[Decimal]] = {name: [] for name in (*_PRICES, "volume")}
    for symbol in data.symbols:
        ts, _ = data.series(symbol, "close")
        symbols.extend([symbol] * len(ts))
        stamps.extend(from_ns(t) for t in ts)
        for name in fields:
            fields[name].extend(data.series(symbol, name)[1])
    return Table({"symbol": symbols, "ts": stamps, **fields}, name="bars")


def market_data_from_frame(
    frame: Any,
    *,
    symbol_col: str = "symbol",
    ts_col: str | None = None,
    tz: str | tzinfo | None = None,
    session: DailyLabel | str | None = None,
    market: MarketRules | str | Mapping[str, MarketRules | str] | None = None,
    close: time | None = None,
    off_calendar: str = "raise",
) -> MarketData:
    """Build :class:`MarketData` from a table, pandas/polars DataFrame, Arrow table or mapping.

    Required columns: ``symbol_col``, the timestamp column (``ts_col``, default ``ts`` else
    ``timestamp``), ``open``, ``high``, ``low`` and ``close``; ``volume`` is optional and
    defaults to 0.  Timestamps are the bar *close* time and may be datetimes or ISO-8601
    strings.  Naive timestamps are rejected unless ``tz`` (an IANA name or ``tzinfo``) says
    how to interpret them.  Floats convert through ``Decimal(repr(x))``, so ``0.1`` is the
    decimal ``0.1``.  Raises :class:`DataError` naming the row index (0-based) and column.

    Daily bars: ``session`` declares how the source stamps a day bar (``"close"``, ``"end"``,
    ``"start"`` or ``"utc_date"``) and ``market`` names its venue (rules, registry id, or a
    mapping ``symbol -> venue``); every bar is then checked and restamped at its venue's daily
    close by :func:`vietquant.data.sessions.normalize_daily` (``close`` and ``off_calendar`` are
    passed on).  Without ``session`` the stamps are kept as they are.
    """
    if (session is None) != (market is None):
        raise DataError("session= and market= go together: declare the label and the venue")
    names = _names(frame)
    ts_name = _timestamp_column(names, ts_col)
    for required in (symbol_col, *_PRICES):
        if required not in names:
            raise DataError(f"missing column {required!r}")
    zone = _zone(tz)
    symbols = _column(frame, symbol_col)
    stamps = _column(frame, ts_name)
    prices = [_column(frame, name) for name in _PRICES]
    volumes = _column(frame, "volume") if "volume" in names else None
    bars: list[Bar] = []
    for i, symbol in enumerate(symbols):
        if not isinstance(symbol, str) or not symbol:
            raise DataError(f"row {i}: column {symbol_col!r} must be a non-empty string")
        moment = _moment(stamps[i], i, ts_name, zone)
        o, h, low, c = (
            _decimal(col[i], i, name) for col, name in zip(prices, _PRICES, strict=True)
        )
        volume = _decimal(volumes[i], i, "volume") if volumes is not None else Decimal(0)
        try:
            bars.append(Bar(symbol, to_ns(moment), o, h, low, c, volume))
        except ValueError as exc:
            raise DataError(f"row {i}: invalid bar ({exc})") from None
    if session is not None and market is not None:
        try:
            bars = normalize_daily(bars, session, market, close=close, off_calendar=off_calendar)
        except SessionError as exc:
            raise DataError(str(exc)) from None
    try:
        return MarketData.from_bars(bars)
    except ValueError as exc:
        raise DataError(str(exc)) from None


# ------------------------------------------------------------------------------ extraction
def _names(frame: Any) -> list[str]:
    if isinstance(frame, Table):
        return list(frame.columns)
    if isinstance(frame, Mapping):
        return [str(key) for key in frame]
    module = type(frame).__module__.split(".")[0]
    if module in {"pandas", "polars"}:
        return [str(c) for c in frame.columns]
    if module == "pyarrow":
        return list(frame.column_names)
    raise TypeError(f"cannot read bars from {type(frame).__name__}")


def _column(frame: Any, name: str) -> Sequence[object]:
    """One column as plain Python values (exact ``Decimal`` / tz-aware datetimes preserved)."""
    if isinstance(frame, Table):
        return frame[name]
    if isinstance(frame, Mapping):
        return list(frame[name])
    module = type(frame).__module__.split(".")[0]
    if module == "pandas":
        return frame[name].tolist()
    if module == "polars":
        return frame[name].to_list()
    return frame.column(name).to_pylist()


def _timestamp_column(names: Sequence[str], ts_col: str | None) -> str:
    if ts_col is not None:
        if ts_col not in names:
            raise DataError(f"missing column {ts_col!r}")
        return ts_col
    for candidate in ("ts", "timestamp"):
        if candidate in names:
            return candidate
    raise DataError("missing timestamp column (expected 'ts' or 'timestamp')")


def _zone(tz: str | tzinfo | None) -> tzinfo | None:
    if tz is None or isinstance(tz, tzinfo):
        return tz
    try:
        return ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        raise DataError(f"unknown time zone {tz!r}") from None


def _missing(value: object) -> bool:
    return value is None or value != value  # NaN, NaT


def _moment(value: object, row: int, column: str, zone: tzinfo | None) -> datetime:
    moment = _datetime(value, row, column)
    if _naive(moment):
        if zone is None:
            raise DataError(
                f"row {row}: column {column!r} has a naive timestamp; pass tz= to localize it"
            )
        moment = _localize(moment, zone, row, column)
    return moment.astimezone(UTC)


def _datetime(value: object, row: int, column: str) -> datetime:
    """A cell as a ``datetime`` (aware or naive, as written)."""
    if _missing(value):
        raise DataError(f"row {row}: column {column!r} is missing")
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError:
            raise DataError(
                f"row {row}: column {column!r} is not an ISO-8601 timestamp: {value!r}"
            ) from None
    to_py = getattr(value, "to_pydatetime", None)
    if to_py is not None:
        value = to_py()
    if not isinstance(value, datetime):
        raise DataError(f"row {row}: column {column!r} must be a timestamp")
    return value


def _naive(moment: datetime) -> bool:
    return moment.tzinfo is None or moment.utcoffset() is None


def _localize(naive: datetime, zone: tzinfo, row: int, column: str) -> datetime:
    """Attach ``zone`` to a naive wall-clock time, refusing times a DST change makes unusable.

    ``replace(tzinfo=...)`` silently picks the first of two repeated wall-clock times (clocks
    going back) and accepts a time that never existed (clocks going forward), shifting the bar by
    an hour.  Either way the timestamp would be a guess, so the row is rejected.
    """
    early = naive.replace(tzinfo=zone, fold=0)
    late = naive.replace(tzinfo=zone, fold=1)
    if early.utcoffset() != late.utcoffset():
        # ambiguous (fall back) or nonexistent (spring forward): the two folds disagree
        kind = (
            "ambiguous (repeated by a clock change)"
            if early.utcoffset() > late.utcoffset()  # type: ignore[operator]
            else "nonexistent (skipped by a clock change)"
        )
        raise DataError(
            f"row {row}: column {column!r} {naive.isoformat()} is {kind} in {zone}; "
            "supply an explicit UTC offset"
        )
    return early


def _decimal(value: object, row: int, column: str) -> Decimal:
    if _missing(value):
        raise DataError(f"row {row}: column {column!r} is missing")
    if isinstance(value, bool):
        raise DataError(f"row {row}: column {column!r} must be a number")
    try:
        if isinstance(value, Decimal):
            number = value
        elif isinstance(value, int):
            number = Decimal(value)
        elif isinstance(value, float):
            number = Decimal(repr(value))
        elif isinstance(value, str):
            number = Decimal(value.strip())
        else:
            raise DataError(f"row {row}: column {column!r} must be a number")
    except InvalidOperation:
        raise DataError(f"row {row}: column {column!r} is not a number: {value!r}") from None
    if not number.is_finite():
        raise DataError(f"row {row}: column {column!r} must be finite")
    return number
