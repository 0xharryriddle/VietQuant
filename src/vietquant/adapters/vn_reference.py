"""Vietnam reference data behind one protocol: listings, index members, sectors, corporate events,
price limits, instrument status and the trading calendar.

The implementations are :class:`vietquant.adapters.ssi.SsiVnData` and
:class:`vietquant.adapters.dnse.DnseVnData`; both are written from the official SSI FastConnect
Data and DNSE OpenAPI documentation only (never from vnstock, whose licence forbids
redistribution).  Every method returns a :class:`~vietquant.tables.Table` with a ``available_at``
column - the earliest moment the row could have been known - and carries a citation
(:func:`vietquant.data.provenance.cite`).  Store snapshots with
:class:`vietquant.lake.reference.ReferenceStore` to build point-in-time history: SSI and DNSE
serve index membership, listings and sector codes as of *now* only.

A provider that documents no endpoint for a method raises :class:`NotAvailable` (never an empty
table), so a missing capability cannot be mistaken for "no rows".  Rows that break an invariant
(``ceiling >= reference >= floor``, weights summing to 1) are refused with ``AdapterError``, not
repaired.

Prices are VND for stocks and index points for derivatives, as everywhere in the adapters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta, timezone
from typing import Any, Protocol, runtime_checkable

from vietquant.adapters.base import AdapterError
from vietquant.tables import Table

__all__ = [
    "CLOSE_TIME",
    "EXCHANGES",
    "KINDS",
    "NotAvailable",
    "VnReference",
    "check_index_members",
    "check_price_limits",
    "ensure",
    "takes_orders",
]

ICT = timezone(timedelta(hours=7))  # Vietnam has no DST
CLOSE_TIME = time(15, 0)  # last board closes 15:00 (DNSE docs: post-close board T3 14:45-15:00)
OPEN_TIME = time(8, 0)  # DNSE secdef sample is stamped 08:00:24: limits are known by ~08:00

EXCHANGES = ("HOSE", "HNX", "UPCOM")
KINDS = ("stock", "etf", "cw", "future", "bond")


def takes_orders(exchange: str, ts_ns: int) -> bool:
    """False when the stock market ``exchange`` (one of :data:`EXCHANGES`) takes no orders on the
    Vietnamese day of ``ts_ns``: its rulebook has ended or is suspended then, as HNX's is for
    shares from 2026-12-24."""
    from vietquant.markets import get_rulebook
    from vietquant.markets.rulebook import halt_on

    day = datetime.fromtimestamp(ts_ns // 1_000_000_000, ICT).date()
    return halt_on(get_rulebook(f"vn.{exchange.lower()}"), day) is None


LISTING_COLUMNS = (
    "symbol",
    "exchange",
    "kind",
    "name",
    "name_en",
    "lot_size",
    "listed_date",
    "last_trading_date",
    "maturity_date",
    "underlying",
    "exercise_price",
    "exercise_ratio",
    "listed_shares",
    "index_names",
    "available_at",
)
MEMBER_COLUMNS = ("index", "symbol", "weight", "available_at")
INDUSTRY_COLUMNS = ("symbol", "exchange", "icb_code", "icb_name", "available_at")
EVENT_COLUMNS = (
    "symbol",
    "exchange",
    "title",
    "ex_date",
    "record_date",
    "issue_date",
    "ratio",
    "available_at",
)
LIMIT_COLUMNS = ("symbol", "exchange", "date", "ceiling", "floor", "reference", "available_at")
STATUS_COLUMNS = (
    "symbol",
    "exchange",
    "board",
    "halted",
    "admin_status",
    "method_status",
    "sanction_status",
    "ceiling",
    "floor",
    "reference",
    "listed_date",
    "final_trade_date",
    "as_of",
    "available_at",
)
DAY_COLUMNS = ("date", "available_at")


class NotAvailable(AdapterError):
    """The provider documents no endpoint (or no usable range) for this method."""


@runtime_checkable
class VnReference(Protocol):
    """Reference data of the Vietnamese market.  See the module docstring."""

    def listing(self, exchange: str, kind: str = "stock") -> Table:
        """Instruments of ``exchange`` (HOSE, HNX or UPCOM) and ``kind`` (``KINDS``)."""
        ...

    def index_members(self, index: str, on: date | None = None) -> Table:
        """Members of ``index`` (``VN30``, ``VN100``, ``HNX30`` ...).  Providers serve the
        current membership only: ``on`` other than today raises ``NotAvailable`` (use a
        ``ReferenceStore`` snapshot for history)."""
        ...

    def industries(self) -> Table:
        """ICB sector code and name per symbol."""
        ...

    def corporate_events(self, start: date, end: date) -> Table:
        """Rights, dividends and issues with ex-rights ``start <= ex_date <= end``."""
        ...

    def price_limits(self, on: date | None = None, symbols: Sequence[str] | None = None) -> Table:
        """Ceiling, floor and reference price per symbol for trading day ``on`` (default: the
        latest)."""
        ...

    def status(self, symbols: Sequence[str]) -> Table:
        """Trading status (halt, warning, control, sanction) of ``symbols`` today."""
        ...

    def trading_days(self, start: date, end: date) -> Table:
        """Trading days in ``[start, end]``."""
        ...


# --------------------------------------------------------------------------- shared helpers


def ensure(violations: Sequence[str], what: str) -> None:
    """Raise ``AdapterError`` listing the first violations; do nothing when there are none."""
    if violations:
        extra = f" (+{len(violations) - 3} more)" if len(violations) > 3 else ""
        raise AdapterError(f"{what} violates its invariants: {'; '.join(violations[:3])}{extra}")


def today() -> date:
    return datetime.now(ICT).date()


def at(day: date, moment: time) -> datetime:
    """``day`` at ``moment`` Vietnam time as an aware UTC datetime."""
    return datetime.combine(day, moment, tzinfo=ICT).astimezone(UTC)


def day_of(value: object, field: str) -> date:
    """A date from ``YYYY/MM/DD`` or ``YYYY-MM-DD`` (optionally followed by a time)."""
    if isinstance(value, datetime):
        return value.astimezone(ICT).date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip().replace("/", "-")[:10]
        try:
            return date.fromisoformat(text)
        except ValueError:
            pass
    raise AdapterError(f"field {field!r} is not a YYYY/MM/DD date: {value!r}")


def optional_day(value: object, field: str) -> date | None:
    """Like :func:`day_of`; ``None`` and empty strings give ``None``."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return day_of(value, field)


def build(name: str, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Table:
    """A table with exactly ``columns``; missing keys become ``None``, extra keys are an error."""
    allowed = set(columns)
    for row in rows:
        extra = set(row) - allowed
        if extra:
            raise AdapterError(f"{name}: unexpected columns {sorted(extra)}")
    return Table.from_rows(list(rows), columns, name=name)


def window(start: date, end: date) -> None:
    if start > end:
        raise ValueError("start must not be after end")


def exchange_of(value: str) -> str:
    key = value.strip().upper() if isinstance(value, str) else ""
    if key not in EXCHANGES:
        raise ValueError(f"exchange must be one of {list(EXCHANGES)}, got {value!r}")
    return key


def kind_of(value: str) -> str:
    key = value.strip().lower() if isinstance(value, str) else ""
    if key not in KINDS:
        raise ValueError(f"kind must be one of {list(KINDS)}, got {value!r}")
    return key


# --------------------------------------------------------------------------- invariants


def check_price_limits(table: Table) -> list[str]:
    """Rows where ``ceiling >= reference >= floor`` fails, or a price is not positive."""
    out = []
    for row in table.rows():
        ceiling, floor, ref = row["ceiling"], row["floor"], row["reference"]
        if ceiling is None or floor is None or ref is None:
            out.append(f"{row['symbol']}: missing price")
        elif not (ceiling >= ref >= floor) or floor <= 0:  # type: ignore[operator]
            out.append(f"{row['symbol']}: floor {floor} reference {ref} ceiling {ceiling}")
    return out


def check_index_members(table: Table, *, tolerance: float = 1e-6) -> list[str]:
    """Duplicate members per index, and weights that do not sum to 1.

    Weights are optional (neither SSI nor DNSE documents them): an index whose rows all have no
    weight passes; a partly weighted index fails.
    """
    out = []
    seen: dict[str, set[str]] = {}
    weights: dict[str, list[object]] = {}
    for row in table.rows():
        members = seen.setdefault(str(row["index"]), set())
        if row["symbol"] in members:
            out.append(f"{row['index']}: duplicate member {row['symbol']}")
        members.add(str(row["symbol"]))
        weights.setdefault(str(row["index"]), []).append(row["weight"])
    for index, values in weights.items():
        given = [w for w in values if w is not None]
        if not given:
            continue
        if len(given) != len(values):
            out.append(f"{index}: some members have no weight")
        elif any(w < 0 for w in given):  # type: ignore[operator]
            out.append(f"{index}: negative weight")
        elif abs(sum(given) - 1.0) > tolerance:  # type: ignore[arg-type]
            out.append(f"{index}: weights sum to {sum(given)}, not 1")  # type: ignore[arg-type]
    return out
