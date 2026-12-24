"""Normalised market and order events: the one schema every feed, venue and recorder speaks.

Every event carries two nanosecond UTC timestamps:

* ``ts_event``: when it happened at the source (exchange time when the provider sends it);
* ``ts_init``: when VietQuant created it (receive time for live feeds, simulated time in
  replay and backtests).

Engines order events by ``ts_init``; that is the causal clock.  ``instrument`` is an id of the
form ``"VENUE:SYMBOL"`` (``"BINANCE:BTCUSDT"``, ``"HOSE:HPG"``, ``"OANDA:EUR_USD"``).
Prices and sizes are exact ``Decimal``.  ``to_dict`` / ``event_from_dict`` give a JSON-ready,
loss-free round trip used by the recorder and the API server.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from decimal import Decimal
from enum import Enum
from typing import Any, ClassVar

from vietquant.core.domain import NS_PER_SECOND, Side


def instrument_id(venue: str, symbol: str) -> str:
    if not venue or not symbol or ":" in venue:
        raise ValueError("venue and symbol must be nonempty and venue must not contain ':'")
    return f"{venue}:{symbol}"


_INTERVAL = re.compile(r"([1-9][0-9]*)([smhdw])")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86_400, "w": 604_800}


def interval_ns(interval: str) -> int | None:
    """The length of a bar interval such as ``"1m"`` or ``"4h"`` (``None``: not of that form)."""
    match = _INTERVAL.fullmatch(interval)
    if match is None:
        return None
    return int(match.group(1)) * _UNIT_SECONDS[match.group(2)] * NS_PER_SECOND


def split_instrument(value: str) -> tuple[str, str]:
    venue, sep, symbol = value.partition(":")
    if not sep or not venue or not symbol:
        raise ValueError(f"instrument id must look like 'VENUE:SYMBOL', got {value!r}")
    return venue, symbol


@dataclass(frozen=True, slots=True, kw_only=True)
class Event:
    """Base class.  ``kind`` names the concrete type in serialised form."""

    kind: ClassVar[str] = "event"
    ts_event: int
    ts_init: int

    def to_dict(self) -> dict[str, Any]:
        cls = type(self)
        names = _FIELD_NAMES.get(cls)
        if names is None:
            names = _FIELD_NAMES[cls] = tuple(f.name for f in fields(cls))
        out: dict[str, Any] = {"kind": self.kind}
        for name in names:
            out[name] = _encode(getattr(self, name))
        return out


@dataclass(frozen=True, slots=True, kw_only=True)
class TradeTick(Event):
    kind: ClassVar[str] = "trade"
    instrument: str
    price: Decimal
    size: Decimal
    aggressor: Side | None = None
    trade_id: str = ""
    #: a trade off the main order book (put-through, odd lot): it says nothing of the session
    off_book: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class QuoteTick(Event):
    """Best bid and offer."""

    kind: ClassVar[str] = "quote"
    instrument: str
    bid: Decimal | None
    bid_size: Decimal
    ask: Decimal | None
    ask_size: Decimal


@dataclass(frozen=True, slots=True, kw_only=True)
class BookLevel:
    price: Decimal
    size: Decimal


@dataclass(frozen=True, slots=True, kw_only=True)
class BookSnapshot(Event):
    """Depth snapshot; bids descending, asks ascending."""

    kind: ClassVar[str] = "book"
    instrument: str
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]
    sequence: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class BookDelta(Event):
    """One level update; ``size == 0`` removes the level."""

    kind: ClassVar[str] = "book_delta"
    instrument: str
    side: Side
    price: Decimal
    size: Decimal
    sequence: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class FundingEvent(Event):
    """Perpetual-swap state: the funding rate and the prices it is computed from.

    ``rate`` is the rate for one funding interval as a fraction (``0.0001`` is 1 bp), the sign
    of a payment from longs to shorts.  ``interval_ns`` is the length of that interval (one
    hour on Hyperliquid, usually eight on Binance USD-M); ``next_funding_ns`` is the time of the
    next settlement, ``0`` when the venue does not send it.  ``rate`` is the venue's current
    (predicted) rate unless ``settled`` is true, in which case it is a rate that was paid.
    """

    kind: ClassVar[str] = "funding"
    instrument: str
    rate: Decimal
    interval_ns: int
    mark_price: Decimal | None = None
    index_price: Decimal | None = None
    open_interest: Decimal | None = None
    next_funding_ns: int = 0
    settled: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class BarEvent(Event):
    """A closed bar ``[ts_event - interval, ts_event)``; ``interval`` like ``"1m"``, ``"1d"``."""

    kind: ClassVar[str] = "bar"
    instrument: str
    interval: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal


class InstrumentStatus(Enum):
    TRADING = "trading"
    HALTED = "halted"
    PRE_OPEN = "pre_open"
    AUCTION = "auction"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True, kw_only=True)
class StatusEvent(Event):
    """Session or trading-status change, with the day's price limits when the venue has them."""

    kind: ClassVar[str] = "status"
    instrument: str
    status: InstrumentStatus
    reference: Decimal | None = None
    floor: Decimal | None = None
    ceiling: Decimal | None = None
    detail: str = ""


class OrderState(Enum):
    SUBMITTED = "submitted"  # sent by the strategy, not yet acknowledged
    ACCEPTED = "accepted"  # acknowledged by the venue
    REJECTED = "rejected"  # refused by the risk engine or the venue
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"
    EXPIRED = "expired"
    # Conditional orders: held by the venue's emulator, trigger met, sent on as a native order,
    # amendment in flight.
    EMULATED = "emulated"
    TRIGGERED = "triggered"
    RELEASED = "released"
    PENDING_UPDATE = "pending_update"

    @property
    def is_terminal(self) -> bool:
        return self in (
            OrderState.REJECTED,
            OrderState.FILLED,
            OrderState.CANCELED,
            OrderState.EXPIRED,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class OrderEvent(Event):
    """A change of an order's state.  ``client_order_id`` is assigned by VietQuant.

    ``reason_code`` is set by an adapter when the venue refused or ended the order because the
    order's own conditions asked for it, not because something failed: one of
    :data:`ORDER_ANSWERS`.  The kill switch's reject rate leaves such a refusal out; the order
    is still ``REJECTED`` (or ``EXPIRED`` / ``CANCELED``) with the venue's text in ``reason``."""

    kind: ClassVar[str] = "order"
    client_order_id: str
    instrument: str
    state: OrderState
    side: Side
    quantity: Decimal
    order_type: str  # "market", "limit", or a venue type such as "ATO", "ATC", "MOC"
    price: Decimal | None = None
    filled: Decimal = Decimal(0)
    venue_order_id: str = ""
    reason: str = ""
    trigger_price: Decimal | None = None
    reason_code: str = ""


#: ``OrderEvent.reason_code``: a post-only order refused (or expired) because it would have
#: taken liquidity.
WOULD_TAKE = "would_take"
#: ``OrderEvent.reason_code``: the venue's self-trade prevention ended the order.
SELF_TRADE = "self_trade"
#: ``OrderEvent.reason_code``: an IOC or FOK limit order that found nothing, or not all it asked
#: for, to match at its price.
NO_MATCH = "no_match"
#: The venue's normal answers to an order's own conditions (``OrderEvent.reason_code``).
ORDER_ANSWERS = frozenset({WOULD_TAKE, SELF_TRADE, NO_MATCH})


@dataclass(frozen=True, slots=True, kw_only=True)
class FillEvent(Event):
    """One execution of an order: ``quantity`` of the order traded at ``price``.

    ``fee`` is the commission's value in the account currency.  A venue that takes its fee out of
    a holding instead of cash (a spot exchange charging the coin bought, or a fee coin such as
    BNB) sets ``fee_instrument`` to that holding and ``fee_quantity`` to the amount taken; the
    ledger then holds ``fee_quantity`` less of ``fee_instrument`` and pays no fee in cash.  The
    order still counts the whole ``quantity`` as filled."""

    kind: ClassVar[str] = "fill"
    client_order_id: str
    instrument: str
    side: Side
    price: Decimal
    quantity: Decimal
    fee: Decimal = Decimal(0)
    liquidity: str = ""  # "maker", "taker", "auction" or ""
    trade_id: str = ""
    fee_instrument: str = ""
    fee_quantity: Decimal = Decimal(0)


@dataclass(frozen=True, slots=True, kw_only=True)
class PositionEvent(Event):
    kind: ClassVar[str] = "position"
    instrument: str
    quantity: Decimal
    average_price: Decimal
    settled: Decimal  # quantity that may be sold now (T+n settlement)
    realized_pnl: Decimal = Decimal(0)


@dataclass(frozen=True, slots=True, kw_only=True)
class AccountEvent(Event):
    kind: ClassVar[str] = "account"
    currency: str
    cash: Decimal
    equity: Decimal
    buying_power: Decimal
    margin_used: Decimal = Decimal(0)


@dataclass(frozen=True, slots=True, kw_only=True)
class TimerEvent(Event):
    kind: ClassVar[str] = "timer"
    name: str


@dataclass(frozen=True, slots=True, kw_only=True)
class LogEvent(Event):
    """Operational message (risk breach, reconnect, kill switch, ...)."""

    kind: ClassVar[str] = "log"
    level: str  # "info", "warning", "error"
    message: str
    source: str = ""
    data: dict[str, str] = field(default_factory=dict)


EVENT_TYPES: dict[str, type[Event]] = {
    cls.kind: cls
    for cls in (
        TradeTick,
        QuoteTick,
        BookSnapshot,
        BookDelta,
        BarEvent,
        StatusEvent,
        FundingEvent,
        OrderEvent,
        FillEvent,
        PositionEvent,
        AccountEvent,
        TimerEvent,
        LogEvent,
    )
}
MARKET_DATA = (TradeTick, QuoteTick, BookSnapshot, BookDelta, BarEvent, StatusEvent, FundingEvent)


_FIELD_NAMES: dict[type, tuple[str, ...]] = {}  # per event class, in dataclass order


def _encode(value: Any) -> Any:
    kind = type(value)
    if kind is int or kind is str or value is None:
        return value
    if kind is Decimal or isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BookLevel):
        return [str(value.price), str(value.size)]
    if isinstance(value, tuple):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


_DECIMAL_FIELDS = frozenset(
    {
        "price",
        "trigger_price",
        "size",
        "bid",
        "bid_size",
        "ask",
        "ask_size",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "reference",
        "floor",
        "ceiling",
        "quantity",
        "filled",
        "fee",
        "fee_quantity",
        "average_price",
        "settled",
        "realized_pnl",
        "cash",
        "equity",
        "buying_power",
        "margin_used",
        "rate",
        "mark_price",
        "index_price",
        "open_interest",
    }
)


def _levels(raw: Any) -> tuple[BookLevel, ...]:
    return tuple(BookLevel(price=Decimal(p), size=Decimal(s)) for p, s in raw)


def _decoders(cls: type[Event]) -> dict[str, Any]:
    """Field name -> converter of its JSON value (``None``: kept as is) for one event class."""
    out: dict[str, Any] = {}
    for f in fields(cls):
        name = f.name
        if name in ("bids", "asks"):
            out[name] = _levels
        elif name in _DECIMAL_FIELDS:
            out[name] = Decimal
        elif name in ("side", "aggressor"):
            out[name] = Side
        elif name == "state":
            out[name] = OrderState
        elif name == "status":
            out[name] = InstrumentStatus
        else:
            out[name] = None
    return out


_DECODERS = {kind: (cls, _decoders(cls)) for kind, cls in EVENT_TYPES.items()}


def event_from_dict(data: dict[str, Any]) -> Event:
    """Inverse of ``Event.to_dict``; raises ``ValueError`` on unknown kinds or fields and on
    a value of the wrong form (a price that is not a number, an unknown side)."""
    if not isinstance(data, dict) or "kind" not in data:
        raise ValueError("event must be a mapping with a 'kind'")
    plan = _DECODERS.get(data["kind"])
    if plan is None:
        raise ValueError(f"unknown event kind {data['kind']!r}")
    cls, decoders = plan
    kwargs: dict[str, Any] = {}
    for name, raw in data.items():
        if name == "kind":
            continue
        if name not in decoders:
            unknown = sorted(set(data) - set(decoders) - {"kind"})
            raise ValueError(f"{cls.kind}: unknown fields {unknown}")
        convert = decoders[name]
        try:
            kwargs[name] = raw if raw is None or convert is None else convert(raw)
        except (ArithmeticError, TypeError, ValueError):  # decimal.InvalidOperation included
            raise ValueError(f"{cls.kind}.{name}: cannot read {raw!r}") from None
    return cls(**kwargs)
