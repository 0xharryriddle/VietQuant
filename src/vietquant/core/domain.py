"""Shared trading domain model for the VietQuant lab layer.

The lab layer (bars, portfolio, execution, strategy, engine, order book, market
flow, analytics and visualization) exchanges only the immutable values defined
here.  Conventions that every lab module relies on:

* Time is an ``int`` count of nanoseconds since the Unix epoch in UTC
  (``ts_ns``).  Integers keep event ordering exact and cheap; use
  :func:`to_ns` / :func:`from_ns` at I/O boundaries.
* Prices and quantities crossing module boundaries are :class:`~decimal.Decimal`
  so accounting stays exact.  Matching engines may use integer ticks/lots
  internally through :meth:`Instrument.to_ticks` and :meth:`Instrument.to_lots`.
* Analytics operate on ``float`` series derived from exact ledger values.

Nothing here establishes data rights, venue rules or execution capability; an
:class:`Instrument` is a caller declaration used by simulations.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from enum import Enum

NS_PER_SECOND = 1_000_000_000
NS_PER_DAY = 86_400 * NS_PER_SECOND
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def to_ns(moment: datetime) -> int:
    """Convert an offset-aware datetime to integer UTC nanoseconds."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("timestamps must include a UTC offset")
    delta = moment - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * NS_PER_SECOND + delta.microseconds * 1_000


def from_ns(ts_ns: int) -> datetime:
    """Convert integer UTC nanoseconds to an aware datetime (microsecond precision)."""
    seconds, remainder = divmod(ts_ns, NS_PER_SECOND)
    return datetime.fromtimestamp(seconds, UTC).replace(microsecond=remainder // 1_000)


def to_ms(ts_ns: int) -> int:
    """Milliseconds since epoch, the resolution used by browser charts."""
    return ts_ns // 1_000_000


class AssetClass(Enum):
    EQUITY = "equity"
    ETF = "etf"
    FUTURE = "future"
    PERPETUAL = "perpetual"
    CRYPTO_SPOT = "crypto_spot"
    FX = "fx"
    INDEX = "index"


class Side(Enum):
    BUY = "buy"
    SELL = "sell"

    # Identity hash (C speed): ``Enum.__hash__`` is a Python-level ``hash(self._name_)`` that the
    # engines pay for on every set/dict lookup keyed by a member.  Members compare by identity.
    __hash__ = object.__hash__

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderType(Enum):
    """``MARKET``/``LIMIT`` are continuous-trading orders.  ``AT_OPEN`` (VN ATO, US MOO) executes
    at the open of the first eligible bar of a session and ``AT_CLOSE`` (VN ATC, US MOC) at the
    close of the last one; both are priceless.  Values are stable serialization keys."""

    MARKET = "market"
    LIMIT = "limit"
    AT_OPEN = "at_open"
    AT_CLOSE = "at_close"
    STOP = "stop"  # market order once ``trigger_price`` is crossed against the position
    STOP_LIMIT = "stop_limit"  # limit order at ``limit_price`` once ``trigger_price`` is crossed
    MIT = "mit"  # market-if-touched: the mirror of STOP (sell on a rise, buy on a fall)
    LIT = "lit"  # limit-if-touched: the mirror of STOP_LIMIT
    TRAILING_STOP = "trailing_stop"  # STOP whose level follows the market by ``trail``
    TRAILING_STOP_LIMIT = "trailing_stop_limit"  # trailing level, limit ``trail.limit_offset`` away
    MTL = "mtl"  # market-to-limit: takes the best price, the remainder rests as a limit order
    PLO = "plo"  # HNX post-close limit order: priceless, fills only at the day's closing price
    NEGOTIATED = "negotiated"  # put-through: agreed ``limit_price``, no impact on board prices

    __hash__ = object.__hash__


class TimeInForce(Enum):
    GTC = "gtc"  # rests until filled or cancelled
    DAY = "day"  # one trading day on intraday bars, one eligible step on daily bars
    IOC = "ioc"  # fill what is possible immediately, cancel the rest
    FOK = "fok"  # fill completely immediately or not at all
    GTD = "gtd"  # rests until filled, cancelled or ``Order.expire_ts_ns``

    __hash__ = object.__hash__


class OrderStatus(Enum):
    SUBMITTED = "submitted"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"
    # Non-terminal states of conditional orders (recorded in order histories).
    EMULATED = "emulated"  # held client-side because the venue has no native type
    HELD = "held"  # contingent child waiting for its parent order to fill
    TRIGGERED = "triggered"  # the trigger condition was met
    RELEASED = "released"  # an emulated order sent on as the venue's native type

    __hash__ = object.__hash__

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL


_TERMINAL = frozenset(
    {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED}
)


class Liquidity(Enum):
    MAKER = "maker"
    TAKER = "taker"

    __hash__ = object.__hash__


def _positive(value: Decimal, name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
        raise ValueError(f"{name} must be a positive finite Decimal")


def _symbol(value: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("symbol must be a nonempty string without surrounding whitespace")


_TICK_ROUNDING = {None: ROUND_HALF_EVEN, Side.BUY: ROUND_FLOOR, Side.SELL: ROUND_CEILING}


@dataclass(frozen=True, slots=True)
class Instrument:
    """Tradable contract declared by the caller.

    ``multiplier`` converts price × quantity into cash (1 for cash equities).
    """

    symbol: str
    asset_class: AssetClass = AssetClass.EQUITY
    currency: str = "USD"
    tick_size: Decimal = Decimal("0.01")
    lot_size: Decimal = Decimal("1")
    multiplier: Decimal = Decimal("1")
    venue: str = "SIM"

    def __post_init__(self) -> None:
        _symbol(self.symbol)
        if not isinstance(self.asset_class, AssetClass):
            raise TypeError("asset_class must be an AssetClass")
        _positive(self.tick_size, "tick_size")
        _positive(self.lot_size, "lot_size")
        _positive(self.multiplier, "multiplier")

    def round_price(self, price: Decimal, side: Side | None = None) -> Decimal:
        """Snap to the tick grid; buys round down and sells round up (passive)."""
        rounding = _TICK_ROUNDING[side]
        steps = (price / self.tick_size).to_integral_value(rounding=rounding)
        return steps * self.tick_size

    def round_quantity(self, quantity: Decimal) -> Decimal:
        """Largest lot multiple whose magnitude does not exceed ``quantity``."""
        lots = (abs(quantity) / self.lot_size).to_integral_value(rounding=ROUND_FLOOR)
        return (lots * self.lot_size).copy_sign(quantity) if lots else Decimal(0)

    def tick_at(self, price: Decimal) -> Decimal:
        """The price step in force at ``price``."""
        return self.tick_size

    def shift_price(self, price: Decimal, ticks: Decimal | int) -> Decimal:
        """``price`` moved by ``ticks`` price steps (negative: down)."""
        return price + ticks * self.tick_size

    def to_ticks(self, price: Decimal) -> int:
        steps = price / self.tick_size
        if steps != steps.to_integral_value():
            raise ValueError(f"price {price} is not on the {self.tick_size} tick grid")
        return int(steps)

    def from_ticks(self, ticks: int) -> Decimal:
        return ticks * self.tick_size

    def to_lots(self, quantity: Decimal) -> int:
        lots = quantity / self.lot_size
        if lots != lots.to_integral_value():
            raise ValueError(f"quantity {quantity} is not a multiple of lot {self.lot_size}")
        return int(lots)

    def from_lots(self, lots: int) -> Decimal:
        return lots * self.lot_size

    def notional(self, price: Decimal, quantity: Decimal) -> Decimal:
        return price * quantity * self.multiplier


@dataclass(frozen=True, slots=True)
class Bar:
    """OHLCV aggregate for ``[ts_ns - period, ts_ns)``; ``ts_ns`` is the close time."""

    symbol: str
    ts_ns: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal = Decimal(0)

    def __post_init__(self) -> None:
        _symbol(self.symbol)
        for name in ("open", "high", "low", "close"):
            _positive(getattr(self, name), name)
        if not isinstance(self.volume, Decimal) or not self.volume.is_finite() or self.volume < 0:
            raise ValueError("volume must be a nonnegative finite Decimal")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError(f"inconsistent OHLC for {self.symbol} at {self.ts_ns}")


class TrailKind(Enum):
    """Unit of a trailing offset."""

    PRICE = "price"  # absolute price distance
    BPS = "bps"  # basis points of the running extreme
    TICKS = "ticks"  # price steps: the venue's tick ladder where rules apply, else tick_size


@dataclass(frozen=True, slots=True)
class Trail:
    """Trailing-stop distance.

    ``offset`` is in ``kind`` units and is measured from the running extreme (highest completed
    high for a sell stop, lowest completed low for a buy stop).  ``activation`` is a price the
    market must reach before the stop starts to trail; ``limit_offset`` (price units, trailing
    stop-limit orders only) puts the limit that far beyond the trigger level."""

    kind: TrailKind
    offset: Decimal
    activation: Decimal | None = None
    limit_offset: Decimal = Decimal(0)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TrailKind):
            try:
                object.__setattr__(self, "kind", TrailKind(str(self.kind).lower()))
            except ValueError:
                raise ValueError("trail kind must be 'price', 'bps' or 'ticks'") from None
        _positive(self.offset, "trail offset")
        if self.activation is not None:
            _positive(self.activation, "trail activation")
        if (
            not isinstance(self.limit_offset, Decimal)
            or not self.limit_offset.is_finite()
            or self.limit_offset < 0
        ):
            raise ValueError("trail limit_offset must be a nonnegative finite Decimal")


class ContingencyKind(Enum):
    OCO = "oco"  # one cancels the other: any fill (even partial) cancels the siblings
    OUO = "ouo"  # one updates the other: a fill reduces the siblings by the filled quantity
    OTO = "oto"  # one triggers the other: the child waits for the parent's fill


@dataclass(frozen=True, slots=True)
class Contingency:
    """Link of an order to a group and/or a parent.

    ``kind`` OCO / OUO makes the order a member of ``group_id`` (siblings act on each other);
    ``parent_id`` makes it a child that is held until the parent order fills (OTO; ``release``
    ``"on_fill"`` releases it when the parent is fully filled, ``"on_partial"`` sizes it to the
    parent's filled quantity after every fill).  ``kind`` OTO is a pure parent link; a bracket
    exit is ``OUO`` with a ``parent_id``."""

    kind: ContingencyKind
    group_id: str
    parent_id: int | str | None = None
    release: str = "on_fill"

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ContingencyKind):
            try:
                object.__setattr__(self, "kind", ContingencyKind(str(self.kind).lower()))
            except ValueError:
                raise ValueError("contingency kind must be 'oco', 'ouo' or 'oto'") from None
        if not isinstance(self.group_id, str) or not self.group_id:
            raise ValueError("contingency group_id must be a nonempty string")
        if self.kind is ContingencyKind.OTO and self.parent_id is None:
            raise ValueError("an OTO contingency needs a parent_id")
        if self.release not in ("on_fill", "on_partial"):
            raise ValueError("contingency release must be 'on_fill' or 'on_partial'")


_LIMIT_TYPES = frozenset({OrderType.LIMIT})
_TRIGGER_TYPES = frozenset({OrderType.STOP, OrderType.STOP_LIMIT, OrderType.MIT, OrderType.LIT})
_TRAIL_TYPES = frozenset({OrderType.TRAILING_STOP, OrderType.TRAILING_STOP_LIMIT})
_LIMIT_NEEDED = frozenset(
    {OrderType.LIMIT, OrderType.STOP_LIMIT, OrderType.LIT, OrderType.NEGOTIATED}
)


@dataclass(frozen=True, slots=True)
class Order:
    """Immutable order intent.  Engines own the mutable lifecycle state.

    ``trigger_price`` is required by STOP / STOP_LIMIT / MIT / LIT and ``trail`` by the trailing
    types; ``limit_price`` by LIMIT / STOP_LIMIT / LIT.  ``expire_ts_ns`` is the expiry of a GTD
    order.  ``post_only`` (limit orders) is refused instead of taking liquidity; ``reduce_only``
    orders never grow or flip a position."""

    id: int
    symbol: str
    side: Side
    quantity: Decimal
    type: OrderType = OrderType.MARKET
    limit_price: Decimal | None = None
    tif: TimeInForce = TimeInForce.GTC
    ts_ns: int = 0
    tag: str = ""
    trigger_price: Decimal | None = None
    trail: Trail | None = None
    post_only: bool = False
    reduce_only: bool = False
    expire_ts_ns: int | None = None
    contingency: Contingency | None = None

    def __post_init__(self) -> None:
        _symbol(self.symbol)
        _positive(self.quantity, "quantity")
        kind = self.type
        if kind in _LIMIT_NEEDED:
            if self.limit_price is None:
                raise ValueError(f"{kind.value} orders require limit_price")
            _positive(self.limit_price, "limit_price")
        elif self.limit_price is not None:
            raise ValueError(f"{kind.value} orders must not carry limit_price")
        if kind in _TRIGGER_TYPES:
            if self.trigger_price is None:
                raise ValueError(f"{kind.value} orders require trigger_price")
            _positive(self.trigger_price, "trigger_price")
        elif self.trigger_price is not None:
            raise ValueError(f"{kind.value} orders must not carry trigger_price")
        if kind in _TRAIL_TYPES:
            if not isinstance(self.trail, Trail):
                raise ValueError(f"{kind.value} orders require trail")
            if kind is OrderType.TRAILING_STOP and self.trail.limit_offset:
                raise ValueError("trailing_stop orders must not carry a trail limit_offset")
        elif self.trail is not None:
            raise ValueError(f"{kind.value} orders must not carry trail")
        if self.expire_ts_ns is not None:
            if self.tif is not TimeInForce.GTD:
                raise ValueError("expire_ts_ns requires time in force gtd")
            if not isinstance(self.expire_ts_ns, int) or self.expire_ts_ns <= 0:
                raise ValueError("expire_ts_ns must be a positive integer")
        if self.post_only and kind not in _LIMIT_TYPES:
            raise ValueError("post_only applies to limit orders only")

    @property
    def signed_quantity(self) -> Decimal:
        return self.quantity * self.side.sign


@dataclass(frozen=True, slots=True)
class Fill:
    """One execution against an order; ``fee`` is a cash cost already in the quote currency."""

    order_id: int
    symbol: str
    side: Side
    quantity: Decimal
    price: Decimal
    ts_ns: int
    fee: Decimal = Decimal(0)
    liquidity: Liquidity = Liquidity.TAKER

    def __post_init__(self) -> None:
        _symbol(self.symbol)
        _positive(self.quantity, "quantity")
        _positive(self.price, "price")
        if not isinstance(self.fee, Decimal) or not self.fee.is_finite() or self.fee < 0:
            raise ValueError("fee must be a nonnegative finite Decimal")

    @property
    def signed_quantity(self) -> Decimal:
        return self.quantity * self.side.sign


@dataclass(frozen=True, slots=True)
class OrderUpdate:
    """Lifecycle transition reported by an exchange model."""

    order_id: int
    status: OrderStatus
    ts_ns: int
    filled_quantity: Decimal = Decimal(0)
    reason: str = ""
