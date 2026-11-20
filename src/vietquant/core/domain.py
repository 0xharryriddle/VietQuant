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


class TimeInForce(Enum):
    GTC = "gtc"  # rests until filled or cancelled
    DAY = "day"  # expires at the end of the bar/session that receives it
    IOC = "ioc"  # fill what is possible immediately, cancel the rest
    FOK = "fok"  # fill completely immediately or not at all


class OrderStatus(Enum):
    SUBMITTED = "submitted"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL


_TERMINAL = frozenset(
    {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED}
)


class Liquidity(Enum):
    MAKER = "maker"
    TAKER = "taker"


def _positive(value: Decimal, name: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
        raise ValueError(f"{name} must be a positive finite Decimal")


def _symbol(value: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("symbol must be a nonempty string without surrounding whitespace")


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
        rounding = {None: ROUND_HALF_EVEN, Side.BUY: ROUND_FLOOR, Side.SELL: ROUND_CEILING}[side]
        steps = (price / self.tick_size).to_integral_value(rounding=rounding)
        return steps * self.tick_size

    def round_quantity(self, quantity: Decimal) -> Decimal:
        """Largest lot multiple whose magnitude does not exceed ``quantity``."""
        lots = (abs(quantity) / self.lot_size).to_integral_value(rounding=ROUND_FLOOR)
        return (lots * self.lot_size).copy_sign(quantity) if lots else Decimal(0)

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


@dataclass(frozen=True, slots=True)
class Order:
    """Immutable order intent.  Engines own the mutable lifecycle state."""

    id: int
    symbol: str
    side: Side
    quantity: Decimal
    type: OrderType = OrderType.MARKET
    limit_price: Decimal | None = None
    tif: TimeInForce = TimeInForce.GTC
    ts_ns: int = 0
    tag: str = ""

    def __post_init__(self) -> None:
        _symbol(self.symbol)
        _positive(self.quantity, "quantity")
        if self.type is OrderType.LIMIT:
            if self.limit_price is None:
                raise ValueError("limit orders require limit_price")
            _positive(self.limit_price, "limit_price")
        elif self.limit_price is not None:
            raise ValueError(f"{self.type.value} orders must not carry limit_price")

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
