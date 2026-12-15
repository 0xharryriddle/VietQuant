"""Order objects, enums and fills of the HFT backtester."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import IntEnum


class OrderType(IntEnum):
    LIMIT = 0
    MARKET = 1


class TimeInForce(IntEnum):
    """GTC rests; GTX is post-only (expires if it would cross on arrival); IOC and FOK never
    rest (FOK additionally needs the whole size to be executable on arrival)."""

    GTC = 0
    GTX = 1
    IOC = 2
    FOK = 3


class Status(IntEnum):
    NONE = 0  # created locally, no response yet
    NEW = 1  # resting on the exchange
    EXPIRED = 2  # GTX that would cross, IOC/FOK remainder, non-marketable IOC/FOK
    FILLED = 3
    CANCELED = 4
    PARTIALLY_FILLED = 5
    REJECTED = 6

    @property
    def active(self) -> bool:
        return self in (Status.NONE, Status.NEW, Status.PARTIALLY_FILLED)


class Request(IntEnum):
    """The request an order is waiting on (``NONE`` once answered)."""

    NONE = 0
    NEW = 1
    MODIFY = 2
    CANCEL = 3


class Order:
    """One order.  The strategy holds the *local* copy; the exchange holds its own copy and
    sends snapshots back after the response latency, so the two can disagree in between."""

    __slots__ = (
        "cum_trade",
        "exec_qty",
        "exch_ts",
        "final_ts",
        "first_fill_ts",
        "front",
        "front0",
        "last_maker",
        "last_price",
        "last_qty",
        "leaves",
        "local_ts",
        "order_id",
        "otype",
        "price",
        "qty",
        "reason",
        "req",
        "rest_ts",
        "seq",
        "side",
        "status",
        "tif",
        "traded_value",
    )

    def __init__(
        self,
        order_id: int,
        side: int,
        price: int,
        qty: int,
        tif: TimeInForce = TimeInForce.GTC,
        otype: OrderType = OrderType.LIMIT,
        local_ts: int = 0,
    ) -> None:
        self.order_id = order_id
        self.side = side
        self.price = price  # ticks (ignored for MARKET)
        self.qty = qty  # lots, total
        self.leaves = qty
        self.tif = tif
        self.otype = otype
        self.status = Status.NONE
        self.req = Request.NEW
        self.exec_qty = 0
        self.traded_value = 0  # sum of price_ticks * lots over fills
        self.last_price = 0
        self.last_qty = 0
        self.last_maker = False
        self.local_ts = local_ts
        self.exch_ts = -1  # exchange arrival time of the latest request
        self.rest_ts = -1  # when it began resting
        self.first_fill_ts = -1
        self.final_ts = -1
        self.front = 0.0  # queue model state: lots ahead
        self.cum_trade = 0.0
        self.front0 = 0.0  # queue ahead at arrival (statistics)
        self.seq = 0
        self.reason = ""

    def copy(self) -> Order:
        new = Order.__new__(Order)
        new.cum_trade = self.cum_trade
        new.exec_qty = self.exec_qty
        new.exch_ts = self.exch_ts
        new.final_ts = self.final_ts
        new.first_fill_ts = self.first_fill_ts
        new.front = self.front
        new.front0 = self.front0
        new.last_maker = self.last_maker
        new.last_price = self.last_price
        new.last_qty = self.last_qty
        new.leaves = self.leaves
        new.local_ts = self.local_ts
        new.order_id = self.order_id
        new.otype = self.otype
        new.price = self.price
        new.qty = self.qty
        new.reason = self.reason
        new.req = self.req
        new.rest_ts = self.rest_ts
        new.seq = self.seq
        new.side = self.side
        new.status = self.status
        new.tif = self.tif
        new.traded_value = self.traded_value
        return new

    @property
    def buy(self) -> bool:
        return self.side > 0

    @property
    def average_price_ticks(self) -> float | None:
        return self.traded_value / self.exec_qty if self.exec_qty else None

    def __repr__(self) -> str:
        return (
            f"Order(id={self.order_id}, {'buy' if self.side > 0 else 'sell'} "
            f"{self.qty}@{self.price}"
            f", {self.status.name}, exec={self.exec_qty})"
        )


@dataclass(frozen=True, slots=True)
class Fill:
    """One execution on the exchange (prices in ticks, sizes in lots)."""

    exch_ts: int
    order_id: int
    side: int
    price: int
    qty: int
    maker: bool
    fee: Decimal
