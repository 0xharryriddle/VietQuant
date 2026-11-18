"""Price-time priority limit order book (L3) with integer tick/lot internals.

Prices and quantities are stored as integer ticks and lots; each price level is a FIFO
``deque`` and the sorted price index is maintained with ``bisect``, so the best price is an
O(1) read and level insertion/removal is O(log n).  Trades always print at the resting
(maker) price.  The book is never crossed after any public operation.

Two layers share one matching core:

* ``submit``/``cancel``/``modify`` accept domain ``Order`` objects (``Decimal``) and report
  ``OrderUpdate``/``Trade`` events.
* ``submit_ticks``/``cancel_ticks`` are the allocation-light integer API used by simulators.

Order ids are unique among *resting* orders; an id may be reused once its order has left the
book.  There is no self-trade prevention: matching is purely price-time.
"""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from typing import NamedTuple

from vietquant.core.domain import (
    Instrument,
    Order,
    OrderStatus,
    OrderType,
    OrderUpdate,
    Side,
    TimeInForce,
)

REJECT_SYMBOL = "symbol mismatch"
REJECT_DUPLICATE = "duplicate order id"
REJECT_UNKNOWN = "unknown order"
REJECT_OFF_TICK = "price is off the tick grid"
REJECT_OFF_LOT = "quantity is off the lot grid"
REJECT_QUANTITY = "quantity must be positive"
REJECT_PRICE = "price must be positive"
REJECT_POST_ONLY_CROSS = "post-only order would cross"
REJECT_POST_ONLY_KIND = "post-only requires a resting limit order"
REJECT_NO_LIQUIDITY = "no liquidity for market order"
CANCEL_REMAINDER = "unfilled remainder cancelled"
CANCEL_FOK = "fill-or-kill not fully fillable"

_RESTING_TIF = frozenset({TimeInForce.GTC, TimeInForce.DAY})


@dataclass(frozen=True, slots=True)
class Trade:
    """One execution; ``aggressor`` is the side of the taker, ``price`` is the maker's."""

    ts_ns: int
    price: Decimal
    quantity: Decimal
    aggressor: Side
    maker_order_id: int
    taker_order_id: int


@dataclass(frozen=True, slots=True)
class BookLevel:
    price: Decimal
    quantity: Decimal
    orders: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Top-of-book depth, both sides ordered best-first."""

    ts_ns: int
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]

    @property
    def best_bid(self) -> Decimal | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return self.asks[0].price if self.asks else None

    @property
    def mid(self) -> Decimal | None:
        if not self.bids or not self.asks:
            return None
        return (self.bids[0].price + self.asks[0].price) / 2

    @property
    def spread(self) -> Decimal | None:
        if not self.bids or not self.asks:
            return None
        return self.asks[0].price - self.bids[0].price

    @property
    def microprice(self) -> Decimal | None:
        """Size-weighted mid: leans toward the side with *less* resting quantity."""
        if not self.bids or not self.asks:
            return None
        bid, ask = self.bids[0], self.asks[0]
        return (bid.price * ask.quantity + ask.price * bid.quantity) / (bid.quantity + ask.quantity)

    def imbalance(self, levels: int = 1) -> float:
        """``(bid - ask) / (bid + ask)`` quantity over the top ``levels``; 0.0 when empty."""
        if levels < 1:
            raise ValueError("levels must be at least 1")
        bid = sum((level.quantity for level in self.bids[:levels]), Decimal(0))
        ask = sum((level.quantity for level in self.asks[:levels]), Decimal(0))
        total = bid + ask
        return float((bid - ask) / total) if total else 0.0


@dataclass(frozen=True, slots=True)
class RestingOrder:
    id: int
    side: Side
    price: Decimal
    remaining: Decimal
    filled: Decimal


@dataclass(frozen=True, slots=True)
class BookResult:
    updates: tuple[OrderUpdate, ...]
    trades: tuple[Trade, ...] = ()


class RawFill(NamedTuple):
    """A maker-side execution in ticks/lots with the maker's post-fill state."""

    maker_id: int
    price: int
    lots: int
    maker_filled: int
    maker_remaining: int


class RawOutcome(NamedTuple):
    """Result of ``submit_ticks``; ``status`` is the taker's final state."""

    status: OrderStatus
    reason: str
    fills: list[RawFill]
    filled: int


class _Resting:
    __slots__ = ("buy", "filled", "id", "price", "remaining")

    def __init__(self, order_id: int, buy: bool, price: int, remaining: int, filled: int) -> None:
        self.id = order_id
        self.buy = buy
        self.price = price
        self.remaining = remaining
        self.filled = filled


class _Level:
    __slots__ = ("orders", "quantity")

    def __init__(self) -> None:
        self.orders: deque[_Resting] = deque()
        self.quantity = 0


def _reject(reason: str) -> RawOutcome:
    return RawOutcome(OrderStatus.REJECTED, reason, [], 0)


class OrderBook:
    """Single-instrument limit order book.

    Per side, ``_keys`` is an ascending list of price keys (price for bids, negated price for
    asks) so the best price is always the last element.
    """

    def __init__(self, instrument: Instrument) -> None:
        self.instrument = instrument
        self._keys: dict[bool, list[int]] = {True: [], False: []}
        self._levels: dict[bool, dict[int, _Level]] = {True: {}, False: {}}
        self._orders: dict[int, _Resting] = {}

    def __len__(self) -> int:
        return len(self._orders)

    # ---- integer API -------------------------------------------------------------------

    def best_bid_ticks(self) -> int | None:
        keys = self._keys[True]
        return keys[-1] if keys else None

    def best_ask_ticks(self) -> int | None:
        keys = self._keys[False]
        return -keys[-1] if keys else None

    def submit_ticks(
        self,
        order_id: int,
        buy: bool,
        price: int | None,
        lots: int,
        tif: TimeInForce = TimeInForce.GTC,
        post_only: bool = False,
    ) -> RawOutcome:
        """Match then rest an order; ``price=None`` is a market order."""
        if order_id in self._orders:
            return _reject(REJECT_DUPLICATE)
        if lots <= 0:
            return _reject(REJECT_QUANTITY)
        if price is not None and price <= 0:
            return _reject(REJECT_PRICE)
        if post_only and (price is None or tif not in _RESTING_TIF):
            return _reject(REJECT_POST_ONLY_KIND)

        opp_keys = self._keys[not buy]
        best = (-opp_keys[-1] if buy else opp_keys[-1]) if opp_keys else None
        if price is None:
            if best is None:
                return _reject(REJECT_NO_LIQUIDITY)
            crosses = True
        else:
            crosses = best is not None and (best <= price if buy else best >= price)
        if crosses:
            if post_only:
                return _reject(REJECT_POST_ONLY_CROSS)
            if tif is TimeInForce.FOK and self._available(buy, price) < lots:
                return RawOutcome(OrderStatus.CANCELLED, CANCEL_FOK, [], 0)

        fills: list[RawFill] = []
        remaining = lots
        if crosses:
            remaining = self._sweep(buy, price, lots, fills)
        filled = lots - remaining
        if not remaining:
            return RawOutcome(OrderStatus.FILLED, "", fills, filled)
        if price is not None and tif in _RESTING_TIF:
            self._rest(order_id, buy, price, remaining, filled)
            status = OrderStatus.PARTIALLY_FILLED if filled else OrderStatus.ACCEPTED
            return RawOutcome(status, "", fills, filled)
        return RawOutcome(OrderStatus.CANCELLED, CANCEL_REMAINDER, fills, filled)

    def cancel_ticks(self, order_id: int) -> bool:
        """Remove a resting order; ``False`` if it is not resting."""
        order = self._orders.pop(order_id, None)
        if order is None:
            return False
        levels = self._levels[order.buy]
        level = levels[order.price]
        level.orders.remove(order)
        level.quantity -= order.remaining
        if not level.orders:
            self._drop_level(order.buy, order.price)
        return True

    # ---- domain API --------------------------------------------------------------------

    def submit(self, order: Order, *, post_only: bool = False) -> BookResult:
        inst = self.instrument
        ts = order.ts_ns
        if order.symbol != inst.symbol:
            return self._rejected(order.id, ts, REJECT_SYMBOL)
        try:
            lots = inst.to_lots(order.quantity)
        except ValueError:
            return self._rejected(order.id, ts, REJECT_OFF_LOT)
        price = None
        if order.type is OrderType.LIMIT:
            assert order.limit_price is not None  # guaranteed by Order validation
            try:
                price = inst.to_ticks(order.limit_price)
            except ValueError:
                return self._rejected(order.id, ts, REJECT_OFF_TICK)
        buy = order.side is Side.BUY
        outcome = self.submit_ticks(order.id, buy, price, lots, order.tif, post_only)
        return self._translate(order.id, order.side, ts, outcome)

    def cancel(self, order_id: int, ts_ns: int) -> BookResult:
        resting = self._orders.get(order_id)
        if resting is None:
            return self._rejected(order_id, ts_ns, REJECT_UNKNOWN)
        filled = self.instrument.from_lots(resting.filled)
        self.cancel_ticks(order_id)
        return BookResult((OrderUpdate(order_id, OrderStatus.CANCELLED, ts_ns, filled),))

    def modify(self, order_id: int, new_quantity: Decimal, ts_ns: int) -> BookResult:
        """Set the *open* quantity of a resting order.

        Reducing keeps queue priority; increasing moves the order to the back of its level.
        """
        resting = self._orders.get(order_id)
        if resting is None:
            return self._rejected(order_id, ts_ns, REJECT_UNKNOWN)
        if new_quantity <= 0:
            return self._rejected(order_id, ts_ns, REJECT_QUANTITY)
        try:
            lots = self.instrument.to_lots(new_quantity)
        except ValueError:
            return self._rejected(order_id, ts_ns, REJECT_OFF_LOT)
        level = self._levels[resting.buy][resting.price]
        delta = lots - resting.remaining
        if delta > 0:
            level.orders.remove(resting)
            level.orders.append(resting)
        level.quantity += delta
        resting.remaining = lots
        reason = "increased: priority lost" if delta > 0 else "reduced" if delta else "unchanged"
        filled = self.instrument.from_lots(resting.filled)
        return BookResult((OrderUpdate(order_id, OrderStatus.ACCEPTED, ts_ns, filled, reason),))

    def best_bid(self) -> Decimal | None:
        ticks = self.best_bid_ticks()
        return None if ticks is None else self.instrument.from_ticks(ticks)

    def best_ask(self) -> Decimal | None:
        ticks = self.best_ask_ticks()
        return None if ticks is None else self.instrument.from_ticks(ticks)

    def mid(self) -> Decimal | None:
        bid, ask = self.best_bid(), self.best_ask()
        return None if bid is None or ask is None else (bid + ask) / 2

    def spread(self) -> Decimal | None:
        bid, ask = self.best_bid(), self.best_ask()
        return None if bid is None or ask is None else ask - bid

    def order(self, order_id: int) -> RestingOrder | None:
        resting = self._orders.get(order_id)
        if resting is None:
            return None
        inst = self.instrument
        return RestingOrder(
            resting.id,
            Side.BUY if resting.buy else Side.SELL,
            inst.from_ticks(resting.price),
            inst.from_lots(resting.remaining),
            inst.from_lots(resting.filled),
        )

    def snapshot(self, ts_ns: int, levels: int = 10) -> BookSnapshot:
        if levels < 1:
            raise ValueError("levels must be at least 1")
        return BookSnapshot(ts_ns, self._side(True, levels), self._side(False, levels))

    # ---- internals ---------------------------------------------------------------------

    def _side(self, buy: bool, depth: int) -> tuple[BookLevel, ...]:
        inst = self.instrument
        levels = self._levels[buy]
        out = []
        for key in reversed(self._keys[buy][-depth:]):
            price = key if buy else -key
            level = levels[price]
            out.append(
                BookLevel(inst.from_ticks(price), inst.from_lots(level.quantity), len(level.orders))
            )
        return tuple(out)

    def _available(self, buy: bool, limit: int | None) -> int:
        """Opposite-side quantity executable at prices no worse than ``limit``."""
        levels = self._levels[not buy]
        total = 0
        for key in reversed(self._keys[not buy]):
            price = -key if buy else key
            if limit is not None and (price > limit if buy else price < limit):
                break
            total += levels[price].quantity
        return total

    def _sweep(self, buy: bool, limit: int | None, lots: int, fills: list[RawFill]) -> int:
        """Consume opposite liquidity in price-time order; returns the unfilled remainder."""
        keys = self._keys[not buy]
        levels = self._levels[not buy]
        remaining = lots
        while remaining and keys:
            price = -keys[-1] if buy else keys[-1]
            if limit is not None and (price > limit if buy else price < limit):
                break
            level = levels[price]
            queue = level.orders
            while remaining and queue:
                maker = queue[0]
                take = maker.remaining if maker.remaining <= remaining else remaining
                maker.remaining -= take
                maker.filled += take
                level.quantity -= take
                remaining -= take
                fills.append(RawFill(maker.id, price, take, maker.filled, maker.remaining))
                if not maker.remaining:
                    queue.popleft()
                    del self._orders[maker.id]
            if not queue:
                del levels[price]
                keys.pop()
        return remaining

    def _rest(self, order_id: int, buy: bool, price: int, remaining: int, filled: int) -> None:
        levels = self._levels[buy]
        level = levels.get(price)
        if level is None:
            level = levels[price] = _Level()
            bisect.insort(self._keys[buy], price if buy else -price)
        resting = _Resting(order_id, buy, price, remaining, filled)
        level.orders.append(resting)
        level.quantity += remaining
        self._orders[order_id] = resting

    def _drop_level(self, buy: bool, price: int) -> None:
        del self._levels[buy][price]
        keys = self._keys[buy]
        del keys[bisect.bisect_left(keys, price if buy else -price)]

    @staticmethod
    def _rejected(order_id: int, ts_ns: int, reason: str) -> BookResult:
        return BookResult((OrderUpdate(order_id, OrderStatus.REJECTED, ts_ns, reason=reason),))

    def _translate(self, order_id: int, side: Side, ts: int, outcome: RawOutcome) -> BookResult:
        if outcome.status is OrderStatus.REJECTED:
            return self._rejected(order_id, ts, outcome.reason)
        inst = self.instrument
        updates = [OrderUpdate(order_id, OrderStatus.ACCEPTED, ts)]
        trades = []
        for fill in outcome.fills:
            trades.append(
                Trade(
                    ts,
                    inst.from_ticks(fill.price),
                    inst.from_lots(fill.lots),
                    side,
                    fill.maker_id,
                    order_id,
                )
            )
            status = OrderStatus.PARTIALLY_FILLED if fill.maker_remaining else OrderStatus.FILLED
            updates.append(
                OrderUpdate(fill.maker_id, status, ts, inst.from_lots(fill.maker_filled))
            )
        if outcome.status is not OrderStatus.ACCEPTED:
            filled = inst.from_lots(outcome.filled)
            updates.append(OrderUpdate(order_id, outcome.status, ts, filled, outcome.reason))
        return BookResult(tuple(updates), tuple(trades))
