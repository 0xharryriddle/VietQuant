"""Call-auction price discovery and allocation (opening / closing auctions, ATO / ATC).

A call auction collects orders without matching, then executes every crossable order at one
single price.  :func:`indicative` finds that price and :func:`uncross` also allocates the
executions.  Quantities and prices may be ``int`` (ticks/lots, as the order book uses) or
``Decimal``; the module only adds, compares and subtracts them, so both stay exact.

Price rule (applied to the candidate prices, in this order)
-----------------------------------------------------------
For a price ``p`` demand ``D(p)`` is every market buy plus every limit buy priced at or above
``p``; supply ``S(p)`` is every market sell plus every limit sell priced at or below ``p``.
The executable volume is ``min(D(p), S(p))`` and the signed imbalance is ``D(p) - S(p)``
(positive = excess buying).  The clearing price is chosen by

1. maximum executable volume;
2. minimum absolute imbalance;
3. the price closest to the reference price (previous close for an opening auction);
4. a deterministic final guard: the higher price when demand exceeds supply at the reference,
   else the lower price.  Because volume is quasi-concave in the price and the reference is
   itself a candidate, ties at equal distance on both sides of the reference cannot survive
   steps 1-3 on a tick grid; the rule exists so the result never depends on iteration order.

This is the maximum-volume / minimum-surplus / reference-price family used by HOSE and by
European venues.  Sources:

* HOSE trading rules (Quy che giao dich chung khoan tai HOSE, Decision 352/QD-SGDHCM, 2021),
  art. 4.1 *Khop lenh dinh ky*, as summarised at fpts.com.vn "Quy dinh giao dich cua HOSE":
  (a) the price with the largest volume, (b) among several, the price at which one side is
  executed in full and the other fully or partly, (c) then the price equal or closest to the
  last executed price (here ``reference``).  Executable volume is ``min(D, S)``, so one side
  is always executed in full; step 2 therefore minimises what the other side is left with
  (``|imbalance|``), the usual formalisation of (b).  Orders better than the price execute in
  full, which follows from maximal volume.
* Euronext / Xetra opening and closing calls use the same sequence (maximum volume, minimum
  surplus, market pressure, reference price) - described here from the published rule
  books' general scheme; not checked line by line against them.
* HOSE ATO/ATC orders are priced after entry; this module instead treats them as market
  orders at the auction (no limit), and ranks them ahead of every limit order on their side,
  time priority among themselves.  A real HOSE ATO does not outrank an earlier limit buy at
  the ceiling or limit sell at the floor; that exception is not modelled.

Allocation: priority is market orders first (arrival order), then limit orders by price (higher
bid / lower ask first), then arrival order.  There is **no pro-rata**: the last order that
partly fits is partly filled and later ones get nothing.  Every fill executes at the single
auction price.  The input sequences are in arrival (time-priority) order.

Candidate prices are the limit prices of both sides, the (band-clamped) reference and, when
``tick`` is given, one tick either side of each limit price (the first grid price strictly
inside a gap between limit prices can beat the gap's edges).  With ``tick=None`` the winner is
exact only among the limit prices and the reference.  ``floor``/``ceiling`` restrict candidates
to the daily price band.

HOSE variant for market-only books (``market_only_shift=True``, needs ``tick``): when there is
no limit order on either side, the price is the reference when volumes are equal, one tick
above it when buy volume exceeds sell volume and one tick below it otherwise, clamped to the
band (HOSE rule for ATO/ATC-only books).  The default leaves the price at the reference.

No cross (no volume at any candidate): ``price`` is ``None``, ``volume`` 0, no fills.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from decimal import Decimal
from itertools import accumulate
from typing import NamedTuple

Number = int | Decimal


class AuctionOrder(NamedTuple):
    """An order entering the auction; ``price=None`` is an at-the-auction (ATO/ATC) order."""

    id: int
    quantity: Number
    price: Number | None = None


class AuctionFill(NamedTuple):
    """One execution at the auction price between a buy and a sell order."""

    bid_id: int
    ask_id: int
    price: Number
    quantity: Number


class Indicative(NamedTuple):
    """Projected auction outcome (``price`` is ``None`` when nothing would trade)."""

    price: Number | None
    volume: Number
    imbalance: Number


@dataclass(frozen=True, slots=True)
class AuctionResult:
    """Outcome of :func:`uncross`; ``imbalance`` is demand - supply at ``price``."""

    price: Number | None
    volume: Number
    fills: tuple[AuctionFill, ...]
    imbalance: Number
    reference: Number


class _Side:
    """One side's market quantity and limit prices with prefix sums for O(log n) lookups."""

    __slots__ = ("market", "prefix", "prices", "total")

    def __init__(self, orders: list[AuctionOrder]) -> None:
        self.market = 0
        limits = []
        for order in orders:
            if order.price is None:
                self.market += order.quantity
            else:
                limits.append((order.price, order.quantity))
        limits.sort(key=_first)
        self.prices = [price for price, _ in limits]
        self.prefix = [0, *accumulate(qty for _, qty in limits)]
        self.total = self.prefix[-1]

    def demand(self, price: Number) -> Number:
        """Market quantity plus limit quantity priced at or above ``price`` (buy side)."""
        return self.market + self.total - self.prefix[bisect_left(self.prices, price)]

    def supply(self, price: Number) -> Number:
        """Market quantity plus limit quantity priced at or below ``price`` (sell side)."""
        return self.market + self.prefix[bisect_right(self.prices, price)]


def _first(item: tuple[Number, Number]) -> Number:
    return item[0]


def _check(orders: list[AuctionOrder], side: str) -> None:
    for order in orders:
        if not order.quantity > 0:
            raise ValueError(f"{side} order {order.id}: quantity must be positive")
        if order.price is not None and not order.price > 0:
            raise ValueError(f"{side} order {order.id}: limit price must be positive")


def _band(floor: Number | None, ceiling: Number | None) -> None:
    if floor is not None and ceiling is not None and floor > ceiling:
        raise ValueError("floor must not exceed ceiling")


def _clamp(price: Number, floor: Number | None, ceiling: Number | None) -> Number:
    if floor is not None and price < floor:
        return floor
    if ceiling is not None and price > ceiling:
        return ceiling
    return price


def _clear(
    bids: list[AuctionOrder],
    asks: list[AuctionOrder],
    reference: Number,
    tick: Number | None,
    floor: Number | None,
    ceiling: Number | None,
    market_only_shift: bool,
) -> Indicative:
    if not reference > 0:
        raise ValueError("reference must be positive")
    if tick is not None and not tick > 0:
        raise ValueError("tick must be positive")
    if market_only_shift and tick is None:
        raise ValueError("market_only_shift requires tick")
    _band(floor, ceiling)
    _check(bids, "bid")
    _check(asks, "ask")
    if not bids or not asks:
        return Indicative(None, 0, 0)
    buy, sell = _Side(bids), _Side(asks)
    ref = _clamp(reference, floor, ceiling)

    prices = {ref}
    if buy.prices or sell.prices:
        for price in (*buy.prices, *sell.prices):
            if (floor is None or price >= floor) and (ceiling is None or price <= ceiling):
                prices.add(price)
            if tick is not None:
                for edge in (price - tick, price + tick):
                    if (
                        edge > 0
                        and (floor is None or edge >= floor)
                        and (ceiling is None or edge <= ceiling)
                    ):
                        prices.add(edge)
    elif market_only_shift:
        assert tick is not None
        shift = (buy.market > sell.market) - (buy.market < sell.market)
        prices = {_clamp(ref + shift * tick, floor, ceiling)}

    pressure = buy.demand(ref) - sell.supply(ref)
    sign = -1 if pressure > 0 else 1  # prefer the higher price under buying pressure
    best_key: tuple | None = None
    best = Indicative(None, 0, 0)
    for price in prices:
        demand, supply = buy.demand(price), sell.supply(price)
        volume = demand if demand < supply else supply
        if not volume > 0:
            continue
        imbalance = demand - supply
        key = (-volume, abs(imbalance), abs(price - ref), sign * price)
        if best_key is None or key < best_key:
            best_key = key
            best = Indicative(price, volume, imbalance)
    return best


def indicative(
    bids: list[AuctionOrder] | tuple[AuctionOrder, ...],
    asks: list[AuctionOrder] | tuple[AuctionOrder, ...],
    reference: Number,
    *,
    tick: Number | None = None,
    floor: Number | None = None,
    ceiling: Number | None = None,
    market_only_shift: bool = False,
) -> Indicative:
    """Projected auction price, volume and imbalance without allocating fills."""
    return _clear(list(bids), list(asks), reference, tick, floor, ceiling, market_only_shift)


def _priority(orders: list[AuctionOrder], price: Number, buy: bool) -> list[AuctionOrder]:
    """Executable orders at ``price`` in execution priority (see module docstring)."""
    market = [o for o in orders if o.price is None]
    if buy:
        limits = sorted(
            (o for o in orders if o.price is not None and o.price >= price),
            key=lambda o: -o.price,  # type: ignore[operator]
        )
    else:
        limits = sorted(
            (o for o in orders if o.price is not None and o.price <= price),
            key=lambda o: o.price,  # type: ignore[arg-type, return-value]
        )
    return market + limits


def uncross(
    bids: list[AuctionOrder] | tuple[AuctionOrder, ...],
    asks: list[AuctionOrder] | tuple[AuctionOrder, ...],
    reference: Number,
    *,
    tick: Number | None = None,
    floor: Number | None = None,
    ceiling: Number | None = None,
    market_only_shift: bool = False,
) -> AuctionResult:
    """Clear a call auction: choose the price and allocate executions.

    ``bids``/``asks`` are in arrival order.  See the module docstring for the price rule,
    priority and the ``tick``/band/``market_only_shift`` options.
    """
    bid_list, ask_list = list(bids), list(asks)
    price, volume, imbalance = _clear(
        bid_list, ask_list, reference, tick, floor, ceiling, market_only_shift
    )
    if price is None:
        return AuctionResult(None, 0, (), 0, reference)
    buy_queue = _priority(bid_list, price, True)
    sell_queue = _priority(ask_list, price, False)
    fills: list[AuctionFill] = []
    i = j = 0
    left_buy, left_sell = buy_queue[0].quantity, sell_queue[0].quantity
    todo = volume
    while todo > 0:
        take = left_buy if left_buy < left_sell else left_sell
        if take > todo:
            take = todo
        fills.append(AuctionFill(buy_queue[i].id, sell_queue[j].id, price, take))
        todo -= take
        left_buy -= take
        left_sell -= take
        if not todo:
            break
        if not left_buy:
            i += 1
            left_buy = buy_queue[i].quantity
        if not left_sell:
            j += 1
            left_sell = sell_queue[j].quantity
    return AuctionResult(price, volume, tuple(fills), imbalance, reference)
