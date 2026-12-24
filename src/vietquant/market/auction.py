"""Call-auction price discovery and allocation (opening / closing auctions, ATO / ATC).

A call auction collects orders without matching, then executes every crossable order at one
single price.  :func:`indicative` finds that price and :func:`uncross` also allocates the
executions.  Quantities and prices may be ``int`` (ticks/lots, as the order book uses) or
``Decimal``; the module only adds, compares and subtracts them, so both stay exact.

Two price rules, chosen with ``price_rule``.  For a price ``p`` demand ``D(p)`` is every market
buy plus every limit buy priced at or above ``p``; supply ``S(p)`` is every market sell plus every
limit sell priced at or below ``p``.  The executable volume is ``min(D(p), S(p))`` and the signed
imbalance is ``D(p) - S(p)`` (positive = excess buying).

``price_rule="generic"`` (default)
----------------------------------
A textbook maximum-volume rule, **not** the rule of a named exchange.  The clearing price is
chosen by

1. maximum executable volume;
2. minimum absolute imbalance;
3. the price closest to the reference price (previous close for an opening auction);
4. a deterministic final guard: the higher price when demand exceeds supply at the reference,
   else the lower price.  Because volume is quasi-concave in the price and the reference is
   itself a candidate, ties at equal distance on both sides of the reference cannot survive
   steps 1-3 on a tick grid; the rule exists so the result never depends on iteration order.

Maximum volume does not make every better-priced order trade in full: 500 bid at 104 and 200 at
101 against 400 offered at 96 (reference 100) trade 400 at any price up to 104, and this rule
picks 102, where the bid at 104 is left 100 short.  Exchanges that forbid that need their own
rule: use ``"vnx"`` for Vietnam.  Xetra and Euronext also apply a market-pressure step that is not
modelled here.

``price_rule="vnx"`` (listed stocks in Vietnam, needs ``tick``)
--------------------------------------------------------------
The periodic-matching rule of the Vietnam Exchange (Decision 22/QD-HDTV of 2026-03-16, art. 22.2),
with the wording HOSE published on 2025-04-29 for the KRX system (``hose_order_rules_2025`` in
:data:`vietquant.markets.vn.SOURCES`).  The price is

(a) one with the largest volume at which every buy priced above it and every sell priced below it
    trades in full;
(b) among several, one at which one side trades in full and the orders of the other side trade in
    full or in part (a price at which waiting orders get nothing is dropped; a price with no order
    on it qualifies);
(c) among several, the one equal or closest to the last executed price (``reference``; the
    reference price when nothing has traded, as in an opening call);
(d) when no price meets (b), the one meeting (a) that is closest to it.

Two prices at the same distance are not covered by the text: the final guard above decides.

An ATO/ATC order carries the price the exchange records for it: with limit orders on the book a
buy is recorded at the highest of the best limit bid plus one tick (at most the ceiling), the
highest limit offer and the reference, a sell at the lowest of the mirrored three; with ATO/ATC
orders only, both sides are recorded at the reference, or one tick above (below) it when buying
(selling) volume is larger, inside the band.  Orders then trade by recorded price and arrival, so
an ATO/ATC order does not outrank a limit buy at the ceiling or a limit sell at the floor entered
before it.  The rule therefore includes what ``priority="krx"`` and ``market_only_shift`` switch
on for the generic rule; those options change nothing here.  Limit prices must lie inside the
band, as the exchange requires.  Books before 2025-05-05 followed earlier regulations, not read.

Priority and allocation (generic rule)
--------------------------------------
ATO/ATC orders are treated as market orders at the auction (no limit) and rank ahead of every
limit order on their side, in time priority among themselves (``priority="legacy"``, the pre-KRX
rule).  Since the KRX go-live (2025-05-05) an ATO/ATC order *no longer outranks* a limit buy at the
ceiling or a limit sell at the floor entered before it (VNDirect, "Nhung thay doi quan trong cua he
thong KRX", item 1: https://support.vndirect.com.vn/hc/vi/articles/46212519665689).
``priority="krx"`` models that alone: a market buy ranks as a limit buy at ``ceiling`` and a market
sell as a limit sell at ``floor``, so order among equal-priced orders is by arrival time.  The
price, volume and imbalance are identical in both modes (the market order is counted at every
candidate price either way); only *who* is filled when one side is short changes.  ``"krx"`` needs
``ceiling`` for market buys and ``floor`` for market sells.  The parts of the KRX change list that
need order state (orders lapse instead of being auto-cancelled) are outside this pure function;
:func:`amend_keeps_priority` encodes the amend rule.

Limit orders rank by price (higher bid / lower ask first), then arrival order.  There is **no
pro-rata**: the last order that partly fits is partly filled and later ones get nothing.  Every
fill executes at the single auction price.  The input sequences are in arrival (time-priority)
order.

Candidate prices are the limit prices of both sides, the (band-clamped) reference and, when
``tick`` is given, one tick either side of each limit price (the first grid price strictly
inside a gap between limit prices can beat the gap's edges).  ``tick`` is a flat tick or a venue's
:class:`~vietquant.markets.base.TickLadder`.  With ``tick=None`` the winner is exact only among
the limit prices and the reference.  ``floor``/``ceiling`` restrict candidates to the daily price
band.

``market_only_shift=True`` (generic rule, needs ``tick``) prices a book without any limit order as
HOSE does: the reference when volumes are equal, one tick above it when buy volume exceeds sell
volume and one tick below it otherwise, clamped to the band.  The default leaves the price at the
reference.

No cross (no volume at any candidate): ``price`` is ``None``, ``volume`` 0, no fills.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from decimal import Decimal
from itertools import accumulate
from typing import NamedTuple

from vietquant.markets.base import TickLadder

Number = int | Decimal
Tick = Number | TickLadder

PRICE_RULES = ("generic", "vnx")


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

    def above(self, price: Number) -> Number:
        """Limit quantity priced strictly above ``price``."""
        return self.total - self.prefix[bisect_right(self.prices, price)]

    def below(self, price: Number) -> Number:
        """Limit quantity priced strictly below ``price``."""
        return self.prefix[bisect_left(self.prices, price)]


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


def _step(price: Number, tick: Tick, up: bool) -> Number:
    """The grid price one tick above (``up``) or below ``price``."""
    if isinstance(tick, TickLadder):
        return tick.step(Decimal(price), up)
    return price + tick if up else price - tick


def _candidates(
    buy: _Side,
    sell: _Side,
    ref: Number,
    tick: Tick | None,
    floor: Number | None,
    ceiling: Number | None,
) -> set[Number]:
    """The reference, every limit price and its grid neighbours, inside the band."""
    prices = {ref}
    for price in (*buy.prices, *sell.prices):
        near = [price]
        if tick is not None:
            near += [_step(price, tick, False), _step(price, tick, True)]
        for edge in near:
            if (
                edge > 0
                and (floor is None or edge >= floor)
                and (ceiling is None or edge <= ceiling)
            ):
                prices.add(edge)
    return prices


def _market_only_price(
    buy: _Side,
    sell: _Side,
    ref: Number,
    tick: Tick,
    floor: Number | None,
    ceiling: Number | None,
) -> Number:
    """HOSE price of a book of ATO/ATC orders only: the reference, or a tick to the larger side."""
    if buy.market == sell.market:
        return ref
    return _clamp(_step(ref, tick, buy.market > sell.market), floor, ceiling)


def _validate(
    bids: list[AuctionOrder],
    asks: list[AuctionOrder],
    reference: Number,
    tick: Tick | None,
    floor: Number | None,
    ceiling: Number | None,
    market_only_shift: bool,
    price_rule: str,
) -> None:
    if price_rule not in PRICE_RULES:
        raise ValueError(f"price_rule must be one of {PRICE_RULES}")
    if not reference > 0:
        raise ValueError("reference must be positive")
    if tick is not None and not isinstance(tick, TickLadder) and not tick > 0:
        raise ValueError("tick must be positive")
    if tick is None and (market_only_shift or price_rule == "vnx"):
        name = "market_only_shift" if market_only_shift else "price_rule='vnx'"
        raise ValueError(f"{name} requires tick")
    _band(floor, ceiling)
    _check(bids, "bid")
    _check(asks, "ask")
    if price_rule == "vnx":
        for side, orders in (("bid", bids), ("ask", asks)):
            for order in orders:
                if order.price is not None and order.price != _clamp(order.price, floor, ceiling):
                    raise ValueError(
                        f"{side} order {order.id}: limit price {order.price} is outside the band"
                    )


def _recorded_prices(
    buy: _Side,
    sell: _Side,
    ref: Number,
    tick: Tick,
    floor: Number | None,
    ceiling: Number | None,
) -> tuple[Number, Number]:
    """The prices the exchange records for an ATO/ATC buy and sell (module docstring, "vnx")."""
    if not buy.prices and not sell.prices:
        price = _market_only_price(buy, sell, ref, tick, floor, ceiling)
        return price, price
    highest, lowest = [ref, *sell.prices[-1:]], [ref, *buy.prices[:1]]
    if buy.prices:
        highest.append(_clamp(_step(buy.prices[-1], tick, True), None, ceiling))
    if sell.prices:
        lowest.append(_clamp(_step(sell.prices[0], tick, False), floor, None))
    return max(highest), min(lowest)


def _clear_vnx(
    bids: list[AuctionOrder],
    asks: list[AuctionOrder],
    reference: Number,
    tick: Tick,
    floor: Number | None,
    ceiling: Number | None,
) -> tuple[Indicative, Number, Number]:
    """The VNX rule: the outcome and the recorded prices of ATO/ATC buys and sells."""
    ref = _clamp(reference, floor, ceiling)
    none = Indicative(None, 0, 0)
    if not bids or not asks:
        return none, ref, ref
    recorded = _recorded_prices(_Side(bids), _Side(asks), ref, tick, floor, ceiling)
    buy, sell = (
        _Side([o if o.price is not None else o._replace(price=price) for o in orders])
        for orders, price in zip((bids, asks), recorded, strict=True)
    )
    rows = []
    for price in _candidates(buy, sell, ref, tick, floor, ceiling):
        demand, supply = buy.demand(price), sell.supply(price)
        rows.append((demand if demand < supply else supply, price, demand - supply))
    volume = max(row[0] for row in rows)
    if not volume > 0:
        return none, *recorded
    # (a) better-priced orders all trade; (b) nobody waiting at the price gets nothing
    full = [
        (price, imbalance)
        for traded, price, imbalance in rows
        if traded == volume and buy.above(price) <= volume and sell.below(price) <= volume
    ]
    shared = [
        (price, imbalance)
        for price, imbalance in full
        if not imbalance or volume > (buy.above(price) if imbalance > 0 else sell.below(price))
    ]
    pressure = buy.demand(ref) - sell.supply(ref)
    sign = -1 if pressure > 0 else 1
    price, imbalance = min(shared or full, key=lambda row: (abs(row[0] - ref), sign * row[0]))
    return Indicative(price, volume, imbalance), *recorded


def _clear_generic(
    bids: list[AuctionOrder],
    asks: list[AuctionOrder],
    reference: Number,
    tick: Tick | None,
    floor: Number | None,
    ceiling: Number | None,
    market_only_shift: bool,
) -> Indicative:
    if not bids or not asks:
        return Indicative(None, 0, 0)
    buy, sell = _Side(bids), _Side(asks)
    ref = _clamp(reference, floor, ceiling)
    if market_only_shift and not buy.prices and not sell.prices:
        assert tick is not None
        prices = {_market_only_price(buy, sell, ref, tick, floor, ceiling)}
    else:
        prices = _candidates(buy, sell, ref, tick, floor, ceiling)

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
    tick: Tick | None = None,
    floor: Number | None = None,
    ceiling: Number | None = None,
    market_only_shift: bool = False,
    price_rule: str = "generic",
) -> Indicative:
    """Projected auction price, volume and imbalance without allocating fills."""
    bid_list, ask_list = list(bids), list(asks)
    _validate(bid_list, ask_list, reference, tick, floor, ceiling, market_only_shift, price_rule)
    if price_rule == "vnx":
        assert tick is not None
        return _clear_vnx(bid_list, ask_list, reference, tick, floor, ceiling)[0]
    return _clear_generic(bid_list, ask_list, reference, tick, floor, ceiling, market_only_shift)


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


def _priority_krx(
    orders: list[AuctionOrder], price: Number, buy: bool, bound: Number | None
) -> list[AuctionOrder]:
    """KRX ranking: a market order is a limit at ``bound`` (the band edge, or the recorded price
    of the VNX rule), then price and arrival order."""
    if bound is None and any(o.price is None for o in orders):
        raise ValueError("priority='krx' needs ceiling for market buys and floor for market sells")

    def effective(o: AuctionOrder) -> Number:
        return bound if o.price is None else o.price  # type: ignore[return-value]

    executable = [
        o for o in orders if o.price is None or (o.price >= price if buy else o.price <= price)
    ]
    # sorted() is stable: equal effective prices keep arrival order.
    return sorted(executable, key=(lambda o: -effective(o)) if buy else effective)


PRIORITIES = ("legacy", "krx")


def amend_keeps_priority(
    old_price: Number, old_quantity: Number, new_price: Number, new_quantity: Number
) -> bool:
    """Whether an amended resting limit order keeps its time priority under KRX.

    Rule (HOSE rulebook Feb 2026 section 9.1; VNDirect KRX list item 3): only a *quantity
    decrease* keeps priority; a quantity increase or a price change re-queues the order at the
    amendment time.  An amendment must change the price *or* the quantity, not both: that
    raises ``ValueError``, as does an unchanged order or a non-positive quantity.
    """
    if not new_quantity > 0:
        raise ValueError("quantity must be positive")
    price_changed = new_price != old_price
    qty_changed = new_quantity != old_quantity
    if price_changed and qty_changed:
        raise ValueError("KRX amends price or quantity, not both")
    if not (price_changed or qty_changed):
        raise ValueError("amend changes nothing")
    return qty_changed and new_quantity < old_quantity


def uncross(
    bids: list[AuctionOrder] | tuple[AuctionOrder, ...],
    asks: list[AuctionOrder] | tuple[AuctionOrder, ...],
    reference: Number,
    *,
    tick: Tick | None = None,
    floor: Number | None = None,
    ceiling: Number | None = None,
    market_only_shift: bool = False,
    priority: str = "legacy",
    price_rule: str = "generic",
) -> AuctionResult:
    """Clear a call auction: choose the price and allocate executions.

    ``bids``/``asks`` are in arrival order.  See the module docstring for the price rules
    (``price_rule="generic"`` or ``"vnx"``, the rule for listed stocks in Vietnam), priority
    (``priority="legacy"`` or ``"krx"``) and the ``tick``/band/``market_only_shift`` options.
    """
    if priority not in PRIORITIES:
        raise ValueError(f"priority must be one of {PRIORITIES}")
    bid_list, ask_list = list(bids), list(asks)
    _validate(bid_list, ask_list, reference, tick, floor, ceiling, market_only_shift, price_rule)
    buy_bound, sell_bound = ceiling, floor
    if price_rule == "vnx":
        assert tick is not None
        found, buy_bound, sell_bound = _clear_vnx(
            bid_list, ask_list, reference, tick, floor, ceiling
        )
    else:
        found = _clear_generic(
            bid_list, ask_list, reference, tick, floor, ceiling, market_only_shift
        )
    price, volume, imbalance = found
    if price is None:
        return AuctionResult(None, 0, (), 0, reference)
    if price_rule == "vnx" or priority == "krx":
        buy_queue = _priority_krx(bid_list, price, True, buy_bound)
        sell_queue = _priority_krx(ask_list, price, False, sell_bound)
    else:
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
