from __future__ import annotations

import random
import time
from decimal import Decimal

import pytest

from vietquant.core.domain import (
    Instrument,
    Order,
    OrderStatus,
    OrderType,
    Side,
    TimeInForce,
)
from vietquant.market.book import (
    CANCEL_FOK,
    CANCEL_REMAINDER,
    REJECT_DUPLICATE,
    REJECT_NO_LIQUIDITY,
    REJECT_OFF_LOT,
    REJECT_OFF_TICK,
    REJECT_POST_ONLY_CROSS,
    REJECT_UNKNOWN,
    BookResult,
    OrderBook,
)

INST = Instrument("SIM", tick_size=Decimal("0.01"), lot_size=Decimal("1"))
D = Decimal


class Harness:
    """Submits orders with auto ids and checks global invariants after every operation."""

    def __init__(self) -> None:
        self.book = OrderBook(INST)
        self.next_id = 1
        self.ts = 0

    def _check(self) -> None:
        bid, ask = self.book.best_bid(), self.book.best_ask()
        assert bid is None or ask is None or bid < ask, "book crossed"

    def limit(
        self,
        side: Side,
        price: str,
        qty: int,
        tif: TimeInForce = TimeInForce.GTC,
        *,
        post_only: bool = False,
        order_id: int | None = None,
    ) -> tuple[int, BookResult]:
        oid = order_id if order_id is not None else self.next_id
        self.next_id = max(self.next_id, oid) + 1
        self.ts += 1
        order = Order(oid, "SIM", side, D(qty), OrderType.LIMIT, D(price), tif, self.ts)
        result = self.book.submit(order, post_only=post_only)
        self._check()
        return oid, result

    def market(self, side: Side, qty: int, tif: TimeInForce = TimeInForce.IOC) -> BookResult:
        oid = self.next_id
        self.next_id += 1
        self.ts += 1
        result = self.book.submit(Order(oid, "SIM", side, D(qty), tif=tif, ts_ns=self.ts))
        self._check()
        return result


def last_status(result: BookResult, order_id: int) -> OrderStatus:
    return next(u.status for u in reversed(result.updates) if u.order_id == order_id)


def test_price_time_priority_fifo_and_maker_price() -> None:
    h = Harness()
    first, _ = h.limit(Side.SELL, "100.02", 5)
    second, _ = h.limit(Side.SELL, "100.02", 5)
    better, _ = h.limit(Side.SELL, "100.01", 3)
    taker, result = h.limit(Side.BUY, "100.05", 9)

    prints = [(t.maker_order_id, t.price, t.quantity) for t in result.trades]
    assert prints == [
        (better, D("100.01"), D(3)),
        (first, D("100.02"), D(5)),
        (second, D("100.02"), D(1)),
    ]
    assert all(t.aggressor is Side.BUY and t.taker_order_id == taker for t in result.trades)
    assert last_status(result, taker) is OrderStatus.FILLED
    assert last_status(result, second) is OrderStatus.PARTIALLY_FILLED
    assert h.book.order(second).remaining == D(4)
    assert h.book.order(first) is None


def test_market_order_sweeps_levels_and_cancels_remainder() -> None:
    h = Harness()
    h.limit(Side.BUY, "99.99", 4)
    h.limit(Side.BUY, "99.98", 4)
    result = h.market(Side.SELL, 10)
    assert [(t.price, t.quantity) for t in result.trades] == [
        (D("99.99"), D(4)),
        (D("99.98"), D(4)),
    ]
    final = result.updates[-1]
    assert final.status is OrderStatus.CANCELLED
    assert final.filled_quantity == D(8)
    assert final.reason == CANCEL_REMAINDER
    assert len(h.book) == 0


def test_market_order_without_liquidity_is_rejected() -> None:
    h = Harness()
    result = h.market(Side.BUY, 1)
    assert result.updates[0].status is OrderStatus.REJECTED
    assert result.updates[0].reason == REJECT_NO_LIQUIDITY
    assert not result.trades


def test_limit_remainder_rests_after_partial_fill() -> None:
    h = Harness()
    h.limit(Side.SELL, "100.00", 3)
    taker, result = h.limit(Side.BUY, "100.00", 10)
    assert last_status(result, taker) is OrderStatus.PARTIALLY_FILLED
    assert h.book.best_bid() == D("100.00") and h.book.best_ask() is None
    assert h.book.order(taker).remaining == D(7) and h.book.order(taker).filled == D(3)


def test_ioc_cancels_remainder_and_never_rests() -> None:
    h = Harness()
    h.limit(Side.SELL, "100.00", 3)
    taker, result = h.limit(Side.BUY, "100.00", 10, TimeInForce.IOC)
    assert last_status(result, taker) is OrderStatus.CANCELLED
    assert sum(t.quantity for t in result.trades) == D(3)
    assert h.book.order(taker) is None and len(h.book) == 0


def test_fok_is_all_or_none() -> None:
    h = Harness()
    h.limit(Side.SELL, "100.00", 3)
    h.limit(Side.SELL, "100.02", 3)

    taker, result = h.limit(Side.BUY, "100.01", 5, TimeInForce.FOK)  # only 3 within limit
    assert not result.trades
    assert result.updates[-1].status is OrderStatus.CANCELLED
    assert result.updates[-1].reason == CANCEL_FOK
    assert len(h.book) == 2

    taker, result = h.limit(Side.BUY, "100.02", 5, TimeInForce.FOK)
    assert sum(t.quantity for t in result.trades) == D(5)
    assert last_status(result, taker) is OrderStatus.FILLED

    assert h.market(Side.BUY, 5, TimeInForce.FOK).updates[-1].status is OrderStatus.CANCELLED


def test_post_only_rejects_crossing_and_rests_otherwise() -> None:
    h = Harness()
    h.limit(Side.SELL, "100.00", 3)
    oid, result = h.limit(Side.BUY, "100.00", 1, post_only=True)
    assert result.updates[0].status is OrderStatus.REJECTED
    assert result.updates[0].reason == REJECT_POST_ONLY_CROSS
    assert not result.trades and h.book.order(oid) is None

    oid, result = h.limit(Side.BUY, "99.99", 1, post_only=True)
    assert last_status(result, oid) is OrderStatus.ACCEPTED
    assert h.book.best_bid() == D("99.99")


def test_input_validation_rejections() -> None:
    h = Harness()
    oid, _ = h.limit(Side.BUY, "99.00", 1)
    _, result = h.limit(Side.BUY, "99.00", 1, order_id=oid)
    assert result.updates[0].reason == REJECT_DUPLICATE
    _, result = h.limit(Side.BUY, "99.005", 1)
    assert result.updates[0].reason == REJECT_OFF_TICK
    lot_book = OrderBook(Instrument("SIM", lot_size=D("10")))
    result = lot_book.submit(Order(1, "SIM", Side.BUY, D(15), OrderType.LIMIT, D("1.00")))
    assert result.updates[0].reason == REJECT_OFF_LOT
    assert h.book.cancel(999, 5).updates[0].reason == REJECT_UNKNOWN
    assert h.book.modify(999, D(1), 5).updates[0].reason == REJECT_UNKNOWN
    wrong = Order(7, "OTHER", Side.BUY, D(1), OrderType.LIMIT, D("1.00"))
    assert h.book.submit(wrong).updates[0].status is OrderStatus.REJECTED


def test_cancel_removes_order_and_empty_level() -> None:
    h = Harness()
    a, _ = h.limit(Side.BUY, "99.00", 2)
    b, _ = h.limit(Side.BUY, "99.00", 3)
    result = h.book.cancel(a, 10)
    assert result.updates[0].status is OrderStatus.CANCELLED
    assert h.book.snapshot(0).bids[0].quantity == D(3)
    h.book.cancel(b, 11)
    assert h.book.best_bid() is None and len(h.book) == 0
    assert h.book.cancel(b, 12).updates[0].reason == REJECT_UNKNOWN


def test_modify_priority_rules() -> None:
    h = Harness()
    a, _ = h.limit(Side.SELL, "100.00", 5)
    b, _ = h.limit(Side.SELL, "100.00", 5)

    reduce = h.book.modify(a, D(2), 20)
    assert reduce.updates[0].reason == "reduced"
    _, result = h.limit(Side.BUY, "100.00", 1)
    assert result.trades[0].maker_order_id == a  # kept the front of the queue

    increase = h.book.modify(a, D(8), 21)
    assert "priority lost" in increase.updates[0].reason
    _, result = h.limit(Side.BUY, "100.00", 1)
    assert result.trades[0].maker_order_id == b  # a moved behind b
    assert h.book.snapshot(0).asks[0].quantity == D(4) + D(8)

    assert h.book.modify(a, D(0), 22).updates[0].status is OrderStatus.REJECTED
    assert h.book.modify(a, D("1.5"), 22).updates[0].reason == REJECT_OFF_LOT


def test_snapshot_and_derived_prices() -> None:
    h = Harness()
    h.limit(Side.BUY, "99.99", 6)
    h.limit(Side.BUY, "99.99", 2)
    h.limit(Side.BUY, "99.97", 10)
    h.limit(Side.SELL, "100.01", 2)
    h.limit(Side.SELL, "100.03", 4)
    snap = h.book.snapshot(5, levels=2)

    assert [(lv.price, lv.quantity, lv.orders) for lv in snap.bids] == [
        (D("99.99"), D(8), 2),
        (D("99.97"), D(10), 1),
    ]
    assert snap.best_bid == D("99.99") and snap.best_ask == D("100.01")
    assert snap.mid == D("100.00") and snap.spread == D("0.02")
    assert snap.microprice == (D("99.99") * 2 + D("100.01") * 8) / 10
    assert snap.imbalance() == pytest.approx((8 - 2) / 10)
    assert snap.imbalance(2) == pytest.approx((18 - 6) / 24)
    assert h.book.mid() == D("100.00") and h.book.spread() == D("0.02")
    with pytest.raises(ValueError):
        snap.imbalance(0)
    empty = OrderBook(INST).snapshot(0)
    assert empty.mid is None and empty.microprice is None and empty.imbalance() == 0.0


class ReferenceBook:
    """Obviously-correct O(n) model: a flat list scanned in (price, sequence) order."""

    def __init__(self) -> None:
        self.orders: list[dict] = []
        self.seq = 0

    def _crossing(self, buy: bool, price: int | None) -> list[dict]:
        opp = [o for o in self.orders if o["buy"] != buy]
        if price is not None:
            opp = [o for o in opp if (o["price"] <= price if buy else o["price"] >= price)]
        return sorted(opp, key=lambda o: ((o["price"] if buy else -o["price"]), o["seq"]))

    def submit(self, oid, buy, price, qty, tif, post_only):
        if any(o["id"] == oid for o in self.orders):
            return None
        crossing = self._crossing(buy, price)
        if price is None and not crossing:
            return None
        if post_only and crossing:
            return None
        if tif is TimeInForce.FOK and sum(o["rem"] for o in crossing) < qty:
            return []
        trades, remaining = [], qty
        for maker in crossing:
            if not remaining:
                break
            take = min(maker["rem"], remaining)
            maker["rem"] -= take
            remaining -= take
            trades.append((maker["id"], maker["price"], take))
        self.orders = [o for o in self.orders if o["rem"] > 0]
        if remaining and price is not None and tif in (TimeInForce.GTC, TimeInForce.DAY):
            self.seq += 1
            self.orders.append(
                {"id": oid, "buy": buy, "price": price, "rem": remaining, "seq": self.seq}
            )
        return trades

    def cancel(self, oid):
        before = len(self.orders)
        self.orders = [o for o in self.orders if o["id"] != oid]
        return len(self.orders) != before

    def modify(self, oid, qty):
        for o in self.orders:
            if o["id"] == oid:
                if qty > o["rem"]:
                    self.seq += 1
                    o["seq"] = self.seq
                o["rem"] = qty
                return True
        return False

    def depth(self, buy: bool) -> list[tuple[int, int, int]]:
        levels: dict[int, list[int]] = {}
        for o in self.orders:
            if o["buy"] == buy:
                entry = levels.setdefault(o["price"], [0, 0])
                entry[0] += o["rem"]
                entry[1] += 1
        ordered = sorted(levels, reverse=buy)
        return [(p, levels[p][0], levels[p][1]) for p in ordered]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_randomized_equivalence_with_reference_and_conservation(seed: int) -> None:
    rng = random.Random(seed)
    book, ref = OrderBook(INST), ReferenceBook()
    tick = INST.tick_size
    live: list[int] = []
    traded_total = taker_filled_total = 0

    for step in range(1, 3001):
        action = rng.random()
        if action < 0.62:
            oid = step if rng.random() > 0.02 or not live else rng.choice(live)  # some dup ids
            buy = rng.random() < 0.5
            market = rng.random() < 0.15
            qty = rng.randint(1, 12)
            price = None if market else rng.randint(95, 105)
            tif = rng.choice(list(TimeInForce))
            post_only = not market and tif is TimeInForce.GTC and rng.random() < 0.15
            order = Order(
                oid,
                "SIM",
                Side.BUY if buy else Side.SELL,
                D(qty),
                OrderType.MARKET if market else OrderType.LIMIT,
                None if market else price * tick,
                tif,
                step,
            )
            result = book.submit(order, post_only=post_only)
            expected = ref.submit(oid, buy, price, qty, tif, post_only)
            if expected is None:
                assert result.updates[0].status is OrderStatus.REJECTED
                assert not result.trades
            else:
                got = [
                    (t.maker_order_id, int(t.price / tick), int(t.quantity)) for t in result.trades
                ]
                assert got == expected
                traded = sum(int(t.quantity) for t in result.trades)
                taker_updates = [u for u in result.updates if u.order_id == oid]
                taker_filled = int(taker_updates[-1].filled_quantity) if traded else 0
                assert traded == taker_filled  # conservation: tape equals taker fill
                traded_total += traded
                taker_filled_total += taker_filled
                if book.order(oid) is not None:
                    live.append(oid)
        elif action < 0.82 and live:
            oid = rng.choice(live)
            assert book.cancel(oid, step).updates[0].status is OrderStatus.CANCELLED
            assert ref.cancel(oid)
            live.remove(oid)
        elif live:
            oid = rng.choice(live)
            qty = rng.randint(1, 15)
            result = book.modify(oid, D(qty), step)
            assert result.updates[0].status is OrderStatus.ACCEPTED
            assert ref.modify(oid, qty)

        live = [oid for oid in live if book.order(oid) is not None]
        snap = book.snapshot(step, levels=50)
        for buy, levels in ((True, snap.bids), (False, snap.asks)):
            got = [(int(lv.price / tick), int(lv.quantity), lv.orders) for lv in levels]
            assert got == ref.depth(buy)
        assert len(book) == len(ref.orders)
        if snap.bids and snap.asks:
            assert snap.bids[0].price < snap.asks[0].price

    assert traded_total == taker_filled_total > 0


def test_submit_throughput_meets_target() -> None:
    """Integer API on a mixed passive/aggressive flow comfortably exceeds 50k orders/s."""
    rng = random.Random(7)
    book = OrderBook(INST)
    n = 60_000
    prices = [rng.randint(9_990, 10_010) for _ in range(n)]
    sides = [rng.random() < 0.5 for _ in range(n)]
    start = time.perf_counter()
    for i in range(n):
        book.submit_ticks(i, sides[i], prices[i], 1 + i % 7)
    rate = n / (time.perf_counter() - start)
    assert rate > 50_000
