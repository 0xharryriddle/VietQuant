from __future__ import annotations

import os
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
from vietquant.market.auction import (
    AuctionFill,
    AuctionOrder,
    AuctionResult,
    indicative,
    uncross,
)
from vietquant.market.book import (
    ACCUMULATING_PHASES,
    CANCEL_AUCTION_REMAINDER,
    REJECT_AUCTION_POST_ONLY,
    REJECT_AUCTION_TIF,
    REJECT_BAND,
    REJECT_CLOSED,
    REJECT_MARKET_MODIFY,
    OrderBook,
)
from vietquant.market.flow import (
    AuctionParams,
    AvellanedaStoikovMaker,
    FlowParams,
    iter_market,
    simulate_market,
)
from vietquant.markets.base import Phase

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

A = AuctionOrder
D = Decimal
INST = Instrument("SIM", tick_size=D("0.01"), lot_size=D("1"))


# ---- price discovery, worked by hand ---------------------------------------------------


def test_crossed_book_maximises_volume_and_allocates_by_priority() -> None:
    bids = [A(1, 10, 101), A(2, 5, 100), A(3, 10, 99)]
    asks = [A(4, 8, 99), A(5, 7, 100), A(6, 10, 102)]
    # price 99: D=25 S=8 -> 8 | 100: D=15 S=15 -> 15 | 101: D=10 S=15 -> 10 | 102: D=0
    result = uncross(bids, asks, 100, tick=1)
    assert (result.price, result.volume, result.imbalance) == (100, 15, 0)
    assert result.fills == (
        AuctionFill(1, 4, 100, 8),
        AuctionFill(1, 5, 100, 2),
        AuctionFill(2, 5, 100, 5),
    )
    assert sum(f.quantity for f in result.fills) == result.volume
    assert all(f.price == result.price for f in result.fills)


def test_minimum_imbalance_beats_closeness_to_reference() -> None:
    bids = [A(1, 10, 102), A(2, 5, 100)]
    asks = [A(3, 8, 100), A(4, 4, 103)]
    # volume 8 at 100 (D=15, S=8, imb +7), 101 and 102 (D=10, S=8, imb +2); 103: D=0
    result = uncross(bids, asks, 100, tick=1)
    assert (result.price, result.volume, result.imbalance) == (101, 8, 2)  # not the reference


def test_reference_breaks_a_tie_and_tick_exposes_gap_prices() -> None:
    bids = [A(1, 10, 102), A(2, 5, 100)]
    asks = [A(3, 8, 100), A(4, 4, 103)]
    # without tick only 100, 102, 103 and the reference are examined: 102 has the least imbalance
    assert uncross(bids, asks, 100).price == 102
    # a plateau of equal volume and imbalance: the price closest to the reference wins
    plateau_bids, plateau_asks = [A(1, 10, 102)], [A(2, 10, 100)]
    assert uncross(plateau_bids, plateau_asks, 101).price == 101  # reference inside the gap
    assert uncross(plateau_bids, plateau_asks, 99).price == 100
    assert uncross(plateau_bids, plateau_asks, 110).price == 102


def test_equal_volume_and_imbalance_prefer_the_price_nearer_the_reference() -> None:
    bids = [A(1, 10, 101), A(2, 3, 100)]
    asks = [A(3, 10, 99), A(4, 3, 101)]
    # 99: D=13 S=10 -> 10 (+3) | 100: D=13 S=10 -> 10 (+3) | 101: D=10 S=13 -> 10 (-3)
    for ref, expected in ((100, 100), (99, 99), (101, 101)):
        assert uncross(bids, asks, ref, tick=1).price == expected


def test_market_orders_only() -> None:
    result = uncross([A(1, 10)], [A(2, 6)], 100)
    assert (result.price, result.volume, result.imbalance) == (100, 6, 4)
    assert result.fills == (AuctionFill(1, 2, 100, 6),)
    # HOSE variant: one tick above the reference when buying exceeds selling, clamped to band
    assert uncross([A(1, 10)], [A(2, 6)], 100, tick=1, market_only_shift=True).price == 101
    assert uncross([A(1, 6)], [A(2, 10)], 100, tick=1, market_only_shift=True).price == 99
    assert uncross([A(1, 6)], [A(2, 6)], 100, tick=1, market_only_shift=True).price == 100
    banded = uncross([A(1, 10)], [A(2, 6)], 100, tick=1, ceiling=100, market_only_shift=True)
    assert banded.price == 100


def test_market_order_against_limits_prices_at_the_limit_side() -> None:
    result = uncross([A(1, 10)], [A(2, 4, 99), A(3, 4, 101)], 100)
    # D=10 always; S(99)=4, S(101)=8: the larger volume wins even above the reference
    assert (result.price, result.volume) == (101, 8)
    assert result.fills == (AuctionFill(1, 2, 101, 4), AuctionFill(1, 3, 101, 4))


def test_no_cross_and_one_sided_books() -> None:
    assert uncross([A(1, 5, 99)], [A(2, 5, 100)], 100) == AuctionResult(None, 0, (), 0, 100)
    assert uncross([A(1, 5)], [], 100).price is None
    assert uncross([], [A(1, 5)], 100).fills == ()
    assert indicative([A(1, 5, 99)], [A(2, 5, 100)], 100).price is None
    assert indicative([A(1, 5, 100)], [A(2, 4, 100)], 100) == (100, 4, 1)


def test_time_priority_and_partial_fills() -> None:
    bids = [A(1, 5, 100), A(2, 5, 100)]
    result = uncross(bids, [A(3, 5, 100)], 100)
    assert result.fills == (AuctionFill(1, 3, 100, 5),)  # earlier order first, later gets nothing
    partial = uncross([A(1, 3, 100), A(2, 5, 100)], [A(3, 6, 100)], 100)
    assert partial.fills == (AuctionFill(1, 3, 100, 3), AuctionFill(2, 3, 100, 3))
    # better price outranks earlier arrival; market orders outrank every limit order
    # (the ATO buy removes the upper bound on demand: D(102)=5=S, zero surplus, so 102 clears)
    ranked = uncross([A(1, 5, 100), A(2, 5, 101), A(3, 5)], [A(4, 5, 100)], 100, tick=1)
    assert ranked.fills == (AuctionFill(3, 4, 102, 5),)
    ranked = uncross([A(1, 5, 100), A(2, 5, 101)], [A(4, 5, 100)], 100)
    assert ranked.fills == (AuctionFill(2, 4, 101, 5),)


def test_band_restricts_the_clearing_price() -> None:
    bids, asks = [A(1, 10, 105)], [A(2, 10, 95)]
    assert uncross(bids, asks, 110, floor=98, ceiling=102).price == 102
    assert uncross(bids, asks, 90, floor=98, ceiling=102).price == 98
    assert uncross(bids, asks, 100, floor=98, ceiling=102).price == 100


def test_decimal_quantities_stay_exact() -> None:
    result = uncross(
        [A(1, D("0.3"), D("10.10"))],
        [A(2, D("0.1"), D("10.00")), A(3, D("0.2"), D("10.05"))],
        D("10"),
    )
    assert result.volume == D("0.3") and sum(f.quantity for f in result.fills) == D("0.3")


@pytest.mark.parametrize(
    ("bids", "asks", "ref", "kwargs", "message"),
    [
        ([A(1, 0, 100)], [A(2, 1, 100)], 100, {}, "quantity"),
        ([A(1, 1, 100)], [A(2, 1, 0)], 100, {}, "price"),
        ([A(1, 1, 100)], [A(2, 1, 100)], 0, {}, "reference"),
        ([A(1, 1, 100)], [A(2, 1, 100)], 100, {"floor": 5, "ceiling": 4}, "floor"),
        ([A(1, 1, 100)], [A(2, 1, 100)], 100, {"tick": 0}, "tick"),
        ([A(1, 1)], [A(2, 1)], 100, {"market_only_shift": True}, "tick"),
    ],
)
def test_invalid_input_is_rejected(bids, asks, ref, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        uncross(bids, asks, ref, **kwargs)


def _brute_force(bids, asks, ref):
    """Independent reference: scan every integer price with the documented selection key."""
    prices = [o.price for o in (*bids, *asks) if o.price is not None]
    lo, hi = min([*prices, ref]) - 1, max([*prices, ref]) + 1
    demand = lambda p: sum(o.quantity for o in bids if o.price is None or o.price >= p)  # noqa: E731
    supply = lambda p: sum(o.quantity for o in asks if o.price is None or o.price <= p)  # noqa: E731
    pressure = demand(ref) - supply(ref)
    best = None
    for p in range(max(lo, 1), hi + 1):
        d, s = demand(p), supply(p)
        volume = min(d, s)
        if volume <= 0:
            continue
        key = (-volume, abs(d - s), abs(p - ref), (-p if pressure > 0 else p))
        if best is None or key < best[0]:
            best = (key, p, volume, d - s)
    return None if best is None else best[1:]


def test_matches_exhaustive_search_on_random_books() -> None:
    rng = random.Random(11)
    for case in range(400):
        bids = [
            A(i, rng.randint(1, 9), rng.randint(95, 105) if rng.random() < 0.85 else None)
            for i in range(rng.randint(1, 8))
        ]
        asks = [
            A(100 + i, rng.randint(1, 9), rng.randint(95, 105) if rng.random() < 0.85 else None)
            for i in range(rng.randint(1, 8))
        ]
        ref = rng.randint(94, 106)
        expected = _brute_force(bids, asks, ref)
        got = uncross(bids, asks, ref, tick=1)
        if expected is None:
            assert got.price is None, case
            continue
        assert (got.price, got.volume, got.imbalance) == expected, case
        bought: dict[int, int] = {}
        sold: dict[int, int] = {}
        for fill in got.fills:
            bought[fill.bid_id] = bought.get(fill.bid_id, 0) + fill.quantity
            sold[fill.ask_id] = sold.get(fill.ask_id, 0) + fill.quantity
        assert sum(bought.values()) == sum(sold.values()) == got.volume
        by_id = {o.id: o for o in (*bids, *asks)}
        for order_id, qty in (*bought.items(), *sold.items()):
            order = by_id[order_id]
            assert qty <= order.quantity
            if order.price is not None:  # nobody trades through their own limit
                assert order.price >= got.price if order_id < 100 else order.price <= got.price


def test_uncross_is_deterministic_and_fast() -> None:
    rng = random.Random(5)
    n = 5000
    bids = [A(i, rng.randint(1, 20), rng.randint(9500, 10100)) for i in range(n)]
    asks = [A(n + i, rng.randint(1, 20), rng.randint(9900, 10500)) for i in range(n)]
    started = time.perf_counter()
    first = uncross(bids, asks, 10000, tick=1)
    elapsed = time.perf_counter() - started
    assert first == uncross(bids, asks, 10000, tick=1)
    assert first.volume > 0 and elapsed < 1.0 * _TIME_SCALE  # 10k orders; ~5 ms on a laptop


# ---- the order book in auction phases -------------------------------------------------


def limit(order_id: int, side: Side, price: str, qty: int, tif=TimeInForce.GTC) -> Order:
    return Order(order_id, "SIM", side, D(qty), OrderType.LIMIT, D(price), tif)


def market(order_id: int, side: Side, qty: int) -> Order:
    return Order(order_id, "SIM", side, D(qty), OrderType.MARKET, None, TimeInForce.DAY)


def auction_book() -> OrderBook:
    book = OrderBook(INST)
    book.set_phase(Phase.OPENING_AUCTION)
    return book


def hand_book() -> OrderBook:
    book = auction_book()
    for order in (
        limit(1, Side.BUY, "10.10", 10),
        limit(2, Side.BUY, "10.00", 5),
        limit(3, Side.SELL, "9.90", 8),
        limit(4, Side.SELL, "10.00", 7),
        limit(5, Side.SELL, "10.30", 4),
        market(6, Side.BUY, 4),  # ATO buy
        market(7, Side.SELL, 6),  # ATO sell
    ):
        result = book.submit(order)
        assert result.trades == () and len(result.updates) == 1
        assert result.updates[0].status is OrderStatus.ACCEPTED
    return book


def test_orders_accumulate_without_matching() -> None:
    book = hand_book()
    snapshot = book.snapshot(0)
    assert book.is_crossed() and len(book) == 7
    assert snapshot.phase is Phase.OPENING_AUCTION and snapshot.best_bid > snapshot.best_ask
    # D(10.00)=10+5+4=19, S(10.00)=8+7+6=21 -> 19, imbalance -2; 9.90 and 10.10 only reach 14
    assert tuple(book.indicative_ticks(1000)) == (1000, 19, -2)
    assert len(book) == 7 and book.is_crossed()  # a projection changes nothing


def test_hand_worked_auction_updates_and_leftovers() -> None:
    book = hand_book()
    outcome = book.uncross(1, D("10.00"))
    assert (outcome.price, outcome.volume, outcome.imbalance) == (D("10.00"), D(19), D(-2))
    assert sum(t.quantity for t in outcome.trades) == 19
    assert {t.price for t in outcome.trades} == {D("10.00")}
    assert all(t.aggressor is Side.SELL for t in outcome.trades)  # supply exceeds demand
    # sells in priority: ATO 7 (6), ask 3 @9.90 (8), then ask 4 @10.00 gets the last 5 of 7
    updates = {u.order_id: (u.status, u.filled_quantity) for u in outcome.updates}
    assert updates == {
        1: (OrderStatus.FILLED, D(10)),
        2: (OrderStatus.FILLED, D(5)),
        3: (OrderStatus.FILLED, D(8)),
        4: (OrderStatus.PARTIALLY_FILLED, D(5)),
        6: (OrderStatus.FILLED, D(4)),
        7: (OrderStatus.FILLED, D(6)),
    }
    assert book.order(4).remaining == D(2) and book.order(5).remaining == D(4)
    assert book.best_bid() is None and book.best_ask() == D("10.00")
    assert len(book) == 2  # only the unexecuted asks rest; every ATO order left the book
    assert not book.is_crossed()


def test_ato_remainder_is_cancelled_and_limit_remainder_rests() -> None:
    book = auction_book()
    book.submit(limit(1, Side.BUY, "10.00", 10))
    book.submit(market(2, Side.BUY, 30))
    book.submit(limit(3, Side.SELL, "10.00", 15))
    # D(10.00)=40 S=15: imbalance +25; D(10.01)=30 (ATO only) S=15: imbalance +15 wins
    outcome = book.uncross(1, D("10.00"))
    assert (outcome.price, outcome.volume, outcome.imbalance) == (D("10.01"), D(15), D(15))
    updates = {u.order_id: u for u in outcome.updates}
    assert updates[2].status is OrderStatus.CANCELLED and updates[2].filled_quantity == D(15)
    assert updates[2].reason == CANCEL_AUCTION_REMAINDER
    assert updates[3].status is OrderStatus.FILLED
    assert 1 not in updates  # not executable at 10.01: still resting
    assert book.order(1).remaining == D(10) and book.order(2) is None and len(book) == 1
    # a market order that finds nothing is cancelled with a reason
    book = auction_book()
    book.submit(market(9, Side.BUY, 5))
    outcome = book.uncross(1, D("10.00"))
    assert outcome.price is None and outcome.volume == 0
    assert outcome.updates[0].status is OrderStatus.CANCELLED
    assert outcome.updates[0].reason == CANCEL_AUCTION_REMAINDER and len(book) == 0


def test_auction_then_continuous_transition() -> None:
    book = auction_book()
    book.submit(limit(1, Side.BUY, "10.00", 10))
    book.submit(limit(2, Side.SELL, "10.00", 4))
    book.submit(limit(3, Side.SELL, "10.05", 5))
    with pytest.raises(ValueError, match="uncross"):
        book.set_phase(Phase.CONTINUOUS)
    outcome = book.uncross(1, D("10.00"))
    assert (outcome.price, outcome.volume) == (D("10.00"), D(4))
    book.set_phase(Phase.CONTINUOUS)
    assert book.snapshot(2).phase is Phase.CONTINUOUS
    # continuous matching is back: a marketable order trades at the maker's price, no cross
    result = book.submit(limit(4, Side.BUY, "10.05", 3))
    assert [(t.price, t.quantity) for t in result.trades] == [(D("10.05"), D(3))]
    assert not book.is_crossed()
    with pytest.raises(ValueError, match="requires an auction phase"):
        book.uncross(3, D("10.00"))
    # a pending ATO order blocks leaving the auction until the uncross has run
    other = auction_book()
    other.submit(market(1, Side.BUY, 1))
    with pytest.raises(ValueError, match="uncross"):
        other.set_phase(Phase.CLOSED)
    other.uncross(1, D("10.00"))
    other.set_phase(Phase.CLOSED)
    assert other.submit(limit(2, Side.BUY, "10.00", 1)).updates[0].reason == REJECT_CLOSED


def test_pre_open_and_closing_auction_accumulate_too() -> None:
    assert {Phase.PRE_OPEN, Phase.OPENING_AUCTION, Phase.CLOSING_AUCTION} == ACCUMULATING_PHASES
    book = OrderBook(INST)
    book.set_phase(Phase.PRE_OPEN)
    book.submit(limit(1, Side.BUY, "10.00", 1))
    book.submit(limit(2, Side.SELL, "10.00", 1))
    assert book.is_crossed() and len(book) == 2
    book.set_phase(Phase.OPENING_AUCTION)  # accumulating -> accumulating keeps the orders
    assert book.uncross(1, D("10.00")).volume == 1
    book.set_phase(Phase.CLOSING_AUCTION)
    book.submit(market(3, Side.BUY, 2))
    book.submit(market(4, Side.SELL, 2))
    outcome = book.uncross(2, D("10.00"))  # market-only: executes at the reference
    assert (outcome.price, outcome.volume) == (D("10.00"), D(2))


def test_auction_order_entry_rules() -> None:
    book = auction_book()
    assert book.submit(limit(1, Side.BUY, "10.00", 1, TimeInForce.IOC)).updates[0].reason == (
        REJECT_AUCTION_TIF
    )
    assert book.submit(limit(2, Side.BUY, "10.00", 1), post_only=True).updates[0].reason == (
        REJECT_AUCTION_POST_ONLY
    )
    book.submit(market(3, Side.BUY, 2))
    assert book.modify(3, D(1), 0).updates[0].reason == REJECT_MARKET_MODIFY
    assert book.submit(market(3, Side.SELL, 1)).updates[0].status is OrderStatus.REJECTED  # dup id
    assert book.cancel(3, 0).updates[0].status is OrderStatus.CANCELLED
    assert len(book) == 0 and book.cancel(3, 0).updates[0].status is OrderStatus.REJECTED
    book.set_phase(Phase.BREAK)
    assert book.submit(limit(4, Side.BUY, "10.00", 1)).updates[0].reason == REJECT_CLOSED


def test_price_band_hook_rejects_out_of_band_orders_in_every_phase() -> None:
    book = OrderBook(INST)
    book.set_price_band(D("9.30"), D("10.70"))
    for phase in (Phase.CONTINUOUS, Phase.OPENING_AUCTION):
        book.set_phase(phase)
        low = book.submit(limit(1, Side.BUY, "9.29", 1))
        high = book.submit(limit(2, Side.SELL, "10.71", 1))
        assert low.updates[0].reason == high.updates[0].reason == REJECT_BAND
        assert book.submit(limit(3, Side.BUY, "9.30", 1)).updates[0].status is OrderStatus.ACCEPTED
        assert book.submit(limit(4, Side.SELL, "10.70", 1)).updates[0].status is (
            OrderStatus.ACCEPTED
        )
        book.cancel(3, 0)
        book.cancel(4, 0)
    # market orders carry no price and are not band-checked; lifting the band restores entry
    book.set_phase(Phase.CONTINUOUS)
    assert book.submit(limit(5, Side.BUY, "9.31", 1)).updates[0].status is OrderStatus.ACCEPTED
    book.set_price_band(None, None)
    assert book.submit(limit(6, Side.SELL, "50.00", 1)).updates[0].status is OrderStatus.ACCEPTED
    with pytest.raises(ValueError, match="floor"):
        book.set_price_band(D("2"), D("1"))
    with pytest.raises(ValueError, match="tick"):
        book.set_price_band(D("1.001"), None)


def test_auction_clearing_respects_the_band() -> None:
    book = OrderBook(INST)
    book.set_price_band(D("9.50"), D("10.50"))
    book.set_phase(Phase.CLOSING_AUCTION)
    book.submit(limit(1, Side.BUY, "10.50", 10))
    book.submit(limit(2, Side.SELL, "9.50", 10))
    assert book.uncross(1, D("11.00")).price == D("10.50")  # reference clamped to the ceiling


def test_default_book_is_unchanged() -> None:
    book = OrderBook(INST)
    assert book.phase is Phase.CONTINUOUS
    book.submit(limit(1, Side.SELL, "10.00", 5))
    result = book.submit(limit(2, Side.BUY, "10.00", 5))
    assert len(result.trades) == 1
    snapshot = book.snapshot(0)
    assert snapshot.phase is Phase.CONTINUOUS and "phase" not in repr(snapshot)


def test_book_uncross_is_deterministic_and_leaves_an_uncrossed_book() -> None:
    def run() -> tuple:
        rng = random.Random(21)
        book = auction_book()
        market_ids = set()
        for order_id in range(1, 600):
            buy = rng.random() < 0.5
            if rng.random() < 0.1:
                market_ids.add(order_id)
                book.submit_ticks(order_id, buy, None, rng.randint(1, 9), TimeInForce.DAY)
            else:
                book.submit_ticks(order_id, buy, rng.randint(990, 1010), rng.randint(1, 9))
        assert book.is_crossed()

        def resting() -> int:
            snap = book.snapshot(0, 50)
            return sum(level.quantity for level in (*snap.bids, *snap.asks))

        before = resting()
        result = book.uncross_ticks(1000)
        assert result.volume > 0 and not book.is_crossed()
        assert all(book.order(order_id) is None for order_id in market_ids)
        via_market = sum(
            f.quantity
            for f in result.fills
            for side_id in (f.bid_id, f.ask_id)
            if side_id in market_ids
        )
        # every executed lot leaves the price levels once per side, except ATO/ATC lots
        assert before - resting() == 2 * result.volume - via_market
        return result, book.snapshot(0, 50)

    assert run() == run()


def test_book_uncross_speed_for_ten_thousand_orders() -> None:
    rng = random.Random(3)
    book = auction_book()
    for order_id in range(1, 10_001):
        buy = order_id % 2 == 0
        centre = 10_050 if buy else 9_950
        book.submit_ticks(order_id, buy, centre + rng.randint(-60, 60), rng.randint(1, 20))
    started = time.perf_counter()
    result = book.uncross_ticks(10_000)
    assert time.perf_counter() - started < 2.0 * _TIME_SCALE
    assert result.volume > 0 and not book.is_crossed()


# ---- session-aware simulation ---------------------------------------------------------

SCHEDULE = [
    (Phase.OPENING_AUCTION, 30),
    (Phase.CONTINUOUS, 60),
    (Phase.BREAK, 10),
    (Phase.CONTINUOUS, 30),
    (Phase.CLOSING_AUCTION, 30),
]
BAND = (D("95.00"), D("105.00"))


def run_session(seed: int = 4, **kwargs):
    kwargs.setdefault("schedule", SCHEDULE)
    return simulate_market(
        INST, FlowParams(), seed=seed, snapshot_interval_ms=1000, depth=5, **kwargs
    )


def test_session_runs_through_the_schedule_and_snapshots_carry_the_phase() -> None:
    sim = run_session(band=BAND)
    phases = [s.phase for s in sim.snapshots]
    assert len(phases) == 160  # duration comes from the schedule
    # frame k is sampled at second k; a boundary snapshot already shows the new phase
    assert phases[28] is Phase.OPENING_AUCTION and phases[29] is Phase.CONTINUOUS
    assert phases[88] is Phase.CONTINUOUS and phases[89] is Phase.BREAK
    assert phases[98] is Phase.BREAK and phases[99] is Phase.CONTINUOUS
    assert phases[128] is Phase.CONTINUOUS and phases[129] is Phase.CLOSING_AUCTION
    assert sim.event_counts["uncross"] == 2
    assert sim.event_counts["auction_limit"] > 0 and sim.event_counts["auction_market"] > 0


def test_auction_trades_print_once_at_one_price_per_auction() -> None:
    sim = run_session(band=BAND)
    start = sim.snapshots[0].ts_ns - 1_000_000_000
    opening = [t for t in sim.trades if t.ts_ns == start + 30_000_000_000]
    closing = [t for t in sim.trades if t.ts_ns == start + 160_000_000_000]
    assert opening and closing
    for batch in (opening, closing):
        assert len({t.price for t in batch}) == 1
        assert BAND[0] <= batch[0].price <= BAND[1]
    # nothing trades while the opening auction accumulates, nor in the break
    in_auction = [t for t in sim.trades if start < t.ts_ns < start + 30_000_000_000]
    in_break = [
        t for t in sim.trades if start + 90_000_000_000 < t.ts_ns <= start + 100_000_000_000
    ]
    assert in_auction == [] and in_break == []
    # the opening reference is the initial price; the auction price stays within the band
    assert abs(opening[0].price - FlowParams().initial_price) < D("5")


def test_accumulating_snapshots_may_be_crossed_but_continuous_ones_never_are() -> None:
    sim = run_session(band=BAND)
    crossed_in_auction = 0
    for snapshot in sim.snapshots:
        bid, ask = snapshot.best_bid, snapshot.best_ask
        if bid is not None and ask is not None and bid >= ask:
            assert snapshot.phase in ACCUMULATING_PHASES
            crossed_in_auction += 1
        for level in (*snapshot.bids, *snapshot.asks):
            assert BAND[0] <= level.price <= BAND[1]
    assert crossed_in_auction > 0


def test_session_is_deterministic_and_seed_sensitive() -> None:
    first, second = run_session(), run_session()
    assert repr(first.snapshots) == repr(second.snapshots)
    assert first.trades == second.trades and first.event_counts == second.event_counts
    assert first.trades != run_session(seed=5).trades
    streamed = list(
        iter_market(
            INST, FlowParams(), seed=4, snapshot_interval_ms=1000, depth=5, schedule=SCHEDULE
        )
    )
    assert tuple(s for s, _, _ in streamed) == first.snapshots


def test_agent_quotes_only_in_continuous_phases_and_trades_consistently() -> None:
    maker = AvellanedaStoikovMaker(
        gamma=0.1, k=100.0, sigma=0.015, horizon_s=160.0, order_size=5.0, max_inventory=20.0
    )
    sim = run_session(band=BAND, agent=maker)
    report = sim.agent_report
    assert report is not None
    phase_at = {s.ts_ns: s.phase for s in sim.snapshots}
    opening = [
        (bid, ask)
        for ts, bid, ask in zip(report.ts_ns, report.bid, report.ask, strict=True)
        if phase_at[ts] is Phase.OPENING_AUCTION
    ]
    assert opening and all(pair == (None, None) for pair in opening)  # no quoting in the auction
    assert any(bid is not None for bid in report.bid)  # but it quotes once trading is continuous
    signed = sum(f.quantity if f.side is Side.BUY else -f.quantity for f in report.fills)
    assert signed == report.inventory[-1]


def test_schedule_validation() -> None:
    def build(**kwargs):
        return simulate_market(INST, FlowParams(), seed=1, **kwargs)

    with pytest.raises(ValueError, match="non-empty"):
        build(schedule=[])
    with pytest.raises(ValueError, match="Phase"):
        build(schedule=[("continuous", 10)])
    with pytest.raises(ValueError, match="positive"):
        build(schedule=[(Phase.CONTINUOUS, 0)])
    with pytest.raises(ValueError, match="PRE_OPEN"):
        build(schedule=[(Phase.PRE_OPEN, 5), (Phase.CONTINUOUS, 5)])
    with pytest.raises(ValueError, match="schedule total"):
        build(schedule=[(Phase.CONTINUOUS, 10)], duration_s=11)
    with pytest.raises(ValueError, match="duration_s"):
        build()
    with pytest.raises(ValueError, match="requires a schedule"):
        build(duration_s=5, auction=AuctionParams())
    with pytest.raises(ValueError, match="inside band"):
        build(duration_s=5, band=(D("101"), D("105")))
    with pytest.raises(ValueError, match="band"):
        build(duration_s=5, band=(D("105"), D("95")))
    with pytest.raises(ValueError, match="market_share"):
        AuctionParams(market_share=1.0)


def test_band_alone_keeps_the_continuous_simulation_inside_it() -> None:
    sim = simulate_market(
        INST, FlowParams(), duration_s=20, seed=2, snapshot_interval_ms=500, band=BAND
    )
    assert all(s.phase is Phase.CONTINUOUS for s in sim.snapshots)
    assert "uncross" not in sim.event_counts
    for snapshot in sim.snapshots:
        for level in (*snapshot.bids, *snapshot.asks):
            assert BAND[0] <= level.price <= BAND[1]


def test_no_schedule_matches_the_legacy_stream_exactly() -> None:
    plain = simulate_market(INST, FlowParams(), duration_s=15, seed=9, snapshot_interval_ms=250)
    single = simulate_market(
        INST, FlowParams(), seed=9, snapshot_interval_ms=250, schedule=[(Phase.CONTINUOUS, 15)]
    )
    # a one-phase continuous schedule is the same random stream as no schedule at all
    assert plain.event_counts.items() <= single.event_counts.items()
    assert repr(plain.snapshots) == repr(single.snapshots)
    assert plain.trades == single.trades
