"""KRX vs legacy auction priority, amend rules, and the unchanged default path."""

from __future__ import annotations

import random
from decimal import Decimal

import pytest

from vietquant import _native as nat
from vietquant.market.auction import AuctionOrder, amend_keeps_priority, uncross

D = Decimal
A = AuctionOrder
REF, FLOOR, CEIL = D(100), D(93), D(107)


def run(bids, asks, **kw):
    return uncross(bids, asks, REF, tick=D(1), floor=FLOOR, ceiling=CEIL, **kw)


def pairs(res):
    return [(f.bid_id, f.ask_id, f.quantity) for f in res.fills]


def test_krx_ato_does_not_jump_ahead_of_an_earlier_ceiling_limit_buy():
    # arrival order: limit buy at the ceiling (id 1) THEN an ATO buy (id 2); one seller of 100
    bids = [A(1, 100, CEIL), A(2, 100)]
    asks = [A(9, 100, D(95))]
    legacy = run(bids, asks)
    krx = run(bids, asks, priority="krx")
    # same price, volume, imbalance: only the allocation differs
    assert (legacy.price, legacy.volume, legacy.imbalance) == (krx.price, krx.volume, krx.imbalance)
    assert (krx.price, krx.volume) == (D(100), 100)
    assert pairs(legacy) == [(2, 9, 100)]  # legacy: ATO first
    assert pairs(krx) == [(1, 9, 100)]  # KRX: the earlier ceiling LO first


def test_krx_orders_by_arrival_when_the_ato_came_first():
    bids = [A(2, 100), A(1, 100, CEIL)]
    asks = [A(9, 100, D(95))]
    assert pairs(run(bids, asks, priority="krx")) == [(2, 9, 100)]


def test_krx_mirror_on_the_sell_side_uses_the_floor():
    bids = [A(7, 100, D(105))]
    asks = [A(1, 100, FLOOR), A(2, 100)]  # limit sell at the floor first, then ATC sell
    legacy, krx = run(bids, asks), run(bids, asks, priority="krx")
    assert pairs(legacy) == [(7, 2, 100)]
    assert pairs(krx) == [(7, 1, 100)]


def test_krx_partial_allocation_with_several_orders_by_hand():
    # buys in arrival order: LO ceiling 60, ATO 50, LO 106 70 ; supply 100 at 95
    bids = [A(1, 60, CEIL), A(2, 50), A(3, 70, D(106))]
    asks = [A(9, 100, D(95))]
    krx = run(bids, asks, priority="krx")
    # effective prices 107, 107, 106 -> order 1, 2, 3: 60 + 40 from the ATO, none to order 3
    assert pairs(krx) == [(1, 9, 60), (2, 9, 40)]
    legacy = run(bids, asks)
    # legacy: ATO (50) first, then by price: 107 -> 50 + 50 of order 1; order 3 nothing
    assert pairs(legacy) == [(2, 9, 50), (1, 9, 50)]


def test_krx_needs_the_band_edge_for_market_orders():
    bids = [A(1, 100), A(2, 100, D(100))]
    asks = [A(9, 100, D(95))]
    with pytest.raises(ValueError, match="needs ceiling"):
        uncross(bids, asks, REF, priority="krx")
    # no market order on the side: no band needed
    assert uncross([A(2, 100, D(100))], [A(9, 100)], REF, floor=FLOOR, priority="krx")
    with pytest.raises(ValueError, match="priority"):
        uncross(bids, asks, REF, priority="nasdaq")


def test_priority_changes_only_who_trades_never_the_outcome():
    rng = random.Random(11)
    for _ in range(300):
        bids, asks = [], []
        for i in range(rng.randint(1, 6)):
            bids.append(
                A(i, rng.randint(1, 80), None if rng.random() < 0.3 else D(rng.randint(93, 107)))
            )
        for i in range(rng.randint(1, 6)):
            asks.append(
                A(
                    100 + i,
                    rng.randint(1, 80),
                    None if rng.random() < 0.3 else D(rng.randint(93, 107)),
                )
            )
        legacy, krx = run(bids, asks), run(bids, asks, priority="krx")
        assert (legacy.price, legacy.volume, legacy.imbalance) == (
            krx.price,
            krx.volume,
            krx.imbalance,
        )
        for res in (legacy, krx):
            assert sum(f.quantity for f in res.fills) == res.volume
            for side, orders in (("bid", bids), ("ask", asks)):
                limit = {o.id: o.quantity for o in orders}
                used: dict[int, int] = {}
                for f in res.fills:
                    oid = f.bid_id if side == "bid" else f.ask_id
                    used[oid] = used.get(oid, 0) + f.quantity
                assert all(q <= limit[i] for i, q in used.items())
        if all(o.price is not None for o in bids + asks):
            assert pairs(legacy) == pairs(krx)  # no market orders: identical allocation


def test_default_output_is_unchanged_and_matches_the_explicit_legacy_option():
    rng = random.Random(5)
    for _ in range(200):
        bids = [
            A(i, rng.randint(1, 50), None if rng.random() < 0.3 else rng.randint(95, 105))
            for i in range(5)
        ]
        asks = [
            A(10 + i, rng.randint(1, 50), None if rng.random() < 0.3 else rng.randint(95, 105))
            for i in range(5)
        ]
        assert uncross(bids, asks, 100, tick=1) == uncross(
            bids, asks, 100, tick=1, priority="legacy"
        )
        tup_b, tup_a = [tuple(o) for o in bids], [tuple(o) for o in asks]
        default = nat.uncross(tup_b, tup_a, 100, 1)
        assert default == nat.uncross(tup_b, tup_a, 100, 1, priority="legacy")
        py = nat.uncross(tup_b, tup_a, 100, 1, backend="python")
        assert default == py  # native (when built) agrees with the Python implementation


def test_native_dispatch_routes_krx_to_python_and_validates():
    bids, asks = [(1, 100, 107), (2, 100, None)], [(9, 100, 95)]
    out = nat.uncross(bids, asks, 100, 1, 93, 107, priority="krx")
    assert out[2] == [(1, 9, 100, 100)]
    with pytest.raises(ValueError):
        nat.uncross(bids, asks, 100, 1, 93, 107, priority="bad")


def test_amend_priority_rules():
    assert amend_keeps_priority(D(100), 500, D(100), 300) is True  # size down keeps it
    assert amend_keeps_priority(D(100), 500, D(100), 800) is False  # size up re-queues
    assert amend_keeps_priority(D(100), 500, D(101), 500) is False  # price change re-queues
    with pytest.raises(ValueError, match="not both"):
        amend_keeps_priority(D(100), 500, D(101), 300)
    with pytest.raises(ValueError, match="nothing"):
        amend_keeps_priority(D(100), 500, D(100), 500)
    with pytest.raises(ValueError):
        amend_keeps_priority(D(100), 500, D(100), 0)
