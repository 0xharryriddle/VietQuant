"""Foreign room records, the exact room ledger, and flow features."""

from __future__ import annotations

import io
import random
from datetime import date
from decimal import Decimal

import pytest

from vietquant.data.fol import (
    ForeignRoomRecord,
    RoomLedger,
    RoomRejected,
    load_foreign_csv,
    room_from_limit,
    to_table,
)
from vietquant.features import vn_flow as flow

D = Decimal
D0 = date(2026, 11, 16)
D2 = date(2026, 11, 18)


# --- ledger by hand (VNDirect KRX list, item 8) -----------------------------------------------


def test_room_drops_on_entry_and_orders_are_rejected_iff_quantity_exceeds_room():
    led = RoomLedger(1_000)
    led.buy_order("a", 400)
    assert led.room == 600 and led.reserved == 400
    assert led.can_buy(600) and not led.can_buy(601)
    with pytest.raises(RoomRejected):
        led.buy_order("b", 601)
    assert led.room == 600 and "b" not in led._orders  # a rejected order changes nothing
    led.buy_order("b", 600)  # exactly the room is accepted
    assert led.room == 0
    with pytest.raises(RoomRejected):
        led.buy_order("c", 1)
    led.check()


def test_amend_cancel_fill_and_sale_settlement():
    led = RoomLedger(1_000)
    led.buy_order("a", 500)
    led.amend_order("a", 300)  # decrease: +200 at once
    assert led.room == 700
    led.amend_order("a", 900)  # increase: -600 at once
    assert led.room == 100
    with pytest.raises(RoomRejected):
        led.amend_order("a", 1_100)  # needs 200 more, room is 100
    assert led.room == 100
    led.fill("a", 250)  # a fill does not move the room
    assert led.room == 100 and led.reserved == 650 and led.consumed == 250
    with pytest.raises(ValueError, match="below the filled"):
        led.amend_order("a", 200)
    assert led.cancel_order("a") == 650  # only the unfilled remainder returns
    assert led.room == 750 and led.reserved == 0
    led.sell(300, settle_on=D2)  # a foreign sale frees room only after settlement
    assert led.room == 750 and led.pending_release == 300
    assert led.settle(date(2026, 11, 17)) == 0 and led.room == 750
    assert led.settle(D2) == 300 and led.room == 1_050 and led.released == 300
    led.check()
    assert [e.kind for e in led.events][:3] == ["buy_order", "amend", "amend"]


def test_negotiated_trades():
    led = RoomLedger(500)
    led.negotiated_buy(200)  # foreign buys from a domestic seller: room consumed at once
    assert led.room == 300
    led.negotiated_buy(999, seller_foreign=True)  # foreign to foreign: unchanged
    assert led.room == 300
    with pytest.raises(RoomRejected):
        led.negotiated_buy(301)
    led.negotiated_sell(100, D2, buyer_foreign=True)  # unchanged
    led.negotiated_sell(100, D2)  # to a domestic buyer: released after settlement
    assert led.room == 300 and led.pending_release == 100
    led.settle(D2)
    assert led.room == 400
    led.check()


def test_end_of_day_lapses_unfilled_orders_and_cap_bounds_releases():
    led = RoomLedger(100, cap=150)
    led.buy_order("a", 60)
    led.fill("a", 20)
    assert led.end_of_day() == 40 and led.room == 80 and led.reserved == 0
    led.sell(71, D2)
    with pytest.raises(ValueError, match="cap"):
        led.settle(D2)
    assert led.room == 80  # the failed release changed nothing
    with pytest.raises(ValueError):
        RoomLedger(200, cap=150)
    with pytest.raises(TypeError):
        led.buy_order("z", 1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        led.buy_order("a", 1) or led.buy_order("a", 1)


def test_random_sequences_keep_the_accounting_identity_against_a_model():
    rng = random.Random(21)
    for seed in range(40):
        rng.seed(seed)
        start = rng.randint(0, 5_000)
        led = RoomLedger(start)
        orders: dict[str, list[int]] = {}  # id -> [quantity, filled] in the test's own model
        pending: list[tuple[int, int]] = []  # (settle_day_index, qty)
        model_room, consumed, released = start, 0, 0
        for _step in range(200):
            action = rng.choice(["buy", "buy", "amend", "fill", "cancel", "sell", "settle", "neg"])
            oid = f"o{rng.randint(0, 6)}"
            q = rng.randint(1, 800)
            if action == "buy" and oid not in orders:
                ok = q <= model_room  # the rejection rule
                try:
                    led.buy_order(oid, q)
                    assert ok
                    orders[oid] = [q, 0]
                    model_room -= q
                except RoomRejected:
                    assert not ok
            elif action == "amend" and oid in orders:
                new = max(q, orders[oid][1] or 1)
                delta = new - orders[oid][0]
                if delta > model_room:
                    with pytest.raises(RoomRejected):
                        led.amend_order(oid, new)
                else:
                    led.amend_order(oid, new)
                    model_room -= delta
                    orders[oid][0] = new
            elif action == "fill" and oid in orders and orders[oid][0] > orders[oid][1]:
                take = rng.randint(1, orders[oid][0] - orders[oid][1])
                led.fill(oid, take)
                orders[oid][1] += take
                consumed += take
            elif action == "cancel" and oid in orders:
                back = orders[oid][0] - orders[oid][1]
                assert led.cancel_order(oid) == back
                model_room += back
                del orders[oid]
            elif action == "sell":
                led.sell(q, date.fromordinal(D0.toordinal() + rng.randint(0, 3)))
                pending.append((D0.toordinal() + 0, q))
            elif action == "settle":
                day = date.fromordinal(D0.toordinal() + rng.randint(0, 3))
                got = led.settle(day)
                assert got >= 0
                released += got
                model_room += got
            elif action == "neg" and q <= model_room:
                led.negotiated_buy(q)
                model_room -= q
                consumed += q
            led.check()
            assert led.room == model_room >= 0
            reserved = sum(o[0] - o[1] for o in orders.values())
            assert led.room == start - reserved - consumed + released  # exact integer identity


# --- records ----------------------------------------------------------------------------------

CSV = """symbol,date,buy_volume,sell_volume,buy_value,sell_value,room,listed_shares,fol_pct
AAA,2026-11-16,1000,400,25000000,10000000,200000,1000000,0.49
BBB,2026-11-16,0,0,0,0,5,,
"""


def test_records_csv_and_derived_fields():
    rows = load_foreign_csv(io.StringIO(CSV))
    a, b = rows
    assert a.net_value == D(15_000_000) and a.net_volume == 600
    assert a.limit_shares == 490_000 and a.foreign_owned == 290_000
    assert a.pressure == pytest.approx(1 - 200_000 / 490_000)
    assert b.limit_shares is None and b.pressure is None
    t = to_table(rows)
    assert t["net_value"] == (15_000_000.0, 0.0) and t["room"] == (200_000, 5)
    assert room_from_limit(1_000_000, "0.49", 290_000) == 200_000
    assert room_from_limit(1_000_000, "0.49", 600_000) == 0
    ledger = RoomLedger.from_record(a)
    assert ledger.room == 200_000 and ledger.cap == 490_000
    with pytest.raises(ValueError, match="exceeds the limit"):
        ForeignRoomRecord("A", D0, 0, 0, D(0), D(0), 600_000, 1_000_000, D("0.49"))
    with pytest.raises(ValueError, match="line 2"):
        load_foreign_csv(io.StringIO(CSV.replace("1000,400", "x,400", 1)))
    with pytest.raises(ValueError, match="header"):
        load_foreign_csv(io.StringIO("a,b\n1,2\n"))


# --- features ---------------------------------------------------------------------------------


def test_foreign_net_and_ratio_by_hand():
    buy, sell, traded = [10, 20, 30, 5], [4, 25, 10, 5], [100, 100, 200, 50]
    assert flow.foreign_net(buy, sell) == [6, -5, 20, 0]
    assert flow.foreign_net(buy, sell, window=2) == [None, 1, 15, 20]
    ratio = flow.foreign_net_ratio(buy, sell, traded, window=2)
    assert (
        ratio[0] is None
        and ratio[1] == pytest.approx(1 / 200)
        and ratio[3] == pytest.approx(20 / 250)
    )
    assert flow.foreign_net_ratio([1], [0], [0]) == [None]


def test_room_pressure_and_change():
    assert flow.room_pressure([100, 50, 0], 100) == [0.0, 0.5, 1.0]
    assert flow.room_pressure([100, 50], [100, 200]) == [0.0, 0.75]
    assert flow.room_pressure([5], 0) == [None]
    with pytest.raises(ValueError, match="outside"):
        flow.room_pressure([101], 100)
    assert flow.room_change([100, 90, 95], 1) == [None, -10, 5]


def test_active_flow_and_tick_rule():
    assert flow.active_buy_ratio([30, 0, 10], [10, 0, 30]) == [0.75, None, 0.25]
    assert flow.active_buy_ratio([30, 10, 10], [10, 10, 30], window=2) == [None, 2 / 3, 1 / 3]
    assert flow.active_net_flow([5, 1], [2, 4]) == [3, -3]
    prices = [100, 101, 101, 100, 100, 100, 102]
    assert flow.tick_rule_sides(prices) == [0, 1, 1, -1, -1, -1, 1]
    assert flow.active_volumes(prices, [1, 2, 3, 4, 5, 6, 7]) == (12.0, 15.0, 1.0)


def test_features_are_causal():
    rng = random.Random(3)
    buy = [rng.random() * 100 for _ in range(40)]
    sell = [rng.random() * 100 for _ in range(40)]
    traded = [b + s + 10 for b, s in zip(buy, sell, strict=False)]
    for fn, args in (
        (flow.foreign_net, (buy, sell, 5)),
        (flow.foreign_net_ratio, (buy, sell, traded, 5)),
        (flow.active_buy_ratio, (buy, sell, 5)),
    ):
        full = fn(*args)
        cut = fn(*[a[:25] if isinstance(a, list) else a for a in args])
        assert full[:25] == cut
    with pytest.raises(ValueError):
        flow.foreign_net([1], [1, 2])
    with pytest.raises(ValueError):
        flow.foreign_net([float("nan")], [1])
    with pytest.raises(ValueError):
        flow.foreign_net([1], [1], window=0)
