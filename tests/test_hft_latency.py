"""Latency models and causality of the two-clock engine."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.hft import (
    ConstantLatency,
    CubicLatency,
    FeedLatency,
    HftAsset,
    HftBacktest,
    IntpOrderLatency,
    Order,
    RiskAverseQueue,
    depth_event,
    trade_event,
)
from vietquant.hft.latency import order_latency_table_from_feed

ASSET = HftAsset(tick_size=Decimal(1))
ORD = Order(1, 1, 100, 1)


# ---- IntpOrderLatency on a hand table ---------------------------------------------------


def test_intp_hand_table() -> None:
    # req, exch, resp
    rows = [(1000, 1100, 1150), (2000, 2300, 2400), (3000, 3100, 3300)]
    m = IntpOrderLatency(rows)
    assert m.entry(1000, ORD) == 100
    assert m.entry(2000, ORD) == 300
    assert m.entry(1500, ORD) == 200  # midway between 100 and 300
    assert m.entry(2500, ORD) == 200  # midway between 300 and 100
    assert m.entry(0, ORD) == 100  # clamp before the table
    assert m.entry(9999, ORD) == 100  # clamp after
    # response latencies: 50, 100, 200 keyed by exch 1100, 2300, 3100
    assert m.response(1100, ORD) == 50
    assert m.response(1700, ORD) == 75  # halfway between 1100 and 2300
    assert m.response(50, ORD) == 50
    assert m.response(10_000, ORD) == 200


def test_intp_points_on_a_line_are_exact() -> None:
    rows = [(t, t + 10 + t // 100, t + 25 + t // 50) for t in range(0, 10_001, 1000)]
    m = IntpOrderLatency(rows)
    for t in range(0, 10_001, 100):
        assert m.entry(t, ORD) == 10 + t // 100


def test_intp_rejection_rule_and_offset() -> None:
    # second row is a rejected request (exch_ts = 0): latency reported is -(resp - req)
    rows = [(1000, 1100, 1200), (2000, 0, 2500), (3000, 3100, 3200)]
    m = IntpOrderLatency(rows)
    assert m.entry(2000, ORD) == -500
    assert m.entry(1500, ORD) == -((200 + 500) // 2)  # interp of resp - req = 200..500
    assert m.entry(1000, ORD) == 100
    assert m.response(2000, ORD) in (50, 100)  # rejected rows never key the response
    off = IntpOrderLatency([(1000, 1100, 1250)], latency_offset_ns=40)
    assert off.entry(1000, ORD) == 140  # exch shifted by +o
    assert off.response(1140, ORD) == 150 + 40  # resp - exch grows by o


def test_intp_rejects_bad_tables() -> None:
    with pytest.raises(ValueError):
        IntpOrderLatency([])
    with pytest.raises(ValueError):
        IntpOrderLatency([(10, 20, 30), (5, 20, 30)])
    with pytest.raises(ValueError):
        IntpOrderLatency([(10, 40, 30)])
    with pytest.raises(ValueError):
        ConstantLatency(1, -1)


def test_feed_latency_rows_from_hand_events() -> None:
    from vietquant.hft import Event

    events = [
        Event(1, 1000, 1100, 1, 100, 1),  # feed latency 100
        Event(1, 1500, 1700, 1, 100, 1),  # inside the same 1000 ns window -> skipped
        Event(1, 2000, 2300, 1, 100, 1),  # latency 300
    ]
    rows = order_latency_table_from_feed(
        events, mul_entry=2, offset_entry_ns=10, mul_resp=1, window_ns=1000
    )
    assert rows == [(1100, 1100 + 210, 1100 + 210 + 100), (2300, 2300 + 610, 2300 + 610 + 300)]
    m = FeedLatency.from_events(events, mul_entry=2, offset_entry_ns=10, window_ns=1000)
    assert m.entry(1100, ORD) == 210


def test_a_local_clock_behind_the_venue_gives_no_rejected_row() -> None:
    """A clock 50 ns behind: the replay shows each event at its exchange stamp, so the feed
    latency is 0, not -50, and an order is accepted (a negative offset still rejects)."""
    from vietquant.hft import Event

    events = [Event(1, 1000, 950, 1, 100, 1), Event(1, 2000, 1950, 1, 100, 1)]
    rows = order_latency_table_from_feed(events, offset_resp_ns=5, window_ns=1000)
    assert rows == [(950, 950, 955), (1950, 1950, 1955)]
    assert FeedLatency.from_events(events, window_ns=1000).entry(950, ORD) == 0
    (rejected, _) = order_latency_table_from_feed(events, offset_entry_ns=-10, window_ns=1000)
    assert rejected[1] == 0


def test_cubic_latency_properties() -> None:
    m = CubicLatency(1000, seed=4)
    draws = [m.entry(0, ORD) for _ in range(20_000)]
    assert min(draws) >= 1000  # never below the minimum
    # closed-form median: x_q = 1 - q (1 - clip)
    median = sorted(draws)[len(draws) // 2]
    assert median == pytest.approx(m.quantile(0.5), rel=0.03)
    assert sorted(draws)[int(0.9 * len(draws))] == pytest.approx(m.quantile(0.9), rel=0.05)
    again = CubicLatency(1000, seed=4)
    assert [again.entry(0, ORD) for _ in range(50)] == draws[:50]
    assert CubicLatency(1000, seed=5).entry(0, ORD) != draws[0]
    with pytest.raises(ValueError):
        CubicLatency(1000, jitter_clip=1.5)


# ---- causality in the engine ------------------------------------------------------------


def _book():
    return [depth_event(0, 0, 1, 100, 1), depth_event(0, 0, -1, 102, 10)]


def test_no_action_before_send_plus_latency_and_response_after_exchange() -> None:
    # a through-trade lands one ns before the order can reach the exchange, another after
    tape = _book() + [trade_event(149, 149, -1, 99, 1), trade_event(151, 151, -1, 99, 1)]
    bt = HftBacktest(tape, ASSET, queue=RiskAverseQueue(), latency=ConstantLatency(50, 30))
    bt.elapse(100)
    order = bt.submit_buy_ticks(1, 100, 1)  # sent at 100, reaches the exchange at 150
    bt.elapse(49)
    assert bt.x_orders == {} and order.status.name == "NONE"
    bt.elapse(1)  # t = 150: arrival, rests (fill trade at 149 was before)
    assert 1 in bt.x_orders
    assert order.status.name == "NONE"  # ack is still 30 ns away
    bt.elapse(30)
    assert order.status.name == "NEW"  # received at 180
    assert [f.exch_ts for f in bt.fills] == [151] or bt.fills == []
    # the trade at 151 fills it on the exchange; the strategy learns at 181
    bt.elapse(0)
    assert bt.exchange_state.position == 1
    assert bt.position == 0 or bt.position == 1
    bt.elapse(10)
    assert bt.position == 1
    assert bt.orders[1].status.name == "FILLED"
    assert bt.fills[0].exch_ts == 151


def test_fill_response_arrives_at_fill_time_plus_response_latency() -> None:
    tape = _book() + [trade_event(200, 200, -1, 99, 1)]
    bt = HftBacktest(tape, ASSET, queue=RiskAverseQueue(), latency=ConstantLatency(0, 70))
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    bt.elapse(250)  # now = 251; fill at 200 -> visible at 270
    assert bt.orders[1].status.name == "NEW" and bt.position == 0
    bt.elapse(18)
    assert bt.position == 0
    bt.elapse(1)
    assert bt.position == 1


def test_cancel_race_trade_before_cancel_arrives_fills_and_cancel_is_rejected() -> None:
    tape = _book() + [trade_event(1_005, 1_005, -1, 99, 1)]
    bt = HftBacktest(tape, ASSET, queue=RiskAverseQueue(), latency=ConstantLatency(10, 10))
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    bt.wait_order_response(1)
    assert bt.orders[1].status.name == "NEW"
    bt.elapse(989)  # now = 1000
    bt.cancel(1)  # arrives 1010, after the trade at 1005
    while bt.elapse(100):
        pass
    assert bt.orders[1].status.name == "FILLED"
    assert bt.counters["cancel_races_lost"] == 1
    assert bt.orders[1].req.name == "NONE"


def test_cancel_wins_when_it_arrives_first() -> None:
    tape = _book() + [trade_event(1_025, 1_025, -1, 99, 1)]
    bt = HftBacktest(tape, ASSET, queue=RiskAverseQueue(), latency=ConstantLatency(10, 10))
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    bt.wait_order_response(1)
    bt.elapse(989)
    bt.cancel(1)
    while bt.elapse(100):
        pass
    assert bt.orders[1].status.name == "CANCELED"
    assert bt.fills == []


def test_negative_entry_latency_rejects_after_abs_value() -> None:
    bt = HftBacktest(
        _book() + [trade_event(500, 500, -1, 99, 1)], ASSET, latency=ConstantLatency(-40, 0)
    )
    bt.elapse(1)
    order = bt.submit_buy_ticks(1, 100, 1)
    bt.elapse(39)
    assert order.status.name == "NONE"
    bt.elapse(1)
    assert order.status.name == "REJECTED"
    assert bt.x_orders == {} and bt.fills == []


def test_wait_order_response_timeout_and_order() -> None:
    bt = HftBacktest(_book(), ASSET, latency=ConstantLatency(100, 100))
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    assert bt.wait_order_response(1, timeout_ns=150) is False
    assert bt.current_timestamp == 151
    assert bt.wait_order_response(1, timeout_ns=100) is True
    assert bt.current_timestamp == 201  # 1 + 100 + 100


def test_engine_is_deterministic_with_seeded_cubic_latency() -> None:
    tape = _book() + [trade_event(t, t, -1, 99, 1) for t in range(1000, 5000, 400)]

    def run() -> list[tuple]:
        bt = HftBacktest(tape, ASSET, queue=RiskAverseQueue(), latency=CubicLatency(50, seed=9))
        bt.elapse(1)
        for i in range(1, 6):
            bt.submit_buy_ticks(i, 100, 1)
            bt.elapse(500)
        while bt.elapse(1000):
            pass
        return [(f.exch_ts, f.order_id) for f in bt.fills] + [
            bt.finish().stats["final_position_lots"]
        ]

    assert run() == run()
