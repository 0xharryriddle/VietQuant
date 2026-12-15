"""Simulated venue: queue / latency models, liquidity consumption, T+n exits, stop latency."""

from __future__ import annotations

import random
from decimal import Decimal

import pytest
from test_runtime_sim import A, D, Probe, S, market_rules, quote, trade

from vietquant.core.domain import Side
from vietquant.hft.latency import ConstantLatency, CubicLatency
from vietquant.hft.orders import Order as HftOrder
from vietquant.hft.queue import RiskAverseQueue, make_queue
from vietquant.runtime.events import BookLevel, BookSnapshot, LogEvent
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.strategy import OrderSpec
from vietquant.runtime.venues.sim import SimulatedVenue

DAY = 86_400 * 1_000_000_000


def send(rt, side, qty, kind="market", price=None, tif="day", **spec):
    return rt.submit_order(
        "probe",
        A,
        side,
        D(qty),
        kind,
        None if price is None else D(price),
        tif,
        spec=OrderSpec(**spec) if spec else None,
    )


def build(rules=None, cash="1000000", **venue_kw):
    rules = rules or market_rules()
    venue = SimulatedVenue(lambda _i: rules, **venue_kw)
    rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(cash))
    probe = Probe()
    rt.add_strategy(probe)
    rt.bus.subscribe(LogEvent, probe.logs.append)
    rt.start(0)
    return rt, probe


# ------------------------------------------------------------------ queue models


def _legacy_fills(tape, size_to_fill):
    """The pre-model queue logic (independent oracle): one resting buy at 10, quotes + trades."""
    ahead = None
    out = []
    left = size_to_fill
    for ev in tape:
        if ev[0] == "q":
            _, bid, bid_size = ev
            if ahead is None:
                ahead = bid_size if bid == D(10) else D(0)
            elif bid == D(10):
                ahead = min(ahead, bid_size)
        else:
            _, price, size = ev
            if price < D(10):
                out.append(left)
                return out
            if price == D(10):
                if size > ahead:
                    take = min(left, size - ahead)
                    ahead = D(0)
                    out.append(take)
                    left -= take
                    if left == 0:
                        return out
                else:
                    ahead -= size
    return out


def _random_tape(seed):
    rnd = random.Random(seed)
    tape = [("q", D(10), D(rnd.randint(20, 200)))]
    for _ in range(40):
        if rnd.random() < 0.5:
            tape.append(("q", D(10), D(rnd.randint(0, 200))))
        else:
            tape.append(("t", D(10), D(rnd.randint(1, 60))))
    return tape


def _run_tape(tape, qty, **kw):
    rt, probe = build(**kw)
    ts = 1
    first = tape[0]
    rt.process([quote(ts, bid="10", bid_size=first[2], ask="10.1")])
    send(rt, Side.BUY, qty, "limit", "10", "gtc")
    for ev in tape[1:]:
        ts += 1
        if ev[0] == "q":
            rt.process([quote(ts, bid="10", bid_size=ev[2], ask="10.1")])
        else:
            rt.process([trade(ts, "10", ev[2])])
    return [f.quantity for f in probe.fills]


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("model", ["back", "risk_averse"])
def test_risk_averse_queue_equals_the_pre_model_behaviour(seed, model):
    tape = _random_tape(seed)
    assert _run_tape(tape, 25, queue=model) == _legacy_fills(tape, D(25))


def test_front_queue_fills_on_the_first_trade_at_the_price():
    assert _run_tape([("q", D(10), D(500)), ("t", D(10), D(3))], 5, queue="front") == [D(3)]


def test_strict_queue_never_fills_on_trades_at_the_price_but_fills_through_it():
    rt, probe = build(queue="strict")
    rt.process([quote(1, bid="10", bid_size=1, ask="10.1")])
    send(rt, Side.BUY, 5, "limit", "10", "gtc")
    rt.process([trade(2, "10", "1000")])
    assert not probe.fills
    rt.process([trade(3, "9.9", "1")])
    assert [f.quantity for f in probe.fills] == [D(5)]


def test_prob_queue_matches_a_hand_computed_front_estimate():
    # Level 100 ahead; the displayed size grows to 300, then drops to 100 with no trades.
    # power(1): p = back/(back+front) = 200/300; front = 100 - (1-p)*200 + min(200 - p*200, 0)
    # = 33.33; a trade of 50 then leaves -16.67 -> round(16.67) = 17 lots reach us.
    # The risk-averse model only clamps the front to the new size: 100, so 50 does not fill.
    tape = [
        ("q", D(10), D(100)),
        ("q", D(10), D(300)),
        ("q", D(10), D(100)),
        ("t", D(10), D(50)),
    ]
    assert _run_tape(tape, 40, queue={"model": "prob", "fn": "power", "n": 1}) == [D(17)]
    assert _run_tape(tape, 40, queue="risk_averse") == []


def _reference_replay(tape, qty, model):
    """The same tape through the hft queue objects with the hft bookkeeping (test-side loop)."""
    queue = make_queue(model)
    order = HftOrder(1, 1, 0, int(qty))
    queue.new_order(order, int(tape[0][2]))
    seen = int(tape[0][2])
    left = int(qty)
    fills = []
    for kind, _, size in tape[1:]:
        size = int(size)
        if kind == "q":
            if size != seen:
                queue.on_depth(order, seen, size)
                seen = size
        else:
            queue.on_trade(order, size)
            exe = queue.filled_lots(order)
            if exe > 0:
                order.front = 0.0
                take = min(left, exe)
                fills.append(Decimal(take))
                left -= take
                if left == 0:
                    break
    return fills


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize(
    "model",
    [
        {"model": "prob", "fn": "power", "n": 1},
        {"model": "prob", "fn": "power2", "n": 2},
        {"model": "prob", "fn": "log"},
        {"model": "prob", "fn": "power3", "n": 3},
    ],
)
def test_prob_queue_family_fills_match_the_hft_models_on_the_same_tape(seed, model):
    tape = _random_tape(100 + seed)
    assert _run_tape(tape, 30, queue=model) == _reference_replay(tape, 30, model)


def test_queue_instance_and_unknown_names():
    assert _run_tape([("q", D(10), D(5)), ("t", D(10), D(9))], 3, queue=RiskAverseQueue()) == [D(3)]
    with pytest.raises(ValueError, match="unknown queue model"):
        build(queue="nope")
    with pytest.raises(ValueError, match="L3"):
        build(queue="l3")


def test_queue_unit_scales_sizes_to_lots():
    # 100-share units: 500 ahead = 5 units; a 700-share trade leaves 2 units = 200 shares for us
    tape = [("q", D(10), D(500)), ("t", D(10), D(700))]
    assert _run_tape(tape, 150, queue="back", queue_unit=D(100)) == [D(150)]
    assert _run_tape(tape, 400, queue="back", queue_unit=D(100)) == [D(200)]


# ------------------------------------------------------------------ latency models


def test_entry_and_response_latency_order_the_events():
    rt, probe = build(latency=ConstantLatency(entry_ns=1_000, response_ns=400))
    rt.process([quote(100, ask="10", ask_size=50)])
    cid = send(rt, Side.BUY, 2)  # sent at 100 -> exchange 1100 -> runtime 1500
    rt.process([quote(1_200, ask="10.2", ask_size=50)])
    assert not probe.fills  # the fill exists at the venue but has not reached the runtime
    rt.process([quote(2_000, ask="12", ask_size=50)])
    (fill,) = probe.fills
    assert fill.price == D(10) or fill.price == D("10.2")
    assert fill.ts_event == 1_100 and fill.ts_init == 1_500
    stamps = [(o.state, o.ts_event, o.ts_init) for o in probe.orders if o.client_order_id == cid]
    assert stamps[0][0] is S.SUBMITTED
    delivered = [t for _, _, t in stamps[1:]]
    assert delivered == sorted(delivered) and all(t >= 1_500 for t in delivered)
    assert probe.states(cid)[-1] is S.FILLED


def test_responses_of_one_order_never_overtake_each_other_under_random_latency():
    latency = CubicLatency(1_000, min_response_ns=500, jitter=2.0, seed=7)
    rt, probe = build(latency=latency)
    rt.process([quote(100, bid="10", bid_size=1, ask="10.1")])
    cid = send(rt, Side.BUY, 100, "limit", "10", "gtc")
    for i in range(1, 60):
        rt.process([trade(100 + i * 20_000, "10", "3")])
    rt.process([quote(10_000_000, bid="10", bid_size=1, ask="10.1")])
    events = [(e.ts_init, e) for e in probe.orders if e.client_order_id == cid] + [
        (f.ts_init, f) for f in probe.fills
    ]
    stamps = [t for t, _ in events[1:]]
    assert probe.fills and all(f.ts_init >= f.ts_event for f in probe.fills)
    fills = [f.ts_init for f in probe.fills]
    assert fills == sorted(fills)
    assert len(stamps) == len(events) - 1


def test_cancel_racing_a_fill_finds_the_order_done_but_the_runtime_still_sees_it_working():
    rt, probe = build(latency=ConstantLatency(entry_ns=1_000, response_ns=2_000))
    rt.process([quote(100, bid="10", bid_size=500, ask="10.1")])
    cid = send(rt, Side.BUY, 5, "limit", "10", "gtc")
    rt.process([quote(1_200, bid="10", bid_size=500, ask="10.1")])  # resting at 1100
    rt.cancel_order(cid, "probe")  # reaches the exchange at 2200
    rt.process([trade(1_500, "9.9", "1")])  # trades through at 1500: filled at the venue
    assert not probe.fills  # response latency: the runtime has not heard yet
    rt.process([quote(9_000, bid="10", bid_size=500, ask="10.1")])
    assert probe.states(cid)[-1] is S.FILLED and S.CANCELED not in probe.states(cid)
    assert any("cancel ignored" in log.message for log in probe.logs)


def test_a_negative_entry_latency_rejects_the_order_after_that_long():
    rt, probe = build(latency=ConstantLatency(entry_ns=-700, response_ns=50))
    rt.process([quote(100, ask="10", ask_size=50)])
    cid = send(rt, Side.BUY, 2)
    rt.process([quote(500, ask="10", ask_size=50)])
    assert probe.states(cid) == [S.SUBMITTED]
    rt.process([quote(900, ask="10", ask_size=50)])
    rejected = probe.orders[-1]
    assert rejected.state is S.REJECTED and rejected.reason == "rejected on entry"
    assert rejected.ts_init == 800  # sent at 100, no response latency on a rejection
    assert not probe.fills


def test_latency_config_forms():
    rt, probe = build(latency={"model": "constant", "entry_ns": 10, "response_ns": 0})
    rt.process([quote(1, ask="10", ask_size=50)])
    send(rt, Side.BUY, 1)
    rt.process([quote(20, ask="10", ask_size=50)])
    assert probe.fills
    with pytest.raises(ValueError, match="either latency"):
        build(latency=ConstantLatency(1, 1), latency_ns=5)
    with pytest.raises(ValueError, match="unknown latency"):
        build(latency={"model": "warp"})
    with pytest.raises(ValueError, match="entry"):
        build(latency=object())


# ------------------------------------------------------------------ consume_liquidity


def test_consume_liquidity_stops_two_own_orders_exceeding_the_displayed_size():
    for consume, expected in ((True, D(1000)), (False, D(1200))):
        rt, probe = build(consume_liquidity=consume)
        rt.process([quote(1, ask="10", ask_size=1000)])
        send(rt, Side.BUY, 700)
        send(rt, Side.BUY, 500)
        assert sum(f.quantity for f in probe.fills) == expected
    # the unfilled 200 wait for the next update and then take what is shown
    rt, probe = build(consume_liquidity=True)
    rt.process([quote(1, ask="10", ask_size=1000)])
    send(rt, Side.BUY, 700)
    second = send(rt, Side.BUY, 500)
    rt.process([quote(2, ask="10", ask_size=1000)])
    assert sum(f.quantity for f in probe.fills) == D(1200)
    assert probe.states(second)[-1] is S.FILLED


def test_consume_liquidity_on_a_depth_book_removes_the_taken_levels():
    rt, probe = build(consume_liquidity=True)
    rt.process(
        [
            BookSnapshot(
                ts_event=1,
                ts_init=1,
                instrument=A,
                bids=(BookLevel(price=D("9.9"), size=D(100)),),
                asks=(
                    BookLevel(price=D("10"), size=D(100)),
                    BookLevel(price=D("10.1"), size=D(100)),
                ),
            )
        ]
    )
    send(rt, Side.BUY, 150)
    send(rt, Side.BUY, 100)
    prices = [(f.price, f.quantity) for f in probe.fills]
    assert prices == [(D("10"), D(100)), (D("10.1"), D(50)), (D("10.1"), D(50))]
    # 50 of the second order waits: the book showed only 200 in total
    assert sum(q for _, q in prices) == D(200)


# ------------------------------------------------------------------ T+n and stop latency


def _t2_rules():
    return market_rules(settlement_days=2, sell_unsettled=False)


def test_triggered_stop_stays_pending_under_t_plus_2_until_the_shares_settle():
    rt, probe = build(rules=_t2_rules())
    rt.process([quote(1, bid="9.9", ask="10", ask_size=100)])
    send(rt, Side.BUY, 10)
    assert rt.accounting.quantity(A) == D(10) and rt.accounting.settled_quantity(A) == D(0)
    stop = send(rt, Side.SELL, 10, "STOP", trigger_price=D("9.5"))
    rt.process([trade(2, "9.4")])  # triggers on day 0: nothing settled yet
    assert not any(f.side is Side.SELL for f in probe.fills)
    assert probe.states(stop)[-1] is not S.REJECTED
    assert any("exit pending until settled" in log.message for log in probe.logs)
    rt.process([trade(6 * DAY, "9.3")])  # settled by then (T+2 on a weekday calendar)
    sells = [f for f in probe.fills if f.side is Side.SELL]
    assert [(f.quantity, f.price) for f in sells] == [(D(10), D("9.3"))]
    assert probe.states(stop)[-1] is S.FILLED


def test_a_plain_sell_of_unsettled_shares_is_rejected_but_a_reduce_only_exit_is_trimmed():
    rt, probe = build(rules=_t2_rules())
    rt.process([quote(1, bid="9.9", ask="10", ask_size=100)])
    send(rt, Side.BUY, 10)
    plain = send(rt, Side.SELL, 4)
    assert probe.states(plain)[-1] is S.REJECTED
    exit_ = rt.submit_order(
        "probe", A, Side.SELL, D(4), "limit", D("9.9"), "gtc", spec=OrderSpec(reduce_only=True)
    )
    rt.process([quote(2, bid="9.9", ask="10", ask_size=100)])
    assert probe.states(exit_)[-1] is not S.REJECTED
    assert not any(f.side is Side.SELL for f in probe.fills)


def test_emulated_stop_is_released_after_the_stop_latency():
    rt, probe = build(stop_latency_ns=1_000)
    stop = send(rt, Side.SELL, 5, "STOP", trigger_price=D("9.5"))
    rt.process([trade(10, "10")])
    rt.process([trade(20, "9.4")])
    assert S.TRIGGERED in probe.states(stop) and S.RELEASED not in probe.states(stop)
    assert not probe.fills
    rt.process([trade(900, "9.3")])  # still inside the latency window: the order is not live
    assert not probe.fills
    rt.process([trade(1_500, "9.2")])
    (fill,) = probe.fills
    assert fill.ts_event == 1_020 and fill.price == D("9.3")  # the last print at its release
    assert probe.states(stop)[-3:] == [S.TRIGGERED, S.RELEASED, S.FILLED]


def test_stop_latency_is_validated():
    with pytest.raises(ValueError, match="stop_latency_ns"):
        build(stop_latency_ns=-1)
