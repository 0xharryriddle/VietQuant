"""A long paper or live session keeps a bounded number of finished orders in memory.

The Docker paper bot of 2026-12-11 grew by about 40 MB an hour: two makers placed some 12,000
orders an hour each, and the result lists, the OMS, the cache and the paper venue kept every
one of them.  ``run.retain_orders`` (10,000 by default outside backtests) bounds what is kept;
the summary still counts every order, and trading does not change.
"""

from __future__ import annotations

from decimal import Decimal

import pytest
from test_runtime_cross_venue import R, T, maker, quote, rules, trade
from test_runtime_node import backtest_config

from vietquant.core.domain import Side
from vietquant.runtime.events import FillEvent, LogEvent, OrderEvent, OrderState
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.noderesult import NodeResult
from vietquant.runtime.oms import OrderManager, UnknownOrder
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
S = OrderState


def order_event(cid: str, state: OrderState, t: int) -> OrderEvent:
    return OrderEvent(
        ts_event=t,
        ts_init=t,
        client_order_id=cid,
        instrument=T,
        state=state,
        side=Side.BUY,
        quantity=D(1),
        order_type="limit",
        price=D(100),
    )


def test_the_summary_counts_every_event_while_the_lists_keep_the_last_few() -> None:
    orders = [
        order_event("A", S.SUBMITTED, 1),
        order_event("A", S.ACCEPTED, 2),
        order_event("B", S.SUBMITTED, 3),
        order_event("A", S.CANCELED, 4),
        order_event("C", S.REJECTED, 5),
        order_event("B", S.ACCEPTED, 6),
        order_event("B", S.FILLED, 7),
        order_event("E", S.SUBMITTED, 8),
    ]
    fills = [
        FillEvent(
            ts_event=7,
            ts_init=7,
            client_order_id="B",
            instrument=T,
            side=Side.BUY,
            price=D(100),
            quantity=D(1),
            fee=D("0.01"),
        )
    ]
    logs = [
        LogEvent(ts_event=t, ts_init=t, level=level, message="m", source="s")
        for t, level in ((1, "warning"), (2, "info"), (3, "error"), (4, "warning"))
    ]
    full = NodeResult("paper", 0)
    kept = NodeResult("paper", 0, retain=2)
    for result in (full, kept):
        for event in orders:
            result.record_order(event)
        for fill in fills:
            result.record_fill(fill)
        for log in logs:
            result.record_log(log)
    assert kept.summary() == full.summary()
    summary = full.summary()
    assert summary["orders"] == 4
    assert summary["order_states"] == {"canceled": 1, "filled": 1, "rejected": 1, "submitted": 1}
    assert (summary["fills"], summary["fees"]) == (1, "0.01")
    assert (summary["warnings"], summary["errors"]) == (2, 1)
    assert list(kept.orders) == orders[-2:] and list(kept.logs) == logs[-2:]
    assert len(full.orders) == len(orders)
    # a result built from lists counts what it was given
    assert NodeResult("backtest", 0, orders=list(orders), logs=list(logs)).summary() == {
        **summary,
        "mode": "backtest",
        "fills": 0,
        "fees": "0",
    }


def test_the_oms_forgets_the_oldest_finished_orders_and_keeps_every_open_one() -> None:
    oms = OrderManager(retain=2)

    def create() -> str:
        order, _ = oms.create(
            instrument=T, side=Side.BUY, quantity=D(1), order_type="limit", price=D(100)
        )
        return order.client_order_id

    resting = [create() for _ in range(3)]
    finished = []
    for _ in range(5):
        cid = create()
        oms.reject(oms.get(cid), "refused", 0)
        finished.append(cid)
    assert [o.client_order_id for o in oms.open_orders()] == resting
    assert len(oms) == 3 + 2
    assert oms.get(finished[-1]).state is S.REJECTED and oms.find(finished[0]) is None
    with pytest.raises(UnknownOrder):
        oms.get(finished[0])


def run_maker(
    retain: int | None, response_latency_ns: int = 0
) -> tuple[Runtime, SimulatedVenue, list[FillEvent]]:
    market = rules()
    venue = SimulatedVenue(
        lambda _i: market, retain_orders=retain, response_latency_ns=response_latency_ns
    )
    rt = Runtime(rules=lambda _i: market, venue=venue, initial_cash=D(100000), retain_orders=retain)
    fills: list[FillEvent] = []
    rt.bus.subscribe(FillEvent, fills.append)
    rt.add_strategy(maker())
    rt.start(0)
    rt.process([quote(0, R, "99.9", "100.1"), quote(0, T, "100.9", "101.1")])
    t = 1.2
    for step in range(150):
        # the reference jumps by 0.5 every step, so both quotes are replaced every step
        ref = D("100.5") if step % 2 else D("100.0")
        rt.process([quote(t, R, str(ref - D("0.1")), str(ref + D("0.1")))])
        rt.process([quote(t + 0.01, T, "100.9", "101.1")])
        if step % 10 == 3:
            rt.process([trade(t + 0.02, "99.0", "0.5")])  # through the bid
        if step % 10 == 8:
            rt.process([trade(t + 0.02, "103.0", "0.5")])  # through the ask
        t += 0.1
    return rt, venue, fills


def test_retention_bounds_the_stores_and_does_not_change_the_trading() -> None:
    rt_all, _, fills_all = run_maker(None)
    rt, venue, fills = run_maker(4)
    assert len(fills_all) >= 10  # the run fills on both sides
    assert [(f.side, f.price, f.quantity, f.ts_init) for f in fills] == [
        (f.side, f.price, f.quantity, f.ts_init) for f in fills_all
    ]
    assert rt.accounting.equity == rt_all.accounting.equity
    assert len(rt_all.oms) > 200  # every replaced quote is a new order
    working = len(rt.oms.open_orders())
    assert len(rt.oms) <= 4 + working
    assert len(rt.cache.orders()) <= 4 + working
    assert len(venue._orders) <= 4 + working  # the paper venue's own order records
    # and what it keeps to act on linked orders: four sessions filled 1 GiB in eight days with it
    assert len(venue._contingency._done) <= 4


def test_a_finished_order_holds_no_empty_queue_of_reports() -> None:
    # 40,000 of them, one for each order four paper sessions kept, took 30 MB
    _, venue, fills = run_maker(50, response_latency_ns=5_000_000)
    finished = [o for o in venue._orders.values() if o.state == "done"]
    assert fills and len(finished) == 50
    assert sum(o.in_flight is not None for o in finished) <= 4  # the reports still on their way


def test_a_node_keeps_the_last_retained_events_and_counts_them_all() -> None:
    full = TradingNode(backtest_config()).run()
    node = TradingNode(backtest_config(run={"retain_orders": 3}))
    kept = node.run()
    assert kept.summary() == full.summary()
    assert full.summary()["orders"] > 3
    assert list(kept.orders) == list(full.orders)[-3:]
    assert len(node.runtime.oms) <= 3 + len(node.runtime.oms.open_orders())
    with pytest.raises(NodeConfigError, match="retain_orders"):
        TradingNode(backtest_config(run={"retain_orders": 0}))
