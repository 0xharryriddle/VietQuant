"""Audit regressions of the tick engine: a modify that crosses and fills leaves no request
pending, and a capped partial-fill exchange shares one print's size among the orders at a price."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.hft import (
    ConstantLatency,
    FrontQueue,
    HftAsset,
    HftBacktest,
    PartialFill,
    RiskAverseQueue,
    depth_event,
    trade_event,
)
from vietquant.hft.orders import Request

ASSET = HftAsset(tick_size=Decimal(1))


def _drain(bt: HftBacktest) -> None:
    while bt.elapse(10):
        pass


@pytest.mark.parametrize("exchange", ["no_partial", "partial"])
def test_a_modify_through_the_ask_fills_and_frees_the_order_id(exchange: str) -> None:
    tape = [depth_event(0, 0, 1, 99, 10), depth_event(0, 0, -1, 101, 5)]
    bt = HftBacktest(
        tape,
        ASSET,
        exchange=exchange,
        queue=RiskAverseQueue(),
        latency=ConstantLatency(5, 5),
        native=False,
    )
    bt.elapse(1)
    bt.submit_buy_ticks(1, 98, 3)
    bt.wait_order_response(1)
    assert bt.orders[1].status.name == "NEW"
    bt.modify_ticks(1, 101, 3)  # crosses the ask: executes on arrival
    bt.wait_order_response(1)
    bt.elapse(100)
    order = bt.orders[1]
    assert order.status.name == "FILLED" and bt.position == 3
    assert order.req is Request.NONE  # the strategy is not left waiting for a modify answer
    bt.clear_inactive_orders()
    assert 1 not in bt.orders
    bt.submit_buy_ticks(1, 98, 1)  # the id is reusable


def test_one_print_is_shared_by_the_orders_it_reaches_at_a_price() -> None:
    tape = [
        depth_event(0, 0, 1, 99, 10),
        depth_event(0, 0, -1, 101, 1),
        trade_event(5, 5, 1, 101, 5),  # a buyer lifts 5 lots at 101
    ]
    bt = HftBacktest(
        tape,
        ASSET,
        exchange=PartialFill(liquidity_cap=True),
        queue=FrontQueue(),
        native=False,
    )
    bt.elapse(1)
    bt.submit_sell_ticks(1, 101, 5)
    bt.submit_sell_ticks(2, 101, 5)
    _drain(bt)
    assert sum(f.qty for f in bt.fills) == 5  # never more than the print
    assert [(f.order_id, f.qty) for f in bt.fills] == [(1, 5)]
