"""Order state machine, idempotency and broker reconciliation."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from vietquant.core.domain import Side
from vietquant.runtime.events import FillEvent, OrderEvent, OrderState
from vietquant.runtime.oms import InvalidTransition, OrderManager, UnknownOrder

D = Decimal
S = OrderState
INSTR = "X:A"


def new_order(oms: OrderManager, qty: str = "10", **kw):
    order, created = oms.create(
        instrument=INSTR, side=Side.BUY, quantity=D(qty), order_type="limit", price=D(5), **kw
    )
    assert created
    return order


def report(order, state: S, ts: int = 1, filled: str = "0", **kw) -> OrderEvent:
    return OrderEvent(
        ts_event=ts,
        ts_init=ts,
        client_order_id=order.client_order_id,
        instrument=order.instrument,
        state=state,
        side=order.side,
        quantity=order.quantity,
        order_type=order.order_type,
        price=order.price,
        filled=D(filled),
        **kw,
    )


def fill(order, qty: str, price: str = "5", ts: int = 2, trade_id: str = "") -> FillEvent:
    return FillEvent(
        ts_event=ts,
        ts_init=ts,
        client_order_id=order.client_order_id,
        instrument=order.instrument,
        side=order.side,
        price=D(price),
        quantity=D(qty),
        trade_id=trade_id,
    )


def test_client_ids_are_deterministic_and_prefixed():
    a, b = OrderManager("RUN1"), OrderManager("RUN1")
    ids = [new_order(a).client_order_id for _ in range(3)]
    assert ids == ["RUN1-00000001", "RUN1-00000002", "RUN1-00000003"]
    assert new_order(b).client_order_id == ids[0]
    with pytest.raises(ValueError):
        OrderManager("")


def test_happy_path_submitted_accepted_partial_filled_with_average_price():
    oms = OrderManager()
    order = new_order(oms)
    assert order.state is S.SUBMITTED and order.is_open
    assert oms.on_order_event(report(order, S.ACCEPTED, venue_order_id="V1")).state is S.ACCEPTED
    assert order.venue_order_id == "V1"
    part = oms.on_fill(fill(order, "4", "5", trade_id="t1"))
    assert part.state is S.PARTIALLY_FILLED and part.filled == D(4)
    done = oms.on_fill(fill(order, "6", "6", trade_id="t2"))
    assert done.state is S.FILLED and done.filled == D(10)
    assert order.average_price == (D(4) * 5 + D(6) * 6) / 10
    assert not order.is_open and oms.open_orders() == []


@pytest.mark.parametrize("terminal", [S.CANCELED, S.EXPIRED, S.REJECTED])
def test_terminal_states_accept_no_new_state(terminal):
    oms = OrderManager()
    order = new_order(oms)
    if terminal is not S.REJECTED:
        oms.on_order_event(report(order, S.ACCEPTED))
    assert oms.on_order_event(report(order, terminal)).state is terminal
    with pytest.raises(InvalidTransition):
        oms.on_order_event(report(order, S.ACCEPTED))
    # an exact repeat of the terminal report is a harmless duplicate
    assert oms.on_order_event(report(order, terminal)) is None


def test_fill_on_a_never_accepted_rejected_order_is_refused():
    oms = OrderManager()
    order = new_order(oms)
    oms.reject(order, "risk", 1)
    with pytest.raises(InvalidTransition, match="fill on rejected"):
        oms.on_fill(fill(order, "1", trade_id="t1"))


@pytest.mark.parametrize("terminal", [S.CANCELED, S.EXPIRED, S.REJECTED])
def test_a_fill_after_the_terminal_report_is_booked_and_the_state_kept(terminal):
    warnings: list[str] = []
    oms = OrderManager(on_warning=warnings.append)
    order = new_order(oms)
    oms.on_order_event(report(order, S.ACCEPTED))
    oms.on_order_event(report(order, terminal, filled="4"))
    assert [o.client_order_id for o in oms.unexplained_fills()] == [order.client_order_id]
    late = oms.on_fill(fill(order, "4", trade_id="t1"))
    assert late is not None and late.state is terminal and late.filled == D(4)
    assert order.state is terminal and order.filled == D(4) and not order.is_open
    assert order.average_price == D(5)
    assert oms.unexplained_fills() == []  # the report is explained by the fill
    assert oms.late_fills == 1 and len(warnings) == 1 and "t1" in warnings[0]
    assert oms.on_fill(fill(order, "4", trade_id="t1")) is None  # a repeat is still a duplicate
    assert order.filled == D(4)


def test_late_fills_stop_at_the_order_quantity_and_at_filled_orders():
    oms = OrderManager()
    order = new_order(oms)
    oms.on_order_event(report(order, S.ACCEPTED))
    oms.on_order_event(report(order, S.CANCELED))
    oms.on_fill(fill(order, "6", trade_id="t1"))
    with pytest.raises(InvalidTransition, match="exceeds remaining"):
        oms.on_fill(fill(order, "5", trade_id="t2"))
    oms.on_fill(fill(order, "4", trade_id="t3"))
    assert order.filled == D(10) and order.state is S.CANCELED
    filled = new_order(oms)
    oms.on_fill(fill(filled, "10", trade_id="u1"))
    with pytest.raises(InvalidTransition, match="fill on filled"):
        oms.on_fill(fill(filled, "1", trade_id="u2"))


def test_a_late_fill_reaches_the_hedging_legs():
    oms = OrderManager(oms="hedging")
    order = new_order(oms)
    oms.on_order_event(report(order, S.ACCEPTED))
    oms.on_order_event(report(order, S.CANCELED))
    oms.on_fill(fill(order, "3", trade_id="t1"))
    assert oms.legs(INSTR) == (D(3), D(0))


def test_invalid_transitions_raise():
    oms = OrderManager()
    order = new_order(oms)
    oms.on_order_event(report(order, S.ACCEPTED))
    with pytest.raises(InvalidTransition, match="submitted"):
        oms.on_order_event(report(order, S.SUBMITTED))
    with pytest.raises(InvalidTransition, match="exceeds remaining"):
        oms.on_fill(fill(order, "11"))
    oms.on_fill(fill(order, "10"))
    with pytest.raises(InvalidTransition):
        oms.on_order_event(report(order, S.CANCELED))  # filled orders cannot be canceled
    with pytest.raises(UnknownOrder):
        oms.on_fill(_foreign_fill())
    with pytest.raises(InvalidTransition, match="does not match"):
        other = new_order(oms)
        bad = fill(other, "1")
        oms.on_fill(replace(bad, side=Side.SELL))


def _foreign_fill() -> FillEvent:
    return FillEvent(
        ts_event=1,
        ts_init=1,
        client_order_id="ghost",
        instrument=INSTR,
        side=Side.BUY,
        price=D(1),
        quantity=D(1),
    )


def test_acceptance_may_be_skipped_but_not_repeated_after_progress():
    oms = OrderManager()
    order = new_order(oms)
    assert oms.on_fill(fill(order, "3", trade_id="a")).state is S.PARTIALLY_FILLED
    with pytest.raises(InvalidTransition):
        oms.on_order_event(report(order, S.ACCEPTED))  # stale ack after a fill


def test_duplicate_fills_and_state_reports_are_idempotent():
    oms = OrderManager()
    order = new_order(oms)
    assert oms.on_order_event(report(order, S.ACCEPTED)) is not None
    assert oms.on_order_event(report(order, S.ACCEPTED)) is None
    assert oms.on_fill(fill(order, "4", trade_id="t1")) is not None
    assert oms.on_fill(fill(order, "4", trade_id="t1")) is None  # replayed execution report
    assert order.filled == D(4)
    # a venue's own PARTIALLY_FILLED/FILLED report does not change state; fills do
    assert oms.on_order_event(report(order, S.FILLED, filled="10")) is None
    assert order.state is S.PARTIALLY_FILLED
    assert [o.client_order_id for o in oms.unexplained_fills()] == [order.client_order_id]
    oms.on_fill(fill(order, "6", trade_id="t2"))
    assert oms.unexplained_fills() == []


def test_create_is_idempotent_on_client_order_id():
    oms = OrderManager()
    first, created = oms.create(
        instrument=INSTR, side=Side.BUY, quantity=D(1), client_order_id="MY-1", strategy_id="s"
    )
    again, created_again = oms.create(
        instrument=INSTR, side=Side.BUY, quantity=D(1), client_order_id="MY-1", strategy_id="s"
    )
    assert created and not created_again and again is first and len(oms) == 1
    with pytest.raises(ValueError, match="different order"):
        oms.create(instrument=INSTR, side=Side.SELL, quantity=D(1), client_order_id="MY-1")
    assert oms.owner("MY-1") == "s" and oms.owner("zzz") is None


def test_local_reject_goes_through_the_state_machine():
    oms = OrderManager()
    order = new_order(oms)
    event = oms.reject(order, "too big", ts=7)
    assert event.state is S.REJECTED and event.reason == "too big" and order.reason == "too big"
    with pytest.raises(InvalidTransition):
        oms.reject(order, "again", ts=8)


def test_reconcile_adopts_unknown_advances_lagging_and_flags_conflicts():
    oms = OrderManager()
    lagging = new_order(oms)  # local: SUBMITTED
    closed = new_order(oms)
    oms.on_order_event(report(closed, S.ACCEPTED))
    oms.on_order_event(report(closed, S.CANCELED))
    silent = new_order(oms)  # open locally, absent at the broker
    ghost = OrderEvent(
        ts_event=5,
        ts_init=5,
        client_order_id="BROKER-ONLY",
        instrument=INSTR,
        state=S.ACCEPTED,
        side=Side.SELL,
        quantity=D(3),
        order_type="limit",
        price=D(9),
    )
    result = oms.reconcile(
        [
            report(lagging, S.ACCEPTED),
            report(closed, S.FILLED, filled="10"),
            ghost,
        ],
        ts=10,
    )
    assert result.adopted == ("BROKER-ONLY",)
    assert result.advanced == (lagging.client_order_id,)
    assert result.missing == (silent.client_order_id,)
    assert any("local canceled, broker filled" in m for m in result.mismatches)
    assert any("broker filled 10, local filled 0" in m for m in result.mismatches)
    assert lagging.state is S.ACCEPTED
    adopted = oms.get("BROKER-ONLY")
    assert adopted.external and adopted.is_open and adopted.strategy_id == ""
    assert not result.clean
    # a stale (behind) broker report changes nothing and reports nothing
    again = oms.reconcile([report(lagging, S.SUBMITTED)], ts=11)
    assert again.advanced == () and again.mismatches == ()
    assert oms.reconcile([], ts=12).missing
