"""Conditional and contingent orders in the runtime: OMS states, risk checks, tick-mode venue."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Contingency, ContingencyKind, Side, Trail, TrailKind, to_ns
from vietquant.markets import get_market
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    PriceBand,
    TickLadder,
    TradingCalendar,
)
from vietquant.markets.vn import HOSE_STOCK_TICKS
from vietquant.runtime.events import (
    BookLevel,
    BookSnapshot,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TradeTick,
    event_from_dict,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.oms import InvalidTransition, OrderManager
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.strategy import Strategy
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
S = OrderState
A = "X:A"


class Probe(Strategy):
    name = "probe"

    def __init__(self) -> None:
        super().__init__("probe", (A,))
        self.orders: list[OrderEvent] = []
        self.fills: list[FillEvent] = []
        self.logs: list[LogEvent] = []

    def on_order(self, event):
        self.orders.append(event)

    def on_fill(self, event):
        self.fills.append(event)

    def states(self, cid):
        return [o.state for o in self.orders if o.client_order_id == cid]

    def last(self, cid):
        return next(o for o in reversed(self.orders) if o.client_order_id == cid)


def rules(**kw) -> MarketRules:
    base = dict(
        id="t.sim",
        name="t",
        currency="USD",
        calendar=TradingCalendar("always", UTC, ()),
        ticks=TickLadder.flat("0.01"),
        fees=FeeSchedule(),
        order_types=("MTL",),
    )
    return MarketRules(**{**base, **kw})


def build(risk=None, venue_kw=None, **rule_kw):
    r = rules(**rule_kw)
    venue = SimulatedVenue(lambda _i: r, **(venue_kw or {}))
    rt = Runtime(rules=lambda _i: r, venue=venue, initial_cash=D(1_000_000), risk=risk)
    probe = Probe()
    rt.add_strategy(probe)
    rt.bus.subscribe(LogEvent, probe.logs.append)
    rt.start(0)
    return rt, probe


def trade(ts, price, size="1"):
    return TradeTick(ts_event=ts, ts_init=ts, instrument=A, price=D(price), size=D(size))


def quote(ts, bid="9.9", ask="10", bid_size=100, ask_size=5):
    return QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=A,
        bid=D(bid),
        bid_size=D(bid_size),
        ask=D(ask),
        ask_size=D(ask_size),
    )


def send(rt, side, qty, kind, price=None, tif="gtc", **spec):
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


# --------------------------------------------------------------------------- stops


def test_emulated_stop_walks_emulated_triggered_released_filled():
    rt, probe = build()
    cid = send(rt, Side.SELL, 5, "STOP", trigger_price=D("9.5"))
    assert probe.states(cid) == [S.SUBMITTED, S.ACCEPTED, S.EMULATED]
    assert probe.last(cid).trigger_price == D("9.5")
    rt.process([trade(1, "10"), trade(2, "9.6")])
    assert not probe.fills
    rt.process([trade(3, "9.4")])  # crosses: market order at the last trade price
    assert [(f.side, f.quantity, f.price) for f in probe.fills] == [(Side.SELL, D(5), D("9.4"))]
    assert probe.states(cid)[3:] == [S.TRIGGERED, S.RELEASED, S.FILLED]
    assert rt.oms.get(cid).state is S.FILLED


def test_native_stop_skips_the_emulated_and_released_states():
    rt, probe = build(order_types=("STOP", "MTL"))
    cid = send(rt, Side.BUY, 2, "STOP", trigger_price=D("10.5"))
    assert probe.states(cid) == [S.SUBMITTED, S.ACCEPTED]
    rt.process([trade(1, "10")])
    rt.process([trade(2, "10.6")])
    assert probe.states(cid)[2:] == [S.TRIGGERED, S.FILLED]


def test_trailing_stop_follows_the_extreme_and_fires_when_price_falls_back():
    rt, probe = build()
    cid = send(rt, Side.SELL, 3, "TRAILING_STOP", trail=Trail(TrailKind.PRICE, D("0.5")))
    rt.process([trade(1, "10"), trade(2, "10.4"), trade(3, "11"), trade(4, "10.6")])
    assert not probe.fills  # level 11 - 0.5 = 10.5; 10.6 is above it
    rt.process([trade(5, "10.4")])
    assert [(f.price, f.quantity) for f in probe.fills] == [(D("10.4"), D(3))]
    assert probe.states(cid)[-1] is S.FILLED


def test_stop_limit_becomes_a_marketable_limit_on_trigger():
    rt, probe = build()
    cid = send(rt, Side.SELL, 4, "STOP_LIMIT", "9.4", trigger_price=D("9.5"))
    rt.process([trade(1, "10")])
    rt.process([trade(2, "9.45")])
    assert [(f.price, f.liquidity) for f in probe.fills] == [(D("9.45"), "taker")]
    assert probe.states(cid)[-1] is S.FILLED


def test_market_if_touched_buys_on_a_dip():
    rt, probe = build()
    send(rt, Side.BUY, 1, "MIT", trigger_price=D("9.5"))
    rt.process([trade(1, "10")])
    rt.process([trade(2, "9.5")])
    assert [f.price for f in probe.fills] == [D("9.5")]


def test_market_to_limit_takes_the_top_level_and_rests_the_remainder_at_that_price():
    rt, probe = build()
    rt.process([quote(1, ask="10", ask_size=5)])
    cid = send(rt, Side.BUY, 8, "MTL")
    assert [(f.quantity, f.price) for f in probe.fills] == [(D(5), D(10))]
    assert probe.states(cid)[-1] is S.PARTIALLY_FILLED
    rt.process([trade(2, "9.95", "100")])  # a trade through the resting limit fills it, maker
    assert [(f.quantity, f.price, f.liquidity) for f in probe.fills][1:] == [(D(3), D(10), "maker")]
    assert probe.states(cid)[-1] is S.FILLED


def book(ts, asks, bids=(("24900", 100),)):
    def levels(side):
        return tuple(BookLevel(price=D(p), size=D(q)) for p, q in side)

    return BookSnapshot(ts_event=ts, ts_init=ts, instrument=A, bids=levels(bids), asks=levels(asks))


@pytest.mark.parametrize(
    ("asks", "fills", "rests"),
    [
        # 300 at 25,000, then a limit one step above it: 25,050, where nothing is offered
        ([("25000", 300), ("25100", 900)], [(300, 25_000)], 25_050),
        # the step reaches the next level: it trades there, and the first level only once
        ([("25000", 300), ("25050", 200)], [(300, 25_000), (200, 25_050)], 25_050),
        # filled at the ceiling: there is no step above it to rest at
        ([("26750", 300)], [(300, 26_750)], 26_750),
        # a first trading day (±20%), which quotes do not say: the rest stays at the fill
        ([("28000", 300)], [(300, 28_000)], 28_000),
    ],
)
def test_a_market_to_limit_remainder_rests_a_step_past_the_last_price(asks, fills, rests):
    hose = dict(
        ticks=HOSE_STOCK_TICKS,
        band=PriceBand(D("0.07")),
        mtl_rest_ticks=1,
        calendar=get_market("vn.hose").calendar,
    )
    rt, probe = build(**hose)
    open_ns = to_ns(datetime(2026, 11, 9, 2, 30, tzinfo=UTC))  # 09:30 in Vietnam
    opened = StatusEvent(
        ts_event=open_ns,
        ts_init=open_ns,
        instrument=A,
        status=InstrumentStatus.TRADING,
        reference=D(25_000),
    )
    rt.process([opened, book(open_ns, asks)])
    cid = send(rt, Side.BUY, 1000, "MTL")
    assert [(f.quantity, f.price) for f in probe.fills] == fills
    left = 1000 - sum(q for q, _ in fills)
    # a trade at the resting price does not pass through it; one below it does
    rt.process([trade(open_ns + 1, rests - 50, "5000")])
    assert [(f.quantity, f.price, f.liquidity) for f in probe.fills][len(fills) :] == [
        (left, rests, "maker")
    ]
    assert probe.states(cid)[-1] is S.FILLED


def test_post_only_limit_that_would_cross_is_rejected_and_one_that_rests_is_not():
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10")])
    crossing = send(rt, Side.BUY, 1, "limit", "10", post_only=True)
    assert probe.states(crossing)[-1] is S.REJECTED
    assert "post-only" in probe.last(crossing).reason
    resting = send(rt, Side.BUY, 1, "limit", "9.9", post_only=True)
    assert probe.states(resting)[-1] is S.ACCEPTED


def test_gtd_order_expires_at_its_expiry_time():
    rt, probe = build()
    cid = send(rt, Side.BUY, 1, "limit", "9", tif="gtd", expire_ts_ns=500)
    rt.process([quote(100)])
    assert probe.states(cid)[-1] is S.ACCEPTED
    rt.process([quote(600)])
    last = probe.last(cid)
    assert last.state is S.EXPIRED and "expired at 500" in last.reason and last.ts_init == 500


def test_reduce_only_order_is_cancelled_when_there_is_nothing_to_reduce():
    rt, probe = build()
    rt.process([quote(1)])
    cid = send(rt, Side.SELL, 1, "limit", "9.9", reduce_only=True)
    rt.process([trade(2, "9.8", "10")])
    assert probe.states(cid)[-1] is S.CANCELED
    assert "reduce-only" in probe.last(cid).reason


# --------------------------------------------------------------------------- contingency


def test_oco_cancels_the_other_order_when_one_fills():
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10")])
    a = send(rt, Side.BUY, 1, "limit", "9")
    b = send(rt, Side.BUY, 1, "limit", "8")
    rt.link_orders("probe", ContingencyKind.OCO, [a, b], "G1")
    rt.process([trade(2, "8.9", "10")])  # through 9 only
    assert probe.states(a)[-1] is S.FILLED
    assert probe.states(b)[-1] is S.CANCELED and "OCO" in probe.last(b).reason


def test_oto_child_is_held_until_the_parent_fills_then_released():
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10", ask_size=100)])
    parent = send(rt, Side.BUY, 5, "market")
    link = OrderSpec(
        trigger_price=D(9),
        reduce_only=True,
        contingency=Contingency(ContingencyKind.OUO, "B1", parent),
    )
    child = rt.submit_order("probe", A, Side.SELL, D(5), "STOP", None, "gtc", spec=link)
    # the parent filled at once (zero latency, marketable): the child arrived after, so it is live
    assert probe.states(parent)[-1] is S.FILLED
    assert S.RELEASED in probe.states(child) or S.EMULATED in probe.states(child)
    rt.process([trade(2, "8.9")])
    assert [f.side for f in probe.fills] == [Side.BUY, Side.SELL]


# --------------------------------------------------------------------------- amendments


def test_modify_goes_through_pending_update_and_updates_the_oms():
    rt, probe = build()
    cid = send(rt, Side.BUY, 5, "limit", "9")
    assert rt.oms.get(cid).price == D(9)
    assert rt.modify_order(cid, "probe", price=D("9.2"), quantity=D(4)) is True
    states = probe.states(cid)
    assert states[-2:] == [S.PENDING_UPDATE, S.ACCEPTED]
    order = rt.oms.get(cid)
    assert (order.price, order.quantity) == (D("9.2"), D(4))
    assert "modified" in probe.last(cid).reason and "priority" in probe.last(cid).reason
    rt.process([trade(1, "9.1", "50")])
    assert [(f.price, f.quantity) for f in probe.fills] == [(D("9.2"), D(4))]


def test_modify_is_refused_by_the_risk_engine_and_by_the_venue():
    rt, probe = build(risk=RiskConfig(max_order_notional=D(100)))
    cid = send(rt, Side.BUY, 5, "limit", "9")
    assert rt.modify_order(cid, "probe", quantity=D(50)) is False  # 450 > 100
    assert any("modify of" in m.message for m in probe.logs)
    assert rt.oms.get(cid).quantity == 5
    other, _ = build()
    cid2 = send(other, Side.BUY, 5, "limit", "9")
    other.venue.modify(cid2, quantity=D(0))  # not above the filled quantity
    assert other.oms.get(cid2).quantity == 5


def test_modify_trigger_moves_a_pending_stop():
    rt, probe = build()
    cid = send(rt, Side.SELL, 1, "STOP", trigger_price=D(9))
    assert rt.modify_order(cid, "probe", trigger_price=D("9.5")) is True
    assert rt.oms.get(cid).trigger_price == D("9.5")
    rt.process([trade(1, "10")])
    rt.process([trade(2, "9.4")])
    assert probe.fills and probe.fills[0].price == D("9.4")


# --------------------------------------------------------------------------- risk


@pytest.mark.parametrize(
    ("kind", "spec", "price", "message"),
    [
        ("STOP", {}, None, "needs a positive trigger price"),
        ("STOP", {"trigger_price": D(9)}, "9", "must not carry a price"),
        ("STOP_LIMIT", {"trigger_price": D(9)}, None, "needs a positive price"),
        ("TRAILING_STOP", {}, None, "needs a trail"),
        ("limit", {"trigger_price": D(9)}, None, "needs a positive price"),
    ],
)
def test_risk_rejects_malformed_conditional_orders(kind, spec, price, message):
    rt, probe = build()
    cid = send(rt, Side.SELL, 1, kind, price, **spec)
    assert probe.states(cid)[-1] is S.REJECTED and message in probe.last(cid).reason


def test_risk_rejects_a_conditional_type_the_venue_lacks_when_emulation_is_off():
    rt, probe = build(risk=RiskConfig(emulate_conditional=False))
    cid = send(rt, Side.SELL, 1, "STOP", trigger_price=D(9))
    assert probe.last(cid).reason == "order type 'STOP' is not supported by t.sim"
    rt2, probe2 = build(
        risk=RiskConfig.from_dict({"emulate_conditional": False}), order_types=("STOP",)
    )
    ok = send(rt2, Side.SELL, 1, "STOP", trigger_price=D(9))
    assert probe2.states(ok)[-1] is S.ACCEPTED


def test_gtd_without_an_expiry_is_refused_and_unsupported_mok_is_refused():
    rt, probe = build()
    cid = send(rt, Side.BUY, 1, "limit", "9", tif="gtd")
    assert probe.last(cid).reason == "gtd orders need an expiry"
    mok = send(rt, Side.BUY, 1, "MOK")
    assert probe.last(mok).reason == "order type 'MOK' is not supported by t.sim"


def test_reduce_only_exits_skip_the_short_sale_and_open_sell_checks():
    rt, probe = build(allow_short=False)
    rt.process([quote(1)])
    first = send(rt, Side.SELL, 5, "limit", "11", reduce_only=True)
    second = send(rt, Side.SELL, 5, "limit", "12", reduce_only=True)
    assert probe.states(first)[-1] is S.ACCEPTED and probe.states(second)[-1] is S.ACCEPTED
    plain = send(rt, Side.SELL, 5, "limit", "13")
    assert probe.states(plain)[-1] is S.REJECTED  # a naked sell is still a short sale


# --------------------------------------------------------------------------- OMS and events


def test_oms_allows_working_state_moves_and_rejects_moves_out_of_terminal_states():
    oms = OrderManager("T")
    order, _ = oms.create(instrument=A, side=Side.BUY, quantity=D(1), order_type="STOP",
                          spec=OrderSpec(trigger_price=D(5)))  # fmt: skip
    base = dict(ts_event=1, ts_init=1, instrument=A, side=Side.BUY, quantity=D(1),
                order_type="STOP")  # fmt: skip
    cid = order.client_order_id
    for state in (S.ACCEPTED, S.EMULATED, S.TRIGGERED, S.RELEASED, S.PENDING_UPDATE, S.ACCEPTED):
        oms.on_order_event(OrderEvent(client_order_id=cid, state=state, **base))
        assert order.state is state
    oms.on_order_event(OrderEvent(client_order_id=cid, state=S.CANCELED, **base))
    # a working report that trails the cancel is superseded; another terminal state is refused
    assert oms.on_order_event(OrderEvent(client_order_id=cid, state=S.TRIGGERED, **base)) is None
    assert order.state is S.CANCELED
    with pytest.raises(InvalidTransition):
        oms.on_order_event(OrderEvent(client_order_id=cid, state=S.EXPIRED, **base))
    assert order.request().spec.trigger_price == D(5)  # type: ignore[attr-defined]


def test_order_events_round_trip_with_trigger_price_and_new_states():
    event = OrderEvent(ts_event=1, ts_init=2, client_order_id="c", instrument=A, state=S.EMULATED,
                       side=Side.SELL, quantity=D(3), order_type="STOP",
                       trigger_price=D("9.5"))  # fmt: skip
    assert event_from_dict(event.to_dict()) == event
    legacy = event.to_dict()
    del legacy["trigger_price"]
    assert event_from_dict(legacy).trigger_price is None
