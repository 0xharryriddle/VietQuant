"""Simulated venue: tick matching (latency, queue, crossing), bars, auctions, guards."""

from __future__ import annotations

from datetime import UTC, datetime, time
from decimal import Decimal

from vietquant.core.domain import Side, to_ns
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    Phase,
    Session,
    TickLadder,
    TradingCalendar,
)
from vietquant.runtime.events import (
    BarEvent,
    BookDelta,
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
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.strategy import Strategy
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
S = OrderState
A = "X:A"


class Probe(Strategy):
    name = "probe"

    def __init__(self, instruments=(A,)):
        super().__init__("probe", instruments)
        self.orders: list[OrderEvent] = []
        self.fills: list[FillEvent] = []
        self.logs: list[LogEvent] = []

    def on_order(self, event):
        self.orders.append(event)

    def on_fill(self, event):
        self.fills.append(event)

    def states(self, cid):
        return [o.state for o in self.orders if o.client_order_id == cid]


def vn_like_calendar() -> TradingCalendar:
    return TradingCalendar(
        "vn-like",
        UTC,
        [
            Session(Phase.OPENING_AUCTION, time(9, 0), time(9, 15)),
            Session(Phase.CONTINUOUS, time(9, 15), time(11, 30)),
            Session(Phase.CLOSING_AUCTION, time(14, 30), time(14, 45)),
            Session(Phase.POST_CLOSE, time(14, 45), time(15, 0)),
        ],
    )


def market_rules(calendar=None, **kw) -> MarketRules:
    base = dict(
        id="t.sim",
        name="t",
        currency="USD",
        calendar=calendar or TradingCalendar("always", UTC, ()),
        ticks=TickLadder.flat("0.01"),
        fees=FeeSchedule(commission_bps=D(10), sell_tax_bps=D(5)),
        order_types=("ATO", "ATC"),
    )
    return MarketRules(**{**base, **kw})


def build(latency=0, rules=None, risk=None, cash="1000000", **venue_kw):
    rules = rules or market_rules()
    venue = SimulatedVenue(lambda _i: rules, latency_ns=latency, **venue_kw)
    rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(cash), risk=risk)
    probe = Probe()
    rt.add_strategy(probe)
    rt.bus.subscribe(LogEvent, probe.logs.append)
    rt.start(0)
    return rt, probe


def quote(ts, bid="9.9", ask="10", bid_size=100, ask_size=5, instrument=A):
    return QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=instrument,
        bid=D(bid),
        bid_size=D(bid_size),
        ask=D(ask),
        ask_size=D(ask_size),
    )


def trade(ts, price, size="1", instrument=A):
    return TradeTick(ts_event=ts, ts_init=ts, instrument=instrument, price=D(price), size=D(size))


def send(rt, side, qty, kind="market", price=None, tif="day"):
    return rt.submit_order("probe", A, side, D(qty), kind, None if price is None else D(price), tif)


def test_market_order_takes_top_of_book_size_then_waits_for_more():
    rt, probe = build()
    rt.process([quote(1, ask="10", ask_size=5)])
    cid = send(rt, Side.BUY, 8)
    assert [(f.quantity, f.price, f.liquidity) for f in probe.fills] == [(D(5), D(10), "taker")]
    assert probe.states(cid) == [S.SUBMITTED, S.ACCEPTED, S.PARTIALLY_FILLED]
    rt.process([quote(2, ask="10.5", ask_size=10)])
    assert [(f.quantity, f.price) for f in probe.fills][1:] == [(D(3), D("10.5"))]
    assert probe.states(cid)[-1] is S.FILLED
    fee = probe.fills[0].fee
    assert fee == D(5) * 10 * D(10) / 10_000  # commission from the market rules (buy: no tax)
    assert rt.accounting.quantity(A) == D(8)
    assert rt.accounting.cash == D(1_000_000) - 50 - D(3) * D("10.5") - fee - probe.fills[1].fee


def test_market_order_on_a_trade_only_feed_fills_at_the_last_trade_and_waits_without_price():
    rt, probe = build()
    cid = send(rt, Side.BUY, 3)  # no price known yet: acknowledged, then waiting
    assert probe.states(cid) == [S.SUBMITTED, S.ACCEPTED] and not probe.fills
    rt.process([trade(5, "11")])
    assert [(f.price, f.quantity) for f in probe.fills] == [(D(11), D(3))]
    send(rt, Side.SELL, 2)
    assert probe.fills[-1].price == D(11) and probe.fills[-1].side is Side.SELL


def test_order_latency_is_a_clock_alarm_evaluated_against_the_book_before_later_events():
    rt, probe = build(latency=1_000)
    rt.process([quote(100, ask="10", ask_size=50)])
    cid = send(rt, Side.BUY, 2)  # submitted at t=100, arrives at t=1100
    assert probe.states(cid) == [S.SUBMITTED]
    rt.process([quote(900, ask="10.2", ask_size=50)])  # still in flight: nothing happens
    assert not probe.fills
    rt.process([quote(2_000, ask="13", ask_size=50)])
    (fill,) = probe.fills
    assert fill.price == D("10.2") and fill.ts_init == 1_100  # the book at t=1100, not 13
    accepted = [o for o in probe.orders if o.state is S.ACCEPTED][0]
    assert accepted.ts_init == 1_100


def test_marketable_limit_gets_price_improvement_and_rests_the_remainder():
    rt, probe = build()
    rt.process([quote(1, bid="9.9", ask="10", ask_size=5)])
    cid = send(rt, Side.BUY, 8, "limit", "10.5")
    assert [(f.price, f.quantity, f.liquidity) for f in probe.fills] == [(D(10), D(5), "taker")]
    assert probe.states(cid)[-1] is S.PARTIALLY_FILLED
    rt.process([quote(2, bid="10.1", ask="10.4", ask_size=9)])  # ask now inside our limit
    assert probe.fills[-1].price == D("10.5") and probe.fills[-1].liquidity == "maker"
    assert probe.states(cid)[-1] is S.FILLED


def test_resting_limit_joins_the_back_of_the_queue_and_fills_after_it_trades_out():
    rt, probe = build()
    rt.process([quote(1, bid="10", bid_size=50, ask="10.1")])
    cid = send(rt, Side.BUY, 5, "limit", "10", "gtc")
    assert not probe.fills and probe.states(cid)[-1] is S.ACCEPTED
    rt.process([trade(2, "10", "30")])  # eats 30 of the 50 ahead
    assert not probe.fills
    rt.process([trade(3, "10", "30")])  # 20 left ahead, then 10 spill onto us (we need 5)
    (fill,) = probe.fills
    assert (fill.price, fill.quantity, fill.liquidity) == (D(10), D(5), "maker")
    assert probe.states(cid)[-1] is S.FILLED


def test_queue_shrinks_when_the_displayed_size_at_our_price_shrinks():
    rt, probe = build()
    rt.process([quote(1, bid="10", bid_size=50, ask="10.1")])
    send(rt, Side.BUY, 5, "limit", "10", "gtc")
    rt.process([quote(2, bid="10", bid_size=4, ask="10.1")])  # cancellations ahead of us
    rt.process([trade(3, "10", "6")])  # 4 ahead consumed, 2 reach us
    assert [(f.price, f.quantity) for f in probe.fills] == [(D(10), D(2))]


def test_queue_front_assumption_fills_on_the_first_trade_at_the_price():
    rt, probe = build(queue="front")
    rt.process([quote(1, bid="10", bid_size=500, ask="10.1")])
    send(rt, Side.BUY, 5, "limit", "10", "gtc")
    rt.process([trade(2, "10", "3")])
    assert [f.quantity for f in probe.fills] == [D(3)]


def test_trade_through_the_limit_fills_it_whole_at_the_limit_price():
    rt, probe = build()
    rt.process([quote(1, bid="10", bid_size=500, ask="10.1")])
    cid = send(rt, Side.BUY, 7, "limit", "10", "gtc")
    sell = send(rt, Side.SELL, 4, "limit", "10.3", "gtc")
    rt.process([trade(2, "9.95", "1")])  # below our bid: the whole level traded
    assert [(f.client_order_id, f.price, f.quantity) for f in probe.fills] == [(cid, D(10), D(7))]
    rt.process([trade(3, "10.4", "1")])
    assert probe.fills[-1].client_order_id == sell and probe.fills[-1].price == D("10.3")


def test_ioc_cancels_the_remainder_and_fok_needs_full_displayed_liquidity():
    rt, probe = build()
    rt.process([quote(1, ask="10", ask_size=5)])
    ioc = send(rt, Side.BUY, 8, tif="ioc")
    assert [f.quantity for f in probe.fills] == [D(5)]
    assert probe.states(ioc)[-1] is S.CANCELED
    fok = send(rt, Side.BUY, 8, tif="fok")
    assert len(probe.fills) == 1 and probe.states(fok)[-1] is S.CANCELED
    ok = send(rt, Side.BUY, 5, tif="fok")
    assert probe.states(ok)[-1] is S.FILLED


def test_book_depth_is_walked_for_market_orders():
    rt, probe = build()
    rt.process(
        [
            BookSnapshot(
                ts_event=1,
                ts_init=1,
                instrument=A,
                bids=(BookLevel(price=D(9), size=D(5)),),
                asks=(
                    BookLevel(price=D(10), size=D(2)),
                    BookLevel(price=D("10.5"), size=D(3)),
                    BookLevel(price=D(11), size=D(10)),
                ),
            )
        ]
    )
    send(rt, Side.BUY, 6)
    assert [(f.price, f.quantity) for f in probe.fills] == [
        (D(10), D(2)),
        (D("10.5"), D(3)),
        (D(11), D(1)),
    ]
    rt.process(
        [BookDelta(ts_event=2, ts_init=2, instrument=A, side=Side.BUY, price=D(9), size=D(0))]
    )
    assert rt.cache.book(A).best_bid() is None


def test_cancel_and_cancel_latency_race():
    rt, probe = build()
    rt.process([quote(1, bid="10", bid_size=500, ask="10.1")])
    cid = send(rt, Side.BUY, 5, "limit", "10", "gtc")
    rt.cancel_order(cid, "probe")
    assert probe.states(cid)[-1] is S.CANCELED
    rt.cancel_order(cid, "probe")  # already done: a no-op, not an error
    assert probe.states(cid).count(S.CANCELED) == 1

    rt2, probe2 = build(latency=1_000)
    rt2.process([quote(100, bid="10", bid_size=500, ask="10.1")])
    c2 = send(rt2, Side.BUY, 5, "limit", "10", "gtc")
    rt2.process([quote(1_200, bid="10", bid_size=500, ask="10.1")])  # arrived and resting
    rt2.cancel_order(c2, "probe")  # cancel request lands at t=2200
    rt2.process([trade(1_500, "9.9", "1")])  # trade through the limit before the cancel lands
    assert probe2.states(c2)[-1] is S.FILLED
    rt2.process([quote(3_000, bid="10", bid_size=500, ask="10.1")])
    assert any("cancel ignored" in log.message for log in probe2.logs)


def test_day_orders_expire_at_close_and_halts_pause_matching():
    rt, probe = build()
    rt.process([quote(1, bid="10", bid_size=500, ask="10.1")])
    day = send(rt, Side.BUY, 2, "limit", "10", "day")
    gtc = send(rt, Side.BUY, 2, "limit", "10", "gtc")

    def status(ts, st):
        return StatusEvent(ts_event=ts, ts_init=ts, instrument=A, status=st)

    rt.process([status(2, InstrumentStatus.HALTED)])
    rt.process([trade(3, "9.5")])  # trade through while halted: nothing matches
    assert not probe.fills
    rt.process([status(4, InstrumentStatus.TRADING)])
    rt.process([status(5, InstrumentStatus.CLOSED)])
    assert probe.states(day)[-1] is S.EXPIRED and probe.states(gtc)[-1] is S.ACCEPTED


def test_leverage_and_short_guards_reject_the_whole_order_with_a_reason():
    rt, probe = build(cash="1000", max_leverage=D(1))
    rt.process([quote(1, bid="9.9", ask="10", ask_size=1000)])
    cid = send(rt, Side.BUY, 200)  # 2000 of exposure on 1000 of equity
    assert probe.states(cid)[-1] is S.REJECTED
    assert "leverage" in [o for o in probe.orders if o.state is S.REJECTED][0].reason
    assert not probe.fills and rt.accounting.quantity(A) == 0

    rt2, probe2 = build(allow_short=False)
    rt2.process([quote(1)])
    sid = send(rt2, Side.SELL, 1)
    assert probe2.states(sid)[-1] is S.REJECTED
    assert "short" in [o for o in probe2.orders if o.state is S.REJECTED][0].reason


# -- bars ----------------------------------------------------------------------------------


def bar(ts, o, h, low, c, instrument=A, volume="1000"):
    return BarEvent(
        ts_event=ts,
        ts_init=ts,
        instrument=instrument,
        interval="1d",
        open=D(o),
        high=D(h),
        low=D(low),
        close=D(c),
        volume=D(volume),
    )


def test_bar_limit_orders_fill_inside_the_range_and_lapse_by_time_in_force():
    rt, probe = build()
    rt.process([bar(10, "100", "101", "99", "100")])
    gtc = send(rt, Side.BUY, 1, "limit", "98", "gtc")
    day = send(rt, Side.BUY, 1, "limit", "98", "day")
    ioc = send(rt, Side.BUY, 1, "limit", "98", "ioc")
    assert not probe.fills  # nothing executes on the bar that was current at submission
    rt.process([bar(20, "100", "101", "99.5", "100")])  # never reaches 98
    assert probe.states(day)[-1] is S.EXPIRED and probe.states(ioc)[-1] is S.CANCELED
    assert probe.states(gtc)[-1] is S.ACCEPTED
    rt.process([bar(30, "99", "99.5", "97", "98")])  # open 99 > limit: fills at the limit, maker
    (fill,) = probe.fills
    assert (fill.client_order_id, fill.price, fill.liquidity, fill.ts_init) == (
        gtc,
        D(98),
        "maker",
        30,
    )


def test_ato_and_atc_orders_fill_at_the_open_and_close_of_the_next_bar():
    rt, probe = build()
    rt.process([bar(10, "100", "101", "99", "100")])
    ato = send(rt, Side.BUY, 1, "ATO")
    atc = send(rt, Side.BUY, 1, "ATC")
    rt.process([bar(20, "102", "105", "101", "104")])
    prices = {f.client_order_id: (f.price, f.liquidity) for f in probe.fills}
    assert prices == {ato: (D(102), "auction"), atc: (D(104), "auction")}


# -- auctions on ticks -----------------------------------------------------------------------


def at(hour, minute):
    return to_ns(datetime(2025, 3, 3, hour, minute, tzinfo=UTC))


def test_ato_fills_at_the_first_continuous_print_and_atc_after_the_closing_auction():
    rules = market_rules(calendar=vn_like_calendar())
    rt, probe = build(rules=rules)
    rt.process([trade(at(9, 5), "10")])  # during the opening auction: just data
    ato = send(rt, Side.BUY, 3, "ATO")
    rt.process([trade(at(9, 10), "10.1")])
    assert not probe.fills  # still the opening auction
    rt.process([trade(at(9, 16), "10.2")])
    assert [(f.price, f.liquidity) for f in probe.fills] == [(D("10.2"), "auction")]

    atc = send(rt, Side.SELL, 3, "ATC")
    rt.process([trade(at(14, 40), "10.3")])  # closing auction in progress
    assert len(probe.fills) == 1
    rt.process([trade(at(14, 46), "10.4")])  # the closing print
    assert probe.fills[-1].price == D("10.4") and probe.states(atc)[-1] is S.FILLED
    assert probe.states(ato)[-1] is S.FILLED


def test_ato_expires_when_the_opening_auction_was_missed():
    rules = market_rules(calendar=vn_like_calendar())
    rt, probe = build(rules=rules)
    rt.process([trade(at(9, 1), "10")])
    ato = send(rt, Side.BUY, 1, "ATO")
    rt.process([trade(at(14, 31), "10.5")])  # next print is in the closing auction
    assert not probe.fills and probe.states(ato)[-1] is S.EXPIRED


def test_unknown_order_types_are_refused_before_reaching_the_matcher():
    rules = market_rules(order_types=())
    rt, probe = build(rules=rules)
    rt.process([quote(1)])
    cid = send(rt, Side.BUY, 1, "ATO")
    assert probe.states(cid)[-1] is S.REJECTED
    assert "not supported" in [o for o in probe.orders if o.state is S.REJECTED][0].reason
