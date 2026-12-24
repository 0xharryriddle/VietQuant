"""Simulated venue on the exchange clock (XS-1): orders and cancels act at exchange time, a lagging
feed gives no foresight, reports are causal; the queue unit default (XS-5); feed-lag statistics."""

from __future__ import annotations

import itertools
import random
from datetime import UTC
from decimal import Decimal

import pytest
from test_runtime_sim import A, D, Probe, S, market_rules

from vietquant.core.domain import NS_PER_SECOND, Side
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.cross_venue import CrossVenueMaker
from vietquant.runtime.events import (
    EVENT_TYPES,
    BarEvent,
    FillEvent,
    LogEvent,
    OrderEvent,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.node import TradingNode
from vietquant.runtime.noderesult import NodeResult
from vietquant.runtime.recorder import MemorySink, Recorder
from vietquant.runtime.strategy import OrderSpec
from vietquant.runtime.venues.sim import FeedLag, SimulatedVenue

MS = 1_000_000
SEC = NS_PER_SECOND
MODES = ("exchange", "arrival")


def q(ev, init, bid="10", bid_size=50, ask="10.1", ask_size=5, instrument=A):
    return QuoteTick(
        ts_event=ev * MS,
        ts_init=init * MS,
        instrument=instrument,
        bid=D(bid),
        bid_size=D(bid_size),
        ask=D(ask),
        ask_size=D(ask_size),
    )


def t(ev, init, price, size="100", instrument=A):
    return TradeTick(
        ts_event=ev * MS,
        ts_init=init * MS,
        instrument=instrument,
        price=D(price),
        size=D(size),
    )


def build(match_clock="exchange", rules=None, **venue_kw):
    rules = rules or market_rules()
    venue_kw.setdefault("queue", "front")
    venue = SimulatedVenue(lambda _i: rules, match_clock=match_clock, **venue_kw)
    rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(1_000_000))
    probe = Probe()
    rt.add_strategy(probe)
    rt.bus.subscribe(LogEvent, probe.logs.append)
    rt.start(0)
    return rt, probe, venue


def send_buy(rt, qty=5, price="10"):
    return rt.submit_order("probe", A, Side.BUY, D(qty), "limit", D(price), "gtc")


def feed(rt, *events):
    for event in events:
        rt.process([event])


def accepted(probe, cid):
    return next(o for o in probe.orders if o.client_order_id == cid and o.state is S.ACCEPTED)


# -- arrival and the exchange-time guard -------------------------------------------------------


@pytest.mark.parametrize(("early_init", "late_init"), [(700, 720), (760, 800)])
def test_an_order_is_never_filled_by_an_event_older_than_its_exchange_arrival(
    early_init, late_init
):
    """Sent at local 400 ms with 50 ms entry latency the order reaches the exchange at 450 ms.  The
    feed lags 300 ms: a trade stamped 420 ms (before the order existed there) is delivered later,
    and so is a trade stamped 500 ms.  Only the second may fill it."""
    rt, probe, _ = build(latency_ns=50 * MS)
    feed(rt, q(0, 300), q(100, 400))
    cid = send_buy(rt)
    feed(rt, t(420, early_init, "9.9"), t(500, late_init, "9.9"))
    (fill,) = probe.fills
    assert (fill.price, fill.quantity, fill.liquidity) == (D(10), D(5), "maker")
    assert fill.ts_event == 500 * MS and fill.ts_event >= 450 * MS
    assert fill.ts_init == late_init * MS  # heard when the trade reached the node, not before
    ack = accepted(probe, cid)
    assert ack.ts_event == 450 * MS  # the ack describes the arrival at the exchange
    assert probe.states(cid)[-1] is S.FILLED


@pytest.mark.parametrize("early_init", [700, 760])
def test_arrival_mode_fills_from_an_event_that_happened_before_the_order_could_arrive(early_init):
    rt, probe, _ = build("arrival", latency_ns=50 * MS)
    feed(rt, q(0, 300), q(100, 400))
    send_buy(rt)
    feed(rt, t(420, early_init, "9.9"))
    (fill,) = probe.fills  # the old behaviour: foresight on a lagging feed
    assert fill.ts_init == early_init * MS and 420 * MS < 450 * MS


@pytest.mark.parametrize(("event_ts", "rejected"), [(449, False), (450, True)])
def test_an_order_joins_the_book_before_the_event_that_reaches_it_is_applied(event_ts, rejected):
    """A post-only bid at 10.1 meets an ask of 10.1.  The ask moves to 10.2 at the exchange: an
    event stamped 449 ms is older than the order (450 ms) and is applied first, so the order
    finds no cross; the event stamped 450 ms reaches it, so it is checked against the book as it
    stood just before."""
    rt, probe, _ = build(latency_ns=50 * MS)
    feed(rt, q(0, 300), q(100, 400))
    cid = rt.submit_order(
        "probe", A, Side.BUY, D(1), "limit", D("10.1"), "gtc", spec=OrderSpec(post_only=True)
    )
    feed(rt, q(event_ts, 700, ask="10.2"), q(460, 710, ask="10.2"))
    assert (probe.states(cid)[-1] is S.REJECTED) is rejected
    if rejected:
        assert "post-only" in probe.orders[-1].reason


def test_an_order_keeps_its_reports_in_order_when_tied_alarms_fire_newest_first():
    """The ACCEPTED and the post-only REJECTED of one order are due at one instant.  A wall clock
    (asyncio) does not fire tied alarms in the order they were set; the runtime must still hear
    ACCEPTED first, or it refuses ``rejected -> accepted`` and keeps a wrong state."""
    rt, probe, _ = build(latency_ns=50 * MS, response_latency_ns=20 * MS)
    rt.clock._seq = itertools.count(0, -1)  # tied alarms fire newest first
    feed(rt, q(0, 0), q(100, 100))  # a feed without lag: both reports wait out the response
    cid = rt.submit_order(
        "probe", A, Side.BUY, D(1), "limit", D("10.1"), "gtc", spec=OrderSpec(post_only=True)
    )
    feed(rt, q(150, 150, ask="10.2"), q(160, 160, ask="10.2"), q(2000, 2000))
    assert probe.states(cid) == [S.SUBMITTED, S.ACCEPTED, S.REJECTED]


def test_a_quiet_market_still_acknowledges_at_the_bounded_fallback():
    rt, probe, _ = build(latency_ns=50 * MS, response_latency_ns=20 * MS)
    feed(rt, q(0, 300), q(100, 400))  # the feed runs 300 ms late
    cid = send_buy(rt)
    feed(rt, q(1000, 1000, instrument="X:B"))  # no event of A after the order: time just passes
    ack = accepted(probe, cid)
    assert ack.ts_event == 450 * MS  # the exchange time of the arrival
    assert ack.ts_init == (400 + 50 + 300) * MS  # now + entry + the instrument's feed lag
    assert probe.states(cid) == [S.SUBMITTED, S.ACCEPTED]
    assert not probe.fills


def test_a_lag_free_feed_acknowledges_when_the_order_arrives():
    rt, probe, _ = build(latency_ns=50 * MS, response_latency_ns=20 * MS)
    feed(rt, q(0, 0), q(100, 100))
    cid = send_buy(rt)
    feed(rt, q(1000, 1000, instrument="X:B"))
    ack = accepted(probe, cid)
    assert (ack.ts_event, ack.ts_init) == (150 * MS, 170 * MS)  # 100 + 50 entry, + 20 response


# -- cancel and modify -------------------------------------------------------------------------


def _resting(match_clock, **kw):
    rt, probe, venue = build(match_clock, latency_ns=50 * MS, **kw)
    feed(rt, q(0, 300), q(100, 400))
    cid = send_buy(rt)
    feed(rt, q(500, 800), q(600, 900))
    assert probe.states(cid)[-1] is S.ACCEPTED
    return rt, probe, venue, cid


def test_a_cancel_leaves_the_order_fillable_by_events_before_its_exchange_arrival():
    """Cancel sent at 900 ms with 50 ms entry latency reaches the exchange at 950 ms.  A trade
    stamped 940 ms is delivered at 1240 ms (before the venue could apply the cancel): it fills."""
    rt, probe, _, cid = _resting("exchange")
    rt.cancel_order(cid, "probe")
    feed(rt, t(940, 1240, "9.9"), q(1000, 1300))
    (fill,) = probe.fills
    assert fill.ts_event == 940 * MS and fill.client_order_id == cid
    assert probe.states(cid)[-1] is S.FILLED and S.CANCELED not in probe.states(cid)
    assert any("cancel ignored" in e.message for e in probe.logs)  # the race was lost, as in life


def test_a_cancel_that_lost_the_race_is_reported_one_response_latency_after_the_exchange_saw_it():
    """Like every other report, the notice reaches the runtime after the response latency, behind
    the order's own fill report (a request reject in the tick simulator does the same)."""
    rt, probe, _ = build(latency_ns=50 * MS, response_latency_ns=20 * MS)
    feed(rt, q(0, 0), q(100, 100))
    cid = send_buy(rt)  # reaches the exchange at 150 ms
    feed(rt, q(200, 200), t(250, 250, "9.9"))  # filled at 250 ms, reported at 270 ms
    rt.cancel_order(cid, "probe")  # sent at 250 ms: the exchange sees it at 300 ms
    feed(rt, q(400, 400))
    (note,) = [e for e in probe.logs if "cancel ignored" in e.message]
    assert (note.ts_event, note.ts_init) == (300 * MS, 320 * MS)
    assert probe.states(cid)[-1] is S.FILLED


def test_arrival_mode_cancels_before_the_late_trade_can_fill():
    rt, probe, _, cid = _resting("arrival")
    rt.cancel_order(cid, "probe")
    feed(rt, t(940, 1240, "9.9"), q(1000, 1300))
    assert not probe.fills and probe.states(cid)[-1] is S.CANCELED


def test_a_cancel_applies_on_the_first_event_at_or_after_its_exchange_arrival():
    rt, probe, _, cid = _resting("exchange")
    rt.cancel_order(cid, "probe")
    feed(rt, q(955, 1245), t(970, 1255, "9.9"))  # the quote carries the cancel's exchange time
    assert not probe.fills
    cancel = next(o for o in probe.orders if o.state is S.CANCELED)
    assert cancel.ts_event == 950 * MS and cancel.ts_init == 1245 * MS
    assert probe.states(cid)[-1] is S.CANCELED


def test_a_cancel_in_a_quiet_market_applies_at_the_fallback_and_no_fill_follows():
    rt, probe, _, cid = _resting("exchange")
    rt.cancel_order(cid, "probe")  # fallback: 900 + 50 + 300 ms
    feed(rt, q(0, 1500, instrument="X:B"))
    assert probe.states(cid)[-1] is S.CANCELED
    cancel = next(o for o in probe.orders if o.state is S.CANCELED)
    assert cancel.ts_event == 950 * MS and cancel.ts_init == 1250 * MS
    feed(rt, t(940, 1600, "9.9"))  # an event that left the exchange before the cancel, very late
    assert not probe.fills  # never a fill after a CANCELED


def test_a_modify_takes_effect_at_its_exchange_arrival_too():
    """The old price still fills a trade stamped before the amendment reached the exchange."""
    rt, probe, _, cid = _resting("exchange")
    assert rt.modify_order(cid, "probe", price=D(9))
    feed(rt, t(940, 1240, "9.95"), q(1000, 1300))
    (fill,) = probe.fills
    assert fill.price == D(10) and fill.ts_event == 940 * MS
    rt2, probe2, _, cid2 = _resting("arrival")
    assert rt2.modify_order(cid2, "probe", price=D(9))
    feed(rt2, t(940, 1240, "9.95"), q(1000, 1300))
    assert not probe2.fills  # 9.95 is not through the amended 9


# -- reports are causal -------------------------------------------------------------------------


def test_a_report_is_never_heard_before_its_exchange_time_plus_the_response_latency():
    rt, probe, _ = build(latency_ns=50 * MS, response_latency_ns=500 * MS)
    feed(rt, q(0, 300), q(100, 400))
    cid = send_buy(rt)
    feed(rt, t(500, 800, "9.9"))  # fill stamped 500, heard at max(800, 500 + 500) = 1000
    assert not probe.fills
    feed(rt, q(900, 1100, instrument="X:B"))
    (fill,) = probe.fills
    assert fill.ts_event == 500 * MS and fill.ts_init == 1000 * MS
    ack = accepted(probe, cid)
    assert ack.ts_event == 450 * MS and ack.ts_init == 950 * MS  # fallback 750; 450 + 500 later
    states = [(o.state, o.ts_init) for o in probe.orders if o.client_order_id == cid]
    assert [ts for _, ts in states] == sorted(ts for _, ts in states)


def _tape_with_cancels(match_clock, lag_ms):
    """A maker quoting against a book that trails by ``lag_ms``: every report in event order."""
    market = _rules()
    rt = Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(
            lambda _i: market,
            latency_ns=100 * MS,
            response_latency_ns=60 * MS,
            match_clock=match_clock,
        ),
        initial_cash=D(1_000_000),
    )
    sink = MemorySink()
    Recorder(sink, list(EVENT_TYPES)).attach(rt.bus)
    rt.add_strategy(_maker())
    rt.start(0)
    for event in _lead_lag_tape(lag_ms):
        rt.process([event])
    return sink.events


def test_no_fill_ever_follows_a_cancelled_report_for_the_same_order():
    for mode in MODES:
        ended: set[str] = set()
        for event in _tape_with_cancels(mode, 300):
            if isinstance(event, OrderEvent) and event.state is S.CANCELED:
                ended.add(event.client_order_id)
            if isinstance(event, FillEvent):
                assert event.client_order_id not in ended, mode


# -- the lead-lag tape: arrival mode gives free fills --------------------------------------------


def _rules() -> MarketRules:
    return MarketRules(
        id="t.xs1",
        name="t",
        currency="USD",
        calendar=TradingCalendar("always", UTC, ()),
        ticks=TickLadder.flat("0.1"),
        lot_size=D("0.001"),
        fees=FeeSchedule(commission_bps=D(5), maker_bps=D(1)),
    )


TRADED, REF = "HL:T", "BN:R"


def _maker() -> CrossVenueMaker:
    return CrossVenueMaker(
        "xv",
        instrument=TRADED,
        reference=REF,
        half_spread_bps="5",
        quote_size="0.5",
        max_position="3",
        skew_bps="0",
        warmup_s=1.0,
        requote_ticks=1,
        max_ref_age_s=0,
        report_s=0,
    )


def _quote(ev_ns, init_ns, instrument, mid, half=0.1):
    return QuoteTick(
        ts_event=ev_ns,
        ts_init=init_ns,
        instrument=instrument,
        bid=D(str(round(mid - half, 1))),
        bid_size=D(5),
        ask=D(str(round(mid + half, 1))),
        ask_size=D(5),
    )


def _lead_lag_tape(lag_ms, cycles=10):
    """The reference moves at ``b`` and the traded book follows 50 ms later on the exchange; the
    traded feed reaches the node ``lag_ms`` after it happened, the reference feed at once.  A
    print at ``b + 50 ms`` sweeps the quotes that were already up before our new ones could have
    arrived (100 ms entry latency); one at ``b + 300 ms`` is a fair fill for them."""
    lag = lag_ms * MS
    events = [_quote(0, 0, REF, 1000.0), _quote(0, lag, TRADED, 1000.0)]
    for k in range(cycles):
        b = round((2 + 3 * k) * SEC)
        down = k % 2 == 0
        ref_mid, t_mid = (990.0, 990.0) if down else (1010.0, 1010.0)
        sweep = "989.0" if down else "1011.0"
        side_cycle = [
            (b, b, _quote(b, b, REF, ref_mid)),
            (b + 50 * MS, b + 50 * MS + lag, _quote(b + 50 * MS, b + 50 * MS + lag, TRADED, t_mid)),
            (
                b + 50 * MS,
                b + 50 * MS + lag,
                TradeTick(
                    ts_event=b + 50 * MS,
                    ts_init=b + 50 * MS + lag,
                    instrument=TRADED,
                    price=D(sweep),
                    size=D(10),
                ),
            ),
            (
                b + 300 * MS,
                b + 300 * MS + lag,
                TradeTick(
                    ts_event=b + 300 * MS,
                    ts_init=b + 300 * MS + lag,
                    instrument=TRADED,
                    price=D(sweep),
                    size=D(10),
                ),
            ),
            (
                b + 1500 * MS,
                b + 1500 * MS,
                _quote(b + 1500 * MS, b + 1500 * MS, REF, 1000.0),
            ),
            (
                b + 1550 * MS,
                b + 1550 * MS + lag,
                _quote(b + 1550 * MS, b + 1550 * MS + lag, TRADED, 1000.0),
            ),
        ]
        events += [e for _, _, e in side_cycle]
    events.sort(key=lambda e: e.ts_init)  # a stable sort: the runtime sees arrival order
    return events


def _impossible_fills(match_clock, lag_ms):
    market = _rules()
    venue = SimulatedVenue(lambda _i: market, latency_ns=100 * MS, match_clock=match_clock)
    rt = Runtime(rules=lambda _i: market, venue=venue, initial_cash=D(1_000_000))
    sink = MemorySink()
    Recorder(sink, list(EVENT_TYPES)).attach(rt.bus)
    rt.add_strategy(_maker())
    rt.start(0)
    tape = _lead_lag_tape(lag_ms)
    traded = {e.ts_init: e.ts_event for e in tape if e.instrument == TRADED}
    for event in tape:
        rt.process([event])
    sent = {
        e.client_order_id: e.ts_init
        for e in sink.events
        if isinstance(e, OrderEvent) and e.state is S.SUBMITTED
    }
    fills = [e for e in sink.events if isinstance(e, FillEvent)]
    impossible = []
    for fill in fills:
        trigger = traded.get(fill.ts_init)
        assert trigger is not None, "every fill of this tape comes from a traded-feed event"
        reaches_exchange = sent[fill.client_order_id] + 100 * MS
        if trigger < reaches_exchange:
            impossible.append(fill)
        if match_clock == "exchange":
            assert fill.ts_event == trigger >= reaches_exchange
    return fills, impossible, venue


def test_a_lagging_traded_feed_gives_the_arrival_clock_fills_that_cannot_happen():
    fills, impossible, _ = _impossible_fills("arrival", 300)
    assert fills and impossible  # the new quotes are hit by prints from before they existed


def test_every_fill_on_the_exchange_clock_comes_from_an_event_after_the_order_arrived():
    fills, impossible, venue = _impossible_fills("exchange", 300)
    assert fills and not impossible  # (the helper also asserts the stamp of each fill)
    stats = venue.feed_lag()[TRADED]
    assert stats["min_ns"] == 300 * MS and stats["p99_ns"] == 300 * MS and stats["negative"] == 0
    assert stats["count"] == 41 and venue.feed_lag()[REF]["p99_ns"] == 0


def test_on_a_tape_without_lag_both_clocks_give_the_same_session():
    """``ts_event == ts_init``: nothing to correct, so the result must not depend on the mode."""
    runs = {}
    for mode in MODES:
        runs[mode] = [
            (type(e).__name__, e.ts_event, e.ts_init, e.client_order_id, getattr(e, "state", None))
            + (getattr(e, "price", None), getattr(e, "quantity", None))
            for e in _tape_with_cancels(mode, 0)
            if isinstance(e, OrderEvent | FillEvent)
        ]
    assert runs["exchange"] == runs["arrival"]
    assert any(row[0] == "FillEvent" for row in runs["exchange"])


def _random_session(match_clock, seed):
    rnd = random.Random(seed)
    market = _rules()
    rt = Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(
            lambda _i: market,
            latency_ns=30 * MS,
            response_latency_ns=20 * MS,
            match_clock=match_clock,
        ),
        initial_cash=D(1_000_000),
    )
    sink = MemorySink()
    Recorder(sink, ["order", "fill"]).attach(rt.bus)
    rt.add_strategy(_maker())
    rt.start(0)
    ref = 1000.0
    for i in range(500):
        ts = i * 100 * MS
        ref += rnd.choice((-0.3, -0.1, 0.0, 0.1, 0.3))
        rt.process([_quote(ts, ts, REF, ref)])
        rt.process([_quote(ts + 30 * MS, ts + 30 * MS, TRADED, ref - 0.2)])  # trails in price only
        if rnd.random() < 0.5:
            price = round(ref - 0.2 + rnd.choice((-0.6, -0.3, 0.0, 0.3, 0.6)), 1)
            rt.process(
                [
                    TradeTick(
                        ts_event=ts + 60 * MS,
                        ts_init=ts + 60 * MS,
                        instrument=TRADED,
                        price=D(str(price)),
                        size=D("0.7"),
                    )
                ]
            )
    return [
        (type(e).__name__, e.ts_event, e.ts_init, e.client_order_id, str(getattr(e, "state", "")))
        + (str(getattr(e, "price", "")), str(getattr(e, "quantity", "")))
        for e in sink.events
    ]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_random_lag_free_session_is_identical_in_both_modes(seed):
    exchange, arrival = _random_session("exchange", seed), _random_session("arrival", seed)
    assert exchange == arrival
    assert any(row[0] == "FillEvent" for row in exchange)


def test_bar_fills_do_not_depend_on_the_match_clock():
    results = []
    for mode in MODES:
        rt, probe, _ = build(mode, latency_ns=5, queue="back")
        bars = [
            BarEvent(
                ts_event=ts,
                ts_init=ts,
                instrument=A,
                interval="1d",
                open=D(o),
                high=D(h),
                low=D(low),
                close=D(c),
                volume=D(1000),
            )
            for ts, o, h, low, c in (
                (10, "100", "101", "99", "100"),
                (20, "100", "101", "99.5", "100"),
                (30, "99", "99.5", "97", "98"),
            )
        ]
        rt.process([bars[0]])
        rt.submit_order("probe", A, Side.BUY, D(1), "limit", D(98), "gtc")
        rt.submit_order("probe", A, Side.BUY, D(1), "market", None, "gtc")
        rt.process([bars[1]])
        rt.process([bars[2]])
        results.append(
            [(f.price, f.quantity, f.liquidity, f.ts_event, f.ts_init) for f in probe.fills]
        )
    assert results[0] == results[1] and len(results[0]) == 2


def test_a_modify_processed_after_a_fill_stamped_ahead_of_the_local_clock_keeps_its_quantity():
    """The local clock is 60 ms behind: a fill is stamped 80 ms while the node reads 20 ms, and a
    modify sent at 22 ms reaches the venue after that fill.  Its reports must not be dated before
    the fill's, or the OMS keeps the old quantity and the next fill overfills the order."""
    rt, probe, _ = build(latency_ns=0)
    feed(rt, q(0, 0, bid="9.9"))
    cid = send_buy(rt, qty=3)  # inside the spread: nothing ahead of it
    feed(rt, t(80, 20, "10", "2"))
    feed(rt, q(81, 22, bid="9.9"))
    rt.modify_order(cid, quantity=D(4), strategy_id="probe")
    feed(rt, t(100, 100, "10", "2"))
    assert [f.quantity for f in probe.fills] == [D(2), D(2)]
    order = rt.oms.get(cid)
    assert (order.quantity, order.state) == (D(4), S.FILLED)


# -- the clock offset ----------------------------------------------------------------------------


def test_a_host_clock_behind_the_exchange_is_corrected_by_clock_offset_ns():
    """The host clock is 140 ms behind: events carry ``ts_init = ts_event - 100 ms`` although they
    took 40 ms to arrive.  With the offset the venue knows the true lag and places the order at
    ``t + entry + offset`` on the exchange clock."""
    rt, probe, venue = build(latency_ns=50 * MS, clock_offset_ns=140 * MS)
    feed(rt, q(1000, 900), q(1010, 910))
    cid = send_buy(rt)  # local 910 ms -> exchange time 910 + 50 + 140 = 1100 ms
    feed(rt, t(1090, 980, "9.9"))  # happened before the order got there
    assert not probe.fills
    feed(rt, t(1110, 1000, "9.9"))
    (fill,) = probe.fills
    assert fill.ts_event == 1110 * MS and fill.ts_init == 1000 * MS
    assert accepted(probe, cid).ts_event == 1100 * MS
    stats = venue.feed_lag()[A]
    assert stats["negative"] == 0 and stats["min_ns"] == 30 * MS


def test_feed_lag_counts_a_slow_host_clock_as_negative_lag():
    rt, _, venue = build()
    feed(rt, q(1000, 900), q(1010, 910), q(1020, 1060))
    stats = venue.feed_lag()[A]
    assert stats == {
        "count": 3,
        "negative": 2,
        "min_ns": -100 * MS,
        "median_ns": -100 * MS,
        "p99_ns": 40 * MS,
    }


def test_the_match_clock_and_offset_are_validated():
    rules = market_rules()
    with pytest.raises(ValueError, match="match_clock"):
        SimulatedVenue(lambda _i: rules, match_clock="wall")
    with pytest.raises(ValueError, match="clock_offset_ns"):
        SimulatedVenue(lambda _i: rules, clock_offset_ns=1.5)  # type: ignore[arg-type]


# -- feed-lag statistics -------------------------------------------------------------------------


def test_feed_lag_statistics_are_exact_for_a_small_sample():
    lag = FeedLag()
    for value in (5, -3, 10, 20, 100):
        lag.add(value)
    assert lag.summary() == {
        "count": 5,
        "negative": 1,
        "min_ns": -3,
        "median_ns": 10,
        "p99_ns": 100,
    }
    assert lag.bound == 100


def test_the_fallback_bound_covers_only_the_last_thousand_events_and_is_never_negative():
    lag = FeedLag()
    assert lag.bound == 0
    lag.add(-50)
    assert lag.bound == 0
    lag.add(900)
    for _ in range(999):
        lag.add(10)
    assert lag.bound == 900  # still inside the window
    lag.add(10)
    assert lag.bound == 10  # the 900 left it
    assert lag.summary()["count"] == 1002 and lag.summary()["negative"] == 1


def test_the_node_summary_carries_the_feed_lag_of_every_instrument():
    from test_runtime_node import RULES, BuyOnce

    events = [
        QuoteTick(
            ts_event=i * 10 * MS,
            ts_init=i * 10 * MS + 25 * MS,
            instrument="FAKE:A",
            bid=D("99.9"),
            bid_size=D(10),
            ask=D("100.1"),
            ask_size=D(10),
        )
        for i in range(4)
    ]
    cfg = {"mode": "backtest", "strategies": [{"name": "buy_once", "instruments": ["FAKE:A"]}]}
    from vietquant.runtime import strategy as module

    module.register_strategy("buy_once", BuyOnce)
    try:
        result = TradingNode(cfg, rules={"*": RULES}, events=events).run()
    finally:
        module.STRATEGIES.pop("buy_once", None)
    assert result.summary()["feed_lag"] == {
        "FAKE:A": {
            "count": 4,
            "negative": 0,
            "min_ns": 25 * MS,
            "median_ns": 25 * MS,
            "p99_ns": 25 * MS,
        }
    }
    assert "feed_lag" not in NodeResult("backtest", 0).summary()  # nothing measured: no key


def test_node_venue_options_reach_the_venue_and_are_validated():
    base = {"mode": "backtest", "strategies": []}
    node = TradingNode(
        {**base, "venue": {"type": "sim", "match_clock": "arrival", "clock_offset_ns": -5}},
        rules={"*": market_rules()},
        events=[],
    )
    assert node.runtime.venue.match_clock == "arrival"
    assert node.runtime.venue.clock_offset_ns == -5
    default = TradingNode(
        {**base, "venue": {"type": "sim"}}, rules={"*": market_rules()}, events=[]
    )
    assert default.runtime.venue.match_clock == "exchange"
    assert default.runtime.venue.clock_offset_ns == 0
    from vietquant.runtime.nodeconfig import NodeConfigError

    for venue, message in (
        ({"match_clock": "wall"}, "match_clock"),
        ({"clock_offset_ns": 1.5}, "clock_offset_ns"),
        ({"clock_offset_ns": True}, "clock_offset_ns"),
    ):
        with pytest.raises(NodeConfigError, match=message):
            TradingNode(
                {**base, "venue": {"type": "sim", **venue}}, rules={"*": market_rules()}, events=[]
            )


# -- XS-5: the queue unit follows the lot --------------------------------------------------------


def _queue_fill(lot, queue_unit=None, ahead="0.3", printed="0.6", qty="0.1"):
    rules = market_rules(lot_size=Decimal(lot))
    kw = {} if queue_unit is None else {"queue_unit": Decimal(queue_unit)}
    rt, probe, _ = build(rules=rules, queue="back", **kw)
    feed(rt, q(1, 1, bid="10", bid_size=ahead, ask="10.1", ask_size=1))
    send_buy(rt, qty)
    feed(rt, t(2, 2, "10", printed))
    return [f.quantity for f in probe.fills]


def test_a_btc_like_lot_counts_the_queue_in_lots_by_default():
    # 0.3 BTC ahead, a 0.6 BTC print at our price: 0.3 BTC reach us
    assert _queue_fill("0.00001") == [D("0.1")]


def test_an_explicit_queue_unit_still_overrides_the_lot():
    assert _queue_fill("0.00001", queue_unit="1") == []  # whole coins: 0.3 ahead, 0.6 printed
    assert _queue_fill("0.00001", queue_unit="0.00001") == [D("0.1")]


def test_share_markets_keep_a_queue_unit_of_one_share():
    # lot 100: 150 shares ahead, a 200-share print: floor(50 + 0.5) = 50 shares reach us
    assert _queue_fill("100", ahead="150", printed="200", qty="100") == [D(50)]
    # a unit of one lot would have rounded the same queue differently (1.5 / 2 lots)
    assert _queue_fill("100", queue_unit="100", ahead="150", printed="200", qty="100") == [D(100)]


def test_a_lot_of_one_keeps_the_unit_of_one():
    assert _queue_fill("1", ahead="3", printed="5", qty="4") == [D(2)]


# -- the end of the data and zero latency -------------------------------------------------------


def test_a_fill_made_at_the_last_event_is_delivered_after_the_data_ends():
    """The last event of the tape fills the resting bid; its report is due 300 ms later, after
    the data: the run goes on to it, so the strategy, the account and the result see the fill."""
    from test_runtime_node import BuyOnce

    rules = market_rules()
    venue = SimulatedVenue(
        lambda _i: rules, latency_ns=50 * MS, response_latency_ns=300 * MS, queue="front"
    )
    rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(1_000_000))
    buyer = BuyOnce("b", (A,), kind="limit", price="10")
    rt.add_strategy(buyer)
    rt.run([q(0, 0), q(100, 100), t(200, 200, "9.9")])
    (fill,) = buyer.fills
    assert (fill.price, fill.ts_event, fill.ts_init) == (D(10), 200 * MS, 500 * MS)
    assert rt.accounting.quantity(A) == D(1) and rt.clock.now_ns == 500 * MS
    assert venue.reports_due() is None


def test_a_feedback_loop_at_zero_latency_stops_the_run_with_an_error(monkeypatch):
    """At zero latency the venue reports a fill while it applies the quote that caused it, before
    the cache holds that quote.  A maker that re-quotes on the report (count_resting) with no
    hold-off after a rejection (retry_s 0) prices against the previous quote, and the venue
    rejects its post-only bid at once, again and again: the bus stops the run instead of hanging."""
    from vietquant.runtime.bus import Bus

    monkeypatch.setattr(Bus, "max_cascade", 10_000)
    T, R = "HL:T", "BN:R"
    rules = market_rules(ticks=TickLadder.flat("0.1"), lot_size=D("0.001"))

    def quote(ms, instrument, bid, ask):
        return QuoteTick(
            ts_event=ms * MS,
            ts_init=ms * MS,
            instrument=instrument,
            bid=D(bid),
            bid_size=D("0.02"),
            ask=D(ask),
            ask_size=D("0.02"),
        )

    events = [
        quote(0, T, "1000.0", "1000.2"),
        quote(0, R, "1000.0", "1000.2"),
        quote(110, T, "1000.0", "1000.2"),
        quote(200, T, "999.4", "999.8"),  # through the resting bid
    ]

    def run(retry_s):
        venue = SimulatedVenue(lambda _i: rules, queue="risk_averse", queue_unit=D("0.001"))
        rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(1_000_000))
        maker = CrossVenueMaker(
            "xv",
            (T, R),
            instrument=T,
            reference=R,
            half_spread_bps="0.3",
            quote_size="0.005",
            max_position="0.02",
            skew_bps="0",
            warmup_s=0.1,
            requote_ticks=1,
            max_ref_age_s=0,
            timer_ms=1e7,
            report_s=0,
            retry_s=retry_s,
            count_resting=True,
        )
        rt.add_strategy(maker)
        rt.run(events)
        return maker

    with pytest.raises(RuntimeError, match="keeps reacting to the events it causes"):
        run(retry_s=0)
    maker = run(retry_s=1)  # the default hold-off ends the loop after one rejection
    assert (maker.fills, maker.rejected) == (1, 1)
