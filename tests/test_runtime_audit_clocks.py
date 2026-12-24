"""The session audit judges a fill on the clock the venue matched on: ``ts_event`` of the market
data ("exchange") or ``ts_init`` ("arrival"), whatever order one instant's events come in."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal as D

import pytest

from vietquant.core.domain import Side
from vietquant.runtime.audit import audit_events, options_from_config
from vietquant.runtime.events import (
    AccountEvent,
    FillEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    TradeTick,
)

A = "X:A"
REF = "X:REF"
S = 1_000_000_000
MS = 1_000_000
LAG = 30 * MS  # the local clock hears a market event this long after the exchange stamp


def quote(at, bid="99", ask="101", instrument=A, lag=LAG):
    return QuoteTick(ts_event=at, ts_init=at + lag, instrument=instrument, bid=D(bid),
                     bid_size=D(5), ask=D(ask), ask_size=D(5))  # fmt: skip


def trade(at, price, lag=LAG):
    return TradeTick(ts_event=at, ts_init=at + lag, instrument=A, price=D(price), size=D(5),
                     aggressor=Side.SELL)  # fmt: skip


def order(ts_event, ts_init, state=OrderState.ACCEPTED, cid="c1", price="100", quantity="2"):
    return OrderEvent(ts_event=ts_event, ts_init=ts_init, client_order_id=cid, instrument=A,
                      state=state, side=Side.BUY, quantity=D(quantity), order_type="limit",
                      price=D(price), venue_order_id="v")  # fmt: skip


def acked(ts_event, ts_init, **more):
    return [
        order(ts_event, ts_init, OrderState.SUBMITTED, **more),
        order(ts_event, ts_init, **more),
    ]


def fill(ts_event, ts_init, price="100", quantity="1", cid="c1", liquidity="maker", **more):
    return FillEvent(ts_event=ts_event, ts_init=ts_init, client_order_id=cid, instrument=A,
                     side=Side.BUY, price=D(price), quantity=D(quantity), liquidity=liquidity,
                     **more)  # fmt: skip


def position(ts, quantity, instrument=A):
    return PositionEvent(ts_event=ts, ts_init=ts, instrument=instrument, quantity=D(quantity),
                         average_price=D(100), settled=D(quantity))  # fmt: skip


def session(clock, price="100", **more):
    """A resting buy at 100 filled by a print at 100, stamped on ``clock``."""
    t = 10 * S
    heard = t + LAG
    stamp = t if clock == "exchange" else heard
    return [
        quote(S),
        *acked(S + LAG, S + LAG),
        trade(t, "100"),
        fill(stamp, heard, price=price, **more),
        order(stamp, heard, OrderState.PARTIALLY_FILLED),
        position(heard, "1"),
    ]


def failed(report):
    return {c.name for c in report.checks if not c.ok}


@pytest.mark.parametrize("clock", ["exchange", "arrival"])
@pytest.mark.parametrize("given", [True, False])
def test_a_fill_is_judged_on_the_clock_it_was_stamped_on(clock, given):
    report = audit_events(session(clock), match_clock=clock if given else None)
    assert report.ok, report.format_text()
    assert report.stats["match_clock"] == clock


@pytest.mark.parametrize("clock", ["exchange", "arrival"])
def test_the_other_clock_does_not_explain_a_fill_when_the_clock_is_named(clock):
    other = "arrival" if clock == "exchange" else "exchange"
    assert failed(audit_events(session(clock), match_clock=other)) == {"fill_market"}


@pytest.mark.parametrize("clock", ["exchange", "arrival"])
def test_a_price_the_market_never_showed_is_reported_on_both_clocks(clock):
    report = audit_events(session(clock, price="99.5"))
    assert failed(report) == {"fill_market"}


@pytest.mark.parametrize("clock", ["exchange", "arrival"])
def test_one_clock_is_taken_for_the_whole_recording(clock):
    """A fill that only the other clock explains is reported, not excused by a second clock."""
    events = session(clock)
    heard = 20 * S + LAG
    other = heard if clock == "exchange" else 20 * S
    events += [trade(20 * S, "100"), fill(other, heard)]  # only the other clock explains it
    events += [
        trade(30 * S, "100"),
        fill(30 * S + (0 if clock == "exchange" else LAG), 30 * S + LAG),
    ]
    report = audit_events(events)
    assert report.stats["match_clock"] == clock
    assert next(c for c in report.checks if c.name == "fill_market").violations == 1


def test_the_config_names_the_clock():
    assert options_from_config({"venue": {"match_clock": "arrival"}})["match_clock"] == "arrival"
    assert "match_clock" not in options_from_config({"venue": {"type": "sim"}})


def test_a_market_event_that_arrives_after_the_brokers_fill_report_backs_it():
    t = 10 * S
    events = [quote(S), *acked(S, S + LAG), fill(t, t + 5 * MS), trade(t, "100")]
    assert audit_events(events).ok
    late = [*events[:-1], trade(t + MS, "100")]
    assert failed(audit_events(late)) == {"fill_market"}


@pytest.mark.parametrize("clock", ["exchange", "arrival"])
def test_a_taker_fill_takes_the_touch_standing_when_it_arrived(clock):
    """A marketable order reaching a quiet market fills against the last quote: no event carries
    its stamp.  A maker fill needs one."""
    t = 30 * S
    taken = fill(t, t, price="101", liquidity="taker")
    events = [quote(S), *acked(t, t, price="101"), taken]
    assert audit_events(events, match_clock=clock).ok
    rested = [*events[:-1], replace(taken, liquidity="maker")]
    assert failed(audit_events(rested, match_clock=clock)) == {"fill_market"}
    through = [*events[:-1], replace(taken, price=D("100.5"))]
    assert failed(audit_events(through, match_clock=clock)) == {"fill_market"}


def test_events_of_one_instant_are_judged_together():
    """A recording's files are merged by ``ts_init`` alone: at one instant the fill can come
    before the acknowledgement, and a submission before the quote that triggered it."""
    t = 10 * S
    events = [
        fill(t - LAG, t),
        order(t - LAG, t, OrderState.SUBMITTED),
        order(t - LAG, t),
        trade(t - LAG, "100"),
    ]
    assert audit_events(events).ok
    never = [fill(t - LAG, t), trade(t - LAG, "100"), order(t, t + MS, OrderState.SUBMITTED)]
    assert "fill_has_order" in failed(audit_events(never))
    quiet = [quote(S, instrument=REF), order(t, t, OrderState.SUBMITTED),
             quote(t - LAG, "100", "102", instrument=REF)]  # fmt: skip
    options = {"references": {A: REF}, "max_ref_age_s": 2.0}
    assert audit_events(quiet, **options).ok
    assert failed(audit_events(quiet[:2], **options)) == {"reference_age"}


def test_a_position_follows_each_fill_of_one_instant():
    t = 10 * S
    events = [
        quote(S),
        *acked(S, S + LAG),
        *acked(S, S + LAG, cid="c2"),
        trade(t, "100"),
        fill(t, t + LAG),
        fill(t, t + LAG, cid="c2"),
        position(t + LAG, "1"),
        position(t + LAG, "2"),
    ]
    assert audit_events(events).ok
    assert failed(audit_events([*events[:-1], position(t + LAG, "3")])) == {"position"}
    assert failed(audit_events(events[:-1])) == {"position"}  # the second fill never booked


def test_a_fill_at_the_price_before_an_amendment_of_the_same_instant():
    t = 10 * S
    events = [quote(S), *acked(S, S + LAG), trade(t, "100"), fill(t, t + LAG),
              order(t, t + LAG, price="98")]  # fmt: skip
    assert audit_events(events).ok
    later = [quote(S), *acked(S, S + LAG), order(S + MS, S + 2 * LAG, price="98"),
             trade(t, "100"), fill(t, t + LAG)]  # fmt: skip
    assert failed(audit_events(later)) == {"fill_price"}


@pytest.mark.parametrize("clock", ["exchange", "arrival"])
def test_markouts_are_measured_from_the_fill_on_its_clock(clock):
    """The mid one second after the fill: on a lagging feed the two clocks disagree on which
    quotes that is."""
    lag = 2 * S
    t = 10 * S
    stamp = t if clock == "exchange" else t + lag
    events = [
        *acked(S, S),
        trade(t, "100", lag=lag),
        fill(stamp, t + lag),
        quote(t + S // 2, "101", "101", lag=lag),  # within a second on both clocks
        quote(t + 3 * S // 2, "103", "103", lag=lag),
        quote(t + 5 * S, "103", "103", lag=lag),
    ]
    report = audit_events(events, match_clock=clock)
    assert report.stats["markout_1s_bps"]["mean"] == pytest.approx(100.0)


def booked(*fills, clock_ack=S, price="100"):
    """A buy order acknowledged at ``clock_ack``, a print at each fill's time, and the fills."""
    events = [*acked(clock_ack, clock_ack, price=price)]
    for f in fills:
        events += [trade(f.ts_event, str(f.price), lag=f.ts_init - f.ts_event), f]
    return events


def test_while_a_position_is_due_only_it_is_accepted():
    t = 10 * S
    buy, sell = fill(t, t), fill(t, t, cid="c2")
    sell = replace(sell, side=Side.SELL)
    ack = [replace(e, side=Side.SELL) for e in acked(S, S, cid="c2")]
    events = [*acked(S, S), *ack, trade(t, "100", lag=0), buy, sell]
    assert audit_events([*events, position(t, "1"), position(t, "0")]).ok
    report = audit_events([*events, position(t, "0"), position(t, "0")])
    assert failed(report) == {"position"}
    # a release of settled shares carries the old quantity and may come first
    release = replace(position(t, "0"), settled=D(1))
    assert audit_events([*events, release, position(t, "1"), position(t, "0")]).ok


def test_every_filled_instrument_shows_a_position_when_the_ledger_recorded():
    t = 10 * S
    events = booked(fill(t, t))
    assert audit_events(events).ok  # a recording of orders and fills alone
    other = [*events, position(t, "0", instrument=REF)]
    assert failed(audit_events(other)) == {"position"}
    account = AccountEvent(ts_event=t, ts_init=t, currency="USD", cash=D(0), equity=D(0),
                           buying_power=D(0), margin_used=D(0))  # fmt: skip
    assert failed(audit_events([*events, account])) == {"position"}


@pytest.mark.parametrize(("ack", "stamp"), [(9 * S, 8 * S), (9 * S + 5 * MS, 9 * S + 4 * MS)])
def test_a_fill_stamped_before_its_acknowledgement(ack, stamp):
    events = [*acked(ack, ack), trade(stamp, "100", lag=ack - stamp), fill(stamp, ack)]
    assert failed(audit_events(events)) == {"fill_has_order"}


def test_a_brokers_coarse_fill_stamp_may_read_before_the_acknowledgement():
    ack, stamp = 9 * S + 500 * MS, 9 * S  # whole seconds: the fill's second
    events = [*acked(ack, ack), trade(stamp, "100", lag=S), fill(stamp, stamp + S)]
    assert audit_events(events).ok


def test_one_execution_booked_twice():
    t = 10 * S
    once = fill(t, t, trade_id="T1")
    events = booked(once)
    assert audit_events(events).ok
    assert audit_events([*events, replace(once, trade_id="T2")]).ok
    assert failed(audit_events([*events, once])) == {"fill_quantity"}


@pytest.mark.parametrize("change", [{"side": Side.SELL}, {"instrument": REF}])
def test_a_fill_on_another_side_or_instrument_than_its_order(change):
    t = 10 * S
    wrong = replace(fill(t, t), **change)
    print_ = replace(trade(t, "100", lag=0), instrument=wrong.instrument)
    assert failed(audit_events([*acked(S, S), print_, wrong])) == {"fill_has_order"}


def test_a_market_order_of_unstated_liquidity_takes_the_standing_quote():
    t = 30 * S
    events = [quote(S), *acked(t, t, price="101"), fill(t, t, price="101", liquidity="")]
    assert audit_events(events).ok


@pytest.mark.parametrize("clock", ["exchange", "arrival"])
def test_a_late_event_backs_the_waiting_fill_with_its_stamp_only(clock):
    """Several fills wait for their market events; each is matched by its own stamp."""
    stamps = [10 * S + k * MS for k in range(3)]
    events = [*acked(S, S, quantity="3"), *(fill(t, stamps[-1]) for t in stamps)]
    late = [replace(trade(t, "100", lag=0), ts_init=stamps[-1]) for t in stamps]
    assert audit_events(events + late, match_clock=clock).ok == (
        clock == "exchange" or len(set(stamps)) == 1
    )
    missing = audit_events(events + late[::2], match_clock="exchange")
    assert next(c for c in missing.checks if c.name == "fill_market").violations == 1


def test_a_fee_paid_in_a_holding_moves_that_position_and_no_cash():
    t = 10 * S
    events = [
        *acked(S, S),
        trade(t, "100"),
        fill(t, t + LAG, fee=D("0.1"), fee_instrument=A, fee_quantity=D("0.001")),
        position(t + LAG, "0.999"),
    ]
    assert audit_events(events).ok
    assert failed(audit_events([*events[:-1], position(t + LAG, "1")])) == {"position"}
