"""Simulated venue, exchange clock: a print and the book change of its block (one ``ts_event``).

An exchange stamps a print and the depth change it caused with the same time and delivers them as
separate messages, so either can reach the node first.  The tick simulator runs the print first
(``hft.data._trades_first``); so must the venue, or a queue the print exactly emptied is clamped by
the depth change first and the order behind it fills.  ``tests/test_hft_engine_parity.py`` holds
the two engines to the same fills on a whole tape; these tests pin the venue's own mechanics.
"""

from __future__ import annotations

from test_runtime_sim import A, D, market_rules
from test_simvenue_exchange_clock import MS, Probe, S, feed, q, send_buy, t

from vietquant.core.domain import Side
from vietquant.runtime.events import (
    BookDelta,
    BookLevel,
    BookSnapshot,
    InstrumentStatus,
    StatusEvent,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.venues.sim import SimulatedVenue

OTHER = "X:B"


def snapshot(ev, init, bids, asks, instrument=A):
    def levels(book):
        return tuple(BookLevel(price=D(p), size=D(s)) for p, s in book)

    return BookSnapshot(
        ts_event=ev * MS,
        ts_init=init * MS,
        instrument=instrument,
        bids=levels(bids),
        asks=levels(asks),
    )


def delta(ev, init, price, size, side=Side.BUY, instrument=A):
    return BookDelta(
        ts_event=ev * MS,
        ts_init=init * MS,
        instrument=instrument,
        side=side,
        price=D(price),
        size=D(size),
    )


def build(strategy=None, **venue_kw):
    rules = market_rules(lot_size=D(1))
    venue_kw.setdefault("latency_ns", 10 * MS)
    venue = SimulatedVenue(
        lambda _i: rules, match_clock="exchange", queue="risk_averse", queue_unit=D(1), **venue_kw
    )
    rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(1_000_000))
    probe = strategy or Probe((A, OTHER))
    rt.add_strategy(probe)
    if strategy is None:
        rt.start(0)
    return rt, probe


def resting_behind_five(rt, probe):
    """Bid 10 x 5 on the book, our 1-lot bid joined behind it (queue 5)."""
    feed(rt, snapshot(0, 0, [("10", 5)], [("10.1", 5)]))
    cid = send_buy(rt, qty=1, price="10")
    feed(rt, q(50, 50, bid="10", bid_size=5))  # the order reached the exchange at 10 ms
    assert probe.states(cid)[-1] is S.ACCEPTED
    return cid


def test_a_print_exactly_emptying_the_queue_does_not_fill_when_its_depth_change_arrives_first():
    rt, probe = build()
    cid = resting_behind_five(rt, probe)
    feed(rt, delta(100, 100, "10", 0))  # the level the print empties
    feed(rt, t(100, 101, "10", "5"))  # 5 lots into the 5 ahead of us: exactly exhausted
    feed(rt, q(150, 150, bid="9.9", bid_size=5))  # the block is over
    assert not probe.fills
    feed(rt, t(160, 160, "10", "1"))  # the next print reaches us
    assert [f.quantity for f in probe.fills] == [D(1)]
    assert probe.states(cid)[-1] is S.FILLED


def test_a_change_that_arrives_after_its_print_changes_nothing():
    """The same block in the order the tick simulator plays it."""
    rt, probe = build()
    resting_behind_five(rt, probe)
    feed(rt, t(100, 100, "10", "5"), delta(100, 101, "10", 0))
    feed(rt, q(150, 150, bid="9.9", bid_size=5))
    assert not probe.fills
    feed(rt, t(160, 160, "10", "1"))
    assert [f.quantity for f in probe.fills] == [D(1)]


def test_a_change_stamped_after_its_print_is_another_block_and_clamps_the_queue():
    """Control: the level shrinks 1 ms after the print.  The print leaves 2 ahead of us, the change
    to a level of 1 then clamps the queue to 1, and a print of 2 fills the order; stamped in the
    print's block the change would be applied after it and a print of 2 would not."""
    rt, probe = build()
    resting_behind_five(rt, probe)
    feed(rt, t(100, 100, "10", "3"))  # 2 ahead of us
    feed(rt, delta(101, 101, "10", 1))  # a later block: the level shows 1, the queue is clamped
    feed(rt, t(110, 110, "10", "2"))  # more than the 1 ahead of us: fills
    assert [f.quantity for f in probe.fills] == [D(1)]


def test_a_print_is_matched_before_the_held_change_with_other_changes_in_between():
    """Level 5 -> 3 in one block, with a change of another level in front of it, and the print of
    the block arrives last: print first leaves 3 ahead (5 - 2), the change to 3 clamps nothing."""
    rt, probe = build()
    resting_behind_five(rt, probe)
    feed(rt, delta(100, 100, "9.9", 7))  # another level: no order queues there
    feed(rt, delta(100, 101, "10", 3))  # our level 5 -> 3, held for its print
    feed(rt, t(100, 102, "10", "2"))
    feed(rt, q(150, 150, bid="10", bid_size=3))  # the block is over
    assert not probe.fills
    feed(rt, t(160, 160, "10", "3"))  # exactly the 3 ahead
    assert not probe.fills
    feed(rt, t(170, 170, "10", "1"))
    assert [f.quantity for f in probe.fills] == [D(1)]


def test_a_request_reaching_the_exchange_sees_the_book_with_the_held_change_applied():
    """Our first bid queues behind 5 and a change of its level to 2 is held for its print.  A second
    bid reaches the exchange after the block: it joins a level of 2, not 5, so a print of 3 fills
    it."""
    rt, probe = build()
    resting_behind_five(rt, probe)
    feed(rt, delta(100, 100, "10", 2))  # held
    second = send_buy(rt, qty=1, price="10")  # sent at 100 ms, reaches the exchange at 110 ms
    feed(rt, q(120, 120, bid="9.9", bid_size=5))
    assert probe.states(second)[-1] is S.ACCEPTED
    feed(rt, t(130, 130, "10", "3"))
    assert second in [f.client_order_id for f in probe.fills]


def test_a_held_change_is_applied_when_no_print_comes_and_the_feed_goes_quiet():
    """A quote that crosses our bid and changes its level waits for a print of its block; none
    comes, so the venue applies it once the grace period is over, and the fill carries the quote's
    exchange time."""
    rt, probe = build()
    resting_behind_five(rt, probe)
    feed(rt, q(100, 100, bid="10", bid_size=3, ask="10", ask_size=4))  # crosses: held
    assert not probe.fills
    feed(rt, q(200, 200, instrument=OTHER))  # time passes on another instrument
    (fill,) = probe.fills
    assert fill.ts_event == 100 * MS and 100 * MS < fill.ts_init <= 200 * MS
    assert fill.liquidity == "maker"


class Bidder(Probe):
    def on_start(self):
        self.submit(A, Side.BUY, D(1), "limit", D(10), "gtc")


def test_the_end_of_the_data_applies_what_is_still_held():
    """The last event of the data is a held crossing quote: the run ends by delivering the reports
    on their way, and the fill the quote caused is among them."""
    rt, probe = build(Bidder((A,)))
    rt.run(
        [
            snapshot(0, 0, [("10", 5)], [("10.1", 5)]),
            q(50, 50, bid="10", bid_size=5),
            q(100, 100, bid="10", bid_size=3, ask="10", ask_size=4),
        ]
    )
    (fill,) = probe.fills
    assert fill.ts_event == 100 * MS and fill.liquidity == "maker"


def test_a_status_change_ends_the_block():
    """A halt is a change of the market itself: what is held back is applied before it."""
    rt, probe = build()
    resting_behind_five(rt, probe)
    feed(rt, q(100, 100, bid="10", bid_size=3, ask="10", ask_size=4))  # crosses: held
    assert not probe.fills
    feed(
        rt,
        StatusEvent(
            ts_event=101 * MS, ts_init=101 * MS, instrument=A, status=InstrumentStatus.HALTED
        ),
    )
    assert len(probe.fills) == 1
