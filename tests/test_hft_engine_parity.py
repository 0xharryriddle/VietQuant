"""Fill-level parity of the tick simulator and the event runtime's simulated venue.

One runtime event list (the traded instrument's snapshot, deltas, best bid/offer and trades; the
reference's quotes only) goes through a ``TradingNode`` backtest (``SimulatedVenue``, risk-averse
queue, ``queue_unit`` = the lot, constant latency) and through ``HftBacktest(events_from_runtime
(...))``, both with the cross-venue maker built from the *same* runtime parameters
(:func:`~vietquant.hft.strategies.cross_maker_params`).  On a tape whose ``ts_event`` equals
``ts_init`` the two must agree on every fill (exchange time, side, price, quantity) and every
post-only expiry.

The tapes are built so that both engines wake the maker on the same states: the touch moves one
side per quote, a quote follows every print and the events of one block carry distinct
nanosecond stamps (the runtime merges recorder files by ``ts_init`` only, so equal stamps of
different kinds would run in file-name order).  The stamps have no grid, so that no response
(a 300 ms response latency is a multiple of any 5 ms feed grid) ties with a feed event: at a tie
the runtime delivers the response first and the tick simulator the feed event first.
``count_resting`` is on so the runtime maker also wakes when an order ends, as the tick maker
does on every response.  The tape ends with a quiet tail, because the node stops at its last
event while the tick simulator plays out every message in flight.

The regime controls (volatility, trend, breaker, markout) act on the clock, so they also depend on
*when* each maker wakes: a pause that ends, or a volatility that decays across a tick, falls
between wake-ups, and each maker acts on it at its next one.  The tick maker wakes on every
feed event of either book, every print and every order response; the runtime maker on quotes and
book events, fills and the end of an order.  Left alone, that gave first submissions after a pause
a few microseconds to a few tens of milliseconds apart, and everything after shifted: on seeds 1-12
and the six latencies, none of 72 plain runs but 21 of 216 control runs diverged.  Four causes,
none in the simulated venue's matching:

* a **print**: the tick maker wakes on it, the runtime maker only on the quote or book change
  that follows (up to microseconds later);
* an **acknowledgement**: the tick maker wakes on a NEW ack, the runtime maker ignores a
  non-terminal order event;
* a **request reject**: a cancel that reaches an order already filled is answered by the tick
  simulator after the response latency and wakes the tick maker; the runtime has no such event
  (the venue reports "cancel ignored" in the log, which no strategy hears);
* a **tie at the start**: the first reference quote and the traded book of ``ts_init`` 0 reach
  the two engines in a different order (the tick simulator runs the traded feed first, the runtime
  merges recorder files), so the runtime maker wakes twice at that instant and samples the
  breaker's window once more than the tick maker does; the tape stamps the first reference quote
  1 us later.

``test_plain_quoting_agrees...`` holds the engines to the same fills on 12 seeds with nothing to
align; ``test_the_regime_controls_agree...`` does the same on 8 seeds for each control once the
runtime maker is woken as the tick maker is (the first three causes: ``woken_like_the_tick_maker``).
With that alignment no run diverged on seeds 1-30 (720 runs, plain and the three controls).
Waking the production maker on its own prints and on every order event is the strategy-side change
that would remove the first two causes there; a request reject needs an event the runtime does not
have, so the third is inherent to the runtime's event model.
"""

from __future__ import annotations

import random
from datetime import UTC
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.core.domain import Side
from vietquant.hft import data as hd
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.engine import HftBacktest
from vietquant.hft.latency import ConstantLatency
from vietquant.hft.orders import Status
from vietquant.hft.reference import ref_from_runtime
from vietquant.hft.strategies import CrossVenueMaker as TickMaker
from vietquant.hft.strategies import cross_maker_params
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.events import (
    BookDelta,
    BookLevel,
    BookSnapshot,
    OrderState,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.node import TradingNode
from vietquant.runtime.recorder import JsonlSink

D = Decimal
MS = 1_000_000
US = 1_000
T = "HL:T"  # traded
R = "BN:R"  # reference
RULES = MarketRules(
    id="t.parity",
    name="t",
    currency="USD",
    calendar=TradingCalendar("always", UTC, ()),
    ticks=TickLadder.flat("0.1"),
    lot_size=D("0.001"),
    fees=FeeSchedule(commission_bps=D(0), maker_bps=D(0)),
)
ASSET = HftAsset(symbol=T, tick_size=D("0.1"), lot_size=D("0.001"))
REF_ASSET = HftAsset(symbol=R, tick_size=D("0.1"), lot_size=D("0.001"))
PARAMS = {
    "instrument": T,
    "reference": R,
    "half_spread_bps": "0.3",
    "quote_size": "0.005",
    "max_position": "0.02",
    "skew_bps": "0",
    "warmup_s": 0.1,
    "requote_ticks": 1,
    "max_ref_age_s": 0,
    "timer_ms": 1e7,  # wake on events only
    "report_s": 0,
    "retry_s": 0,
    "count_resting": True,
}
LATENCY = (5_300_000, 3_100_000)  # entry, response (ns)


def px(ticks: int) -> Decimal:
    return D(ticks) / 10


def sz(lots: int) -> Decimal:
    return D(lots) / 1000


def quote(ts: int, inst: str, bid: int, ask: int, bid_lots: int, ask_lots: int, init=None):
    return QuoteTick(
        ts_event=ts,
        ts_init=ts if init is None else init,
        instrument=inst,
        bid=px(bid),
        bid_size=sz(bid_lots),
        ask=px(ask),
        ask_size=sz(ask_lots),
    )


def snapshot(ts: int, bids, asks, init=None):
    def levels(book):
        return tuple(BookLevel(price=px(p), size=sz(q)) for p, q in book)

    return BookSnapshot(
        ts_event=ts,
        ts_init=ts if init is None else init,
        instrument=T,
        bids=levels(bids),
        asks=levels(asks),
    )


def delta(ts: int, side: int, ticks: int, lots: int, init=None):
    return BookDelta(
        ts_event=ts,
        ts_init=ts if init is None else init,
        instrument=T,
        side=Side.BUY if side > 0 else Side.SELL,
        price=px(ticks),
        size=sz(lots),
    )


def trade(ts: int, ticks: int, lots: int, aggressor: int, init=None):
    return TradeTick(
        ts_event=ts,
        ts_init=ts if init is None else init,
        instrument=T,
        price=px(ticks),
        size=sz(lots),
        aggressor=Side.BUY if aggressor > 0 else Side.SELL,
    )


def run_runtime(events, tmp_path: Path, params: dict, latency=LATENCY):
    """``(fills, expiries)`` of a ``TradingNode`` backtest of ``events``."""
    sink = JsonlSink(tmp_path / "rec")
    for e in sorted(events, key=lambda e: e.ts_init):
        sink.write(e)
    sink.close()
    config = {
        "mode": "backtest",
        "account": {"currency": "USD", "initial_cash": "1000000"},
        "venue": {
            "type": "sim",
            "queue": "risk_averse",
            "queue_unit": "0.001",  # the lot: the tick simulator counts in lots
            "latency": {"model": "constant", "entry_ns": latency[0], "response_ns": latency[1]},
        },
        "replay": {"files": sorted(str(p) for p in (tmp_path / "rec").rglob("*.jsonl"))},
        "strategies": [
            {"id": "xv", "name": "cross_venue_maker", "instruments": [T, R], "params": params}
        ],
    }
    result = TradingNode(config, rules={"*": RULES}).run()
    fills = [
        (f.ts_event, 1 if f.side is Side.BUY else -1, int(f.price * 10), int(f.quantity * 1000))
        for f in result.fills
    ]
    expiries = [
        (o.ts_event, 1 if o.side is Side.BUY else -1, int(o.price * 10))
        for o in result.orders
        if o.state is OrderState.REJECTED and "post-only" in o.reason
    ]
    return fills, expiries


def run_tick(events, params: dict, latency=LATENCY):
    """``(fills, expiries)`` of the same events through the tick simulator."""
    tape = hd.events_from_runtime(events, ASSET, instrument=T)
    ref = ref_from_runtime(events, REF_ASSET, instrument=R)
    bt = HftBacktest(
        tape,
        ASSET,
        latency=ConstantLatency(*latency),
        queue="risk_averse",
        exchange="partial",
        fees=FeeModel(maker_bps=D(0), taker_bps=D(0)),
        refs={"ref": (REF_ASSET, ref)},
    )
    TickMaker(**cross_maker_params(params, ASSET))(bt)
    result = bt.finish()
    fills = [(f.exch_ts, f.side, f.price, f.qty) for f in result.fills]
    expiries = [(o[10], o[1], o[2]) for o in result.orders if o[5] == int(Status.EXPIRED)]
    return fills, expiries


def same_expiries(a, b, tolerance_ns: int = 10 * US) -> bool:
    """Equal sides and prices, and times within ``tolerance_ns``: after a warm-up or a pause the
    tick maker can act on a print a couple of microseconds before the runtime maker acts on the
    quote that follows it (the runtime maker does not wake on prints), and that shifts the
    arrival, hence the expiry stamp, of the order by as much.  Fills are compared exactly."""
    return len(a) == len(b) and all(
        x[1:] == y[1:] and abs(x[0] - y[0]) <= tolerance_ns for x, y in zip(a, b, strict=True)
    )


def both(events, tmp_path, params=PARAMS, latency=LATENCY):
    return run_runtime(events, tmp_path, params, latency), run_tick(events, params, latency)


# -- a seeded tape ----------------------------------------------------------------------------


def market_tape(
    seed: int,
    *,
    steps: int = 900,
    lag_ns: int = 0,
    tail_ns: int = 1_500 * MS,
    blocks: bool = False,
) -> list:
    """A traded book that follows a reference one tick at a time, with prints at the touch,
    its own spread-narrowing quotes and some refills; every touch move is one quote that changes
    one side.  ``lag_ns`` delays the traded feed's ``ts_init``.  A tail of ``tail_ns`` of deep
    size changes follows: the node stops at its last event, so responses still in flight (up to
    entry plus response latency) would never be delivered to the runtime strategy, while the
    tick simulator always plays them out.

    ``blocks``: the prints at the touch come as an exchange block, as Hyperliquid stamps them: the
    lots in one to three prints, the depth change and the best bid/offer all carry the print's
    exchange stamp and arrive in any order."""
    rng = random.Random(seed)
    out: list = []
    book = {
        1: {10000: 20, 9999: 15, 9998: 30, 9997: 10},
        -1: {10002: 20, 10003: 15, 10004: 30, 10005: 10},
    }

    def best(side: int) -> int:
        return max(book[side]) if side > 0 else min(book[side])

    def touch_quote(ts: int, init: int | None = None) -> None:
        b, a = best(1), best(-1)
        out.append(
            quote(ts, T, b, a, book[1][b], book[-1][a], (ts if init is None else init) + lag_ns)
        )

    out.append(snapshot(0, sorted(book[1].items(), reverse=True), sorted(book[-1].items()), lag_ns))
    touch_quote(0)
    rbid, rask = 10000, 10002
    out.append(quote(US, R, rbid, rask, 5, 5))  # (after the traded book: no tie at ts_init 0)
    ts = 0
    for _ in range(steps):
        ts += 5 * MS + rng.randint(
            0, 999_999
        )  # (no grid: a response must not tie with a feed event)
        u = rng.random()
        if u < 0.35:  # the reference moves one side by one tick
            side, step = rng.choice((1, -1)), rng.choice((1, -1))
            nb, na = (rbid + step, rask) if side > 0 else (rbid, rask + step)
            if not 1 <= na - nb <= 3:
                continue
            rbid, rask = nb, na
            out.append(quote(ts, R, rbid, rask, 5, 5))
        elif u < 0.6:  # the traded touch follows it
            b, a = best(1), best(-1)
            side = rng.choice((1, -1))
            target, cur = (rbid, b) if side > 0 else (rask, a)
            if cur == target:
                continue
            new = cur + (1 if target > cur else -1)
            if (side > 0 and new >= a - 1) or (side < 0 and new <= b + 1):
                continue
            book[side].setdefault(new, rng.randint(5, 30))
            for p in [p for p in book[side] if (p > new if side > 0 else p < new)]:
                del book[side][p]
            touch_quote(ts)
        elif u < 0.7:  # a print at the touch, the depth change it causes, then the bbo
            aggressor = rng.choice((1, -1))
            resting = -aggressor
            level = best(resting)
            lots = rng.randint(1, 25)
            if not blocks:
                out.append(trade(ts, level, lots, aggressor, ts + lag_ns))
            left = book[resting][level] - lots
            change = None
            if left > 0:
                book[resting][level] = left
                change = delta(ts + US, resting, level, left, ts + US + lag_ns)
            else:
                del book[resting][level]
                if not book[resting]:
                    book[resting][level + (-1 if resting > 0 else 1)] = 10
            if not blocks:
                if change is not None:
                    out.append(change)
                touch_quote(ts + 2 * US)
                continue
            k = rng.randint(1, min(3, lots))
            cuts = sorted(rng.sample(range(1, lots), k - 1))
            arrivals = [
                (trade, (ts, level, b - a, aggressor))
                for a, b in zip([0, *cuts], [*cuts, lots], strict=True)
            ]
            if change is not None:
                arrivals.insert(rng.randint(0, k), (delta, (ts, resting, level, left)))
            b, a = best(1), best(-1)
            top = (quote, (ts, T, b, a, book[1][b], book[-1][a]))
            arrivals.insert(rng.randint(0, len(arrivals)), top)
            for i, (make, args) in enumerate(arrivals):
                out.append(make(*args, init=ts + i * US + lag_ns))
        elif u < 0.82:  # the traded spread narrows on its own
            b, a = best(1), best(-1)
            if a - b < 3:
                continue
            side = rng.choice((1, -1))
            book[side][b + 1 if side > 0 else a - 1] = rng.randint(5, 30)
            touch_quote(ts)
        else:  # a refill far from the touch
            for side in (1, -1):
                if len(book[side]) < 4:
                    far = min(book[side]) - 1 if side > 0 else max(book[side]) + 1
                    book[side][far] = rng.randint(5, 30)
                    out.append(delta(ts, side, far, book[side][far], ts + lag_ns))
                    break
    for k in range(1, tail_ns // (50 * MS) + 1):  # touches nothing: only wakes the maker
        out.append(delta(ts + k * 50 * MS, 1, 9970, 5 + k % 2, ts + k * 50 * MS + lag_ns))
    return out


REGIME = {"vol_k": 0.5, "vol_window_s": 1.0, "trend_pull_bps": 2.0, "trend_halflife_s": 1.0}
BREAKER = {"breaker_bps": 2.0, "breaker_window_s": 0.1, "breaker_pause_s": 0.1}
MARKOUT = {"tox_bps": 0.5, "tox_horizon_s": 0.1, "tox_fills": 2, "tox_pause_s": 0.2}
LATENCIES = [  # (entry, response) in ns: fast and the ones a paper bot trades with (0.2-0.6 s)
    (2_900_000, 1_300_000),
    LATENCY,
    (23_700_000, 4_100_000),
    (210_300_000, 300_000_000),
    (410_700_000, 300_000_000),
    (590_100_000, 300_000_000),
]
SEEDS = range(1, 9)
CONTROLS = {"regime": REGIME, "breaker": BREAKER, "markout": MARKOUT}


@pytest.fixture
def woken_like_the_tick_maker(monkeypatch):
    """The production runtime maker wakes on quotes, book events, fills and the end of an order;
    the tick maker also on every print, every acknowledgement and every request reject.  Wake the
    runtime maker on its own prints and order events (a request reject, which the runtime has no
    event for, is the venue's "cancel ignored" notice: the venue's sink is wrapped to wake it)."""
    from vietquant.runtime.cross_venue import CrossVenueMaker as Maker
    from vietquant.runtime.events import LogEvent
    from vietquant.runtime.events import OrderState as State
    from vietquant.runtime.venues.sim import SimulatedVenue

    makers: list = []
    base_start, base_trade, base_order = Maker.on_start, Maker.on_trade, Maker.on_order

    def on_start(self):
        makers.append(self)
        base_start(self)

    def on_trade(self, event):
        base_trade(self, event)
        if event.instrument == self.instrument:
            self._requote()

    def on_order(self, event):
        base_order(self, event)
        if event.instrument == self.instrument and event.state is not State.SUBMITTED:
            self._requote()  # (SUBMITTED is the strategy's own submit, still being placed)

    connect = SimulatedVenue.connect

    def connected(self, sink, clock, accounting):
        def wake(event):
            sink(event)
            if isinstance(event, LogEvent) and event.message.startswith("cancel ignored"):
                for maker in makers:
                    maker._requote()

        connect(self, wake, clock, accounting)

    monkeypatch.setattr(Maker, "on_start", on_start)
    monkeypatch.setattr(Maker, "on_trade", on_trade)
    monkeypatch.setattr(Maker, "on_order", on_order)
    monkeypatch.setattr(SimulatedVenue, "connect", connected)


@pytest.mark.parametrize("latency", LATENCIES)
@pytest.mark.parametrize("seed", range(1, 13))
def test_plain_quoting_agrees_on_every_seed_and_latency(tmp_path, latency, seed):
    (rt_fills, rt_expired), (tick_fills, tick_expired) = both(
        market_tape(seed), tmp_path, PARAMS, latency
    )
    assert tick_fills  # not vacuous
    assert rt_fills == tick_fills
    assert same_expiries(rt_expired, tick_expired), (rt_expired, tick_expired)


@pytest.mark.parametrize("latency", [LATENCY, (210_300_000, 300_000_000)])
@pytest.mark.parametrize("seed", range(1, 9))
def test_block_stamped_tapes_with_several_prints_per_block_agree(tmp_path, latency, seed):
    """Prints, their depth change and the best bid/offer share one exchange stamp and arrive in
    any order: the venue holds the change back until the block ends, the tick simulator runs
    every print of the block first, so both see the same queues."""
    tape = market_tape(seed, blocks=True)
    (rt_fills, rt_expired), (tick_fills, tick_expired) = both(tape, tmp_path, PARAMS, latency)
    assert tick_fills  # not vacuous
    assert rt_fills == tick_fills
    assert same_expiries(rt_expired, tick_expired), (rt_expired, tick_expired)


@pytest.mark.usefixtures("woken_like_the_tick_maker")
@pytest.mark.parametrize("control", CONTROLS)
@pytest.mark.parametrize("latency", LATENCIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_the_regime_controls_agree_when_both_makers_wake_alike(tmp_path, control, latency, seed):
    (rt_fills, rt_expired), (tick_fills, tick_expired) = both(
        market_tape(seed), tmp_path, {**PARAMS, **CONTROLS[control]}, latency
    )
    assert tick_fills  # not vacuous
    assert rt_fills == tick_fills
    assert same_expiries(rt_expired, tick_expired), (rt_expired, tick_expired)


def test_the_tapes_exercise_expiries_pauses_and_the_controls_change_the_fills():
    expired = [run_tick(market_tape(seed), PARAMS)[1] for seed in (1, 2, 3, 4)]
    assert sum(len(e) for e in expired) >= 3
    plain = run_tick(market_tape(1), PARAMS)
    assert run_tick(market_tape(1), {**PARAMS, **REGIME}) != plain
    for extra, trips, seeds in (
        (BREAKER, "breaker_trips", SEEDS),
        (MARKOUT, "tox_trips", (1, 2, 3)),
    ):
        for seed in seeds:
            tape = hd.events_from_runtime(market_tape(seed), ASSET, instrument=T)
            ref = ref_from_runtime(market_tape(seed), REF_ASSET, instrument=R)
            bt = HftBacktest(
                tape,
                ASSET,
                latency=ConstantLatency(*LATENCY),
                queue="risk_averse",
                exchange="partial",
                fees=FeeModel(),
                refs={"ref": (REF_ASSET, ref)},
            )
            maker = TickMaker(**cross_maker_params({**PARAMS, **extra}, ASSET))
            maker(bt)
            assert getattr(maker, trips) > 0, (trips, seed)


# -- the edge cases ---------------------------------------------------------------------------


def base_book() -> list:
    """Bid 1000.0 x 20 / ask 1000.2 x 20 on both venues; a deep delta at 110 ms wakes the maker
    after its warm-up and it quotes both sides behind 20 lots."""
    return [
        snapshot(0, [(10000, 20), (9999, 15)], [(10002, 20), (10003, 15)]),
        quote(0, T, 10000, 10002, 20, 20),
        quote(0, R, 10000, 10002, 5, 5),
        delta(110 * MS, 1, 9990, 9),
    ]


def block(*events) -> list:
    """``base_book`` plus ``events`` plus a late deep delta: the node stops at its last event,
    and a fill is delivered one response latency after the print that caused it."""
    return [*base_book(), *events, delta(400 * MS, 1, 9980, 5)]


def test_a_print_that_exactly_exhausts_the_queue_ahead_does_not_fill_the_order(tmp_path):
    exact = (
        trade(200 * MS, 10000, 20, -1),  # 20 lots sold into the 20 lots ahead of our bid
        delta(200 * MS + US, 1, 10000, 20),  # the level is back
    )
    (rt, rt_exp), (tick, tick_exp) = both(block(*exact), tmp_path / "a")
    assert rt == tick == []
    assert rt_exp == tick_exp == []
    (rt, _), (tick, _) = both(block(*exact, trade(210 * MS, 10000, 1, -1)), tmp_path / "b")
    assert rt == tick == [(210 * MS, 1, 10000, 1)]


def test_a_trade_and_a_depth_change_of_one_block_run_print_first_in_the_tick_simulator(tmp_path):
    """The exchange stamps the print and the depth change it caused with one block time but
    delivers them separately.  The print comes first on the exchange, wherever the depth change
    arrives locally: a 20-lot sell empties the 20-lot level and removes it; the order behind it
    is exhausted exactly, not filled."""
    in_order = block(
        trade(200 * MS, 10000, 20, -1, 200 * MS),
        delta(200 * MS, 1, 10000, 0, 200 * MS + 100 * US),
    )
    skewed = block(
        trade(200 * MS, 10000, 20, -1, 200 * MS + 100 * US),
        delta(200 * MS, 1, 10000, 0, 200 * MS),
    )
    assert run_tick(in_order, PARAMS)[0] == [] == run_tick(skewed, PARAMS)[0]


def test_a_depth_change_arriving_before_its_print_gives_the_same_fills_in_both_engines(tmp_path):
    skewed = block(
        trade(200 * MS, 10000, 20, -1, 200 * MS + 100 * US),
        delta(200 * MS, 1, 10000, 0, 200 * MS),
    )
    (rt, _), (tick, _) = both(skewed, tmp_path)
    assert rt == tick == []


SAME_BLOCK_CHANGES = {  # the level of our bid goes from 20 to 15 lots, at 200 ms, in three forms
    "delta": lambda init: delta(200 * MS, 1, 10000, 15, init),
    "quote": lambda init: quote(200 * MS, T, 10000, 10002, 15, 20, init),
    "snapshot": lambda init: snapshot(
        200 * MS, [(10000, 15), (9999, 15)], [(10002, 20), (10003, 15)], init
    ),
}


@pytest.mark.parametrize("change", SAME_BLOCK_CHANGES)
@pytest.mark.parametrize(("follow_up", "fills"), [(11, []), (16, [(210 * MS, 1, 10000, 1)])])
def test_a_print_runs_before_a_book_change_of_its_block_whichever_arrives_first(
    tmp_path, change, follow_up, fills
):
    """Queue ahead 20; a 5-lot print and a change of the level to 15 share one block.  Print first
    the queue is 15, change first it is 15 and then 10: a later 11-lot print fills only in the
    wrong order."""
    events = block(
        SAME_BLOCK_CHANGES[change](200 * MS),
        trade(200 * MS, 10000, 5, -1, 200 * MS + 100 * US),
        trade(210 * MS, 10000, follow_up, -1),
    )
    (rt, _), (tick, _) = both(events, tmp_path)
    assert rt == tick == fills


def test_a_block_with_two_prints_runs_both_before_the_depth_change(tmp_path):
    """Two 5-lot prints and one change of the level to 10, the size the two prints leave: both
    prints run first (20 -> 15 -> 10 lots ahead) and the change clamps nothing, wherever it
    arrives.  A later 6-lot print leaves 4 ahead and a 5-lot print after it fills one lot.  Had
    the second print run after the change it would count twice (20 -> 15 -> 10 -> 5), and the
    6-lot print would fill."""
    follow_ups = (trade(210 * MS, 10000, 6, -1), trade(220 * MS, 10000, 5, -1))
    first = trade(200 * MS, 10000, 5, -1, 200 * MS + 100 * US)
    second = trade(200 * MS, 10000, 5, -1, 200 * MS + 300 * US)
    for name, change in (
        ("first", delta(200 * MS, 1, 10000, 10, 200 * MS)),
        ("between", delta(200 * MS, 1, 10000, 10, 200 * MS + 200 * US)),
        ("last", delta(200 * MS, 1, 10000, 10, 200 * MS + 400 * US)),
    ):
        (rt, _), (tick, _) = both(block(change, first, second, *follow_ups), tmp_path / name)
        assert rt == tick == [(220 * MS, 1, 10000, 1)], name


def test_a_delta_older_than_the_last_quote_cannot_open_a_phantom_touch(tmp_path):
    """The quote at 150 ms holds the touch; a late ask at 999.9 stamped 100 ms (it crosses our bid)
    must not purge the book's real bid level and with it our queue position."""
    late = block(
        quote(150 * MS, T, 10000, 10002, 20, 20),
        delta(100 * MS, -1, 9999, 5, init=160 * MS),
        trade(200 * MS, 10000, 1, -1),  # 1 lot into a queue of 20 ahead
    )
    (rt, rt_exp), (tick, tick_exp) = both(late, tmp_path)
    assert rt == tick == []
    assert rt_exp == tick_exp


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("latency", [(5_300_000, 47_300_000), (210_300_000, 300_000_000)])
def test_a_lagged_traded_feed_gives_the_same_fills_in_both_engines(tmp_path, seed, latency):
    """The traded feed reaches the node 30 ms after its exchange stamps; both engines match on
    the exchange clock, and a response slower than the feed reaches both strategies at the same
    instant."""
    events = market_tape(seed, lag_ns=30 * MS)
    (rt_fills, rt_expired), (tick_fills, tick_expired) = both(events, tmp_path, latency=latency)
    assert tick_fills
    assert rt_fills == tick_fills
    assert rt_expired == tick_expired


@pytest.mark.xfail(
    strict=True,
    reason="a response faster than the feed: the tick simulator delivers a fill at its exchange "
    "time plus the response latency, before the lagged feed shows the print; the runtime venue "
    "learns of the print from the event the node receives, so its strategy hears of the fill "
    "only then (SimulatedVenue reports at max(now, exchange time + response))",
)
@pytest.mark.parametrize("seed", [1, 2])
def test_a_response_faster_than_a_lagged_feed_reaches_the_runtime_strategy_later(tmp_path, seed):
    events = market_tape(seed, lag_ns=30 * MS)
    (rt_fills, rt_expired), (tick_fills, tick_expired) = both(events, tmp_path)
    assert tick_fills
    assert rt_fills == tick_fills
    assert rt_expired == tick_expired


# -- the shared parameter mapping --------------------------------------------------------------


def test_cross_maker_params_maps_seconds_decimals_and_every_control():
    asset = HftAsset(symbol="X", tick_size=D("0.1"), lot_size=D("0.001"))
    params = {
        "strategy_id": "xv",
        "instrument": "HL:X",
        "reference": "BN:X",
        "instruments": ["HL:X"],
        "half_spread_bps": D("2.5"),
        "quote_size": "0.021",
        "max_position": D("0.105"),
        "requote_ticks": 3,
        "basis_halflife_s": 30,
        "warmup_s": "1.5",
        "max_ref_age_s": 5,
        "max_feed_lag_s": 0.25,
        "timer_ms": 100,
        "report_s": 60,
        "retry_s": 1,
        "vol_k": 0.5,
        "vol_window_s": 2,
        "trend_pull_bps": 3,
        "trend_halflife_s": 4,
        "breaker_bps": 8,
        "breaker_window_s": 1,
        "breaker_pause_s": 5,
        "tox_bps": 1.0,
        "tox_horizon_s": 2,
        "tox_fills": 3,
        "tox_pause_s": 30,
        "count_resting": True,
        "stale_on_silence": True,
        "quote_model": "fixed",
        "alpha": {"signals": ["ofi"]},
        "as_premium": {"horizon_s": 1.0},
        "intensity": {"window_s": 60},
        "cancel_on_lead_bps": 2.0,
        "lead_window_ms": 80.0,
        "pending_fence": True,
    }
    out = cross_maker_params(params, asset, ref="r")
    assert out == {
        "ref": "r",
        "half_spread_bps": 2.5,
        "skew_bps": 2.5,  # as in the runtime: the skew follows the half spread
        "qty_lots": 21,
        "max_position": 105,
        "requote_ticks": 3,
        "basis_halflife_ns": 30_000_000_000,
        "warmup_ns": 1_500_000_000,
        "max_ref_age_ns": 5_000_000_000,
        "max_feed_lag_ns": 250_000_000,
        "timer_ns": 100_000_000,
        "vol_k": 0.5,
        "vol_window_ns": 2_000_000_000,
        "trend_pull_bps": 3,
        "trend_halflife_ns": 4_000_000_000,
        "breaker_bps": 8,
        "breaker_window_ns": 1_000_000_000,
        "breaker_pause_ns": 5_000_000_000,
        "tox_bps": 1.0,
        "tox_horizon_ns": 2_000_000_000,
        "tox_fills": 3,
        "tox_pause_ns": 30_000_000_000,
        "count_resting": True,
        "stale_on_silence": True,
        "quote_model": "fixed",
        "alpha": {"signals": ["ofi"]},
        "as_premium": {"horizon_s": 1.0},
        "intensity": {"window_s": 60},
        "cancel_on_lead_bps": 2.0,
        "lead_window_ms": 80.0,
        "pending_fence": True,
    }
    maker = TickMaker(**out)
    assert maker.stale_on_silence and maker.max_feed_lag_ns == 250_000_000


def test_cross_maker_params_defaults_follow_the_runtime_and_unknown_names_raise():
    asset = HftAsset(symbol="X", tick_size=D("0.1"), lot_size=D("0.001"))
    assert cross_maker_params({"instrument": "HL:X", "reference": "BN:X"}, asset) == {
        "ref": "ref",
        "skew_bps": 2.0,
    }
    assert cross_maker_params({"skew_bps": 0, "half_spread_bps": "3"}, asset)["skew_bps"] == 0.0
    with pytest.raises(ValueError, match="unknown cross_venue_maker parameter 'warmup_ns'"):
        cross_maker_params({"warmup_ns": 1}, asset)
    with pytest.raises(ValueError, match="multiple of lot"):
        cross_maker_params({"quote_size": "0.0005"}, asset)
