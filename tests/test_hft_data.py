"""Event tapes: two-clock validation, loaders, synthetic generator."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.core.domain import Side
from vietquant.hft import (
    Event,
    HftAsset,
    correct_event_order,
    depth_event,
    trade_event,
    validate_event_order,
)
from vietquant.hft import events as ev
from vietquant.hft.data import (
    events_from_runtime,
    load_csv,
    load_jsonl,
    save_csv,
    synthetic_events,
)
from vietquant.runtime import events as rt
from vietquant.runtime.recorder import JsonlSink

ASSET = HftAsset(symbol="XYZ", tick_size=Decimal("0.05"), lot_size=Decimal(100))


def test_validate_counts_inversions_and_negative_latency() -> None:
    tape = [
        depth_event(100, 110, 1, 10, 5),
        depth_event(90, 120, 1, 10, 4),  # exchange clock goes backwards
        depth_event(130, 125, 1, 10, 3),  # negative feed latency
        depth_event(140, 119, 1, 10, 2),  # local clock goes backwards
        Event(ev.DEPTH, -1, 200, 1, 10, 1),  # local-only event
    ]
    r = validate_event_order(tape)
    assert (r.events, r.exch_out_of_order, r.local_out_of_order, r.negative_latency) == (5, 1, 1, 2)
    assert (r.min_latency_ns, r.max_latency_ns) == (-21, 30)
    assert (r.first_exch_index, r.first_negative_index) == (1, 2)
    assert not r.ok and validate_event_order(tape[:1]).ok


def test_correct_event_order_sorts_and_repairs_local_clock() -> None:
    tape = [
        depth_event(100, 110, 1, 10, 5),
        depth_event(90, 120, 1, 10, 4),
        depth_event(130, 125, 1, 10, 3),
    ]
    fixed = correct_event_order(tape)
    assert [e.exch_ts for e in fixed] == [90, 100, 130]
    assert validate_event_order(fixed).ok
    assert [e.local_ts for e in fixed] == [120, 120, 130]


def test_engine_sorts_clocks_and_can_refuse_disorder() -> None:
    from vietquant.hft import HftBacktest

    tape = [depth_event(100, 100, 1, 10, 5), depth_event(90, 90, -1, 12, 4)]
    bt = HftBacktest(tape, HftAsset(tick_size=Decimal(1)))
    assert bt.disorder == {"exch": 1, "local": 1, "negative_latency": 0}
    bt.elapse(1000)
    assert bt.depth.best_ask_tick == 12 and bt.depth.best_bid_tick == 10
    with pytest.raises(ValueError):
        HftBacktest(tape, HftAsset(tick_size=Decimal(1)), on_disorder="raise")


def test_csv_roundtrip_and_errors(tmp_path) -> None:
    tape = [
        depth_event(1, 2, 1, 500, 3),
        trade_event(5, 6, -1, 499, 2),
        Event(ev.ADD, 7, -1, -1, 502, 1, 42),
    ]
    path = tmp_path / "t.csv"
    save_csv(tape, path, ASSET)
    assert load_csv(path, ASSET) == tape
    assert "25.00" in path.read_text()
    bad = tmp_path / "bad.csv"
    bad.write_text("kind,exch_ts,local_ts,side,price,qty,order_id\ndepth,1,2,buy,25.01,100,\n")
    with pytest.raises(ValueError, match="bad.csv:2"):
        load_csv(bad, ASSET)
    bad.write_text("kind,exch_ts,local_ts\nfoo,1,2\n")
    with pytest.raises(ValueError):
        load_csv(bad, ASSET)


def _lv(price: str, size: str) -> rt.BookLevel:
    return rt.BookLevel(price=Decimal(price), size=Decimal(size))


def test_events_from_runtime_diffs_snapshots_and_infers_aggressor() -> None:
    inst = "SIM:XYZ"
    stream = [
        rt.BookSnapshot(
            ts_event=10,
            ts_init=15,
            instrument=inst,
            bids=(_lv("25.00", "300"), _lv("24.95", "100")),
            asks=(_lv("25.10", "200"),),
        ),
        rt.BookSnapshot(
            ts_event=20,
            ts_init=25,
            instrument=inst,
            bids=(_lv("25.00", "200"),),
            asks=(_lv("25.10", "200"),),
        ),
        rt.TradeTick(
            ts_event=30, ts_init=31, instrument=inst, price=Decimal("25.10"), size=Decimal(100)
        ),
        rt.TradeTick(
            ts_event=32, ts_init=33, instrument=inst, price=Decimal("25.00"), size=Decimal(100)
        ),
        rt.TradeTick(
            ts_event=34,
            ts_init=35,
            instrument=inst,
            price=Decimal("25.00"),
            size=Decimal(100),
            aggressor=Side.BUY,
        ),
        rt.BookDelta(
            ts_event=40,
            ts_init=41,
            instrument=inst,
            side=Side.SELL,
            price=Decimal("25.15"),
            size=Decimal(300),
        ),
        rt.TradeTick(
            ts_event=50, ts_init=51, instrument="SIM:OTHER", price=Decimal("1"), size=Decimal(1)
        ),
    ]
    out = events_from_runtime(stream, ASSET, instrument=inst)
    depth1 = [e for e in out if e.exch_ts == 10]
    assert {(e.side, e.price, e.qty) for e in depth1} == {(1, 500, 3), (1, 499, 1), (-1, 502, 2)}
    assert all(e.local_ts == 15 for e in depth1)
    # second snapshot: only the changed level and the dropped one
    assert {(e.side, e.price, e.qty) for e in out if e.exch_ts == 20} == {(1, 500, 2), (1, 499, 0)}
    trades = [e for e in out if e.kind == ev.TRADE]
    assert [(t.side, t.price) for t in trades] == [
        (1, 502),
        (-1, 500),
        (1, 500),
    ]  # at ask, at bid, explicit
    assert out[-1] == Event(ev.DEPTH, 40, 41, -1, 503, 3)
    assert not any(e.exch_ts == 50 for e in out)


def test_events_from_runtime_rejects_off_grid() -> None:
    bad = [
        rt.BookDelta(
            ts_event=1,
            ts_init=1,
            instrument="SIM:XYZ",
            side=Side.BUY,
            price=Decimal("25.01"),
            size=Decimal(100),
        )
    ]
    with pytest.raises(ValueError, match="book_delta"):
        events_from_runtime(bad, ASSET)


def test_load_jsonl_reads_recorder_files(tmp_path) -> None:
    sink = JsonlSink(tmp_path)
    inst = "SIM:XYZ"
    sink.write(
        rt.BookDelta(
            ts_event=1_000,
            ts_init=1_100,
            instrument=inst,
            side=Side.BUY,
            price=Decimal("25.00"),
            size=Decimal(300),
        )
    )
    sink.write(
        rt.TradeTick(
            ts_event=2_000,
            ts_init=2_100,
            instrument=inst,
            price=Decimal("25.00"),
            size=Decimal(100),
            aggressor=Side.SELL,
        )
    )
    sink.close()
    out = load_jsonl(tmp_path, ASSET, instrument=inst)
    assert sorted((e.kind, e.exch_ts, e.local_ts) for e in out) == [
        (ev.DEPTH, 1_000, 1_100),
        (ev.TRADE, 2_000, 2_100),
    ]


def test_synthetic_tape_is_seeded_and_valid() -> None:
    a1, t1 = synthetic_events(
        seed=5, duration_s=10, feed_latency_ns=500_000, feed_jitter_ns=100_000
    )
    a2, t2 = synthetic_events(
        seed=5, duration_s=10, feed_latency_ns=500_000, feed_jitter_ns=100_000
    )
    _, t3 = synthetic_events(seed=6, duration_s=10, feed_latency_ns=500_000, feed_jitter_ns=100_000)
    assert t1 == t2 and t1 != t3 and len(t1) > 100
    r = validate_event_order(t1)
    assert r.exch_out_of_order == 0 and r.negative_latency == 0
    assert 500_000 <= r.min_latency_ns and r.max_latency_ns <= 600_000
    # replaying the depth events reproduces a never-crossed book
    from vietquant.hft import Depth

    d = Depth(a1.tick_size, a1.lot_size)
    for e in t1:
        if e.kind == ev.DEPTH:
            d.set_level(e.side, e.price, e.qty)
            assert d.best_bid < d.best_ask


# -- trades first at one exchange stamp (XS-3) ------------------------------------------------

UNIT = HftAsset(symbol="U", tick_size=Decimal(1), lot_size=Decimal(1))
INST = "SIM:U"


def _snap(ts: int, bids, asks, init: int | None = None) -> rt.BookSnapshot:
    return rt.BookSnapshot(
        ts_event=ts,
        ts_init=ts if init is None else init,
        instrument=INST,
        bids=tuple(rt.BookLevel(price=Decimal(p), size=Decimal(q)) for p, q in bids),
        asks=tuple(rt.BookLevel(price=Decimal(p), size=Decimal(q)) for p, q in asks),
    )


def _delta(ts: int, side: Side, price: int, size: int, init: int | None = None) -> rt.BookDelta:
    return rt.BookDelta(
        ts_event=ts,
        ts_init=ts if init is None else init,
        instrument=INST,
        side=side,
        price=Decimal(price),
        size=Decimal(size),
    )


def _print(ts: int, price: int, size: int, aggressor: Side, init: int | None = None):
    return rt.TradeTick(
        ts_event=ts,
        ts_init=ts if init is None else init,
        instrument=INST,
        price=Decimal(price),
        size=Decimal(size),
        aggressor=aggressor,
    )


@pytest.mark.parametrize("print_arrives_first", [True, False])
def test_a_print_runs_before_the_depth_change_of_its_block_whichever_arrives_first(
    print_arrives_first,
) -> None:
    first, second = (1_010, 1_020) if print_arrives_first else (1_020, 1_010)
    stream = [
        _snap(0, [(99, 5)], [(101, 5)]),
        _delta(1_000, Side.BUY, 99, 0, init=second),  # the print emptied the level
        _print(1_000, 99, 5, Side.SELL, init=first),
    ]
    tape = events_from_runtime(stream, UNIT, instrument=INST)
    block = [e for e in tape if e.exch_ts == 1_000]
    assert [e.kind for e in block] == [ev.TRADE, ev.DEPTH]
    # the moved event keeps its own local stamp; the engine still accepts the tape as ordered
    from vietquant.hft import HftBacktest

    bt = HftBacktest(tape, UNIT, on_disorder="raise")
    assert bt.disorder == {"exch": 0, "local": 0, "negative_latency": 0}


@pytest.mark.parametrize("print_arrives_first", [True, False])
def test_a_print_that_exactly_empties_the_queue_ahead_never_fills_whichever_arrives_first(
    print_arrives_first,
) -> None:
    from vietquant.hft import HftBacktest, TimeInForce

    first, second = (1_010, 1_020) if print_arrives_first else (1_020, 1_010)
    stream = [
        _snap(0, [(99, 5)], [(101, 5)]),
        _delta(1_000, Side.BUY, 99, 0, init=second),
        _print(1_000, 99, 5, Side.SELL, init=first),
        _delta(2_000, Side.BUY, 98, 1),  # keeps the tape alive past the block
    ]
    bt = HftBacktest(events_from_runtime(stream, UNIT, instrument=INST), UNIT, queue="risk_averse")
    bt.elapse(100)
    bt.submit_buy_ticks(1, 99, 1, TimeInForce.GTX)  # joins behind 5 lots
    while bt.elapse(500):
        pass
    result = bt.finish()
    assert result.stats["num_fills"] == 0


def test_the_runs_of_other_stamps_and_the_order_inside_a_run_are_kept() -> None:
    stream = [
        _snap(0, [(99, 5)], [(101, 5)]),
        _delta(10, Side.BUY, 98, 2),
        _print(20, 101, 3, Side.BUY),
        _delta(20, Side.SELL, 101, 2),
        _delta(20, Side.SELL, 102, 4),
        _print(30, 99, 1, Side.SELL),
    ]
    tape = events_from_runtime(stream, UNIT, instrument=INST)
    assert [(e.kind, e.exch_ts, e.price) for e in tape if e.exch_ts >= 10] == [
        (ev.DEPTH, 10, 98),
        (ev.TRADE, 20, 101),
        (ev.DEPTH, 20, 101),
        (ev.DEPTH, 20, 102),
        (ev.TRADE, 30, 99),
    ]


def test_a_real_local_inversion_between_exchange_stamps_is_still_disorder() -> None:
    from vietquant.hft import HftBacktest

    tape = [
        depth_event(100, 110, 1, 10, 5),
        depth_event(150, 260, 1, 10, 4),
        depth_event(160, 250, -1, 12, 3),  # arrives before the one stamped earlier
    ]
    assert HftBacktest(tape, UNIT).disorder["local"] == 1
    with pytest.raises(ValueError, match="not time-ordered"):
        HftBacktest(tape, UNIT, on_disorder="raise")
    assert (
        ev.local_disorder([depth_event(100, 120, 1, 10, 5), depth_event(100, 110, 1, 10, 4)]) == 0
    )


# -- a local clock behind the venue's (XS-4) --------------------------------------------------


def test_clamp_negative_latency_raises_only_the_local_stamps_that_precede_the_exchange_stamp() -> (
    None
):
    tape = [
        depth_event(100, 90, 1, 10, 5),
        depth_event(100, 100, 1, 10, 4),
        Event(ev.DEPTH, -1, 50, 1, 10, 3),  # local only
        Event(ev.DEPTH, 70, -1, 1, 10, 2),  # exchange only
        depth_event(120, 130, -1, 12, 1),
    ]
    fixed, n = ev.clamp_negative_latency(tape)
    assert n == 1
    assert fixed == [depth_event(100, 100, 1, 10, 5), *tape[1:]]
    assert validate_event_order(fixed).negative_latency == 0


def _skewed_sweep() -> list[Event]:
    """Bid 99 x 5 and ask 101 x 5, then a sell print sweeping the bid at exchange time 1000 that
    reaches a clock 200 ns behind the venue's at local time 800."""
    return [
        depth_event(0, 0, 1, 99, 5),
        depth_event(0, 0, -1, 101, 5),
        trade_event(1_000, 800, -1, 99, 6),
        depth_event(1_100, 1_100, 1, 98, 1),
    ]


def test_a_print_stamped_after_it_reached_the_strategy_is_shown_at_the_exchange_stamp() -> None:
    from vietquant.hft import HftBacktest, TimeInForce

    def run() -> HftBacktest:
        bt = HftBacktest(_skewed_sweep(), UNIT, queue="risk_averse")
        bt.submit_buy_ticks(1, 99, 1, TimeInForce.GTX)  # behind the 5 lots on the bid
        seen = None
        while bt.wait_next_feed():
            if seen is None and bt.last_trades:
                seen = bt.current_timestamp
                bt.cancel(1)  # a strategy that pulls its bid on seeing a sweep
        bt.seen = seen  # type: ignore[attr-defined]
        return bt

    bt = run()
    assert bt.disorder["negative_latency"] == 1 == bt.negative_latency
    assert bt.seen >= 1_000  # not at 800: the print had not happened yet
    result = bt.finish()
    assert result.stats["negative_latency_events"] == 1
    assert result.stats["num_fills"] == 1  # the bid was still there when the print came
    clean = HftBacktest(
        [e._replace(local_ts=1_000) if e.kind == ev.TRADE else e for e in _skewed_sweep()], UNIT
    )
    assert clean.negative_latency == 0 and clean.finish().stats["negative_latency_events"] == 0


def test_refusing_a_tape_whose_local_clock_is_behind_the_venues() -> None:
    from vietquant.hft import HftBacktest

    with pytest.raises(ValueError, match="1 events arrive before the exchange produced them"):
        HftBacktest(_skewed_sweep(), UNIT, on_disorder="raise")
    fixed, _ = ev.clamp_negative_latency(_skewed_sweep())
    HftBacktest(fixed, UNIT, on_disorder="raise")  # repaired input is accepted


# -- deltas and snapshots older than the last quote (XS-6) ------------------------------------


def _quote(ts: int, bid, ask, init: int | None = None) -> rt.QuoteTick:
    return rt.QuoteTick(
        ts_event=ts,
        ts_init=ts if init is None else init,
        instrument=INST,
        bid=None if bid is None else Decimal(bid[0]),
        bid_size=Decimal(0) if bid is None else Decimal(bid[1]),
        ask=None if ask is None else Decimal(ask[0]),
        ask_size=Decimal(0) if ask is None else Decimal(ask[1]),
    )


def _replay(tape: list[Event]) -> tuple[dict[int, int], dict[int, int]]:
    from vietquant.hft import Depth

    d = Depth(Decimal(1), Decimal(1))
    for e in tape:
        if e.kind in (ev.DEPTH, ev.SNAPSHOT):
            d.set_level(e.side, e.price, e.qty)
        elif e.kind == ev.CLEAR:
            d.clear(e.side)
    return dict(d.bids), dict(d.asks)


def test_a_delta_older_than_the_last_quote_cannot_put_a_level_through_the_touch() -> None:
    stream = [
        _snap(0, [(99, 5), (98, 4)], [(101, 5), (102, 4)]),
        _quote(200, (99, 6), (101, 7)),
        _delta(100, Side.BUY, 100, 3, init=300),  # a better bid than the quote shows
        _delta(100, Side.SELL, 100, 3, init=310),  # an ask through the quoted bid
        _delta(100, Side.BUY, 99, 9, init=320),  # at the touch: the quote's size stands
        _delta(100, Side.BUY, 97, 8, init=330),  # behind the touch: kept
    ]
    bids, asks = _replay(events_from_runtime(stream, UNIT, instrument=INST))
    assert bids == {99: 6, 98: 4, 97: 8}
    assert asks == {101: 7, 102: 4}


def test_a_delta_stamped_at_or_after_the_last_quote_is_applied() -> None:
    stream = [
        _snap(0, [(99, 5)], [(101, 5)]),
        _quote(200, (99, 6), (101, 7)),
        _delta(200, Side.BUY, 100, 3),  # same stamp: it is not older
        _delta(250, Side.SELL, 100, 2, init=251),
    ]
    bids, asks = _replay(events_from_runtime(stream, UNIT, instrument=INST))
    assert 100 in asks  # the ask at 100 crosses the new bid at 100: Depth purges the bid
    assert 99 in bids or 100 not in bids


def test_a_snapshot_older_than_the_last_quote_is_clipped_to_it() -> None:
    stream = [
        _quote(200, (99, 6), (101, 7)),
        _snap(100, [(100, 3), (99, 5), (98, 4)], [(100, 9), (101, 5), (102, 4)], init=300),
    ]
    bids, asks = _replay(events_from_runtime(stream, UNIT, instrument=INST))
    assert bids == {99: 6, 98: 4}
    assert asks == {101: 7, 102: 4}


def test_a_quote_with_a_zero_size_touch_removes_it_and_a_side_without_price_clears_the_side() -> (
    None
):
    stream = [
        _snap(0, [(99, 5), (98, 4)], [(101, 5), (102, 4)]),
        _quote(10, (98, 4), (101, 5)),  # a bid of 99 moved down through the old touch
        _quote(20, None, (101, 5)),
        _quote(30, None, (101, 6)),  # still nothing on the bid side: no second clear
    ]
    tape = events_from_runtime(stream, UNIT, instrument=INST)
    assert [(e.kind, e.exch_ts, e.side) for e in tape if e.kind == ev.CLEAR] == [(ev.CLEAR, 20, 1)]
    assert _replay(tape) == ({}, {101: 6, 102: 4})


def _runtime_depth(stream) -> tuple[dict[int, int], dict[int, int]]:
    """The book of the runtime venue after ``stream`` (``SimulatedVenue._on_quote/_on_book``)."""
    from vietquant.runtime.cache import OrderBook
    from vietquant.runtime.venues.sim import _Market

    market = _Market()
    market.depth = OrderBook()
    for e in stream:
        if isinstance(e, rt.QuoteTick):
            market.bid, market.bid_size = e.bid, e.bid_size
            market.ask, market.ask_size = e.ask, e.ask_size
            market.quote_ts = e.ts_event
            market.quote_onto_depth()
        else:
            if isinstance(e, rt.BookSnapshot):
                market.depth.apply_snapshot(e)
            else:
                market.depth.apply_delta(e)
            if market.quote_ts > e.ts_event:
                market.quote_onto_depth()
            else:
                market.sync_from_depth()
    return (
        {int(p): int(q) for p, q in market.depth.bids.items()},
        {int(p): int(q) for p, q in market.depth.asks.items()},
    )


@pytest.mark.parametrize("seed", range(12))
def test_the_tape_replays_to_the_book_of_the_runtime_venue_on_random_streams(seed) -> None:
    import random

    rng = random.Random(seed)
    stream: list = [
        _snap(0, [(100 - i, 3 + i) for i in range(4)], [(102 + i, 3 + i) for i in range(4)])
    ]
    clock = 10
    for _ in range(300):
        clock += rng.randint(1, 5)
        stamp = clock - (rng.randint(1, 40) if rng.random() < 0.3 else 0)  # some are old news
        kind = rng.random()
        if kind < 0.35:
            bid = 100 - rng.randint(0, 3)
            ask = 102 + rng.randint(0, 3)
            stream.append(_quote(clock, (bid, rng.randint(1, 9)), (ask, rng.randint(1, 9))))
        elif kind < 0.85:
            side = rng.choice((Side.BUY, Side.SELL))
            price = 100 - rng.randint(0, 5) if side is Side.BUY else 102 + rng.randint(0, 5)
            stream.append(_delta(stamp, side, price, rng.choice((0, 0, 1, 2, 6)), init=clock))
        else:
            bids = [(100 - i, rng.randint(1, 9)) for i in range(rng.randint(1, 5))]
            asks = [(102 + i, rng.randint(1, 9)) for i in range(rng.randint(1, 5))]
            stream.append(_snap(stamp, bids, asks, init=clock))
    expected = _runtime_depth(stream)
    assert _replay(events_from_runtime(stream, UNIT, instrument=INST)) == expected


# -- the tape is cheap to build and Order.copy is complete (XS-7) -----------------------------


def test_order_copy_carries_every_field_and_is_independent() -> None:
    from vietquant.hft.orders import Order, OrderType, Request, Status, TimeInForce

    o = Order(7, -1, 123, 9, TimeInForce.GTX, OrderType.LIMIT, 55)
    for i, name in enumerate(Order.__slots__):
        if name not in ("order_id", "side", "price", "qty", "tif", "otype", "local_ts"):
            current = getattr(o, name)
            setattr(
                o,
                name,
                {
                    "status": Status.PARTIALLY_FILLED,
                    "req": Request.MODIFY,
                    "reason": "why",
                    "last_maker": not current,
                    "front": 3.5,
                    "front0": 4.5,
                    "cum_trade": 5.5,
                }.get(name, 1_000 + i),
            )
    c = o.copy()
    assert c is not o
    assert {n: getattr(c, n) for n in Order.__slots__} == {
        n: getattr(o, n) for n in Order.__slots__
    }
    c.leaves += 1
    assert o.leaves != c.leaves


def test_repeated_prices_and_sizes_convert_the_same_and_off_grid_still_raises() -> None:
    stream = [_delta(i, Side.BUY, 99 - i % 3, 1 + i % 2) for i in range(20)]
    tape = events_from_runtime(stream, UNIT, instrument=INST)
    assert [(e.price, e.qty) for e in tape] == [(99 - i % 3, 1 + i % 2) for i in range(20)]
    with pytest.raises(ValueError, match="book_delta"):
        events_from_runtime(
            [
                _delta(1, Side.BUY, 99, 1),
                stream[0].__class__(
                    ts_event=2,
                    ts_init=2,
                    instrument=INST,
                    side=Side.BUY,
                    price=Decimal("99.5"),
                    size=Decimal(1),
                ),
            ],
            UNIT,
        )
