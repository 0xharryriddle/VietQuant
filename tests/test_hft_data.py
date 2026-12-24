"""Event tapes: two-clock validation, loaders, synthetic generator."""

from __future__ import annotations

import random
from dataclasses import replace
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


def test_a_print_with_no_change_at_its_price_is_kept_once() -> None:
    """A print at 101 and a change of the bid at 99 in one block: two events, not three."""
    stream = [
        _snap(0, [(99, 5)], [(101, 5)]),
        _delta(20, Side.BUY, 99, 3, init=21),
        _print(20, 101, 2, Side.BUY, init=22),
    ]
    tape = events_from_runtime(stream, UNIT, instrument=INST)
    assert [(e.kind, e.price, e.qty) for e in tape if e.exch_ts == 20] == [
        (ev.TRADE, 101, 2),
        (ev.DEPTH, 99, 3),
    ]


def _arrived(block: list) -> list:
    """``block`` stamped with local times in the order given (the order it arrived in)."""
    return [replace(e, ts_init=e.ts_event + 10 + i) for i, e in enumerate(block)]


def _bid_fills(stream, queue="risk_averse", qty=1) -> list[tuple[int, int]]:
    """``(exch_ts, lots)`` of the fills of a ``qty``-lot bid at 99 that joins at local time 100."""
    from vietquant.hft import HftBacktest, TimeInForce

    tape = events_from_runtime(stream, UNIT, instrument=INST)
    bt = HftBacktest(tape, UNIT, queue=queue, exchange="partial")
    bt.elapse(100)
    bt.submit_buy_ticks(1, 99, qty, TimeInForce.GTX)
    while bt.elapse(1_000):
        pass
    return [(f.exch_ts, f.qty) for f in bt.finish().fills]


def _stamp(tape, ts) -> list[tuple[int, int]]:
    return [(e.kind, e.qty) for e in tape if e.exch_ts == ts]


T, DEP = ev.TRADE, ev.DEPTH


@pytest.mark.parametrize("change_at", [0, 1, 2, 3])
def test_every_print_of_a_block_runs_before_its_change_and_empties_the_queue_once(
    change_at,
) -> None:
    """Prints of 4, 4 and 2 lots sell the 10 lots ahead of our bid and the level shows 0: the
    order is exactly at the front, so it fills only from a later print, wherever the change of
    the level arrived in the block."""
    block = [_print(1_000, 99, q, Side.SELL) for q in (4, 4, 2)]
    block.insert(change_at, _delta(1_000, Side.BUY, 99, 0))
    stream = [
        _snap(0, [(99, 10)], [(101, 5)]),
        *_arrived(block),
        _delta(2_000, Side.BUY, 98, 1),
        _print(3_000, 99, 1, Side.SELL),
    ]
    tape = events_from_runtime(stream, UNIT, instrument=INST)
    assert _stamp(tape, 1_000) == [(T, 4), (T, 4), (T, 2), (DEP, 0)]
    assert _bid_fills(stream) == [(3_000, 1)]


@pytest.mark.parametrize("changes_at", [0, 1, 3])
def test_the_end_state_sent_twice_takes_every_print_of_the_block(changes_at) -> None:
    """Level 10, three 1-lot prints and the state at the end of the block twice (7 lots, as a
    snapshot and the best bid and offer of one block show it): 7 lots stay ahead of our bid, so
    a 7-lot print does not fill it and the next lot does."""
    block = [_print(1_000, 99, 1, Side.SELL) for _ in range(3)]
    block[changes_at:changes_at] = [_delta(1_000, Side.BUY, 99, 7), _delta(1_000, Side.BUY, 99, 7)]
    stream = [
        _snap(0, [(99, 10)], [(101, 5)]),
        *_arrived(block),
        _print(2_000, 99, 7, Side.SELL),
        _print(3_000, 99, 1, Side.SELL),
    ]
    tape = events_from_runtime(stream, UNIT, instrument=INST)
    assert _stamp(tape, 1_000) == [(T, 1), (T, 1), (T, 1), (DEP, 7), (DEP, 7)]
    assert _bid_fills(stream) == [(3_000, 1)]


@pytest.mark.parametrize("prints", [(4,), (1, 1, 1, 1)])
def test_a_level_refilled_in_its_block_still_counts_every_print_once(prints) -> None:
    """Level 11, 4 lots traded and 2 lots added in one block, whose end state (9) comes twice
    and first: 7 of the 11 lots ahead of our bid are left, not 9 less the prints."""
    block = [_delta(1_000, Side.BUY, 99, 9), _delta(1_000, Side.BUY, 99, 9)]
    block += [_print(1_000, 99, q, Side.SELL) for q in prints]
    stream = [
        _snap(0, [(99, 11)], [(101, 5)]),
        *_arrived(block),
        _print(2_000, 99, 7, Side.SELL),
        _print(3_000, 99, 1, Side.SELL),
    ]
    assert _bid_fills(stream) == [(3_000, 1)]


def test_a_change_after_each_match_keeps_the_print_it_shows_in_front_of_it() -> None:
    """A book built from orders sends the level after each match: 11 -> 10 -> 9 -> 8 for three
    1-lot prints.  Whichever arrives first, each print goes right before its change."""
    changes = [_delta(1_000, Side.BUY, 99, q) for q in (10, 9, 8)]
    prints = [_print(1_000, 99, 1, Side.SELL) for _ in range(3)]
    for block in (changes + prints, prints + changes):
        stream = [_snap(0, [(99, 11)], [(101, 5)]), *_arrived(block)]
        tape = events_from_runtime(stream, UNIT, instrument=INST)
        assert _stamp(tape, 1_000) == [(T, 1), (DEP, 10), (T, 1), (DEP, 9), (T, 1), (DEP, 8)]


def test_a_level_that_moves_and_comes_back_keeps_each_print_at_its_own_change() -> None:
    """Level 10: 3 lots traded (7), 3 added (10), 3 traded (7), a change after each.  The first
    change shows the size the last one will, yet only the first print is behind it."""
    changes = [_delta(1_000, Side.BUY, 99, q) for q in (7, 10, 7)]
    prints = [_print(1_000, 99, 3, Side.SELL) for _ in range(2)]
    for block in (changes + prints, prints + changes):
        stream = [_snap(0, [(99, 10)], [(101, 5)]), *_arrived(block)]
        tape = events_from_runtime(stream, UNIT, instrument=INST)
        assert _stamp(tape, 1_000) == [(T, 3), (DEP, 7), (DEP, 10), (T, 3), (DEP, 7)]


def test_an_iceberg_refill_reported_with_its_match_leaves_the_print_in_front() -> None:
    """Level 10: 3 lots traded and 1 shown again in one message (8), then 1 added (9).  No
    change falls by the print, and the last one is a rise: the print belongs before the fall, so
    7 lots are left ahead of our bid and it fills after 8 more lots."""
    block = [_delta(1_000, Side.BUY, 99, 8), _delta(1_000, Side.BUY, 99, 9)]
    stream = [
        _snap(0, [(99, 10)], [(101, 5)]),
        *_arrived([*block, _print(1_000, 99, 3, Side.SELL)]),
        _print(2_000, 99, 6, Side.SELL),
        _print(3_000, 99, 1, Side.SELL),
        _print(4_000, 99, 1, Side.SELL),
    ]
    assert _bid_fills(stream) == [(4_000, 1)]


def test_a_print_that_arrives_after_the_next_blocks_change_is_counted_once() -> None:
    """The print that empties the 10 lots ahead of our bid is delivered after a change of the
    next block: it still runs before its own block's change, and only a later print fills us."""
    late = [
        _delta(1_000, Side.BUY, 99, 0, init=1_010),
        _delta(1_100, Side.BUY, 98, 1, init=1_110),
        _print(1_000, 99, 10, Side.SELL, init=1_120),
    ]
    stream = [_snap(0, [(99, 10)], [(101, 5)]), *late, _print(2_000, 99, 1, Side.SELL)]
    assert _bid_fills(stream) == [(2_000, 1)]


def test_without_a_known_level_all_prints_of_the_stamp_go_first() -> None:
    """Prints of 4 and 2 lots and the level going to 6, then 0.  At a known level of 10, 6 is
    what the 4-lot print leaves, so the 2-lot print waits for the 0.  When the level was never
    seen, or a quote without a bid dropped it, both prints go first."""
    block = _arrived(
        [
            _delta(1_000, Side.BUY, 99, 6),
            _delta(1_000, Side.BUY, 99, 0),
            _print(1_000, 99, 4, Side.SELL),
            _print(1_000, 99, 2, Side.SELL),
        ]
    )
    known = [_snap(0, [(99, 10)], [(101, 5)]), *block]
    unseen = [_snap(0, [(98, 10)], [(101, 5)]), *block]
    dropped = [*known[:1], _quote(500, None, (101, 5)), *block]
    order = [
        _stamp(events_from_runtime(s, UNIT, instrument=INST), 1_000)
        for s in (known, unseen, dropped)
    ]
    assert order[0] == [(T, 4), (DEP, 6), (T, 2), (DEP, 0)]
    assert order[1] == order[2] == [(T, 4), (T, 2), (DEP, 6), (DEP, 0)]


def _queue_stream(seed: int, cancels: bool) -> tuple[list, list[tuple[int, int]]]:
    """A bid level at 99 built from orders, and the exact fills of a 5-lot bid that joins behind
    its 20 lots at the start.  Each exchange stamp has one to four actions: orders added at the
    back, sells executed from the front and, with ``cancels``, orders behind ours cancelled.  The
    level is sent after each action (a book built from orders) or once or twice at the end of
    the stamp (a snapshot, a best bid and offer), and the prints and the changes arrive in a
    random interleaving.  Our bid is not on the feed: it fills by the volume that trades past
    the 20 lots ahead of it."""
    rng = random.Random(seed)
    ahead, behind, volume, filled = 20, 0, 0, 0
    stream: list = [_snap(0, [(99, 20)], [(101, 50)])]
    fills: list[tuple[int, int]] = []
    for b in range(1, 301):
        ts = b * 1_000
        prints: list = []
        changes: list = []
        each, start = rng.random() < 0.5, ahead + behind
        for _ in range(rng.randint(1, 4)):
            level, u = ahead + behind, rng.random()
            if u < 0.5 and level > 1:
                qty = rng.randint(1, min(level - 1, 6))
                prints.append(_print(ts, 99, qty, Side.SELL))
                eaten = min(ahead, qty)
                ahead, behind, volume = ahead - eaten, behind - (qty - eaten), volume + qty
                now = min(5, max(0, volume - 20))
                if now > filled:
                    fills.append((ts, now - filled))
                    filled = now
            elif u < 0.8 or not cancels or not behind:
                behind += rng.randint(1, 5)
            else:
                behind -= rng.randint(1, behind)
            if each:
                changes.append(_delta(ts, Side.BUY, 99, ahead + behind))
        if not each and ahead + behind != start:
            changes += [_delta(ts, Side.BUY, 99, ahead + behind)] * rng.randint(1, 2)
        merged = []
        while prints or changes:
            source = prints if prints and (not changes or rng.random() < 0.5) else changes
            merged.append(source.pop(0))
        stream += _arrived(merged)
    return stream, fills


@pytest.mark.parametrize(
    ("queue", "cancels"),
    [("risk_averse", True), ({"model": "prob", "fn": "power", "n": 2.0}, False)],
)
@pytest.mark.parametrize("seed", range(1, 31))
def test_an_order_at_a_known_place_in_a_true_queue_gets_exactly_its_fills(seed, queue, cancels):
    """Risk-averse treats every decrease that is not a print as a cancellation behind us, the
    probability queue splits it; with cancellations only behind us (risk-averse) or none (the
    probability queue) either knows the queue exactly, so the fills are exact, whatever shape
    the changes come in and whichever message arrives first."""
    stream, fills = _queue_stream(seed, cancels)
    assert fills  # not vacuous
    assert _bid_fills(stream, queue, qty=5) == fills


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
