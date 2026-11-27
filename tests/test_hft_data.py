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
    assert bt.disorder == {"exch": 1, "local": 1}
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
