"""Replay merging and the JSONL recorder round trip."""

from __future__ import annotations

import gzip
import json
from decimal import Decimal

import pytest

from vietquant.core.domain import Side
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.runtime.bus import Bus
from vietquant.runtime.events import (
    EVENT_TYPES,
    BarEvent,
    BookLevel,
    BookSnapshot,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    TradeTick,
    event_from_dict,
)
from vietquant.runtime.recorder import EventSink, JsonlSink, MemorySink, Recorder
from vietquant.runtime.replay import bar_events, merge_events, read_jsonl, window

D = Decimal


def trade(ts: int, tag: str, instrument: str = "X:A") -> TradeTick:
    return TradeTick(
        ts_event=ts, ts_init=ts, instrument=instrument, price=D("10.5"), size=D(1), trade_id=tag
    )


def tags(events) -> list[str]:
    return [e.trade_id for e in events]


def test_merge_orders_by_ts_init_with_stable_tie_breaking():
    a = [trade(1, "a1"), trade(3, "a3"), trade(3, "a3b"), trade(7, "a7")]
    b = [trade(2, "b2"), trade(3, "b3"), trade(8, "b8")]
    c = [trade(3, "c3")]
    merged = list(merge_events(a, b, c))
    assert tags(merged) == ["a1", "b2", "a3", "a3b", "b3", "c3", "a7", "b8"]
    assert tags(merge_events(c, b, a))[2:5] == ["c3", "b3", "a3"]  # source order breaks ties
    assert tags(merge_events(a)) == tags(a)
    assert list(merge_events()) == []


def test_merge_rejects_a_source_that_goes_backwards_and_accepts_generators():
    with pytest.raises(ValueError, match="not sorted"):
        list(merge_events([trade(5, "x"), trade(4, "y")]))
    gen = (trade(t, str(t)) for t in (1, 2, 3))
    assert tags(merge_events(gen, [trade(2, "z")])) == ["1", "2", "z", "3"]


def test_window_bounds_are_inclusive():
    events = [trade(t, str(t)) for t in range(1, 8)]
    assert tags(window(events, 3, 5)) == ["3", "4", "5"]
    assert tags(window(events, None, 2)) == ["1", "2"]
    assert tags(window(events, 6)) == ["6", "7"]


def test_start_skips_earlier_lines_without_changing_what_the_window_keeps(tmp_path):
    book = BookSnapshot(
        ts_event=4,
        ts_init=4,
        instrument="X:A",
        bids=(BookLevel(price=D("10"), size=D("1")),),
        asks=(BookLevel(price=D("11"), size=D("1")),),
    )
    lines = [json.dumps(trade(t, str(t)).to_dict(), separators=(",", ":")) for t in (1, 2, 3)]
    # key orders and spacing other writers use: ts_init after a list, and after a space
    nested = {"bids": book.to_dict()["bids"], **book.to_dict()}
    lines += [json.dumps(nested), json.dumps(trade(5, "5").to_dict())]
    lines += [json.dumps(trade(t, str(t)).to_dict(), separators=(",", ":")) for t in (6, 7)]
    path = tmp_path / "mixed.jsonl"
    path.write_text("\n".join(lines) + "\n")
    for start in (0, 2, 4, 5, 6, 8):
        expected = list(window(read_jsonl(path), start))
        assert list(window(read_jsonl(path, start_ns=start), start)) == expected
        assert list(window(merge_events(path, start_ns=start), start)) == expected
    # the skipped lines are not decoded: damage before the start no longer stops the read
    path.write_text(lines[0] + "\n" + lines[1].replace("10.5", "ten") + "\n" + "\n".join(lines[2:]))
    with pytest.raises(ValueError, match="mixed.jsonl:2"):
        list(read_jsonl(path))
    assert [e.ts_init for e in read_jsonl(path, start_ns=3)] == [3, 4, 5, 6, 7]


def test_bar_events_follow_the_bar_engine_clock_and_order():
    from datetime import UTC, datetime

    instruments, bars = synthetic_universe(
        ["BBB", "AAA"], start=datetime(2025, 1, 1, tzinfo=UTC), periods=4, seed=3
    )
    data = MarketData.from_bars(bars)
    events = list(bar_events(data, venue="SIM", interval="1d"))
    assert len(events) == 8 and all(isinstance(e, BarEvent) for e in events)
    assert [e.instrument for e in events[:2]] == ["SIM:AAA", "SIM:BBB"]  # symbols sorted per ts
    assert all(e.ts_event == e.ts_init for e in events)
    first = data.bar("AAA", data.timeline[0])
    assert (events[0].open, events[0].close, events[0].volume) == (
        first.open,
        first.close,
        first.volume,
    )
    assert [e.ts_init for e in events] == sorted(e.ts_init for e in events)
    assert [e.ts_init for e in bar_events(bars)] == [e.ts_init for e in events]


def sample_events():
    return [
        trade(1_700_000_000_000_000_000, "t1"),
        QuoteTick(
            ts_event=1_700_000_000_000_000_001,
            ts_init=1_700_000_000_000_000_002,
            instrument="X:A",
            bid=D("10.1"),
            bid_size=D(3),
            ask=None,
            ask_size=D(0),
        ),
        BookSnapshot(
            ts_event=1_700_000_000_000_000_003,
            ts_init=1_700_000_000_000_000_003,
            instrument="X:B",
            bids=(BookLevel(price=D(9), size=D(2)),),
            asks=(BookLevel(price=D(11), size=D(4)),),
            sequence=7,
        ),
        BarEvent(
            ts_event=1_700_086_400_000_000_000,  # next UTC day
            ts_init=1_700_086_400_000_000_000,
            instrument="X:A",
            interval="1d",
            open=D(1),
            high=D(2),
            low=D(1),
            close=D("1.5"),
            volume=D(100),
        ),
        OrderEvent(
            ts_event=1_700_086_400_000_000_001,
            ts_init=1_700_086_400_000_000_001,
            client_order_id="C1",
            instrument="X:A",
            state=OrderState.FILLED,
            side=Side.BUY,
            quantity=D(1),
            order_type="limit",
            price=D(1),
            filled=D(1),
        ),
        FillEvent(
            ts_event=1_700_086_400_000_000_002,
            ts_init=1_700_086_400_000_000_002,
            client_order_id="C1",
            instrument="X:A",
            side=Side.BUY,
            price=D(1),
            quantity=D(1),
        ),
        LogEvent(
            ts_event=1_700_086_400_000_000_003,
            ts_init=1_700_086_400_000_000_003,
            level="info",
            message="hello",
            data={"k": "v"},
        ),
    ]


@pytest.mark.parametrize("compress", [False, True])
def test_jsonl_round_trip_is_lossless_and_files_are_per_day_kind_and_instrument(tmp_path, compress):
    events = sample_events()
    sink = JsonlSink(tmp_path, compress=compress)
    assert isinstance(sink, EventSink) and isinstance(MemorySink(), EventSink)
    for event in events:
        sink.write(event)
    sink.close()
    suffix = ".jsonl.gz" if compress else ".jsonl"
    files = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*" + suffix))
    (run,) = {p.parent.name for p in tmp_path.rglob("*" + suffix)}
    assert run.startswith("run-")  # one run folder per sink instance
    assert files == [
        f"2023-11-14/{run}/book__X_B{suffix}",
        f"2023-11-14/{run}/quote__X_A{suffix}",
        f"2023-11-14/{run}/trade__X_A{suffix}",
        f"2023-11-15/{run}/bar__X_A{suffix}",
        f"2023-11-15/{run}/fill__X_A{suffix}",
        f"2023-11-15/{run}/log{suffix}",
        f"2023-11-15/{run}/order__X_A{suffix}",
    ]
    assert sink.written == len(events)
    back = list(read_jsonl(tmp_path))
    assert back == events  # exact Decimals, None fields, enums, nested levels, dict payloads
    assert [e.to_dict() for e in back] == [e.to_dict() for e in events]


def test_recorded_lines_are_plain_json_that_event_from_dict_accepts(tmp_path):
    sink = JsonlSink(tmp_path)
    sink.write(trade(1_700_000_000_000_000_000, "t"))
    sink.close()
    (path,) = tmp_path.rglob("*.jsonl")
    line = path.read_text().strip()
    assert json.loads(line)["price"] == "10.5"  # Decimals are strings, never floats
    assert event_from_dict(json.loads(line)).price == D("10.5")


def test_sink_bounds_open_files_and_a_restart_writes_its_own_run_folder(tmp_path):
    first = JsonlSink(tmp_path, compress=True, max_open_files=2)
    for i in range(6):  # six instruments with two open files at a time
        first.write(trade(1_700_000_000_000_000_000 + i, f"a{i}", instrument=f"X:S{i}"))
    first.write(trade(1_700_000_000_000_000_100, "again", instrument="X:S0"))  # reopened in append
    first.close()
    second = JsonlSink(tmp_path, compress=True)
    second.write(trade(1_700_000_000_000_000_200, "restart", instrument="X:S0"))
    second.close()
    got = tags(read_jsonl(tmp_path))
    assert sorted(got) == sorted(["a0", "a1", "a2", "a3", "a4", "a5", "again", "restart"])
    s0_files = sorted(tmp_path.rglob("trade__X_S0*"))
    assert len(s0_files) == 2 and s0_files[0].parent != s0_files[1].parent
    # the restart never appends to the first run's file
    assert sorted(tags(read_jsonl(f)) for f in s0_files) == [["a0", "again"], ["restart"]]
    assert tags(read_jsonl(tmp_path, instruments=["X:S0"])) == ["a0", "again", "restart"]


def test_recorder_attaches_to_the_bus_with_kind_filter(tmp_path):
    bus = Bus()
    memory = MemorySink()
    recorder = Recorder(memory)  # default: market data only
    recorder.attach(bus)
    for event in sample_events():
        bus.publish(event)
    assert [e.kind for e in memory.events] == ["trade", "quote", "book", "bar"]
    recorder.detach()
    bus.publish(trade(1, "late"))
    assert len(memory.events) == 4

    everything = MemorySink()
    all_kinds = Recorder(everything, kinds=EVENT_TYPES)
    all_kinds.attach(bus)
    for event in sample_events():
        bus.publish(event)
    assert len(everything.events) == len(sample_events())
    with pytest.raises(ValueError, match="unknown event kinds"):
        Recorder(memory, kinds=["tradez"])
    with pytest.raises(RuntimeError):
        all_kinds.attach(bus)


def test_recorded_session_replays_into_the_same_stream(tmp_path):
    day_one = [trade(1_700_000_000_000_000_000 + i * 10, f"d1-{i}") for i in range(5)]
    day_two = [trade(1_700_086_400_000_000_000 + i * 10, f"d2-{i}") for i in range(5)]
    other = [trade(1_700_000_000_000_000_015, "mid", instrument="X:B")]
    sink = JsonlSink(tmp_path / "rec")
    for event in merge_events(day_one + day_two, other):
        sink.write(event)
    sink.close()
    replayed = list(merge_events(tmp_path / "rec"))
    assert tags(replayed) == tags(merge_events(day_one + day_two, other))
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no .jsonl"):
        list(read_jsonl(tmp_path / "empty"))
    (tmp_path / "bad.jsonl").write_text('{"kind":"trade"}\n{"kind":"trade"}\n')
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        list(read_jsonl(tmp_path / "bad.jsonl"))
    with pytest.raises(ValueError, match="does not exist"):
        list(read_jsonl(tmp_path / "missing.jsonl"))


def test_merging_one_run_folder_twice_keeps_the_traded_volume(tmp_path):
    import warnings

    tape = [trade(1_700_000_000_000_000_000 + i, f"t{i}") for i in range(3)]
    anonymous = trade(1_700_000_000_000_000_001, "", instrument="X:B")  # no trade id
    sink = JsonlSink(tmp_path / "rec")
    for event in merge_events(tape, [anonymous]):
        sink.write(event)
    sink.close()
    assert sum(e.size for e in merge_events(tmp_path / "rec")) == 4
    with pytest.warns(RuntimeWarning, match=r"dropped 3 event\(s\).*the first: trade t0 of X:A"):
        twice = list(merge_events(tmp_path / "rec", tmp_path / "rec"))
    # the three identified trades once; the trade without an id cannot be matched: kept twice
    assert tags(twice) == ["t0", "t1", "", "", "t2"]
    assert sum(e.size for e in twice) == 5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kept = tags(merge_events([trade(1, "x"), trade(2, "x")], [trade(3, "y")]))
    assert kept == ["x", "x", "y"]  # a repeat inside one source is what the recorded run got


def test_two_paper_runs_that_number_their_fills_alike_both_count():
    def fill(ts, order, trade_id="PAPER-T1"):
        return FillEvent(
            ts_event=ts,
            ts_init=ts,
            client_order_id=order,
            instrument="X:A",
            side=Side.BUY,
            price=Decimal(10),
            quantity=Decimal(1),
            trade_id=trade_id,
        )

    first, second = [fill(1, "A-1")], [fill(2, "B-1")]
    assert list(merge_events(first, second)) == first + second
    with pytest.warns(RuntimeWarning, match=r"dropped 1 event\(s\)"):  # one run read twice
        assert list(merge_events(first, second, second)) == first + second


def test_a_repeated_trade_is_recognised_for_an_hour():
    hour = 3600 * 10**9
    first = [trade(0, "a"), trade(hour - 1, "b"), trade(2 * hour, "c")]
    again = [trade(hour - 2, "a"), trade(2 * hour - 2, "b"), trade(3 * hour + 1, "c")]
    with pytest.warns(RuntimeWarning, match=r"dropped 2 event\(s\)"):
        assert tags(merge_events(first, again[:2])) == ["a", "b", "c"]
    late = [trade(5 * hour, "a")]  # far past the memory: nothing says it is the same trade
    assert tags(merge_events(first, late)) == ["a", "b", "c", "a"]


def test_gzip_member_boundaries_do_not_hide_events(tmp_path):
    sink = JsonlSink(tmp_path, compress=True, max_open_files=1)
    for i in range(4):
        sink.write(trade(1_700_000_000_000_000_000 + i, f"x{i}", instrument="X:A"))
        sink.write(trade(1_700_000_000_000_000_000 + i, f"y{i}", instrument="X:B"))
    sink.close()
    with gzip.open(next(tmp_path.rglob("trade__X_A*")), "rt") as handle:
        assert len(handle.read().splitlines()) == 4


def test_read_jsonl_picks_files_by_kind_and_instrument(tmp_path) -> None:
    from vietquant.runtime.recorder import instrument_tag

    sink = JsonlSink(tmp_path)
    for i, inst in enumerate(["HL:BTC", "HL:ETH", "BN:BTC/USD"]):
        sink.write(
            QuoteTick(
                ts_event=i,
                ts_init=i,
                instrument=inst,
                bid=Decimal(1),
                bid_size=Decimal(1),
                ask=Decimal(2),
                ask_size=Decimal(1),
            )
        )
    sink.close()
    day = next(tmp_path.glob("*/run-*"))
    (day / "order__HL_BTC.jsonl").write_text("not json\n")  # outputs are never opened
    got = list(read_jsonl(tmp_path, kinds=["quote"], instruments=["HL:BTC", "BN:BTC/USD"]))
    assert [e.instrument for e in got] == ["HL:BTC", "BN:BTC/USD"]
    assert instrument_tag("BN:BTC/USD") == "BN_BTC-USD"
    single = list(read_jsonl(day / "quote__HL_ETH.jsonl", instruments=["HL:BTC"]))
    assert single == []
    with pytest.raises(ValueError, match="files of trade under"):
        list(read_jsonl(tmp_path, kinds=["trade"]))
