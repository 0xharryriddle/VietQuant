"""Reference feeds, local-clock re-stamping and the cross-venue maker."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.hft import events as ev
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.config import run_config
from vietquant.hft.engine import HftBacktest
from vietquant.hft.events import Event, trade_event, with_feed_latency
from vietquant.hft.latency import ConstantLatency
from vietquant.hft.reference import (
    RefFeed,
    clip,
    load_ref_jsonl,
    ref_from_runtime,
    synthetic_lead_lag,
)
from vietquant.hft.strategies import CrossVenueMaker, MarketMaker
from vietquant.runtime.events import event_from_dict

MS = 1_000_000
T0 = 1_700_000_000_000_000_000
ASSET = HftAsset(symbol="X", tick_size=Decimal("1"), lot_size=Decimal("1"))
REF_ASSET = HftAsset(symbol="R", tick_size=Decimal("0.1"), lot_size=Decimal("0.001"))


def _quote(ts: int, bid: str, ask: str, size: str = "1", inst: str = "BINANCE_USDM:BTCUSDT"):
    return {
        "kind": "quote", "ts_event": ts, "ts_init": ts + 3 * MS, "instrument": inst,
        "bid": bid, "bid_size": size, "ask": ask, "ask_size": size,
    }  # fmt: skip


def _book(ts: int, local: int) -> list[Event]:
    return [
        Event(ev.DEPTH, ts, local, 1, 100, 10),
        Event(ev.DEPTH, ts, local, -1, 101, 10),
    ]


# ---- re-stamping and loaders ----------------------------------------------------------------


def test_with_feed_latency_restamps_from_the_exchange_clock() -> None:
    tape = [
        Event(ev.DEPTH, T0 + 5, T0 + 900, 1, 100, 1),
        Event(ev.DEPTH, T0, T0 + 950, -1, 101, 1),  # arrived later but produced first
        Event(ev.DEPTH, -1, T0 + 7, 1, 99, 1),  # no exchange stamp: kept as is
    ]
    out = with_feed_latency(tape, 2)
    assert [(e.exch_ts, e.local_ts) for e in out] == [
        (T0, T0 + 2),
        (T0 + 5, T0 + 7),
        (-1, T0 + 7),
    ]
    with pytest.raises(ValueError, match="negative"):
        with_feed_latency(tape, -1)


def test_prices_only_drops_size_only_quotes() -> None:
    stream = [
        event_from_dict(_quote(T0, "100.0", "100.1")),
        event_from_dict(_quote(T0 + MS, "100.0", "100.1", size="5")),  # size only
        event_from_dict(_quote(T0 + 2 * MS, "100.1", "100.2")),
        event_from_dict(_quote(T0 + 3 * MS, "1", "2", inst="BINANCE_USDM:ETHUSDT")),
    ]
    kept = ref_from_runtime(stream, REF_ASSET, instrument="BINANCE_USDM:BTCUSDT")
    full = ref_from_runtime(stream, REF_ASSET, instrument="BINANCE_USDM:BTCUSDT", prices_only=False)
    assert {e.exch_ts for e in kept} == {T0, T0 + 2 * MS}
    assert T0 + MS in {e.exch_ts for e in full}
    assert all(e.local_ts == e.exch_ts + 3 * MS for e in kept)
    with pytest.raises(ValueError, match="unknown kinds"):
        ref_from_runtime(stream, REF_ASSET, kinds=("ticker",))


def test_load_ref_jsonl_reads_only_the_wanted_files(tmp_path: Path) -> None:
    day = tmp_path / "2026-12-08"
    day.mkdir()
    rows = [_quote(T0, "100.0", "100.1"), _quote(T0 + MS, "100.2", "100.3")]
    (day / "quote__BINANCE_USDM_BTCUSDT.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    # a file that would fail to parse: it must not be opened for a quote-only reference (the
    # malformed line is not the last one, so the reader cannot take it for crash damage)
    (day / "book_delta__BINANCE_USDM_BTCUSDT.jsonl").write_text(
        "not json\n" + json.dumps(rows[0]) + "\n"
    )
    tape = load_ref_jsonl(tmp_path, REF_ASSET, instrument="BINANCE_USDM:BTCUSDT")
    assert {e.price for e in tape if e.side > 0} == {1000, 1002}
    with pytest.raises(ValueError, match="files of quote for BINANCE_USDM:ETHUSDT"):
        load_ref_jsonl(tmp_path, REF_ASSET, instrument="BINANCE_USDM:ETHUSDT")
    with pytest.raises(ValueError):
        load_ref_jsonl(
            tmp_path, REF_ASSET, instrument="BINANCE_USDM:BTCUSDT", kinds=("book_delta",)
        )


def test_clip_keeps_the_window_on_either_clock() -> None:
    tape = [Event(ev.DEPTH, T0 + i, T0 + 10 * i, 1, 100, 1) for i in range(5)]
    assert [e.exch_ts - T0 for e in clip(tape, T0 + 10, T0 + 30)] == [1, 2, 3]
    assert [e.exch_ts - T0 for e in clip(tape, T0 + 1, T0 + 2, clock="exch")] == [1, 2]
    with pytest.raises(ValueError):
        clip(tape, 0, 1, clock="wall")


# ---- engine -------------------------------------------------------------------------------


def test_reference_book_changes_at_its_local_stamp_only() -> None:
    tape = _book(T0, T0 + MS) + [trade_event(T0 + 50 * MS, T0 + 51 * MS, 1, 101, 1)]
    ref = [
        Event(ev.DEPTH, T0, T0 + 20 * MS, 1, 1000, 1),
        Event(ev.DEPTH, T0, T0 + 20 * MS, -1, 1001, 1),
        trade_event(T0 + 30 * MS, T0 + 40 * MS, -1, 1000, 2),
    ]
    bt = HftBacktest(tape, ASSET, refs={"binance": (REF_ASSET, ref)})
    book = bt.ref("binance")
    bt.elapse(19 * MS)  # local clock at T0 + 19 ms
    assert not book.has_bid
    assert bt.wait_next_feed()  # wakes on the reference event, not on the traded book
    assert bt.current_timestamp == T0 + 20 * MS
    bt.elapse(0)  # the ask of the same stamp
    assert (book.best_bid_tick, book.best_ask_tick) == (1000, 1001)
    bt.elapse(25 * MS)
    assert bt.ref_trades["binance"] == [(T0 + 40 * MS, -1, 1000, 2)]
    bt.clear_last_trades()
    assert bt.ref_trades["binance"] == []
    while bt.elapse(10 * MS):
        pass
    assert bt.done and bt.events_processed == 2 * len(tape)  # both clocks


def test_reference_feed_rules() -> None:
    tape = _book(T0, T0 + MS)
    with pytest.raises(ValueError, match="reference feeds need the Python engine"):
        HftBacktest(tape, ASSET, native=True, refs={"r": (REF_ASSET, [])})
    l3 = [Event(ev.ADD, T0, T0, 1, 1000, 1, 7)]
    with pytest.raises(ValueError, match="market-by-price"):
        HftBacktest(tape, ASSET, refs={"r": (REF_ASSET, l3)})
    bt = HftBacktest(tape, ASSET, refs={"r": RefFeed(REF_ASSET, [])})
    with pytest.raises(KeyError, match="no reference feed 'binance'"):
        bt.ref("binance")


# ---- the cross-venue maker on a planted lead ------------------------------------------------


def _run(strategy, lag_ms: float, *, duration_s: float = 240.0, ref_cut_s: float | None = None):
    asset, tape, ref = synthetic_lead_lag(seed=3, duration_s=duration_s, lag_ms=lag_ms)
    ref_tape = ref.events
    if ref_cut_s is not None:
        ref_tape = clip(ref_tape, 0, ref_tape[0].local_ts + int(ref_cut_s * 1e9))
    bt = HftBacktest(
        tape,
        asset,
        latency=ConstantLatency(5 * MS, 5 * MS),
        queue="risk_averse",
        exchange="partial",
        fees=FeeModel(maker_bps=Decimal(0), taker_bps=Decimal(0)),
        refs={"ref": RefFeed(ref.asset, ref_tape)},
    )
    strategy(bt)
    return bt, bt.finish().stats


def _cross() -> CrossVenueMaker:
    return CrossVenueMaker(ref="ref", half_spread_bps=1.0, qty_lots=100, max_position=500)


def test_cross_maker_earns_the_planted_lead_and_the_naive_maker_does_not() -> None:
    _, cross = _run(_cross(), 200.0)
    naive = MarketMaker(
        half_spread_ticks=5, qty_lots=100, max_position=500, skew_ticks_per_lot=0.02
    )
    _, plain = _run(naive, 200.0)
    assert cross["num_fills"] > 20 and cross["taker_fills"] == 0
    assert cross["pnl"] > 0
    assert plain["pnl"] < 0  # the same tape picks off quotes that ignore the reference


def test_cross_maker_finds_nothing_without_a_lead() -> None:
    _, stats = _run(_cross(), 0.0)
    assert stats["pnl"] <= 0 or stats["num_fills"] == 0


def test_cross_maker_pulls_quotes_when_the_reference_goes_quiet() -> None:
    strat = _cross()
    bt, stats = _run(strat, 200.0, ref_cut_s=60.0)
    cut = bt.ref("ref")  # the reference stopped at 60 s of its local clock
    assert cut.has_bid
    assert strat.stale_pulls > 0
    last_ref = 60 * 10**9
    late = [f for f in bt.fills if f.exch_ts - bt.start_ts > last_ref + 5 * 10**9 + 20 * MS]
    assert late == []
    assert not any(o.status.active for o in bt.orders.values())


def test_cross_maker_rejects_impossible_sizes() -> None:
    asset, tape, ref = synthetic_lead_lag(seed=1, duration_s=5.0)
    bt = HftBacktest(tape, asset, refs={"ref": ref})
    with pytest.raises(ValueError, match="qty_lots"):
        CrossVenueMaker(ref="ref", qty_lots=10, max_position=5)(bt)


# ---- config -------------------------------------------------------------------------------


def test_config_runs_a_lead_lag_tape_with_the_cross_maker() -> None:
    cfg = {
        "data": {"source": "lead_lag", "seed": 3, "duration_s": 120, "lag_ms": 200},
        "latency": {"model": "constant", "entry_ns": 5 * MS, "response_ns": 5 * MS},
        "queue": "risk_averse",
        "exchange": "partial",
        "strategy": {"name": "cross_maker", "ref": "ref", "half_spread_bps": 1.0,
                     "qty_lots": 100, "max_position": 500},
    }  # fmt: skip
    first, again = run_config(cfg), run_config(cfg)
    assert first.stats["num_fills"] > 0
    assert first.stats["pnl"] == again.stats["pnl"]  # seeded


def test_config_refs_from_a_recording(tmp_path: Path) -> None:
    rec = tmp_path / "bn"
    rec.mkdir()
    rows = [_quote(T0 + i * 100 * MS, f"{100 + i}.0", f"{100 + i}.1") for i in range(5)]
    (rec / "quote__BINANCE_USDM_BTCUSDT.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    tape_rows = [
        {"kind": "quote", "ts_event": T0 + i * 100 * MS, "ts_init": T0 + i * 100 * MS + 7 * MS,
         "instrument": "HYPERLIQUID:BTC", "bid": str(100 + i), "bid_size": "1", "ask": str(101 + i),
         "ask_size": "1"}
        for i in range(3)
    ]  # fmt: skip
    (tmp_path / "hl.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tape_rows))
    seen: list[int] = []

    def probe(bt: HftBacktest) -> None:
        while bt.wait_next_feed():
            bid = bt.ref("binance").best_bid_tick
            if not seen or seen[-1] != bid:
                seen.append(bid)

    cfg = {
        "data": {"source": "jsonl", "path": str(tmp_path / "hl.jsonl"), "local_latency_ns": MS},
        "asset": {"tick_size": "1", "lot_size": "1"},
        "refs": {"binance": {"path": str(rec), "instrument": "BINANCE_USDM:BTCUSDT",
                             "tick_size": "0.1", "lot_size": "0.001", "local_latency_ns": 2 * MS}},
        "strategy": {"callable": f"{__name__}:_probe_strategy", "params": {}},
    }  # fmt: skip
    _PROBE["fn"] = probe
    run_config(cfg)
    # re-stamped, the traded tape ends at T0 + 201 ms and the reference quotes arrive at
    # T0 + 2, 102, 202, ... ms: the last one the strategy can see is the second
    assert seen == [0, 1000, 1010]
    bad = dict(cfg, refs={"binance": {"path": str(rec), "instrument": "X:Y", "tick_size": "1",
                                      "colour": "red"}})  # fmt: skip
    with pytest.raises(ValueError, match="unknown keys"):
        run_config(bad)
    clash = dict(cfg, data={"source": "lead_lag", "duration_s": 5},
                 refs={"ref": cfg["refs"]["binance"]})  # fmt: skip
    with pytest.raises(ValueError, match="clash"):
        run_config(clash)


_PROBE: dict[str, object] = {}


def _probe_strategy(bt: HftBacktest) -> None:
    _PROBE["fn"](bt)  # type: ignore[operator]
