"""Funding of perpetual positions: schedules from FundingEvents, accrual in the engine, loaders."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.hft import ConstantLatency, HftAsset, HftBacktest, OrderType, depth_event
from vietquant.hft import fees as hf
from vietquant.hft.config import build_fees, build_funding, run_config
from vietquant.hft.data import (
    events_from_runtime,
    funding_from_runtime,
    load_jsonl_with_funding,
    load_lake_with_funding,
    runtime_from_events,
)
from vietquant.runtime import events as rt
from vietquant.runtime.recorder import JsonlSink

D = Decimal
HOUR = 3_600 * 1_000_000_000
ASSET = HftAsset("BTC", D("0.01"), D(1))
INST = "HYPERLIQUID:BTC"


def fe(ts: int, rate: str, **kw) -> rt.FundingEvent:
    kw.setdefault("interval_ns", HOUR)
    return rt.FundingEvent(
        ts_event=ts, ts_init=ts + 5, instrument=kw.pop("instrument", INST), rate=D(rate), **kw
    )


def book_tape(until: int = 10 * HOUR):
    """A frozen book: bid 99.99 / ask 100.01 (mid 100.00) from t=1 to the end."""
    return [
        depth_event(1, 1, 1, 9999, 1000),
        depth_event(1, 1, -1, 10001, 1000),
        depth_event(until, until, 1, 9999, 1000),
    ]


def long_bt(schedule, lots: int = 10, **kw) -> HftBacktest:
    bt = HftBacktest(book_tape(), ASSET, funding=schedule, native=False, **kw)
    bt.elapse(10)
    bt.submit_buy_order(1, 0, lots, otype=OrderType.MARKET, wait=True)
    return bt


# ---- schedule from events ------------------------------------------------------------------


def test_settled_events_become_points_priced_per_venue_basis() -> None:
    events = [
        fe(HOUR, "0.0001", settled=True, mark_price=D(101), index_price=D(100)),
        fe(2 * HOUR, "-0.0002", settled=True, mark_price=D(103)),  # no oracle: falls back to mark
    ]
    hl = funding_from_runtime(events, "hyperliquid")
    assert [(p.ts, p.rate, p.price, p.settled) for p in hl.points] == [
        (HOUR, D("0.0001"), D(100), True),  # Hyperliquid prices at the oracle (index) price
        (2 * HOUR, D("-0.0002"), D(103), True),
    ]
    bn = funding_from_runtime(events, "binance-usdm")
    assert [p.price for p in bn.points] == [D(101), D(103)]  # Binance prices at the mark price
    assert hl.convention is hf.HYPERLIQUID_FUNDING


def test_predicted_rate_last_before_the_settlement_is_the_one_charged() -> None:
    nxt = 8 * HOUR
    events = [
        fe(HOUR, "0.0001", interval_ns=8 * HOUR, next_funding_ns=nxt, mark_price=D(100)),
        fe(7 * HOUR, "0.0003", interval_ns=8 * HOUR, next_funding_ns=nxt, mark_price=D(105)),
        # an announcement stamped after its own settlement is stale and ignored
        fe(9 * HOUR, "0.0009", interval_ns=8 * HOUR, next_funding_ns=nxt, mark_price=D(1)),
        fe(10 * HOUR, "0.0002", interval_ns=8 * HOUR, next_funding_ns=16 * HOUR, mark_price=D(110)),
    ]
    s = funding_from_runtime(events, "binance-usdm")
    assert [(p.ts, p.rate, p.price, p.settled) for p in s.points] == [
        (nxt, D("0.0003"), D(105), False),
        (16 * HOUR, D("0.0002"), D(110), False),
    ]


def test_missing_next_funding_time_is_inferred_from_the_interval() -> None:
    s = funding_from_runtime(
        [fe(HOUR + 5, "0.0001", next_funding_ns=0, index_price=D(100))], "hyperliquid"
    )
    assert [p.ts for p in s.points] == [2 * HOUR]  # next hourly boundary
    s8 = funding_from_runtime(
        [fe(9 * HOUR, "0.0001", interval_ns=0, next_funding_ns=0, mark_price=D(100))],
        "binance-usdm",
    )
    assert [p.ts for p in s8.points] == [16 * HOUR]  # 00:00 / 08:00 / 16:00 UTC


def test_a_settled_event_replaces_the_predicted_point_near_it_and_instruments_are_split() -> None:
    events = [
        fe(30 * 60 * 10**9, "0.0005", next_funding_ns=HOUR, index_price=D(100)),
        fe(HOUR + 3_000_000, "0.0004", settled=True, index_price=D(100)),  # 3 ms late
        fe(HOUR, "0.5", instrument="HYPERLIQUID:ETH", settled=True),
    ]
    s = funding_from_runtime(events, "hyperliquid", instrument=INST)
    assert [(p.rate, p.settled) for p in s.points] == [(D("0.0004"), True)]
    assert len(funding_from_runtime(events, "hyperliquid")) == 2  # both instruments


# ---- accrual in the engine ------------------------------------------------------------------


def test_a_long_pays_a_positive_rate_at_the_settlement_price() -> None:
    sched = hf.FundingSchedule.from_points([(HOUR, "0.0001", "105"), (2 * HOUR, "-0.0002")])
    bt = long_bt(sched, 10)
    cash0 = bt.x_state.balance
    bt.elapse(3 * HOUR)
    first, second = bt.funding_log
    # position 10, price 105 (the point's own price), rate +1 bp: the long pays 0.105
    assert first[:4] == (HOUR, 10, D(105), D("0.0001"))
    assert first[4] == D("-0.1050")
    # no price on the point: the exchange mid (100.00); negative rate: the long receives
    assert second[2] == D("100.00") and second[4] == D("0.2000")
    assert bt.x_state.balance - cash0 == D("0.0950")
    res = bt.finish()
    assert res.stats["funding_pnl"] == D("0.0950") and res.stats["funding_settlements"] == 2
    # pnl = funding + position marked to the mid (1000.00) - cost at the ask (1000.10)
    assert res.stats["pnl"] == D("0.0950") - D("0.10")


def test_a_short_receives_a_positive_rate_and_a_flat_account_nothing() -> None:
    sched = hf.FundingSchedule.from_points([(HOUR, "0.0010", "100"), (3 * HOUR, "0.0010", "100")])
    bt = HftBacktest(book_tape(), ASSET, funding=sched, native=False)
    bt.elapse(10)
    bt.submit_sell_order(1, 0, 4, otype=OrderType.MARKET, wait=True)
    bt.elapse(2 * HOUR)
    assert bt.x_state.position == -4
    assert bt.funding_log[0][4] == D("0.4000")  # +0.1% of 400 notional, received
    bt.submit_buy_order(2, 0, 4, otype=OrderType.MARKET, wait=True)  # flat before the 2nd
    bt.elapse(2 * HOUR)
    assert bt.x_state.position == 0
    assert bt.funding_log[1][1] == 0 and bt.funding_log[1][4] == 0


def test_a_fill_at_the_settlement_instant_does_not_pay() -> None:
    sched = hf.FundingSchedule.from_points([(HOUR, "0.01", "100"), (2 * HOUR, "0.01", "100")])
    bt = HftBacktest(book_tape(), ASSET, latency=ConstantLatency(1_000, 0), funding=sched)
    bt.elapse(HOUR - 1_000 - bt.now)
    bt.submit_buy_order(1, 0, 10, otype=OrderType.MARKET)  # reaches the exchange at exactly HOUR
    bt.elapse(2 * HOUR)
    assert [f.exch_ts for f in bt.finish().fills] == [HOUR]
    first, second = bt.funding_log
    assert first[1] == 0 and first[4] == 0  # the settlement came before the fill
    assert second[1] == 10 and second[4] == D("-10.00")


def test_multiplier_and_lot_scale_the_payment() -> None:
    asset = HftAsset("BTC", D("0.01"), D("0.5"), multiplier=D(2))
    sched = hf.FundingSchedule.from_points([(HOUR, "0.001", "100")])
    bt = HftBacktest(book_tape(), asset, funding=sched, native=False)
    bt.elapse(10)
    bt.submit_buy_order(1, 0, 3, otype=OrderType.MARKET, wait=True)  # 6 lots of 0.5
    bt.elapse(HOUR)
    assert bt.x_state.position == 6
    assert bt.funding_log[0][4] == -(6 * D("0.5") * D(100) * 2 * D("0.001"))


def test_native_core_cannot_run_funding() -> None:
    sched = hf.FundingSchedule.from_points([(HOUR, "0.0001")])
    with pytest.raises(ValueError, match="funding needs the Python engine"):
        HftBacktest(book_tape(), ASSET, funding=sched, native=True)
    bt = HftBacktest(book_tape(), ASSET, funding=sched)  # default: Python loop, no native core
    assert not bt.native


def test_no_funding_keeps_results_unchanged() -> None:
    a = HftBacktest(book_tape(), ASSET, native=False)
    b = HftBacktest(book_tape(), ASSET, funding=hf.FundingSchedule(), native=False)
    for bt in (a, b):
        bt.elapse(10)
        bt.submit_buy_order(1, 0, 3, otype=OrderType.MARKET, wait=True)
        bt.elapse(HOUR)
    assert a.finish().stats["pnl"] == b.finish().stats["pnl"]
    assert b.funding_log == []


# ---- config and loaders ---------------------------------------------------------------------


def test_config_builds_fees_by_venue_and_funding_points() -> None:
    fm = build_fees({"venue": "binance-usdm", "volume": "60000000", "bnb_balance": "30"}, None)
    assert (fm.maker_bps, fm.taker_bps) == (D("1.6"), D("4.0"))  # VIP 2
    sched = build_funding({"venue": "hyperliquid", "points": [[HOUR, "0.0001", "100"]]})
    assert sched is not None and sched.points[0].price == D(100)
    assert build_funding(None) is None
    with pytest.raises(ValueError, match="venue"):
        build_funding({"points": []})
    with pytest.raises(ValueError, match="unknown keys"):
        build_funding({"venue": "hyperliquid", "points": [], "extra": 1})


def test_run_config_charges_funding_from_the_config() -> None:
    cfg = {
        "data": {"source": "synthetic", "seed": 1, "duration_s": 5},
        "asset": {"symbol": "SIM", "tick_size": "0.01", "lot_size": "1"},
        "strategy": {"name": "market_maker", "half_spread_ticks": 1, "max_position": 5},
        "funding": {"venue": "hyperliquid", "points": [[2_000_000_000, "0.01", "100"]]},
    }
    res = run_config(cfg)
    assert res.stats["funding_settlements"] == 1
    assert "funding_pnl" in res.to_dict()["stats"]


def _recording():
    tape = [
        depth_event(10, 12, 1, 9999, 5),
        depth_event(10, 12, -1, 10001, 5),
        depth_event(20, 22, 1, 9998, 5),
    ]
    rows = [
        *runtime_from_events(tape, ASSET, INST),
        fe(HOUR, "0.0001", settled=True, index_price=D(100)),
        fe(2 * HOUR, "0.0002", settled=True, index_price=D(101)),
    ]
    return sorted(rows, key=lambda e: e.ts_init), tape


def test_jsonl_recording_loads_tape_and_funding_together(tmp_path) -> None:
    rows, tape = _recording()
    sink = JsonlSink(tmp_path)
    for r in rows:
        sink.write(r)
    sink.close()
    events, sched = load_jsonl_with_funding(tmp_path, ASSET, "hyperliquid", instrument=INST)
    assert events == events_from_runtime(rows, ASSET, instrument=INST)
    assert len(events) == 3 and [p.rate for p in sched.points] == [D("0.0001"), D("0.0002")]


def test_funding_event_round_trips_through_the_lake(tmp_path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from vietquant.lake import Lake

    rows, _ = _recording()
    funding = [r for r in rows if isinstance(r, rt.FundingEvent)]
    extra = fe(
        3 * HOUR,
        "0.00012345",
        mark_price=D("100.5"),
        index_price=None,
        open_interest=D("12345.678"),
        next_funding_ns=4 * HOUR,
    )
    lake = Lake(tmp_path / "lake")
    lake.write_events([*rows, extra])
    back = list(lake.events(kinds=["funding"]))
    assert back == [*funding, extra]
    assert [e.settled for e in back] == [True, True, False]
    tape, sched = load_lake_with_funding(lake, INST, ASSET, "hyperliquid")
    assert len(tape) == 3
    assert [(p.ts, p.settled) for p in sched.points] == [
        (HOUR, True),
        (2 * HOUR, True),
        (4 * HOUR, False),
    ]
