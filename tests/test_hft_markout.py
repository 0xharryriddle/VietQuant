"""Markouts of trades and fills, and the adverse-selection reading."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant import diagnostics as diag
from vietquant.core.domain import Side
from vietquant.hft import HftAsset
from vietquant.hft import events as ev
from vietquant.hft.alpha import planted_events
from vietquant.hft.markout import (
    Execution,
    MidPath,
    adverse_selection,
    executions_from_fills,
    executions_from_runtime,
    executions_from_trades,
    markouts,
)
from vietquant.hft.orders import Fill
from vietquant.runtime import events as rt

MS = 1_000_000
# bid 99 / ask 101 (mid 100) until 1 s, then bid 100 / ask 102 (mid 101)
TAPE = [
    ev.depth_event(0, 1 * MS, 1, 99, 5),
    ev.depth_event(0, 1 * MS, -1, 101, 5),
    ev.depth_event(1_000 * MS, 1_001 * MS, -1, 102, 5),
    ev.depth_event(1_000 * MS, 1_001 * MS, -1, 101, 0),
    ev.depth_event(1_000 * MS, 1_001 * MS, 1, 100, 5),
    ev.depth_event(1_000 * MS, 1_001 * MS, 1, 99, 0),
    ev.depth_event(3_000 * MS, 3_001 * MS, 1, 100, 4),  # last book change
]


def test_mid_path_is_queried_before_and_at_a_time() -> None:
    path = MidPath(TAPE)
    assert path.times == [0, 1_000 * MS] or path.times[0] == 0
    assert path.at(999 * MS) == 100.0 and path.at(1_000 * MS) == 101.0
    assert path.before(1_000 * MS) == 100.0 and path.before(0) is None
    assert path.end_ns == 3_000 * MS  # the last event, a size change that left the mid alone
    local = MidPath(TAPE, clock="local")
    assert local.before(1_001 * MS) == 100.0 and local.at(1_001 * MS) == 101.0
    with pytest.raises(ValueError):
        MidPath(TAPE, clock="wall")


def test_mid_path_ignores_a_one_sided_book_and_sorts_by_its_clock() -> None:
    shuffled = [TAPE[4], TAPE[0], TAPE[1], TAPE[5], TAPE[2], TAPE[3]]
    path = MidPath(shuffled)
    assert path.at(500 * MS) == 100.0 and path.at(2_000 * MS) == 101.0
    assert MidPath([ev.depth_event(0, 0, 1, 99, 5)]).at(10**9) is None


def test_markout_capture_and_drift_add_up_exactly() -> None:
    path = MidPath(TAPE)
    buy = Execution(500 * MS, 1, 101.0, 2.0, "taker")
    sell = Execution(500 * MS, -1, 101.0, 2.0, "maker")
    r = markouts([buy, sell], path, [1_000, 400])
    taker, maker = r.by_liquidity[1], r.by_liquidity[0]
    assert (maker.label, taker.label) == ("maker", "taker")
    # buyer pays 101 against a mid of 100, and the mid is 101 a second later
    assert taker.capture[1_000] == pytest.approx(-1 / 101 * 1e4)
    assert taker.markout[1_000] == pytest.approx(0.0)
    assert taker.drift[1_000] == pytest.approx(1 / 101 * 1e4)
    # the seller captured the spread and gave it back when the mid rose
    assert maker.capture[1_000] == pytest.approx(1 / 101 * 1e4)
    assert maker.drift[1_000] == pytest.approx(-1 / 101 * 1e4)
    # 400 ms after 500 ms is still before the jump: mid unchanged, drift zero
    assert maker.drift[400] == 0.0 and maker.markout[400] == pytest.approx(maker.capture[400])
    for g in (taker, maker, *r.by_side, r.overall):
        for h in (1_000, 400):
            assert g.markout[h] == pytest.approx(g.capture[h] + g.drift[h])
    assert [g.label for g in r.by_side] == ["buy", "sell"]
    assert r.overall.n_total == 2 and r.overall.qty == 4.0


def test_executions_without_a_mid_or_past_the_tape_are_unmatched() -> None:
    path = MidPath(TAPE)
    early = Execution(0, 1, 100.0, 1.0)  # no quote strictly before the first book
    late = Execution(2_900 * MS, 1, 101.0, 1.0)  # every horizon ends after the tape does
    ok = Execution(100 * MS, 1, 101.0, 1.0)
    r = markouts([early, late, ok], path, [500, 2_000])
    assert r.n_executions == 3 and r.n_unmatched == 2
    assert r.overall.n == {500: 1, 2_000: 1}
    r2 = markouts([early], path, [500])
    assert r2.overall.markout[500] is None and r2.by_side == ()


def test_size_buckets_are_quantiles_or_explicit_edges() -> None:
    path = MidPath(TAPE)
    rows = [Execution(100 * MS, 1, 101.0, float(q)) for q in (1, 1, 2, 3, 5, 8, 13, 21, 34)]
    auto = markouts(rows, path, [500])
    assert [g.label for g in auto.by_size] == ["small", "medium", "large"]
    assert [g.n_total for g in auto.by_size] == [3, 3, 3]
    manual = markouts(rows, path, [500], size_edges=[2.0, 10.0])
    assert [g.n_total for g in manual.by_size] == [2, 4, 3]  # <2, 2..<10, >=10
    assert manual.size_edges == (2.0, 10.0)
    one = markouts(rows, path, [500], size_buckets=1)
    assert [g.label for g in one.by_size] == ["all"]
    with pytest.raises(ValueError, match="ascending"):
        markouts(rows, path, [500], size_edges=[5.0, 2.0])
    for bad in ([], [0], [-5]):
        with pytest.raises(ValueError):
            markouts(rows, path, bad)


def test_group_statistics_weights_adverse_share_and_t() -> None:
    path = MidPath(TAPE)
    rows = [
        Execution(100 * MS, 1, 101.0, 1.0),  # pays 101, mid 101 later: 0
        Execution(100 * MS, 1, 102.0, 3.0),  # pays 102, mid 101 later: negative
        Execution(100 * MS, 1, 100.0, 1.0),  # pays 100, mid 101 later: positive
        Execution(100 * MS, 1, 99.0, 1.0),
    ]
    g = markouts(rows, path, [1_000]).overall
    vals = [(101 - p) / p * 1e4 for p in (101.0, 102.0, 100.0, 99.0)]
    assert g.markout[1_000] == pytest.approx(sum(vals) / 4)
    assert g.weighted_markout[1_000] == pytest.approx(
        (vals[0] + 3 * vals[1] + vals[2] + vals[3]) / 6
    )
    assert g.adverse_share[1_000] == 0.25
    assert g.t_stat[1_000] is not None and g.drift_t_stat[1_000] is not None


def test_adverse_selection_reads_maker_drift() -> None:
    path = MidPath(TAPE)
    makers = [
        Execution((100 + 10 * k) * MS, -1, 101.0 + 0.01 * k, 1.0, "maker", -0.5) for k in range(8)
    ]
    r = markouts(makers, path, [1_000])
    a = adverse_selection(r, 1_000)
    assert a.reading == "adverse" and a.n == 8
    assert a.capture_bps > 0 > a.drift_bps and a.drift_t <= -2
    assert a.lost_share == pytest.approx(-a.drift_bps / a.capture_bps)
    assert a.net_edge_bps == pytest.approx(a.markout_bps + 0.5)  # a rebate adds to the edge
    # buyers lifting an ask just before the mid rises are on the right side of the move
    takers = [Execution((100 + 10 * k) * MS, 1, 101.0 + 0.01 * k, 1.0, "taker") for k in range(8)]
    favourable = adverse_selection(markouts(takers, path, [1_000]), 1_000, liquidity="taker")
    assert favourable.reading == "favourable"
    assert adverse_selection(r, 1_000, liquidity="taker").reading == "inconclusive"
    assert adverse_selection(r, 1_000, liquidity=None).n == 8
    with pytest.raises(ValueError, match="not computed"):
        adverse_selection(r, 5)


def test_few_executions_are_inconclusive() -> None:
    path = MidPath(TAPE)
    r = markouts([Execution(100 * MS, -1, 101.0, 1.0, "maker")], path, [1_000])
    assert adverse_selection(r, 1_000).reading == "inconclusive"


# ------------------------------------------------------------------------------- sources
def test_public_trades_become_taker_executions() -> None:
    tape = [
        *TAPE,
        ev.trade_event(10 * MS, 11 * MS, ev.BUY, 101, 3),
        ev.trade_event(20 * MS, 21 * MS, ev.SELL, 99, 2),
        ev.trade_event(30 * MS, 31 * MS, ev.BUY, 101, 0),  # no size: not a trade
    ]
    got = executions_from_trades(tape)
    assert got == [
        Execution(10 * MS, 1, 101.0, 3.0, "taker"),
        Execution(20 * MS, -1, 99.0, 2.0, "taker"),
    ]
    assert executions_from_trades(tape, clock="local")[0].ts_ns == 11 * MS


def test_engine_fills_become_executions_with_a_fee_in_basis_points() -> None:
    asset = HftAsset(tick_size=Decimal("0.5"), lot_size=Decimal(2))
    fills = [
        Fill(5 * MS, 1, 1, 200, 3, True, Decimal("0.5")),
        Fill(6 * MS, 2, -1, 200, 3, False, Decimal("-0.3")),
    ]
    maker, taker = executions_from_fills(fills, asset)
    # notional = 200 ticks * 0.5 * 3 lots * 2 = 600
    assert (maker.ts_ns, maker.side, maker.price, maker.qty, maker.liquidity) == (
        5 * MS, 1, 200.0, 3.0, "maker",
    )  # fmt: skip
    assert maker.fee_bps == pytest.approx(0.5 / 600 * 1e4)
    assert (taker.side, taker.liquidity, taker.fee_bps) == (-1, "taker", pytest.approx(-5.0))


def test_recorded_fill_events_become_executions() -> None:
    asset = HftAsset(tick_size=Decimal("0.5"), lot_size=Decimal("0.1"))
    fill = rt.FillEvent(
        ts_event=7 * MS,
        ts_init=9 * MS,
        client_order_id="c1",
        instrument="BINANCE_USDM:BTCUSDT",
        side=Side.BUY,
        price=Decimal("100.5"),
        quantity=Decimal("0.3"),
        fee=Decimal("0.00603"),
        liquidity="maker",
    )
    other = rt.FillEvent(
        ts_event=8 * MS,
        ts_init=9 * MS,
        client_order_id="c2",
        instrument="HYPERLIQUID:BTC",
        side=Side.SELL,
        price=Decimal("100"),
        quantity=Decimal("1"),
        liquidity="auction",
    )
    quote = rt.QuoteTick(
        ts_event=1, ts_init=1, instrument="X:Y", bid=Decimal(1), bid_size=Decimal(1),
        ask=Decimal(2), ask_size=Decimal(1),
    )  # fmt: skip
    (x,) = executions_from_runtime([quote, fill, other], asset, instrument="BINANCE_USDM:BTCUSDT")
    assert (x.ts_ns, x.side, x.price, x.liquidity) == (7 * MS, 1, 201.0, "maker")
    assert x.qty == pytest.approx(3.0) and x.fee_bps == pytest.approx(2.0)  # 0.00603 / 30.15
    both = executions_from_runtime([fill, other], asset, clock="local")
    assert [e.ts_ns for e in both] == [9 * MS, 9 * MS]
    assert both[1].liquidity == "" and both[1].fee_bps == 0.0 and both[1].side == -1


def test_the_fee_of_a_recorded_futures_fill_is_in_bps_of_the_contract_notional() -> None:
    """VN30F: 1 contract at 1,300.0 points is 1,300.0 * 100,000 = 130,000,000 VND; a fee of
    39,000 VND is 3 bps of it."""
    asset = HftAsset("VN30F1M", Decimal("0.1"), Decimal(1), Decimal(100_000))
    fill = rt.FillEvent(
        ts_event=1,
        ts_init=2,
        client_order_id="a",
        instrument="HNX:VN30F1M",
        side=Side.BUY,
        price=Decimal("1300.0"),
        quantity=Decimal(1),
        fee=Decimal(39_000),
        liquidity="maker",
    )
    (x,) = executions_from_runtime([fill], asset)
    assert x.fee_bps == pytest.approx(3.0)


# ------------------------------------------------------------------------- planted tape
def test_planted_flow_shows_up_as_favourable_drift_for_the_aggressor() -> None:
    _, tape = planted_events(seed=2, duration_s=300, strength=0.4)
    r = markouts(executions_from_trades(tape), MidPath(tape), [100, 1_000])
    # a one-tick-wide half spread: every taker starts about 1 bp down (a 2-tick spread at 100.00)
    assert r.overall.capture[1_000] == pytest.approx(-1.0, abs=0.05)
    assert r.overall.drift[1_000] > 0.1 and r.overall.drift_t_stat[1_000] > 2
    null_tape = planted_events(seed=2, duration_s=300, strength=0.0)[1]
    null = markouts(executions_from_trades(null_tape), MidPath(null_tape), [100, 1_000])
    assert abs(null.overall.drift_t_stat[1_000]) < 3


def test_markouts_are_instrumented() -> None:
    was_on = diag.enabled()
    diag.reset()
    diag.enable()
    try:
        markouts(
            [Execution(100 * MS, 1, 101.0, 1.0), Execution(0, 1, 1.0, 1.0)], MidPath(TAPE), [500]
        )
        snap = diag.snapshot()
    finally:
        diag.reset()
        if not was_on:
            diag.disable()
    timings = {(t["component"], t["operation"]): t["calls"] for t in snap["timings"]}
    assert timings[("vietquant.hft.markout", "markouts")] == 1
    counters = {(c["component"], c["metric"]): c["value"] for c in snap["counters"]}
    assert counters[("vietquant.hft.markout", "executions")] == 2
    assert counters[("vietquant.hft.markout", "unmatched")] == 1
