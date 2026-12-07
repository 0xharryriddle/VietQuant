from __future__ import annotations

import math
import os
import time
from decimal import Decimal

import pytest

from vietquant.core.domain import Instrument, Side
from vietquant.market.book import Trade
from vietquant.market.flow import (
    AGENT_ID_BASE,
    AvellanedaStoikovMaker,
    FlowParams,
    Quote,
    iter_market,
    simulate_market,
)

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

INST = Instrument("SIM", tick_size=Decimal("0.01"))
PARAMS = FlowParams()


def fingerprint(sim) -> tuple:
    return (
        tuple((s.ts_ns, s.bids, s.asks) for s in sim.snapshots),
        sim.trades,
        tuple(sorted(sim.event_counts.items())),
    )


def maker(**overrides: float) -> AvellanedaStoikovMaker:
    values = dict(
        gamma=0.1, k=150.0, sigma=0.02, horizon_s=20.0, order_size=5.0, max_inventory=15.0
    )
    values.update(overrides)
    return AvellanedaStoikovMaker(**values)


def test_default_simulation_is_lively_fast_and_never_crossed() -> None:
    start = time.perf_counter()
    sim = simulate_market(INST, PARAMS, duration_s=120, seed=1)
    elapsed = time.perf_counter() - start

    assert elapsed < 5.0 * _TIME_SCALE
    assert len(sim.snapshots) == 1200
    assert len(sim.trades) > 2000
    assert sim.event_counts["market"] > 1000 and sim.event_counts["cancel"] > 1000
    for s in sim.snapshots:
        assert s.bids and s.asks and s.bids[0].price < s.asks[0].price
        assert [lv.price for lv in s.bids] == sorted((lv.price for lv in s.bids), reverse=True)
        assert [lv.price for lv in s.asks] == sorted(lv.price for lv in s.asks)
    spreads = [int(s.spread / INST.tick_size) for s in sim.snapshots]
    assert 1 <= sum(spreads) / len(spreads) <= 3
    assert min(spreads) == 1


def test_trades_are_ordered_and_priced_on_the_book() -> None:
    sim = simulate_market(INST, PARAMS, duration_s=20, seed=4)
    stamps = [t.ts_ns for t in sim.trades]
    assert stamps == sorted(stamps)
    assert all(t.quantity > 0 and t.price % INST.tick_size == 0 for t in sim.trades)
    assert {t.aggressor for t in sim.trades} == {Side.BUY, Side.SELL}
    assert all(t.maker_order_id != t.taker_order_id for t in sim.trades)


def test_book_depth_grows_away_from_the_touch() -> None:
    sim = simulate_market(INST, PARAMS, duration_s=60, seed=2)
    frames = [s for s in sim.snapshots[50:] if len(s.bids) >= 4 and len(s.asks) >= 4]
    assert len(frames) > 400
    for side in ("bids", "asks"):
        touch = sum(float(getattr(s, side)[0].quantity) for s in frames) / len(frames)
        away = sum(float(getattr(s, side)[2].quantity) for s in frames) / len(frames)
        assert away > touch


def test_trades_cluster_hawkes_style() -> None:
    """Hawkes excitation makes inter-trade gaps over-dispersed relative to Poisson."""
    sim = simulate_market(INST, PARAMS, duration_s=120, seed=3)
    counts: dict[int, int] = {}
    for t in sim.trades:
        counts[(t.ts_ns - sim.snapshots[0].ts_ns) // 1_000_000_000] = (
            counts.get((t.ts_ns - sim.snapshots[0].ts_ns) // 1_000_000_000, 0) + 1
        )
    series = [counts.get(i, 0) for i in range(120)]
    mean = sum(series) / 120
    variance = sum((c - mean) ** 2 for c in series) / 119
    assert variance > 1.5 * mean


def test_same_seed_identical_different_seed_differs() -> None:
    a = simulate_market(INST, PARAMS, duration_s=10, seed=21)
    b = simulate_market(INST, PARAMS, duration_s=10, seed=21)
    c = simulate_market(INST, PARAMS, duration_s=10, seed=22)
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a) != fingerprint(c)


def test_iter_market_matches_simulate_market_and_streams_lazily() -> None:
    agent = maker()
    sim = simulate_market(INST, PARAMS, duration_s=15, seed=8, agent=agent)
    frames = list(iter_market(INST, PARAMS, duration_s=15, seed=8, agent=agent))
    assert tuple(f[0] for f in frames) == sim.snapshots
    assert tuple(t for f in frames for t in f[1]) == sim.trades
    states = [f[2] for f in frames]
    assert all(s is not None for s in states)
    assert sim.agent_report is not None
    assert tuple(s.inventory for s in states) == sim.agent_report.inventory
    assert tuple(s.pnl for s in states) == sim.agent_report.pnl
    # Each frame's trades belong to its own interval.
    previous = 0
    for snapshot, trades, _ in frames:
        assert all(previous < t.ts_ns <= snapshot.ts_ns for t in trades)
        previous = snapshot.ts_ns
    iterator = iter_market(INST, PARAMS, duration_s=1000, seed=1)
    assert next(iterator)[0].ts_ns == sim.snapshots[0].ts_ns


def test_invalid_inputs_fail_closed() -> None:
    with pytest.raises(ValueError):
        simulate_market(INST, PARAMS, duration_s=0, seed=1)
    with pytest.raises(ValueError):
        iter_market(INST, PARAMS, duration_s=1, seed=1, snapshot_interval_ms=0)
    with pytest.raises(ValueError):
        iter_market(INST, PARAMS, duration_s=0.01, seed=1)
    with pytest.raises(ValueError):
        iter_market(INST, PARAMS, duration_s=1, seed=1, depth=0)
    with pytest.raises(ValueError):
        FlowParams(hawkes_excitation=10.0, hawkes_decay=10.0)
    with pytest.raises(ValueError):
        FlowParams(limit_rate=0.0)
    with pytest.raises(ValueError):
        FlowParams(mean_order_size=0.5)
    with pytest.raises(ValueError):
        simulate_market(INST, FlowParams(initial_price=Decimal("100.005")), duration_s=1, seed=1)
    with pytest.raises(ValueError):
        AvellanedaStoikovMaker(gamma=0, k=1, sigma=0.1, horizon_s=1, order_size=1, max_inventory=1)


def test_as_reservation_price_skews_against_inventory_and_spread_formula() -> None:
    m = maker(gamma=0.1, k=1.5, sigma=0.5, horizon_s=10.0)
    mid = 100.0
    long_r = m.reservation_price(mid, 4.0, 0.0)
    flat_r = m.reservation_price(mid, 0.0, 0.0)
    short_r = m.reservation_price(mid, -4.0, 0.0)
    assert long_r < flat_r == mid < short_r
    assert long_r == pytest.approx(mid - 4 * 0.1 * 0.25 * 10)
    assert m.optimal_spread(0.0) == pytest.approx(0.1 * 0.25 * 10 + 20 * math.log(1 + 0.1 / 1.5))
    # Horizon restarts, so tau (and the skew) shrinks over the cycle and then resets.
    assert m.reservation_price(mid, 4.0, 9.0) > long_r
    assert m.reservation_price(mid, 4.0, 10.0) == pytest.approx(long_r)

    q = m.quote(0.0, 4.0, mid)
    assert q.bid == pytest.approx(long_r - m.optimal_spread(0.0) / 2)
    assert q.ask == pytest.approx(long_r + m.optimal_spread(0.0) / 2)
    assert q.bid < q.ask


def test_as_quote_withdraws_and_caps_at_inventory_limits() -> None:
    m = maker(order_size=5.0, max_inventory=12.0)
    assert m.quote(0.0, 0.0, 100.0).bid_size == 5.0
    at_long = m.quote(0.0, 12.0, 100.0)
    assert at_long.bid is None and at_long.bid_size == 0.0 and at_long.ask is not None
    near_long = m.quote(0.0, 10.0, 100.0)
    assert near_long.bid_size == 2.0 and near_long.ask_size == 5.0
    at_short = m.quote(0.0, -12.0, 100.0)
    assert at_short.ask is None and at_short.bid is not None


def test_agent_trades_in_the_book_with_bounded_inventory_and_exact_ledger() -> None:
    agent = maker(max_inventory=15.0)
    sim = simulate_market(INST, PARAMS, duration_s=120, seed=5, agent=agent)
    report = sim.agent_report
    assert report is not None and report.name == agent.name
    n = len(sim.snapshots)
    assert len(report.ts_ns) == len(report.pnl) == len(report.bid) == n
    assert len(report.fills) > 20

    assert max(abs(i) for i in report.inventory) <= Decimal(15)
    signed = [f.quantity if f.side is Side.BUY else -f.quantity for f in report.fills]
    assert sum(signed, Decimal(0)) == report.inventory[-1]
    assert (
        sum((-s * f.price for s, f in zip(signed, report.fills, strict=True)), Decimal(0))
        == report.cash[-1]
    )
    mid = sim.snapshots[-1].mid
    assert report.pnl[-1] == report.cash[-1] + report.inventory[-1] * mid

    # Agent fills are real tape prints against its resting orders.
    agent_prints = [t for t in sim.trades if AGENT_ID_BASE <= t.maker_order_id]
    assert sum(t.quantity for t in agent_prints) == sum(f.quantity for f in report.fills)
    # Quotes stay passive: never crossing the book they sit in.
    for s, bid, ask in zip(sim.snapshots, report.bid, report.ask, strict=True):
        assert bid is None or bid <= s.best_bid
        assert ask is None or ask >= s.best_ask


def test_agent_inventory_limit_binds_with_tight_cap() -> None:
    agent = maker(order_size=5.0, max_inventory=5.0)
    sim = simulate_market(INST, PARAMS, duration_s=60, seed=6, agent=agent)
    report = sim.agent_report
    assert report is not None
    assert max(abs(i) for i in report.inventory) <= Decimal(5)
    # At the long cap the bid side must be withdrawn.
    for inventory, bid in zip(report.inventory, report.bid, strict=True):
        if inventory == 5:
            assert bid is None


class _StubbornBidder:
    """Always bids far through the market: the engine must keep the quote passive."""

    name = "stubborn"
    refresh_s = 0.2

    def quote(self, now_s: float, inventory: float, mid: float) -> Quote:
        return Quote(mid + 5.0, None, 1.0, 0.0)


def test_engine_caps_aggressive_agent_quotes_to_remain_passive() -> None:
    sim = simulate_market(INST, PARAMS, duration_s=10, seed=9, agent=_StubbornBidder())
    assert sim.agent_report is not None
    for s, bid in zip(sim.snapshots, sim.agent_report.bid, strict=True):
        assert bid is None or bid < s.best_ask
    assert all(isinstance(t, Trade) for t in sim.trades)
