"""The Rust replay core must reproduce the Python HFT engine exactly.

Every case runs one tape and one strategy through ``HftBacktest(native=False)`` (the reference) and
``native=True`` and compares fills, order logs, local order states, positions, cash, equity
samples, last trades, resting orders (queue ``front`` included, bit for bit) and result stats.
Skipped when ``vietquant_core`` is not built.
"""

from __future__ import annotations

import random
from decimal import Decimal

import pytest

from vietquant import _native as nat
from vietquant.hft import (
    ConstantLatency,
    FeeModel,
    FrontQueue,
    HftAsset,
    HftBacktest,
    IntpOrderLatency,
    L3FifoQueue,
    NoPartialFill,
    OrderType,
    PartialFill,
    ProbQueue,
    RiskAverseQueue,
    StrictCrossQueue,
    TimeInForce,
    depth_event,
    trade_event,
)
from vietquant.hft.data import synthetic_events
from vietquant.hft.strategies import MarketMaker
from vietquant.market.flow import FlowParams

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(not nat.hft_available(), reason="vietquant_core is not built"),
]

FLOW = FlowParams(limit_rate=300.0, market_rate=150.0, cancel_rate=4.0, hawkes_excitation=6.0)
FEES = FeeModel(maker_bps=Decimal("-0.5"), taker_bps=Decimal("2"), sell_tax_bps=Decimal("1"))


def _tape(seed: int = 3, seconds: float = 6.0, feed_latency_ns: int = 200_000):
    return synthetic_events(
        seed=seed,
        duration_s=seconds,
        params=FLOW,
        snapshot_interval_ms=1,
        feed_latency_ns=feed_latency_ns,
        feed_jitter_ns=50_000,
    )


def _chaos(bt: HftBacktest, seed: int, step_ns: int = 7_000_000) -> None:
    """Random but seeded order flow reading only the strategy-visible state."""
    rng = random.Random(seed)
    next_id = 1
    while bt.elapse(step_ns):
        bt.clear_last_trades()
        d = bt.depth
        if not (d.has_bid and d.has_ask):
            continue
        bid, ask = d.best_bid_tick, d.best_ask_tick
        live = [o for o in bt.orders.values() if o.status.active and o.req.name == "NONE"]
        roll = rng.random()
        if roll < 0.55:
            side = rng.choice((1, -1))
            tif = rng.choice(list(TimeInForce))
            otype = (
                OrderType.MARKET
                if rng.random() < 0.1 and tif is not TimeInForce.GTX
                else OrderType.LIMIT
            )
            ref = bid if side > 0 else ask
            price = ref + rng.randint(-2, 2)
            if price < 1:
                continue
            send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
            send(next_id, price, rng.randint(1, 6), tif, otype)
            next_id += 1
        elif roll < 0.8 and live:
            bt.cancel(rng.choice(live).order_id)
        elif live:
            o = rng.choice(live)
            bt.modify_ticks(
                o.order_id, max(1, o.price + rng.randint(-1, 1)), o.qty + rng.randint(-1, 2) or 1
            )
        if rng.random() < 0.2:
            bt.clear_inactive_orders()


def _snapshot(bt: HftBacktest) -> dict:
    result = bt.finish()
    orders = {
        k: (
            o.side, o.price, o.qty, o.leaves, int(o.status), int(o.req), o.exec_qty, o.traded_value,
            o.last_price, o.last_qty, o.last_maker, o.exch_ts, o.seq, o.reason,
        )
        for k, o in bt.orders.items()
    }  # fmt: skip
    resting = {
        k: (o.price, o.qty, o.leaves, int(o.status), o.exec_qty, o.front, o.cum_trade, o.front0,
            o.rest_ts, o.first_fill_ts, o.seq, o.exch_ts)
        for k, o in bt.x_orders.items()
    }  # fmt: skip
    d = bt.depth
    return {
        "now": bt.now,
        "fills": bt.fills,
        "order_log": bt.order_log,
        "orders": orders,
        "resting": resting,
        "list(resting)": list(bt.x_orders),
        "position": bt.position,
        "x_position": bt.exchange_state.position,
        "cash": bt.state.balance,
        "x_cash": bt.exchange_state.balance,
        "fees": (bt.state.fee, bt.exchange_state.fee),
        "equity": bt.equity(),
        "mid": bt.mid_price,
        "last_trades": bt.last_trades,
        "samples": bt.samples,
        "counters": bt.counters,
        "latencies": (bt.entry_latencies, bt.response_latencies),
        "levels": (d.bid_levels(50), d.ask_levels(50), d.best_bid_tick, d.best_ask_tick),
        "x_levels": (bt.x_depth.bid_levels(50), bt.x_depth.ask_levels(50)),
        "stats": result.stats,
        "result_orders": result.orders,
        "events": bt.events_processed,
        "feed_ts": bt.feed_ts_ns,
    }


def _both(strategy, tape, asset, **kw):
    ref = HftBacktest(tape, asset, native=False, **kw)
    nat_bt = HftBacktest(tape, asset, native=True, **kw)
    assert not ref.native and nat_bt.native
    strategy(ref)
    strategy(nat_bt)
    a, b = _snapshot(ref), _snapshot(nat_bt)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key] == b[key], key
    return ref, nat_bt


QUEUES = {
    "risk_averse": RiskAverseQueue,
    "front": FrontQueue,
    "strict": StrictCrossQueue,
    "power1": lambda: ProbQueue.power(1.0),
    "power2": lambda: ProbQueue.power(2.0),
    "power_half": lambda: ProbQueue.power(0.5),
    "power2_3": lambda: ProbQueue.power2(3.0),
    "power3_2": lambda: ProbQueue.power3(2.0),
    "log": ProbQueue.log,
    "log2": ProbQueue.log2,
}
EXCHANGES = {
    "no_partial": NoPartialFill,
    "partial": PartialFill,
    "capped": lambda: PartialFill(liquidity_cap=True),
}


@pytest.mark.parametrize("queue", QUEUES)
@pytest.mark.parametrize("exchange", EXCHANGES)
def test_market_maker_matches_python(queue: str, exchange: str) -> None:
    asset, tape = _tape()
    strat = MarketMaker(half_spread_ticks=1.0, interval_ns=5_000_000, post_only=False)
    ref, _ = _both(
        strat,
        tape,
        asset,
        queue=QUEUES[queue](),
        exchange=EXCHANGES[exchange](),
        latency=ConstantLatency(1_000_000, 500_000),
        fees=FEES,
        initial_cash=1000,
        record_interval_ns=50_000_000,
    )
    assert ref.fills or queue == "strict"  # the scenario actually trades


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("queue", ["risk_averse", "power2", "log2", "front"])
@pytest.mark.parametrize("exchange", ["no_partial", "partial", "capped"])
def test_random_order_flow_matches_python(seed: int, queue: str, exchange: str) -> None:
    asset, tape = _tape(seed=seed + 10, seconds=3.0)
    entry = (0, 300_000, 2_000_000)[seed % 3]
    ref, _ = _both(
        lambda bt: _chaos(bt, seed),
        tape,
        asset,
        queue=QUEUES[queue](),
        exchange=EXCHANGES[exchange](),
        latency=ConstantLatency(entry, seed * 100_000),
        fees=FEES,
        record_interval_ns=20_000_000,
    )
    assert ref.fills or queue == "strict"


def test_rejected_on_entry_and_negative_latency() -> None:
    asset, tape = _tape(seconds=2.0)
    _both(
        lambda bt: _chaos(bt, 4),
        tape,
        asset,
        latency=ConstantLatency(-1_000_000, 100_000),
    )


def test_waits_stop_at_the_same_points() -> None:
    asset, tape = _tape(seconds=3.0)

    def script(bt: HftBacktest) -> None:
        bt.elapse(500_000_000)
        d = bt.depth
        bt.submit_buy_ticks(1, d.best_ask_tick + 1, 3)  # marketable
        bt.wait_order_response(1)
        bt.submit_sell_ticks(2, d.best_ask_tick + 3, 2)
        bt.wait_order_response(2, timeout_ns=1_000)
        while bt.wait_next_feed(include_order_resp=True, timeout_ns=10_000_000):
            if bt.now > 1_500_000_000:
                break
        bt.cancel(2, wait=True)

    _both(script, tape, asset, exchange=PartialFill(), latency=ConstantLatency(300_000, 300_000))


def test_disorder_clear_and_snapshot_events() -> None:
    asset = HftAsset(tick_size=Decimal(1))
    tape = [
        depth_event(5, 7, 1, 99, 10),
        depth_event(0, 1, 1, 98, 4, snapshot=True),
        depth_event(0, 1, -1, 101, 6),
        depth_event(3, 4, -1, 100, 3),  # crosses 99? no: sits above the bid
        trade_event(9, 12, -1, 99, 4),
        trade_event(8, 10, -1, 99, 8),
        depth_event(20, 22, 1, 100, 5),  # bid rises into the ask: crosses resting sells
        depth_event(30, 31, 0, 0, 0),
    ]
    tape[-1] = tape[-1]._replace(kind=3)  # CLEAR both sides

    def script(bt: HftBacktest) -> None:
        bt.elapse(1)
        bt.submit_sell_ticks(1, 100, 2)
        bt.submit_buy_ticks(2, 99, 2)
        while bt.elapse(2):
            pass

    ref, nat_bt = _both(script, tape, asset)
    assert ref.disorder == nat_bt.disorder and sum(ref.disorder.values()) > 0
    with pytest.raises(ValueError, match="not time-ordered"):
        HftBacktest(tape, asset, native=True, on_disorder="raise")


def test_feed_age_guard_reads_the_same_stamp() -> None:
    asset = HftAsset(tick_size=Decimal(1))
    tape = [depth_event(1_000, 1_500, 1, 100, 5), depth_event(9_000, 9_500, -1, 101, 5)]
    for native in (False, True):
        bt = HftBacktest(tape, asset, native=native)
        assert (bt.native, bt.now, bt.feed_ts_ns) == (native, 1_000, None)
        bt.elapse(1_000)  # local 2_000: the bid arrived at 1_500, stamped 1_000 by the venue
        assert (bt.now, bt.feed_ts_ns) == (2_000, 1_000)
        bt.elapse(8_000)  # local 10_000: the ask arrived at 9_500, stamped 9_000
        assert (bt.now, bt.feed_ts_ns) == (10_000, 9_000)


def test_unsupported_configurations_fall_back_to_python() -> None:
    asset, tape = _tape(seconds=1.0)
    l3 = HftBacktest(tape, asset, queue=L3FifoQueue())
    assert not l3.native
    assert l3.native_reason == "market-by-order queue models run in Python"
    intp = HftBacktest(tape, asset, latency=IntpOrderLatency([(0, 1, 2)]))
    assert not intp.native
    assert intp.native_reason == "latency model IntpOrderLatency is not constant"
    assert not HftBacktest(tape, asset, queue=ProbQueue(lambda f, b: 0.5)).native
    assert HftBacktest(tape, asset).native
    assert HftBacktest(tape, asset).native_reason is None
    with pytest.raises(ValueError, match="native=True"):
        HftBacktest(tape, asset, native=True, queue=L3FifoQueue())
    assert not HftBacktest(tape, asset, native=False).native


def test_market_by_order_tape_runs_in_python() -> None:
    from vietquant.hft import events as ev

    tape = [ev.Event(ev.ADD, 0, 0, 1, 100, 5, 1), ev.Event(ev.ADD, 0, 0, -1, 101, 5, 2)]
    assert not HftBacktest(tape, HftAsset(tick_size=Decimal(1))).native
    with pytest.raises(ValueError, match="native=True"):
        HftBacktest(tape, HftAsset(tick_size=Decimal(1)), native=True)


def test_native_is_disabled_by_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    asset, tape = _tape(seconds=1.0)
    monkeypatch.setenv(nat.ENV_VAR, "0")
    assert not HftBacktest(tape, asset).native
