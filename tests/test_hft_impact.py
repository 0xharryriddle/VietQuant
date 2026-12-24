"""Market-impact overlay of the HFT replay: hand-computed oracles and Python/Rust parity."""

from __future__ import annotations

import math
import random
from decimal import Decimal

import pytest
from test_hft_native import FEES, QUEUES, _snapshot, _tape

from vietquant import _native as nat
from vietquant.hft import (
    ConstantLatency,
    HftAsset,
    HftBacktest,
    ImpactModel,
    NoPartialFill,
    OrderType,
    PartialFill,
    RiskAverseQueue,
    TimeInForce,
    depth_event,
    trade_event,
)
from vietquant.hft.config import run_config
from vietquant.hft.impact import exp_neg

ASSET = HftAsset(tick_size=Decimal(1))
NATIVE = [False, pytest.param(True, marks=pytest.mark.native)] if nat.hft_available() else [False]


def _book(extra=()):
    return [
        depth_event(0, 0, 1, 100, 5),
        depth_event(0, 0, 1, 99, 10),
        depth_event(0, 0, -1, 101, 5),
        depth_event(0, 0, -1, 102, 10),
        depth_event(0, 0, -1, 103, 20),
        *extra,
    ]


def _bt(tape, native, **kw):
    kw.setdefault("exchange", PartialFill())
    kw.setdefault("queue", RiskAverseQueue())
    bt = HftBacktest(tape, ASSET, native=native, **kw)
    if native:
        assert bt.native
    return bt


def _asks(bt):
    return bt.x_depth.ask_levels(5)


# ---- depletion -------------------------------------------------------------------------------


@pytest.mark.parametrize("native", NATIVE)
def test_default_off_reuses_displayed_liquidity(native: bool) -> None:
    bt = _bt(_book(), native)
    bt.elapse(1)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)
    bt.elapse(10)
    bt.submit_buy_ticks(2, 0, 4, otype=OrderType.MARKET)
    bt.elapse(10)
    assert [(f.price, f.qty) for f in bt.fills] == [(101, 3), (101, 4)]
    assert _asks(bt) == [(101, 5), (102, 10), (103, 20)]


@pytest.mark.parametrize("native", NATIVE)
def test_two_market_buys_walk_the_book_and_recover(native: bool) -> None:
    bt = _bt(_book(), native, impact=ImpactModel(recovery_ns=1000))
    bt.elapse(1)  # t = 1 (book is up)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)  # arrives at 1: takes 3 of 101
    bt.elapse(0)
    assert _asks(bt) == [(101, 2), (102, 10), (103, 20)]
    bt.elapse(9)  # t = 10
    bt.submit_buy_ticks(2, 0, 4, otype=OrderType.MARKET)  # 2@101 then 2@102
    bt.elapse(0)
    assert _asks(bt) == [(102, 8), (103, 20)]
    assert [(f.price, f.qty) for f in bt.fills] == [(101, 3), (101, 2), (102, 2)]
    assert bt.x_depth.best_ask_tick == 102
    # first 3 lots return at 1 + 1000, the next 2 + 2 at 10 + 1000
    bt.elapse(1000 - 10)  # t = 1000: nothing yet
    assert _asks(bt) == [(102, 8), (103, 20)]
    bt.elapse(1)  # t = 1001
    assert _asks(bt) == [(101, 3), (102, 8), (103, 20)]
    bt.elapse(10)  # t = 1011
    assert _asks(bt) == [(101, 5), (102, 10), (103, 20)]
    bt.submit_buy_ticks(3, 0, 5, otype=OrderType.MARKET)
    bt.elapse(10)
    assert bt.fills[-1].price == 101 and bt.fills[-1].qty == 5


@pytest.mark.parametrize("native", NATIVE)
def test_depleted_book_is_seen_by_ioc_fok_and_limits(native: bool) -> None:
    bt = _bt(_book(), native, impact=ImpactModel(recovery_ns=10**9))
    bt.elapse(1)
    bt.submit_buy_ticks(1, 0, 5, otype=OrderType.MARKET)  # takes all of 101
    bt.elapse(5)
    # a limit at 101 is no longer marketable and rests; best ask is 102
    bt.submit_buy_ticks(2, 101, 1)
    bt.elapse(5)
    assert bt.x_orders[2].status.name == "NEW"
    bt.submit_buy_ticks(3, 102, 11, TimeInForce.FOK)  # only 10 left at <= 102
    bt.elapse(5)
    assert bt.orders[3].status.name == "EXPIRED"
    bt.submit_buy_ticks(4, 102, 10, TimeInForce.FOK)
    bt.elapse(5)
    assert bt.orders[4].status.name == "FILLED"


@pytest.mark.parametrize("native", NATIVE)
def test_feed_update_of_the_level_voids_the_pending_return(native: bool) -> None:
    tape = _book([depth_event(500, 500, -1, 101, 4)])
    bt = _bt(tape, native, impact=ImpactModel(recovery_ns=1000))
    bt.elapse(1)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)
    bt.elapse(10)
    assert _asks(bt)[0] == (101, 2)
    bt.elapse(600)  # feed sets the level to 4 at t=500
    assert _asks(bt)[0] == (101, 4)
    bt.elapse(2000)  # the 3 lots would have returned at 1001: they must not
    assert _asks(bt)[0] == (101, 4)


@pytest.mark.parametrize("native", NATIVE)
def test_without_recovery_only_the_feed_refreshes(native: bool) -> None:
    tape = _book([depth_event(5 * 10**6, 5 * 10**6, -1, 101, 5)])
    bt = _bt(tape, native, impact=ImpactModel())
    bt.elapse(1)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)
    bt.elapse(10**6 - 1)
    assert _asks(bt)[0] == (101, 2)
    assert bt.now == 10**6
    bt.elapse(10**7)
    assert _asks(bt)[0] == (101, 5)


@pytest.mark.parametrize("native", NATIVE)
def test_clear_voids_returns_of_that_side_only(native: bool) -> None:
    from vietquant.hft.events import Event

    tape = _book(
        [
            Event(3, 400, 400, 1, 0, 0, 0),  # CLEAR bids at 400
            depth_event(450, 450, 1, 100, 5),
        ]
    )
    bt = _bt(tape, native, impact=ImpactModel(recovery_ns=1000))
    bt.elapse(1)
    bt.submit_sell_ticks(1, 0, 2, otype=OrderType.MARKET)  # hits 2 of bid 100
    bt.submit_buy_ticks(2, 0, 2, otype=OrderType.MARKET)  # lifts 2 of ask 101
    bt.elapse(10)
    assert bt.x_depth.bid_levels(3) == [(100, 3), (99, 10)]
    assert _asks(bt)[0] == (101, 3)
    bt.elapse(2000)
    # the bid return was voided by the CLEAR + refresh (book has the feed's value); the ask is back
    assert bt.x_depth.bid_levels(3) == [(100, 5)]
    assert _asks(bt)[0] == (101, 5)


@pytest.mark.parametrize("native", NATIVE)
def test_no_partial_exchange_depletes_at_most_the_level(native: bool) -> None:
    bt = _bt(_book(), native, exchange=NoPartialFill(), impact=ImpactModel(recovery_ns=1000))
    bt.elapse(1)
    bt.submit_buy_ticks(1, 0, 8, otype=OrderType.MARKET)  # fills 8@101 on the full-size rule
    bt.elapse(5)
    assert [(f.price, f.qty) for f in bt.fills] == [(101, 8)]
    assert _asks(bt) == [(102, 10), (103, 20)]  # level 101 had 5: all of it is gone
    bt.submit_buy_ticks(2, 0, 1, otype=OrderType.MARKET)
    bt.elapse(5)
    assert bt.fills[-1].price == 102
    bt.elapse(2000)
    assert _asks(bt)[0] == (101, 5)  # only 5 lots (not 8) come back


@pytest.mark.parametrize("native", NATIVE)
def test_own_resting_order_queue_sees_the_depletion(native: bool) -> None:
    bt = _bt(_book(), native, impact=ImpactModel(recovery_ns=1000))
    bt.elapse(1)
    bt.submit_sell_ticks(1, 101, 1)  # rests behind the 5 displayed at 101
    bt.elapse(2)
    assert bt.x_orders[1].front == 5.0
    bt.submit_buy_ticks(2, 0, 4, otype=OrderType.MARKET)  # level 101: 5 -> 1
    bt.elapse(2)
    assert _asks(bt)[0] == (101, 1)
    assert bt.x_orders[1].front == 1.0  # clamped to the displayed size like a feed cancel
    assert bt.x_orders[1].status.name == "NEW"


# ---- transient price impact ----------------------------------------------------------------


@pytest.mark.parametrize("native", NATIVE)
def test_transient_impact_follows_the_decay_closed_form(native: bool) -> None:
    g, tau = 2.0, 1000
    tape = [depth_event(0, 0, 1, 100, 500), depth_event(0, 0, -1, 101, 500)]
    imp = ImpactModel(consume=False, shift_ticks_per_lot=g, decay_ns=tau)
    bt = _bt(tape, native, impact=imp)
    bt.elapse(1)
    bt.submit_buy_ticks(1, 0, 1, otype=OrderType.MARKET)  # t=1: floor(0 + 1 + .5) = 1 tick
    bt.elapse(tau)
    bt.submit_buy_ticks(2, 0, 1, otype=OrderType.MARKET)  # t=1001: S = 2 e^-1 = 0.7358
    bt.elapse(3 * tau)
    bt.submit_buy_ticks(3, 0, 1, otype=OrderType.MARKET)  # t=4001: S = (2 e^-1 + 2) e^-3
    bt.elapse(60 * tau)
    bt.submit_sell_ticks(4, 0, 1, otype=OrderType.MARKET)  # decayed away: -floor(-0 + 1 + .5) = -1
    bt.elapse(10)
    s2 = 2.0 * math.exp(-1.0)
    want = [
        101 + math.floor(0 + 1.0 + 0.5),
        101 + math.floor(s2 + 1.0 + 0.5),
        101 + math.floor((s2 + 2.0) * math.exp(-3.0) + 1.0 + 0.5),
        100 - math.floor(-((s2 + 2.0) * math.exp(-3.0) + 2.0) * math.exp(-60.0) + 1.0 + 0.5),
    ]
    assert [f.price for f in bt.fills] == want == [102, 103, 102, 99]


@pytest.mark.parametrize("native", NATIVE)
def test_opposite_side_trade_gets_a_better_price_and_limits_cap_the_shift(native: bool) -> None:
    tape = [depth_event(0, 0, 1, 100, 500), depth_event(0, 0, -1, 101, 500)]
    imp = ImpactModel(consume=False, shift_ticks_per_lot=2.0, decay_ns=10**9)
    bt = _bt(tape, native, impact=imp)
    bt.elapse(1)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)  # S = 6; fill 101 + floor(3 + .5)
    bt.elapse(2)
    bt.submit_sell_ticks(2, 0, 1, otype=OrderType.MARKET)  # 100 - floor(-6 + 1 + .5) = 105
    bt.elapse(2)
    bt.submit_buy_ticks(3, 101, 1)  # marketable limit: never worse than its 101
    bt.elapse(2)
    assert [f.price for f in bt.fills] == [104, 105, 101]


@pytest.mark.parametrize("native", NATIVE)
@pytest.mark.parametrize("lots", [1, 3])
def test_a_sell_slips_as_far_as_the_mirrored_buy(native: bool, lots: int) -> None:
    """From rest, g = 1: half the impact of the slice is ``lots / 2`` ticks, which rounds half a
    tick away from the touch on both sides (1 lot: 1 tick, 3 lots: 2 ticks)."""
    tape = [depth_event(0, 0, 1, 100, 500), depth_event(0, 0, -1, 102, 500)]
    imp = ImpactModel(consume=False, shift_ticks_per_lot=1.0, decay_ns=10**9)
    slips = []
    for side in (1, -1):
        bt = _bt(tape, native, impact=imp)
        bt.elapse(1)
        submit = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
        submit(1, 0, lots, otype=OrderType.MARKET)
        bt.elapse(2)
        (fill,) = bt.fills
        slips.append(side * (fill.price - (102 if side > 0 else 100)))
    assert slips == [(lots + 1) // 2] * 2


@pytest.mark.parametrize("native", NATIVE)
def test_depletion_and_shift_compose(native: bool) -> None:
    imp = ImpactModel(recovery_ns=10**6, shift_ticks_per_lot=1.0, decay_ns=10**6)
    bt = _bt(_book(), native, impact=imp)
    bt.elapse(1)
    bt.submit_buy_ticks(1, 0, 7, otype=OrderType.MARKET)  # 5@101, 2@102
    bt.elapse(2)
    # slice 1: floor(0 + 2.5 + .5) = 3 -> 104; slice 2: S = 5, floor(5 + 1 + .5) = 6 -> 108
    assert [(f.price, f.qty) for f in bt.fills] == [(104, 5), (108, 2)]
    assert _asks(bt) == [(102, 8), (103, 20)]


def test_exp_neg_is_accurate_and_exact_at_zero() -> None:
    assert exp_neg(0.0) == 1.0 and exp_neg(-1.0) == 1.0 and exp_neg(701.0) == 0.0
    rng = random.Random(1)
    for x in [rng.random() * 50 for _ in range(2000)] + [1e-9, 0.5, 1.0, 10.0, 700.0]:
        assert exp_neg(x) == pytest.approx(math.exp(-x), rel=1e-14, abs=0)


# ---- validation and wiring -------------------------------------------------------------------


def test_validation_names_the_key() -> None:
    for kw, key in [
        ({"recovery_ns": 0}, "impact.recovery_ns"),
        ({"recovery_ns": 1.5}, "impact.recovery_ns"),
        ({"consume": 1}, "impact.consume"),
        ({"shift_ticks_per_lot": -1.0}, "impact.shift_ticks_per_lot"),
        ({"shift_ticks_per_lot": 1.0}, "impact.decay_ns"),
        ({"decay_ns": -5}, "impact.decay_ns"),
        ({"consume": False}, "impact does nothing"),
    ]:
        with pytest.raises(ValueError, match=key):
            ImpactModel(**kw)
    with pytest.raises(ValueError, match="unknown keys"):
        ImpactModel.coerce({"recovery": 5})
    with pytest.raises(ValueError, match="impact must be"):
        ImpactModel.coerce(5)


def test_l3_and_market_by_order_are_refused() -> None:
    from vietquant.hft import L3FifoQueue

    with pytest.raises(ValueError, match="market-by-price"):
        HftBacktest(_book(), ASSET, queue=L3FifoQueue(), impact={"recovery_ns": 5})
    from vietquant.hft.events import Event

    with pytest.raises(ValueError, match="market-by-price"):
        HftBacktest([Event(5, 0, 0, 1, 100, 3, 7)], ASSET, impact={"recovery_ns": 5})


def test_config_key_and_default_unchanged() -> None:
    cfg = {
        "data": {"source": "synthetic", "seed": 5, "duration_s": 2, "snapshot_interval_ms": 5},
        "latency": {"model": "constant", "entry_ns": 100000, "response_ns": 100000},
        "exchange": "partial",
        "strategy": {"callable": "test_hft_impact:_taker_flow", "params": {"seed": 2}},
    }
    base = run_config(cfg)
    with_impact = run_config(
        {**cfg, "impact": {"recovery_ns": 10**8, "shift_ticks_per_lot": 1.0, "decay_ns": 10**8}}
    )
    again = run_config(cfg)
    assert base.stats == again.stats
    assert with_impact.stats != base.stats
    with pytest.raises(ValueError, match="impact: unknown keys"):
        run_config({**cfg, "impact": {"bogus": 1}})


# ---- Python / Rust parity --------------------------------------------------------------------


def _taker_flow(bt: HftBacktest, seed: int, step_ns: int = 4_000_000) -> None:
    rng = random.Random(seed)
    oid = 1
    while bt.elapse(step_ns):
        bt.clear_last_trades()
        d = bt.depth
        if not (d.has_bid and d.has_ask):
            continue
        bid, ask = d.best_bid_tick, d.best_ask_tick
        roll = rng.random()
        live = [o for o in bt.orders.values() if o.status.active and o.req.name == "NONE"]
        if roll < 0.35:
            side = rng.choice((1, -1))
            send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
            send(oid, 0, rng.randint(1, 40), TimeInForce.GTC, OrderType.MARKET)
            oid += 1
        elif roll < 0.6:
            side = rng.choice((1, -1))
            send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
            px = (ask + rng.randint(0, 3)) if side > 0 else (bid - rng.randint(0, 3))
            tif = rng.choice((TimeInForce.GTC, TimeInForce.IOC, TimeInForce.FOK))
            if px >= 1:
                send(oid, px, rng.randint(1, 30), tif)
                oid += 1
        elif roll < 0.8:
            side = rng.choice((1, -1))
            send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
            px = (bid - rng.randint(0, 2)) if side > 0 else (ask + rng.randint(0, 2))
            if px >= 1:
                send(oid, px, rng.randint(1, 5), TimeInForce.GTC)
                oid += 1
        elif live:
            bt.cancel(rng.choice(live).order_id)
        if rng.random() < 0.2:
            bt.clear_inactive_orders()


IMPACTS = {
    "recover": ImpactModel(recovery_ns=30_000_000),
    "forever": ImpactModel(),
    "shift": ImpactModel(consume=False, shift_ticks_per_lot=0.37, decay_ns=40_000_000),
    "both": ImpactModel(recovery_ns=80_000_000, shift_ticks_per_lot=0.21, decay_ns=25_000_000),
    "visible": ImpactModel(recovery_ns=30_000_000, visible=True),
    "visible_forever": ImpactModel(visible=True),
    "visible_all": ImpactModel(
        recovery_ns=50_000_000, shift_ticks_per_lot=0.3, decay_ns=20_000_000, visible=True
    ),
}


@pytest.mark.skipif(not nat.hft_available(), reason="vietquant_core is not built")
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("impact", IMPACTS)
@pytest.mark.parametrize("queue", ["risk_averse", "power2", "front"])
@pytest.mark.parametrize("exchange", ["no_partial", "partial", "capped"])
def test_native_matches_python_with_impact(seed: int, impact: str, queue: str, exchange: str):
    asset, tape = _tape(seed=seed + 40, seconds=3.0)
    exch = {
        "no_partial": NoPartialFill,
        "partial": PartialFill,
        "capped": lambda: PartialFill(liquidity_cap=True),
    }[exchange]
    kw = dict(
        queue=QUEUES[queue](),
        latency=ConstantLatency((0, 300_000, 2_000_000)[seed % 3], seed * 100_000),
        fees=FEES,
        initial_cash=1000,
        record_interval_ns=20_000_000,
        impact=IMPACTS[impact],
    )
    ref = HftBacktest(tape, asset, native=False, exchange=exch(), **kw)
    nat_bt = HftBacktest(tape, asset, native=True, exchange=exch(), **kw)
    assert not ref.native and nat_bt.native
    _taker_flow(ref, seed)
    _taker_flow(nat_bt, seed)
    a, b = _snapshot(ref), _snapshot(nat_bt)
    for key in a:
        assert a[key] == b[key], key
    assert ref.fills, "the scenario must trade"
    if IMPACTS[impact].shift_ticks_per_lot or (exchange == "partial" and queue == "front"):
        off = HftBacktest(tape, asset, native=False, exchange=exch(), **{**kw, "impact": None})
        _taker_flow(off, seed)
        assert off.fills != ref.fills  # the overlay changes the run


def test_impact_off_is_the_same_object_state() -> None:
    asset, tape = _tape(seed=3, seconds=2.0)
    kw = dict(exchange=PartialFill(), latency=ConstantLatency(100_000, 100_000), fees=FEES)
    a = HftBacktest(tape, asset, native=False, **kw)
    b = HftBacktest(tape, asset, native=False, impact=None, **kw)
    _taker_flow(a, 1)
    _taker_flow(b, 1)
    assert a.fills == b.fills and a.order_log == b.order_log and a.samples == b.samples


def test_stale_return_does_not_cross_the_book() -> None:
    """If the bids rose through a depleted ask level, the returning lots are dropped."""
    tape = _book([depth_event(300, 300, 1, 101, 7)])  # a bid at 101 purges asks <= 101
    for native in NATIVE:
        bt = _bt(tape, native, impact=ImpactModel(recovery_ns=1000))
        bt.elapse(1)
        bt.submit_buy_ticks(1, 0, 5, otype=OrderType.MARKET)  # level 101 emptied
        bt.elapse(5000)
        assert bt.x_depth.bid_levels(3)[0] == (101, 7)
        assert bt.x_depth.ask_levels(3)[0] == (102, 10)
        assert bt.x_depth.best_bid_tick < bt.x_depth.best_ask_tick


def test_trade_events_do_not_touch_the_overlay() -> None:
    tape = _book([trade_event(5, 5, 1, 101, 2)])
    for native in NATIVE:
        bt = _bt(tape, native, impact=ImpactModel(recovery_ns=1000))
        bt.elapse(1)
        bt.submit_buy_ticks(1, 0, 2, otype=OrderType.MARKET)
        bt.elapse(10)
        assert _asks(bt)[0] == (101, 3)


# ---- visible depletion ---------------------------------------------------------------------


def _vbook(lat, extra=()):
    """The ``_book`` levels stamped exchange 0 / local ``lat`` (a feed latency of ``lat`` ns)."""
    return [
        depth_event(0, lat, 1, 100, 5),
        depth_event(0, lat, 1, 99, 10),
        depth_event(0, lat, -1, 101, 5),
        depth_event(0, lat, -1, 102, 10),
        depth_event(0, lat, -1, 103, 20),
        *extra,
    ]


def _local(bt):
    return bt.depth.ask_levels(5)


@pytest.mark.parametrize("native", NATIVE)
def test_visible_depletion_and_recovery_arrive_one_feed_latency_later(native: bool) -> None:
    lat = 100
    bt = _bt(_vbook(lat), native, impact=ImpactModel(recovery_ns=1000, visible=True))
    bt.elapse(200)  # the strategy has seen the book (local ts 100)
    assert _local(bt)[0] == (101, 5)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)  # fills on the exchange at t = 200
    bt.elapse(lat - 1)  # t = 299
    assert _asks(bt)[0] == (101, 2)  # the exchange book is depleted at once
    assert _local(bt)[0] == (101, 5)  # the strategy has not been told yet
    bt.elapse(1)  # t = 300 = 200 + feed latency
    assert _local(bt) == [(101, 2), (102, 10), (103, 20)]
    bt.elapse(999)  # t = 1299; the lots return on the exchange at 1200
    assert _asks(bt)[0] == (101, 5)
    assert _local(bt)[0] == (101, 2)
    bt.elapse(1)  # t = 1300
    assert _local(bt)[0] == (101, 5)


@pytest.mark.parametrize("native", NATIVE)
def test_visible_is_off_by_default(native: bool) -> None:
    bt = _bt(_vbook(100), native, impact=ImpactModel(recovery_ns=1000))
    bt.elapse(200)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)
    bt.elapse(500)
    assert _asks(bt)[0] == (101, 2) and _local(bt)[0] == (101, 5)


@pytest.mark.parametrize("native", NATIVE)
def test_visible_without_recovery_stays_until_the_feed_updates(native: bool) -> None:
    tape = _vbook(100, [depth_event(5000, 5100, -1, 101, 7)])
    bt = _bt(tape, native, impact=ImpactModel(visible=True))
    bt.elapse(200)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)
    bt.elapse(1000)
    assert _local(bt)[0] == (101, 2)
    bt.elapse(5000)
    assert _local(bt)[0] == (101, 7)


@pytest.mark.parametrize("native", NATIVE)
def test_visible_feed_update_before_and_after_the_fill(native: bool) -> None:
    # exchange time 150 precedes our fill (200): the depletion applies on top of the new size;
    # exchange time 250 follows it: the feed's value replaces the depleted level
    tape = _vbook(
        100,
        [depth_event(150, 250, -1, 101, 4), depth_event(250, 350, -1, 101, 10)],
    )
    bt = _bt(tape, native, impact=ImpactModel(recovery_ns=10**6, visible=True))
    bt.elapse(200)
    bt.submit_buy_ticks(1, 0, 3, otype=OrderType.MARKET)
    bt.elapse(50)  # t = 250: local sees the 4
    assert _local(bt)[0] == (101, 4)
    bt.elapse(50)  # t = 300: our depletion becomes visible on top of it
    assert _local(bt)[0] == (101, 1) and _asks(bt)[0] == (101, 10)
    bt.elapse(50)  # t = 350: the later feed update voids it
    assert _local(bt)[0] == (101, 10)
    bt.elapse(2 * 10**6)  # the voided return must not add lots
    assert _local(bt)[0] == (101, 10) and _asks(bt)[0] == (101, 10)


def test_visible_validation() -> None:
    with pytest.raises(ValueError, match="impact.visible must be"):
        ImpactModel(visible=1)
    with pytest.raises(ValueError, match="impact.visible needs"):
        ImpactModel(consume=False, shift_ticks_per_lot=1.0, decay_ns=5, visible=True)
    assert ImpactModel.coerce({"visible": True}).visible is True
