"""Regime controls of the cross-venue maker: each one in the event runtime and in the tick
simulator, and the two engines held to the same quotes on the same synthetic input."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import UTC
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_SECOND, Side
from vietquant.hft import events as ev
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.engine import HftBacktest
from vietquant.hft.events import Event
from vietquant.hft.latency import ConstantLatency
from vietquant.hft.strategies import CrossVenueMaker as TickMaker
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.cross_venue import CrossVenueMaker
from vietquant.runtime.events import (
    EVENT_TYPES,
    BookLevel,
    BookSnapshot,
    OrderEvent,
    OrderState,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.recorder import MemorySink, Recorder
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
SEC = NS_PER_SECOND
T = "HL:T"  # traded
R = "BN:R"  # reference


def rules() -> MarketRules:
    return MarketRules(
        id="t.regime",
        name="t",
        currency="USD",
        calendar=TradingCalendar("always", UTC, ()),
        ticks=TickLadder.flat("0.1"),
        lot_size=D("0.001"),
        fees=FeeSchedule(commission_bps=D(5), maker_bps=D(1)),
    )


def runtime(latency_ns: int = 0) -> tuple[Runtime, MemorySink]:
    market = rules()
    rt = Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(
            lambda _i: market, latency_ns=latency_ns, response_latency_ns=latency_ns
        ),
        initial_cash=D(1_000_000),
    )
    sink = MemorySink()
    Recorder(sink, list(EVENT_TYPES)).attach(rt.bus)
    return rt, sink


def quote(ts: float, instrument: str, mid: float, half: float = 0.1, size: int = 5) -> QuoteTick:
    t = round(ts * SEC)
    return QuoteTick(
        ts_event=t,
        ts_init=t,
        instrument=instrument,
        bid=D(str(round(mid - half, 1))),
        bid_size=D(size),
        ask=D(str(round(mid + half, 1))),
        ask_size=D(size),
    )


def trade(ts: float, price: str, size: str = "1") -> TradeTick:
    t = round(ts * SEC)
    return TradeTick(ts_event=t, ts_init=t, instrument=T, price=D(price), size=D(size))


def maker(**kw) -> CrossVenueMaker:
    params = dict(
        instrument=T,
        reference=R,
        half_spread_bps="5",
        quote_size="0.5",
        max_position="3",
        skew_bps="0",
        warmup_s=1.0,
        requote_ticks=2,
        max_ref_age_s=0,
        report_s=0,
    )
    return CrossVenueMaker("xv", **{**params, **kw})


def start(rt: Runtime, strat: CrossVenueMaker, mid: float = 1000.0) -> None:
    rt.add_strategy(strat)
    rt.start(0)
    rt.process([quote(0, R, mid), quote(0, T, mid + 0.5)])  # basis 5 bps


def working(rt: Runtime) -> dict[Side, D]:
    return {o.side: o.price for o in rt.oms.open_orders()}


def step(rt: Runtime, ts: float, ref_mid: float, *, basis: float = 0.5) -> None:
    """The reference goes to ``ref_mid`` and the traded touch follows at a constant basis."""
    rt.process([quote(ts, R, ref_mid)])
    rt.process([quote(ts + 0.01, T, ref_mid + basis)])


def spread(rt: Runtime) -> D:
    w = working(rt)
    return w[Side.SELL] - w[Side.BUY]


# -- the controls in the event runtime --------------------------------------------------------


def test_defaults_are_the_old_maker_and_every_counter_stays_zero():
    path = [1000.0, 1000.0, 1004.0, 1004.2, 1001.0, 1010.0, 1009.0, 1000.0]

    def run(**kw):
        rt, sink = runtime()
        strat = maker(**kw)
        start(rt, strat)
        for i, mid in enumerate(path):
            step(rt, 1.2 + i * 0.3, mid)
        orders = [
            (e.ts_event, e.side, e.price)
            for e in sink.events
            if isinstance(e, OrderEvent) and e.state is OrderState.SUBMITTED
        ]
        return orders, strat

    default, strat = run()
    explicit, _ = run(
        vol_k=0,
        trend_pull_bps=0,
        breaker_bps=0,
        tox_bps=0,
        count_resting=False,
        stale_on_silence=False,
    )
    assert default == explicit and len(default) > 4
    assert (strat.paused, strat.trend_pulls, strat.breaker_trips, strat.tox_trips) == (0, 0, 0, 0)


def test_vol_k_widens_the_half_spread_after_a_fast_move_and_relaxes_when_it_is_calm():
    rt, _ = runtime()
    start(rt, maker(vol_k=0.5))  # 20 bps of realised vol -> a 10 bps half spread
    step(rt, 1.2, 1000.0)
    base = spread(rt)
    assert D("1.0") <= base <= D("1.3")  # 2 x 5 bps of 1000, rounded outwards to the ticks
    step(rt, 2.0, 1002.0)  # +20 bps in one move
    wide = spread(rt)
    assert wide >= D("2.0") and wide > base + D("0.7")
    for i in range(1, 60):  # a minute of nothing: the 5 s window forgets it
        step(rt, 2.0 + i, 1002.0 + (0.1 if i % 2 else 0.0))
    assert spread(rt) <= base + D("0.1")


def test_a_vol_k_that_stays_below_the_base_spread_changes_nothing():
    plain, tuned = runtime()[0], runtime()[0]
    start(plain, maker())
    start(tuned, maker(vol_k=0.01))
    for rt in (plain, tuned):
        step(rt, 1.2, 1000.0)
        step(rt, 1.5, 1001.0)  # 10 bps move, 0.01 x 10 = 0.1 bps: under the 5 bps base
    assert working(plain) == working(tuned)


def test_the_breaker_pulls_both_quotes_on_a_fast_move_and_resumes_when_calm():
    rt, _ = runtime()
    strat = maker(breaker_bps=10, breaker_window_s=1.0, breaker_pause_s=3.0)
    start(rt, strat)
    step(rt, 1.2, 1000.0)
    assert set(working(rt)) == {Side.BUY, Side.SELL}
    step(rt, 1.5, 1000.5)  # 5 bps: under the threshold
    assert set(working(rt)) == {Side.BUY, Side.SELL} and strat.breaker_trips == 0
    step(rt, 2.0, 1002.0)  # 15 bps from 1000 within a second
    assert working(rt) == {} and strat.breaker_trips == 1
    step(rt, 3.0, 1002.0)
    step(rt, 5.2, 1002.0)  # the move stays in the 1 s window until 3.0, the pause runs to ~6.0
    assert working(rt) == {}
    step(rt, 6.5, 1002.0)
    assert set(working(rt)) == {Side.BUY, Side.SELL}
    assert strat.paused > 0 and strat.breaker_trips == 1


def test_a_second_fast_move_during_the_pause_extends_it():
    rt, _ = runtime()
    strat = maker(breaker_bps=10, breaker_window_s=1.0, breaker_pause_s=3.0)
    start(rt, strat)
    step(rt, 1.2, 1000.0)
    step(rt, 2.0, 1002.0)
    step(rt, 4.0, 1004.5)  # 25 bps in two seconds, 12 in the last second window: trips again
    step(rt, 7.0, 1004.5)  # the first pause would be over (~6.0); the second runs to ~8.0
    assert working(rt) == {} and strat.breaker_trips == 1  # one pause, extended
    step(rt, 8.5, 1004.5)
    assert set(working(rt)) == {Side.BUY, Side.SELL}


def test_trend_pull_quotes_one_side_only_while_the_reference_runs():
    rt, _ = runtime()
    strat = maker(trend_pull_bps=5, trend_halflife_s=10)
    start(rt, strat)
    step(rt, 1.2, 1000.0)
    assert set(working(rt)) == {Side.BUY, Side.SELL}
    mid = 1000.0
    for i in range(10):  # up 2 bps every 0.1 s
        mid *= 1.0002
        step(rt, 1.5 + i * 0.1, mid)
    assert set(working(rt)) == {Side.BUY}  # the ask would be run over
    assert strat.trend_pulls > 0
    for i in range(30):  # down 2 bps every 0.1 s, far below its average
        mid *= 0.9998
        step(rt, 3.0 + i * 0.1, mid)
    assert set(working(rt)) == {Side.SELL}
    step(rt, 200.0, mid)  # a long calm: the average has caught up
    assert set(working(rt)) == {Side.BUY, Side.SELL}


def test_the_markout_guard_pauses_after_an_adverse_fill_and_not_after_a_good_one():
    def session(final_mid: float):
        rt, _ = runtime()
        strat = maker(tox_bps=5, tox_horizon_s=1.0, tox_fills=1, tox_pause_s=5.0)
        start(rt, strat)
        step(rt, 1.2, 1000.0)
        bid = working(rt)[Side.BUY]
        rt.process([trade(1.4, str(bid - D("0.1")), "5")])  # through the bid: it fills
        assert strat.fills == 1
        step(rt, 2.0, final_mid)  # the fill is scored against the fair value at ~2.4 s
        step(rt, 2.6, final_mid)
        return rt, strat

    rt, strat = session(998.0)  # -20 bps against a buyer
    assert working(rt) == {} and strat.tox_trips == 1
    step(rt, 5.0, 998.0)
    assert working(rt) == {}
    step(rt, 8.5, 998.0)  # the 5 s pause from 2.4 is over
    assert set(working(rt)) == {Side.BUY, Side.SELL}
    rt, strat = session(1002.0)  # +20 bps for a buyer
    assert working(rt) != {} and strat.tox_trips == 0


def test_count_resting_keeps_the_position_plus_every_working_buy_within_the_cap():
    def worst(count_resting: bool) -> D:
        rt, _ = runtime(latency_ns=SEC // 10)  # a cancel takes 0.2 s to be acknowledged
        strat = maker(
            quote_size="0.5", max_position="1", requote_ticks=1, count_resting=count_resting
        )
        rt.add_strategy(strat)
        rt.start(0)
        rt.process([quote(0, R, 1000.0), quote(0, T, 1000.5)])
        peak = D(0)
        for i in range(120):  # the reference wanders ~6 bps up and down every 50 ms
            mid = 1000.0 + (0.6 if i % 2 else 0.0) + (i // 40) * 0.0
            step(rt, 1.2 + i * 0.05, mid)
            buys = sum(o.quantity - o.filled for o in rt.oms.open_orders() if o.side is Side.BUY)
            peak = max(peak, rt.accounting.quantity(T) + buys)
        return peak

    assert worst(False) > D(1)  # a replacement quote is sent while the old one may still fill
    assert worst(True) <= D(1)


def test_count_resting_quotes_again_once_the_cancel_is_acknowledged():
    rt, _ = runtime(latency_ns=SEC // 10)
    strat = maker(quote_size="0.5", max_position="1", requote_ticks=1, count_resting=True)
    start(rt, strat)
    step(rt, 1.2, 1000.0)
    step(rt, 1.5, 1001.0)
    step(rt, 2.5, 1001.0)
    assert set(working(rt)) == {Side.BUY, Side.SELL}


def test_stale_on_silence_keeps_quoting_while_sizes_change_and_pulls_on_real_silence():
    def run(**kw):
        rt, _ = runtime()
        start(rt, maker(max_ref_age_s=2.0, **kw))
        out = []
        for i in range(8):  # the reference mid is frozen but its sizes keep changing
            rt.process([quote(1.2 + i * 0.5, R, 1000.0, size=5 + i)])
            rt.process([quote(1.25 + i * 0.5, T, 1000.5)])
            out.append(set(working(rt)))
        for i in range(6):  # now no reference event at all
            rt.process([quote(5.5 + i * 0.5, T, 1000.5)])
        return out, set(working(rt))

    mid_rule, _ = run()
    silence_rule, after_silence = run(stale_on_silence=True)
    assert set() in mid_rule  # the mid alone stood still: pulled
    assert all(sides == {Side.BUY, Side.SELL} for sides in silence_rule)
    assert after_silence == set()  # no reference event for over 2 s: pulled


def test_set_param_reaches_the_new_controls_and_checks_them():
    rt, _ = runtime()
    strat = maker()
    start(rt, strat)
    step(rt, 1.2, 1000.0)
    assert strat.set_param("breaker_bps", "10") == 10.0
    assert strat.set_param("breaker_pause_s", 3) == 3.0
    assert strat.set_param("vol_k", "0.5") == 0.5
    assert strat.set_param("tox_fills", 3) == 3 and strat.set_param("count_resting", 1) == 1
    p = strat.params()
    assert (p["breaker_bps"], p["vol_k"], p["tox_fills"], p["count_resting"]) == (10.0, 0.5, 3, 1)
    step(rt, 2.0, 1002.0)  # a control switched on while running acts at once
    assert working(rt) == {} and strat.breaker_trips == 1
    for name, value, message in (
        ("vol_k", "-1", ">= 0"),
        ("breaker_window_s", 0, "positive"),
        ("tox_fills", "1.5", "positive integer"),
        ("tox_fills", 0, "positive integer"),
        ("count_resting", 2, "0 or 1"),
        ("trend_pull_bps", "nan", ">= 0"),
    ):
        with pytest.raises(ValueError, match=message):
            strat.set_param(name, value)
    for name in strat.TUNABLE:
        assert name in strat.params()


def test_constructor_rejects_bad_regime_settings():
    for kwargs, message in (
        ({"vol_k": -1}, ">= 0"),
        ({"breaker_window_s": 0}, "positive"),
        ({"tox_fills": 0}, "positive integer"),
        ({"count_resting": 1}, "true or false"),
    ):
        with pytest.raises(ValueError, match=message):
            maker(**kwargs)


# -- the two engines on the same input --------------------------------------------------------

SZ = 3  # displayed size of every level


def _path() -> list[tuple[int, str, float]]:
    """``(ts_ns, instrument, mid)``: a calm start, a run up, a spike, a run down and a chop of the
    reference every 0.1 s, each followed by the traded touch 50 ms later at a 1.0 basis."""
    mid, out = 20000.0, [(0, R, 20000.0), (0, T, 20001.0)]
    jitter = [0.1 if k % 2 else -0.1 for k in range(400)]
    moves = (
        [jitter[k] for k in range(30)]
        + [mid * 0.00004] * 40  # +0.4 bps per step: a run up
        + [mid * 0.0015]  # a 15 bps spike
        + [jitter[k] for k in range(30)]
        + [-mid * 0.00004] * 40  # a run down
        + [(mid * 0.0002) * (1 if k % 2 else -1) for k in range(30)]  # chop, 2 bps each way
        + [jitter[k] for k in range(40)]
    )
    for i, move in enumerate(moves, start=1):
        mid = round(mid + move, 1)
        out.append((round((0.013 + i * 0.1) * SEC), R, mid))
        out.append((round((0.063 + i * 0.1) * SEC), T, mid + 1.0))
    return out


def _touches() -> list[tuple[int, str, tuple[int, int] | None, list[tuple[int, int]]]]:
    """Per update ``(ts, instrument, touch before, touches seen on the way)`` in ticks.

    The tick simulator applies a quote as level events, so it wakes on the half-moved touch (the
    side that makes room first) before the final one; the runtime is fed the same two states."""
    out, prev = [], {}
    for ts, inst, mid in _path():
        bid, ask = round((mid - 0.1) * 10), round((mid + 0.1) * 10)
        old = prev.get(inst)
        prev[inst] = (bid, ask)
        if old is None:
            states = [(bid, ask)]
        elif old == (bid, ask):
            continue
        elif bid > old[0] or ask > old[1]:
            states = [(old[0], ask), (bid, ask)]
        else:
            states = [(bid, old[1]), (bid, ask)]
        out.append((ts, inst, old, states))
    return out


def _const_size(_side: int, _price: int) -> int:
    return SZ


def _varying_size(side: int, price: int) -> int:
    """A displayed size that depends on the level, so the queue signals move with the price."""
    return 2 + (price * 7 + (1 if side > 0 else 0)) % 5


def _quote_tick(ts: int, inst: str, touch: tuple[int, int], size=_const_size) -> QuoteTick:
    return QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=inst,
        bid=D(touch[0]) / 10,
        bid_size=D(size(1, touch[0])) * D("0.001"),  # sizes are lots of the tick simulator
        ask=D(touch[1]) / 10,
        ask_size=D(size(-1, touch[1])) * D("0.001"),
    )


def _level_events(
    old: tuple[int, int] | None, new: tuple[int, int], ts: int, size=_const_size
) -> list[Event]:
    if old is None:
        return [
            Event(ev.DEPTH, ts, ts, 1, new[0], size(1, new[0])),
            Event(ev.DEPTH, ts, ts, -1, new[1], size(-1, new[1])),
        ]
    up = new[0] > old[0] or new[1] > old[1]
    sides = (
        ((-1, old[1], new[1]), (1, old[0], new[0]))
        if up
        else ((1, old[0], new[0]), (-1, old[1], new[1]))
    )
    out: list[Event] = []
    for side, was, now in sides:
        if was != now:
            # the side is empty between the two events: the maker skips that wake-up
            out += [
                Event(ev.DEPTH, ts, ts, side, was, 0),
                Event(ev.DEPTH, ts, ts, side, now, size(side, now)),
            ]
    return out


_FEE0 = {"maker_fee_bps": 0.0}  # the runtime reads 1 bps from its rules, the simulator has 0
_GLFT = {"name": "glft", "params": {"gamma": 0.4, "a": 0.5, "k_bps": 0.8, **_FEE0}}
_ALPHA = {
    "signals": ["ref_lead", "queue_imbalance", "ofi"],
    "guard": False,
    "horizon_s": 1.0,
    "warmup_s": 2.0,
    "min_obs": 20,
    "cap_bps": 0.8,
    "ridge": 2.0,
}
PARITY_CASES = {
    "default": {},
    "vol": {"vol_k": 0.8},
    "trend": {"trend_pull_bps": 3.0, "trend_halflife_s": 6.0},
    "breaker": {"breaker_bps": 8.0, "breaker_window_s": 1.0, "breaker_pause_s": 4.0},
    "all": {
        "vol_k": 0.6,
        "trend_pull_bps": 4.0,
        "breaker_bps": 12.0,
        "breaker_pause_s": 2.0,
        "vol_window_s": 3.0,
    },
    "kit_fixed": {"quote_model": "fixed"},
    "kit_fixed_vol": {"quote_model": "fixed", "vol_k": 0.8},
    "kit_glft": {"quote_model": _GLFT, "vol_window_s": 3.0},
    "kit_as": {
        "quote_model": {
            "name": "avellaneda_stoikov",
            "params": {"gamma": 0.3, "k_bps": 0.8, "horizon_s": 5.0, **_FEE0},
        },
        "vol_window_s": 3.0,
    },
    "lead": {"cancel_on_lead_bps": 2.0, "lead_window_ms": 300.0},
    "alpha": {"alpha": _ALPHA},
    "kit_all": {
        "quote_model": _GLFT,
        "alpha": {**_ALPHA, "guard": True},
        "as_premium": {"horizon_s": 1.0, "prior_bps": 0.2},
        "cancel_on_lead_bps": 3.0,
        "lead_window_ms": 200.0,
        # (pending_fence is not here: at zero latency the simulated venues acknowledge a cancel
        # at different moments; the fence has its own tests with latency below)
        "vol_window_s": 3.0,
    },
}
VARYING_SIZES = {"alpha", "kit_all"}  # cases whose signals read the queue sizes


def _runtime_run(
    params: dict, size=_const_size
) -> tuple[list[tuple[int, int, int]], CrossVenueMaker]:
    rt, sink = runtime()
    strat = CrossVenueMaker(
        "xv",
        instrument=T,
        reference=R,
        half_spread_bps="2",
        quote_size="0.5",
        max_position="1",
        skew_bps="0",
        warmup_s=2.0,
        requote_ticks=2,
        max_ref_age_s=0,
        timer_ms=1e7,  # wake on events only, as the tick simulator does without silence
        report_s=0,
        **params,
    )
    rt.add_strategy(strat)
    rt.start(0)
    for ts, inst, _old, states in _touches():
        for touch in states:
            rt.process([_quote_tick(ts, inst, touch, size if inst == T else _const_size)])
    sent = [
        (e.ts_event, 1 if e.side is Side.BUY else -1, round(e.price * 10))
        for e in sink.events
        if isinstance(e, OrderEvent) and e.state is OrderState.SUBMITTED
    ]
    return sorted(sent), strat


def _runtime_orders(params: dict) -> tuple[list[tuple[int, int, int]], int]:
    sent, strat = _runtime_run(params)
    return sent, strat.paused


def _tick_run(params: dict, size=_const_size) -> tuple[list[tuple[int, int, int]], TickMaker]:
    asset = HftAsset(symbol=T, tick_size=D("0.1"), lot_size=D("0.001"))
    ref_asset = HftAsset(symbol=R, tick_size=D("0.1"), lot_size=D("0.001"))
    tape: list[Event] = []
    ref: list[Event] = []
    for ts, inst, old, states in _touches():
        if inst == T:
            tape.extend(_level_events(old, states[-1], ts, size))
        else:
            ref.extend(_level_events(old, states[-1], ts))
    bt = HftBacktest(
        tape,
        asset,
        latency=ConstantLatency(0, 0),
        queue="risk_averse",
        exchange="partial",
        fees=FeeModel(maker_bps=D(0), taker_bps=D(0)),
        refs={"ref": (ref_asset, ref)},
    )
    kw = {k.replace("_s", "_ns") if k.endswith("_s") else k: v for k, v in params.items()}
    kw = {k: int(v * 1e9) if k.endswith("_ns") else v for k, v in kw.items()}
    strat = TickMaker(
        ref="ref",
        half_spread_bps=2.0,
        qty_lots=500,
        max_position=1000,
        skew_bps=0.0,
        warmup_ns=2 * SEC,
        requote_ticks=2,
        max_ref_age_ns=0,
        timer_ns=10**15,
        **kw,
    )
    strat(bt)
    return sorted((r[6], r[1], r[2]) for r in bt.finish().orders), strat


def _tick_orders(params: dict) -> tuple[list[tuple[int, int, int]], int]:
    sent, strat = _tick_run(params)
    return sent, strat.paused


@pytest.mark.parametrize("case", sorted(PARITY_CASES))
def test_runtime_and_tick_simulator_send_the_same_quotes(case):
    params = PARITY_CASES[case]
    size = _varying_size if case in VARYING_SIZES else _const_size
    runtime_orders, runtime_strat = _runtime_run(params, size)
    tick_orders, tick_strat = _tick_run(params, size)
    assert len(runtime_orders) > 10
    assert tick_orders == runtime_orders
    assert (tick_strat.paused > 0) == (runtime_strat.paused > 0)
    # the tick simulator also wakes on order responses, so the counters agree only in sign
    assert (tick_strat.lead_pulls > 0) == (runtime_strat.lead_pulls > 0)
    assert (tick_strat.fence_blocks > 0) == (runtime_strat.fence_blocks > 0)


def test_the_parity_script_exercises_every_control():
    for case in ("vol", "trend", "breaker"):
        plain, _ = _runtime_orders({})
        tuned, paused = _runtime_orders(PARITY_CASES[case])
        assert tuned != plain, case
    assert _runtime_orders(PARITY_CASES["breaker"])[1] > 0
    plain, _ = _runtime_run({})
    for case in ("kit_glft", "kit_as", "lead", "alpha", "kit_all"):
        size = _varying_size if case in VARYING_SIZES else _const_size
        tuned, strat = _runtime_run(PARITY_CASES[case], size)
        assert tuned != plain, case
    assert _runtime_run(PARITY_CASES["lead"])[1].lead_pulls > 0
    assert _runtime_run(PARITY_CASES["alpha"], _varying_size)[1].alpha_bps != 0.0


def test_the_fixed_quote_model_is_the_old_maker_in_both_engines():
    for engine in (_runtime_run, _tick_run):
        assert engine({"quote_model": "fixed"})[0] == engine({})[0]
        both = {"quote_model": "fixed", "vol_k": 0.8}
        assert engine(both)[0] == engine({"vol_k": 0.8})[0]


# -- the controls in the tick simulator --------------------------------------------------------

TICK_T = HftAsset(symbol="X", tick_size=D(1), lot_size=D(1))
TICK_R = HftAsset(symbol="R", tick_size=D(1), lot_size=D(1))
MS = 1_000_000


def _tape(trades=()):
    """Traded book bid 9990 / ask 10010 for 8 s; ``trades`` are ``(ms, price)`` sells."""
    tape = [
        Event(ev.DEPTH, 0, 0, 1, 9990, 10),
        Event(ev.DEPTH, 0, 0, -1, 10010, 10),
        Event(ev.DEPTH, 8_000 * MS, 8_000 * MS, 1, 9990, 11),  # keeps the tape alive to 8 s
    ]
    tape += [Event(ev.TRADE, ms * MS, ms * MS, -1, price, 1) for ms, price in trades]
    return sorted(tape, key=lambda e: e.local_ts)


def _bt(tape, ref, latency_ms=0):
    return HftBacktest(
        tape,
        TICK_T,
        latency=ConstantLatency(latency_ms * MS, latency_ms * MS),
        queue="risk_averse",
        exchange="partial",
        fees=FeeModel(maker_bps=D(0), taker_bps=D(0)),
        refs={"ref": (TICK_R, ref)},
    )


def _ref_jump(path):
    """Reference events for a path of ``(ms, mid)``: the old touch is cleared, the new one set."""
    out, prev = [], 10000
    out += [Event(ev.DEPTH, 0, 0, 1, 9999, 5), Event(ev.DEPTH, 0, 0, -1, 10001, 5)]
    for ms, mid in path:
        t = ms * MS
        out += [
            Event(ev.DEPTH, t, t, 1, prev - 1, 0),
            Event(ev.DEPTH, t, t, -1, prev + 1, 0),
            Event(ev.DEPTH, t, t, 1, mid - 1, 5),
            Event(ev.DEPTH, t, t, -1, mid + 1, 5),
        ]
        prev = mid
    return out


def test_tick_breaker_pauses_and_resumes():
    tape = _tape()
    ref = _ref_jump([(3_000, 10040), (3_500, 10040)])  # +40 bps at 3 s
    bt = _bt(tape, ref)
    strat = TickMaker(
        ref="ref",
        half_spread_bps=5.0,
        qty_lots=1,
        max_position=5,
        skew_bps=0.0,
        warmup_ns=SEC,
        requote_ticks=1,
        max_ref_age_ns=0,
        max_feed_lag_ns=0,
        breaker_bps=20.0,
        breaker_pause_ns=2 * SEC,
    )
    strat(bt)
    assert strat.breaker_trips == 1 and strat.paused > 0
    sent = sorted(r[6] for r in bt.finish().orders)
    assert any(t < 3_000 * MS for t in sent)  # it was quoting before the move
    assert not any(3_000 * MS <= t < 5_000 * MS for t in sent)  # nothing during the pause
    assert any(t >= 5_000 * MS for t in sent)  # and it came back


def test_tick_markout_guard_pauses_after_an_adverse_fill():
    # the bid at ~9995 is sold into at 2 s, then the reference falls 40 bps before the 1 s horizon
    tape = _tape(trades=[(2_000, 9990)])
    ref = _ref_jump([(2_500, 9960)])
    bt = _bt(tape, ref)
    strat = TickMaker(
        ref="ref",
        half_spread_bps=5.0,
        qty_lots=1,
        max_position=5,
        skew_bps=0.0,
        warmup_ns=SEC,
        requote_ticks=1,
        max_ref_age_ns=0,
        max_feed_lag_ns=0,
        tox_bps=5.0,
        tox_horizon_ns=SEC,
        tox_fills=1,
        tox_pause_ns=3 * SEC,
    )
    strat(bt)
    assert bt.state.position == 1 or bt.exchange_state.position == 1
    assert strat.tox_trips == 1
    sent = sorted(r[6] for r in bt.finish().orders)
    assert any(t < 2_000 * MS for t in sent)  # quoting before the fill
    assert not any(3_100 * MS <= t < 5_900 * MS for t in sent)  # paused ~3.0 s to ~6.0 s
    assert any(t >= 6_100 * MS for t in sent)  # and back


def test_tick_count_resting_never_lets_the_position_pass_the_cap():
    # reference jumps at 2 s so the live bid is replaced while sells hit the old and new bids
    # inside the 100 ms each-way latency
    tape = _tape(trades=[(2_050, 9990), (2_200, 10005)])
    ref = _ref_jump([(2_000, 10020)])

    def peak(count_resting):
        bt = _bt(tape, ref, latency_ms=100)
        strat = TickMaker(
            ref="ref",
            half_spread_bps=5.0,
            qty_lots=1,
            max_position=1,
            skew_bps=0.0,
            warmup_ns=SEC,
            requote_ticks=1,
            max_ref_age_ns=0,
            max_feed_lag_ns=0,
            count_resting=count_resting,
        )
        strat(bt)
        return bt.finish().stats["max_abs_position_lots"]

    assert peak(False) == 2
    assert peak(True) <= 1


def test_tick_pending_fence_sends_no_second_quote_while_a_cancel_is_in_flight():
    tape = _tape(trades=[(2_050, 9990), (2_200, 10005)])
    ref = _ref_jump([(2_000, 10020)])

    def peak(pending_fence):
        bt = _bt(tape, ref, latency_ms=100)
        strat = TickMaker(
            ref="ref",
            half_spread_bps=5.0,
            qty_lots=1,
            max_position=1,
            skew_bps=0.0,
            warmup_ns=SEC,
            requote_ticks=1,
            max_ref_age_ns=0,
            max_feed_lag_ns=0,
            pending_fence=pending_fence,
        )
        strat(bt)
        return bt.finish().stats["max_abs_position_lots"], strat.fence_blocks

    assert peak(False) == (2, 0)
    position, blocks = peak(True)
    assert position <= 1 and blocks > 0


def test_tick_cancel_on_lead_pulls_the_ask_when_the_reference_runs_up_and_not_before():
    tape = _tape()
    ref = _ref_jump([(3_000, 10040)])  # +40 bps at 3 s; the traded book does not move

    def cancels(**kw):
        bt = _bt(tape, ref)
        strat = TickMaker(
            ref="ref",
            half_spread_bps=5.0,
            qty_lots=1,
            max_position=5,
            skew_bps=0.0,
            warmup_ns=SEC,
            requote_ticks=1000,  # a quote is never replaced for a small move of the target
            max_ref_age_ns=0,
            max_feed_lag_ns=0,
            **kw,
        )
        strat(bt)
        rows = bt.finish().orders
        return strat, [(r[1], r[10]) for r in rows if r[5] == 4]  # (side, final stamp) cancelled

    plain, plain_cancels = cancels()
    guarded, guarded_cancels = cancels(cancel_on_lead_bps=10.0, lead_window_ms=100.0)
    assert plain_cancels == [] and plain.lead_pulls == 0
    assert guarded.lead_pulls > 0
    assert [side for side, _ in guarded_cancels] == [-1]  # the ask only: the stale side
    assert 3_000 * MS <= guarded_cancels[0][1] < 3_300 * MS


def test_tick_stale_on_silence_keeps_quoting_while_the_reference_sizes_change():
    tape = _tape()
    ref = [Event(ev.DEPTH, 0, 0, 1, 9999, 5), Event(ev.DEPTH, 0, 0, -1, 10001, 5)]
    for k in range(1, 12):  # same prices, a new size every 500 ms until 5.5 s, then silence
        t = k * 500 * MS
        ref += [Event(ev.DEPTH, t, t, 1, 9999, 5 + k), Event(ev.DEPTH, t, t, -1, 10001, 5 + k)]

    def last_cancel(**kw):
        bt = _bt(tape, ref)
        strat = TickMaker(
            ref="ref",
            half_spread_bps=5.0,
            qty_lots=1,
            max_position=5,
            skew_bps=0.0,
            warmup_ns=SEC,
            requote_ticks=1,
            max_ref_age_ns=2 * SEC,
            max_feed_lag_ns=0,
            **kw,
        )
        strat(bt)
        rows = bt.finish().orders
        assert rows
        return max(r[10] for r in rows)

    assert last_cancel() < 3_000 * MS  # the mid never changed: pulled after 2 s
    assert last_cancel(stale_on_silence=True) > 7_000 * MS  # pulled 2 s after the last size


def _lag_tape(lagged=(), skip=()):
    """Traded book bid 9990 / ask 10010 with a size change every 500 ms to 8 s, except at the
    exchange times in ``skip`` (ms); the events at the times in ``lagged`` reach the strategy
    1.5 s late."""
    tape = [Event(ev.DEPTH, 0, 0, 1, 9990, 10), Event(ev.DEPTH, 0, 0, -1, 10010, 10)]
    for k in range(1, 17):
        t = k * 500
        late = 1_500 if t in lagged else 0
        if t not in skip:
            tape.append(Event(ev.DEPTH, t * MS, (t + late) * MS, 1, 9990, 10 + k))
    return tape


def _zigzag_ref(late_from_ms=None):
    """Reference mid alternating 10000 / 10004 every 250 ms, so the target quote moves at every
    event; from ``late_from_ms`` on, the events reach the strategy 1.5 s late."""
    out, prev = [Event(ev.DEPTH, 0, 0, 1, 9999, 5), Event(ev.DEPTH, 0, 0, -1, 10001, 5)], 10000
    for k in range(1, 33):
        t = k * 250
        mid = 10004 if k % 2 else 10000
        loc = (t + 1_500 if late_from_ms is not None and t >= late_from_ms else t) * MS
        out += [
            Event(ev.DEPTH, t * MS, loc, 1, prev - 1, 0),
            Event(ev.DEPTH, t * MS, loc, -1, prev + 1, 0),
            Event(ev.DEPTH, t * MS, loc, 1, mid - 1, 5),
            Event(ev.DEPTH, t * MS, loc, -1, mid + 1, 5),
        ]
        prev = mid
    return out


def _lag_run(tape, ref, **kw):
    """The guard is off unless ``kw`` sets ``max_feed_lag_ns``."""
    bt = _bt(tape, ref)
    strat = TickMaker(
        ref="ref",
        half_spread_bps=5.0,
        qty_lots=1,
        max_position=5,
        skew_bps=0.0,
        warmup_ns=SEC,
        requote_ticks=1,
        max_ref_age_ns=0,
        **{"max_feed_lag_ns": 0, **kw},
    )
    strat(bt)
    return strat, sorted(r[6] for r in bt.finish().orders)  # local stamps of the submissions


def test_tick_max_feed_lag_pulls_both_quotes_while_the_traded_feed_is_late():
    # the traded events stamped 3.0, 3.5 and 4.0 s arrive at 4.5, 5.0 and 5.5 s and none follows
    # until the one stamped (and received) at 7.0 s, which ends the lag
    tape = _lag_tape(lagged={3_000, 3_500, 4_000}, skip=range(4_500, 7_000, 500))
    ref = _zigzag_ref()
    off, off_sent = _lag_run(tape, ref)
    on, sent = _lag_run(tape, ref, max_feed_lag_ns=SEC)
    assert off.lag_pulls == 0 and any(4_600 * MS <= t < 7_000 * MS for t in off_sent)
    assert on.lag_pulls > 0
    assert any(t < 4_500 * MS for t in sent)  # quoting before the lag shows
    assert not any(4_500 * MS <= t < 7_000 * MS for t in sent)  # nothing while it lasts
    assert any(t >= 7_000 * MS for t in sent)  # and it came back
    assert on.stale_pulls == 0  # counted on its own


def test_tick_max_feed_lag_pulls_both_quotes_while_the_reference_is_late():
    tape = _lag_tape()
    ref = _zigzag_ref(late_from_ms=3_000)  # nothing arrives from ~2.75 s to 4.5 s, then 1.5 s late
    off, off_sent = _lag_run(tape, ref)
    on, sent = _lag_run(tape, ref, max_feed_lag_ns=SEC)
    assert off.lag_pulls == 0 and any(t >= 4_600 * MS for t in off_sent)
    assert on.lag_pulls > 0
    assert any(t < 4_500 * MS for t in sent) and not any(t >= 4_500 * MS for t in sent)


def _silent_ref_run(**kw):
    """Traded feed fresh to 8 s, the reference silent after 3 s: the stamps (ms) at which the
    maker's quotes were cancelled (row field 5 == 4 is a cancel, field 10 its final stamp)."""
    ref = [e for e in _zigzag_ref() if e[1] <= 3_000 * MS]
    bt = _bt(_lag_tape(), ref)
    strat = TickMaker(
        ref="ref", half_spread_bps=5.0, qty_lots=1, max_position=5, skew_bps=0.0,
        warmup_ns=SEC, requote_ticks=1, max_ref_age_ns=0, **kw,
    )  # fmt: skip
    strat(bt)
    rows = bt.finish().orders
    return strat, sorted(r[10] // MS for r in rows if r[5] == 4)


def test_tick_max_feed_lag_pulls_both_quotes_when_the_reference_goes_silent():
    off, off_cancels = _silent_ref_run(max_feed_lag_ns=0)
    on, cancels = _silent_ref_run(max_feed_lag_ns=SEC)
    assert off.lag_pulls == 0 and not any(t >= 3_500 for t in off_cancels)  # quotes just rest
    assert on.lag_pulls > 0
    assert any(4_000 <= t < 4_300 for t in cancels)  # the last event is a second old at ~4 s


def test_tick_max_feed_lag_defaults_to_two_seconds_like_the_runtime_maker():
    strat, cancels = _silent_ref_run()
    assert strat.max_feed_lag_ns == 2 * SEC and strat.lag_pulls > 0
    assert any(5_000 <= t < 5_300 for t in cancels) and not any(3_500 <= t < 4_900 for t in cancels)


def test_tick_max_feed_lag_below_the_threshold_changes_nothing_and_a_negative_one_is_refused():
    tape = _lag_tape(lagged={3_000, 3_500, 4_000})
    ref = _zigzag_ref()
    plain, plain_sent = _lag_run(tape, ref)
    loose, loose_sent = _lag_run(tape, ref, max_feed_lag_ns=2 * SEC)
    assert loose.lag_pulls == 0 and loose_sent == plain_sent
    with pytest.raises(ValueError, match="max_feed_lag_ns"):
        _lag_run(tape, ref, max_feed_lag_ns=-1)


def test_every_regime_parameter_of_the_bot_example_is_tunable():
    import json
    from pathlib import Path

    config = json.loads((Path(__file__).parents[1] / "examples/bot/telegram.json").read_text())
    named = {k.split(".")[-1] for k in config["sessions"]["xv"]["tunable"]}
    regime = {
        "vol_k", "vol_window_s", "trend_pull_bps", "trend_halflife_s", "breaker_bps",
        "breaker_window_s", "breaker_pause_s", "tox_bps", "tox_horizon_s", "tox_fills",
        "tox_pause_s", "count_resting", "stale_on_silence",
    }  # fmt: skip
    assert regime <= named
    assert named <= set(CrossVenueMaker.TUNABLE)


def test_the_runtime_maker_clamps_to_the_best_bid_offer_not_to_an_old_book_snapshot():
    rt, _ = runtime()
    strat = maker(half_spread_bps="1")
    rt.add_strategy(strat)
    rt.start(0)
    rt.process([quote(0, R, 1000.0)])
    snap = BookSnapshot(
        ts_event=0,
        ts_init=0,
        instrument=T,
        bids=(BookLevel(price=D("1000.9"), size=D(5)),),
        asks=(BookLevel(price=D("1001.1"), size=D(5)),),
    )
    rt.process([snap])  # the book of a feed that pushes a snapshot every ~12 s
    rt.process([quote(2.0, T, 999.95, half=0.05)])  # the block-rate touch has moved down
    assert working(rt)[Side.BUY] == D("999.9")  # target ~1000.9, held one tick under the 1000.0 ask


# -- the market-making kit in the event runtime ---------------------------------------------


def test_the_fixed_model_is_the_old_maker_with_inventory_and_a_skew():
    def session(**kw):
        rt, _ = runtime()
        strat = maker(skew_bps="5", requote_ticks=1, **kw)
        start(rt, strat)
        step(rt, 1.2, 1000.0)
        bid = working(rt)[Side.BUY]
        rt.process([trade(1.4, str(bid - D("0.1")), "0.5")])  # a fill: the maker is long
        assert rt.accounting.quantity(T) == D("0.5")
        step(rt, 2.0, 1001.0)
        return working(rt)

    assert session(quote_model="fixed") == session()


def test_cancel_on_lead_pulls_the_stale_side_in_the_runtime():
    def session(**kw):
        rt, _ = runtime()
        strat = maker(requote_ticks=50, **kw)  # a quote is not replaced for a 5-tick move
        start(rt, strat)
        step(rt, 1.2, 1000.0)
        rt.process([quote(1.5, R, 1000.5)])  # the reference jumps +5 bps, the traded touch lags
        during = set(working(rt))
        rt.process([quote(1.51, T, 1001.0)])  # the traded touch catches up
        rt.process([quote(1.6, R, 1000.5)])
        return during, set(working(rt)), strat

    during, after, strat = session(cancel_on_lead_bps=3.0, lead_window_ms=300.0)
    assert during == {Side.BUY}  # the ask a lagging touch would run into is gone
    assert after == {Side.BUY, Side.SELL} and strat.lead_pulls > 0
    plain_during, _, plain = session()
    assert plain_during == {Side.BUY, Side.SELL} and plain.lead_pulls == 0
    rt, _ = runtime()
    start(rt, maker(requote_ticks=50, cancel_on_lead_bps=3.0, lead_window_ms=300.0))
    step(rt, 1.2, 1000.0)
    rt.process([quote(1.5, R, 999.5)])  # a fall pulls the bid
    assert set(working(rt)) == {Side.SELL}


def test_pending_fence_waits_for_the_cancel_acknowledgement_in_the_runtime():
    def peak(pending_fence):
        rt, _ = runtime(latency_ns=SEC // 10)  # a cancel takes 0.2 s to be acknowledged
        strat = maker(
            quote_size="0.5", max_position="3", requote_ticks=1, pending_fence=pending_fence
        )
        rt.add_strategy(strat)
        rt.start(0)
        rt.process([quote(0, R, 1000.0), quote(0, T, 1000.5)])
        most = 0
        for i in range(120):
            step(rt, 1.2 + i * 0.05, 1000.0 + (0.6 if i % 2 else 0.0))
            most = max(most, sum(1 for o in rt.oms.open_orders() if o.side is Side.BUY))
        return most, strat

    unfenced, _ = peak(False)
    fenced, strat = peak(True)
    assert unfenced > 1 and fenced == 1 and strat.fence_blocks > 0
    # and it quotes again once the cancel is acknowledged
    rt, _ = runtime(latency_ns=SEC // 10)
    start(rt, maker(requote_ticks=1, pending_fence=True))
    step(rt, 1.2, 1000.0)
    step(rt, 1.5, 1001.0)
    step(rt, 2.5, 1001.0)
    assert set(working(rt)) == {Side.BUY, Side.SELL}


def test_the_alpha_term_learns_a_planted_signal_through_the_runtime_feed():
    rng = random.Random(5)
    rt, _ = runtime()
    strat = maker(
        alpha={
            "signals": ["queue_imbalance"],
            "guard": False,
            "target": "mid",
            "horizon_s": 0.1,
            "warmup_s": 3.0,
            "min_obs": 30,
            "cap_bps": 5.0,
            "ridge": 1.0,
            "forgetting": 0.9999,
        },
        warmup_s=1.0,
        requote_ticks=1,
    )
    start(rt, strat)
    # The touch shows ``imb`` at step k and the mid moves by 0.2 * imb at step k + 1.  The grid
    # sample taken at the start of step k + 1 sees ``imb`` and is labelled by that move.
    mid, prev, trail = 1000.5, 0.0, []
    for k in range(1, 900):
        t = k * 0.1 + 0.02
        imb = rng.uniform(-0.9, 0.9)
        rt.process([quote(t - 0.005, R, 1000.0)])
        rt.process(
            [
                QuoteTick(
                    ts_event=round(t * SEC),
                    ts_init=round(t * SEC),
                    instrument=T,
                    bid=D(str(round(mid - 0.1, 1))),
                    bid_size=D(str(round(100 * (1 + imb), 1))),
                    ask=D(str(round(mid + 0.1, 1))),
                    ask_size=D(str(round(100 * (1 - imb), 1))),
                )
            ]
        )
        trail.append((strat.alpha_bps, prev))  # alpha at step k comes from the touch of step k-1
        prev = imb
        mid += 0.2 * imb
    late = trail[500:]
    corr = sum(a * i for a, i in late) / math.sqrt(
        sum(a * a for a, _ in late) * sum(i * i for _, i in late)
    )
    assert corr > 0.8
    assert strat._kit is not None and strat._kit.alpha.model.coefficients[0] > 0.5  # type: ignore[union-attr]


def test_kit_parameters_are_tunable_and_listed_the_same_in_both_engines():
    from vietquant.optimal.mm_kit import MakerKit

    assert set(MakerKit.TUNABLE) <= set(CrossVenueMaker.TUNABLE)
    assert set(CrossVenueMaker.TUNABLE) - set(MakerKit.TUNABLE) <= set(maker().params())
    rt, _ = runtime()
    strat = maker()
    assert strat.set_param("cancel_on_lead_bps", 4) == 4.0  # builds the kit on a plain maker
    assert strat.params()["cancel_on_lead_bps"] == 4.0 and strat.lead_pulls == 0
    assert strat.set_param("pending_fence", 1) == 1.0
    with pytest.raises(ValueError, match="not enabled"):
        strat.set_param("alpha_cap_bps", 2)
    with pytest.raises(ValueError):
        strat.set_param("lead_window_ms", 0)
    modelled = maker(quote_model="glft")
    assert modelled.set_param("quote_gamma", 0.3) == 0.3
    assert modelled.params()["quote_gamma"] == 0.3
    followed = maker(quote_model="fixed", half_spread_bps="2")
    followed.set_param("half_spread_bps", "4")  # the model follows the engine's tuning
    rt.add_strategy(followed)
    rt.start(0)
    rt.process([quote(0, R, 1000.0), quote(0, T, 1000.5)])
    step(rt, 1.2, 1000.0)
    assert spread(rt) >= D("0.7")  # about 8 bps of 1000, not 4


def test_a_quote_model_on_a_venue_without_a_maker_rate_uses_the_commission():
    def quotes(fees: FeeSchedule) -> dict[Side, D]:
        market = replace(rules(), fees=fees)
        rt = Runtime(
            rules=lambda _i: market,
            venue=SimulatedVenue(lambda _i: market),
            initial_cash=D(1_000_000),
        )
        start(rt, maker(quote_model="glft"))
        step(rt, 1.2, 1000.0)
        return working(rt)

    # FeeSchedule: no maker rate charges every fill commission_bps, which the model must price
    flat = quotes(FeeSchedule(commission_bps=D(5)))
    assert flat == quotes(FeeSchedule(commission_bps=D(5), maker_bps=D(5)))
    assert flat != quotes(FeeSchedule(commission_bps=D(5), maker_bps=D(1)))  # the fee matters
    assert set(flat) == {Side.BUY, Side.SELL}


def test_constructor_rejects_bad_kit_settings():
    for kwargs in (
        {"cancel_on_lead_bps": -1},
        {"lead_window_ms": 0, "cancel_on_lead_bps": 1},
        {"pending_fence": 1},
        {"quote_model": "nope"},
        {"alpha": {"signals": ["hawkes"]}},
        {"as_premium": {"buckets": 0}},
    ):
        with pytest.raises(Exception):  # noqa: B017 - ValueError or PluginError
            maker(**kwargs)
