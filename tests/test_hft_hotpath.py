"""The quoting hot path: reference behaviour and Python-vs-Rust parity on seeded tapes.

The native half is skipped when ``vietquant_core`` is not built; ``VIETQUANT_REQUIRE_NATIVE=1``
turns that into a failure.
"""

from __future__ import annotations

import os
import random
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from vietquant import _native
from vietquant import diagnostics as diag
from vietquant.hft import hotpath as hp
from vietquant.hft.data import synthetic_events
from vietquant.hft.events import CLEAR, DEPTH, SNAPSHOT, Event
from vietquant.hft.hotpath import (
    ASK,
    BID,
    CANCEL,
    PLACE,
    REPLACE,
    SCALE,
    HotPathConfig,
    PyHotPath,
    glft_config,
    make_hotpath,
    pack_events,
)

NATIVE = hp.native_available()
if os.environ.get("VIETQUANT_REQUIRE_NATIVE") == "1" and not NATIVE:
    raise RuntimeError("VIETQUANT_REQUIRE_NATIVE=1 but the native hot path cannot be loaded")
_needs_core = pytest.mark.skipif(not NATIVE, reason="vietquant_core is not built")


def native(test: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a test that needs the Rust core: ``native`` tier, skipped when it is not built."""
    return pytest.mark.native(_needs_core(test))


MS = 1_000_000

CONFIGS = {
    "default": HotPathConfig(order_lots=3, max_inventory=12),
    "throttled": HotPathConfig(
        order_lots=4,
        max_inventory=9,
        min_requote_ns=35 * MS,
        max_orders_per_sec=6,
        min_price_change=2,
        half_spread=1_200_000,
        skew=150_000,
    ),
    "signals": HotPathConfig(
        micro_coefs=(300_000, -80_000, 120_000),
        ofi_alpha=350_000,
        ofi_coef=25_000,
        flow_alpha=250_000,
        flow_coef=-15_000,
        order_lots=2,
        max_inventory=5,
        min_requote_ns=5 * MS,
        max_orders_per_sec=50,
        half_spread=900_000,
        skew=300_000,
        max_levels=6,
    ),
}


def _book(cfg: HotPathConfig | None = None) -> PyHotPath:
    hot = PyHotPath(cfg or replace(HotPathConfig(), min_requote_ns=0, max_orders_per_sec=1000))
    hot.on_depth(0, BID, 100, 10)
    hot.on_depth(0, ASK, 104, 10)
    return hot


# ---- reference behaviour ----------------------------------------------------------------


def test_places_both_sides_and_weighted_mid_is_the_default() -> None:
    hot = PyHotPath(HotPathConfig(half_spread=1_000_000, skew=0, order_lots=5))
    assert hot.on_depth(0, BID, 100, 30) == []
    out = hot.on_depth(0, ASK, 104, 10)
    # weighted mid = (100 * 10 + 104 * 30) / 40 = 103; quotes 102 and 104 -> capped at ask - 1
    assert hot.signals()[3] == 103 * SCALE
    assert out == [(PLACE, BID, 1, 0, 102, 5), (PLACE, ASK, 2, 0, 104, 5)]


def test_inventory_skews_and_bounds_the_quotes() -> None:
    cfg = HotPathConfig(
        half_spread=1_000_000,
        skew=500_000,
        order_lots=2,
        max_inventory=4,
        min_requote_ns=0,
        max_orders_per_sec=100,
    )
    hot = _book(cfg)
    assert hot.live(BID)[1:] == (101, 2) and hot.live(ASK)[1:] == (103, 2)
    bid_cid = hot.live(BID)[0]
    out = hot.on_fill(10, BID, bid_cid, 101, 2)  # long 2: skew moves both quotes down by 1
    assert hot.inventory == 2
    assert [(i[0], i[1], i[4]) for i in out] == [(PLACE, BID, 100), (REPLACE, ASK, 102)]
    out = hot.on_fill(20, BID, hot.live(BID)[0], 100, 2)  # long 4 = bound: no bid left
    assert hot.inventory == 4 and hot.live(BID) is None
    assert [(i[0], i[1], i[4]) for i in out] == [(REPLACE, ASK, 101)]  # skew is now 2 ticks
    out = hot.on_fill(30, ASK, hot.live(ASK)[0], 103, 2)  # back to 2: bids return
    assert hot.inventory == 2
    assert any(i[0] == PLACE and i[1] == BID for i in out)


def test_ofi_rule_and_ewma() -> None:
    hot = _book()
    hot.on_depth(1, BID, 100, 14)  # same price, +4
    assert hot.signals()[0] == 4
    hot.on_depth(2, ASK, 103, 7)  # ask improves: -7
    assert hot.signals()[0] == -7
    hot.on_depth(3, BID, 99, 3)
    hot.on_depth(3, BID, 100, 0)  # best bid 14 pulled: -14
    last, ewma, _, _ = hot.signals()
    assert last == -14
    # ewma: alpha 0.2 over e = 4, -7, -14 starting from the book build (flooring each step)
    value = 0
    for e in (4, -7, -14):
        value += (e * SCALE - value) * 200_000 // SCALE
    assert ewma == value


def test_throttles_hold_quotes_and_the_timer_releases_them() -> None:
    cfg = HotPathConfig(
        half_spread=1_000_000, min_requote_ns=5000, max_orders_per_sec=100, min_price_change=2
    )
    hot = _book(cfg)
    assert hot.stats()[1] == 2
    hot.on_depth(10, BID, 101, 10)  # moves the target by less than 2 ticks: nothing
    assert hot.stats()[3] == 0
    # a big move 1 000 ns after the last action: held, then released by the timer
    assert hot.on_depth(1000, ASK, 112, 10) == []
    assert hot.on_depth(1000, ASK, 104, 0) == []
    assert hot.on_timer(4999) == []
    released = hot.on_timer(5000)
    assert [i[0] for i in released] == [REPLACE, REPLACE]
    assert hot.stats()[4] > 0


def test_rate_cap_never_holds_back_a_cancel() -> None:
    cfg = HotPathConfig(min_requote_ns=0, max_orders_per_sec=2)
    hot = _book(cfg)
    assert hot.stats()[1] == 2
    assert hot.on_depth(1, ASK, 112, 10) == [] and hot.on_depth(1, ASK, 104, 0) == []
    cancels = hot.on_clear(2)
    assert [i[0] for i in cancels] == [CANCEL, CANCEL]
    assert hot.on_timer(2 * 10**9) == []


def test_crossed_or_empty_book_pulls_quotes() -> None:
    hot = _book()
    out = hot.on_depth(5, BID, 105, 3)  # bid above the ask
    assert {i[:2] for i in out} == {(CANCEL, BID), (CANCEL, ASK)}


def test_level_cap_keeps_the_best_levels() -> None:
    hot = PyHotPath(HotPathConfig(max_levels=3))
    for price in (100, 99, 98, 97):
        hot.on_depth(0, BID, price, 1)
    assert hot._bid_keys == [98, 99, 100]
    hot.on_depth(0, BID, 100, 0)
    assert hot.best_bid() == (99, 1)


def test_time_never_runs_backwards_and_closed_orders_are_requoted() -> None:
    hot = _book()
    cid = hot.live(BID)[0]
    assert hot.on_depth(-5, BID, 100, 11) == []  # stale clock: ignored, not an error
    out = hot.on_closed(50, cid)  # venue rejected our bid
    assert [(i[0], i[1]) for i in out] == [(PLACE, BID)]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda h: h.on_depth(0, 2, 100, 1), "side"),
        (lambda h: h.on_depth(0, BID, 0, 1), "price"),
        (lambda h: h.on_depth(0, BID, 100, -1), "qty"),
        (lambda h: h.on_trade(0, BID, 100, 0), "qty"),
        (lambda h: h.on_fill(0, ASK, 1, 100, 0), "qty"),
        (lambda h: h.process([Event(8, 0, 0, 1, 1, 1, 0)]), "kind"),
    ],
)
def test_bad_input_is_a_value_error(call: Callable[[PyHotPath], object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        call(PyHotPath())


def test_config_is_validated() -> None:
    for bad in (
        {"max_orders_per_sec": 0},
        {"ofi_alpha": 0},
        {"micro_coefs": ()},
        {"min_price_change": 0},
        {"first_cid": 0},
    ):
        with pytest.raises(ValueError):
            PyHotPath(HotPathConfig(**bad))


def test_glft_config_converts_to_ticks_and_lots() -> None:
    from vietquant.optimal import glft_asymptotic

    base = HotPathConfig(order_lots=7)
    cfg = glft_config(tick_size=0.01, lot_size=2.0, a=1.0, k=1.0, gamma=0.1, sigma=0.05, base=base)
    q = glft_asymptotic(a=1.0, k=1.0, gamma=0.1, sigma=0.05)
    assert cfg.order_lots == 7
    assert cfg.half_spread == round(q.half_spread / 0.01 * SCALE)
    assert cfg.skew == round(q.skew * 2.0 / 0.01 * SCALE)
    with pytest.raises(ValueError):
        glft_config(tick_size=0, lot_size=1, a=1, k=1, gamma=0.1, sigma=0.1)


def test_diagnostics_time_batches_and_count_intents() -> None:
    diag.reset()
    diag.enable()
    try:
        _, events = synthetic_events(seed=3, duration_s=3)
        out = PyHotPath(CONFIGS["default"]).process(events)
        snap = diag.snapshot()
    finally:
        diag.disable()
        diag.reset()
    batch = [
        t for t in snap["timings"] if (t["component"], t["operation"]) == (hp.__name__, "batch")
    ]
    counts = {c["metric"]: c["value"] for c in snap["counters"] if c["component"] == hp.__name__}
    assert batch[0]["calls"] == 1 and batch[0]["layer"] == "engines"
    assert counts == {"events": len(events), "intents": len(out)}


# ---- parity ----------------------------------------------------------------------------


def drive(hot, events, seed: int):
    """One deterministic session: the tape, fills against our quotes, timers, rejects.

    Every random draw is independent of the book state, so two backends in the same state see the
    same calls; any divergence in state shows up in the logged intents.
    """
    rng = random.Random(seed)
    log = []
    for ev in events:
        kind, now, side, price, qty = ev.kind, ev.local_ts, ev.side, ev.price, ev.qty
        if kind == DEPTH or kind == SNAPSHOT:
            log.append(hot.on_depth(now, side, price, qty))
        elif kind == CLEAR:
            log.append(hot.on_clear(now, side))
        else:
            log.append(hot.on_trade(now, side, price, qty))
            mine = hot.live(BID if side == -1 else ASK)
            if mine is not None and (price <= mine[1] if side == -1 else price >= mine[1]):
                got = min(qty, mine[2])
                log.append(hot.on_fill(now, BID if side == -1 else ASK, mine[0], mine[1], got))
        draw = rng.random()
        if draw < 0.08:
            log.append(hot.on_timer(now + rng.randrange(1, 40 * MS)))
        elif draw < 0.10:
            mine = hot.live(BID if rng.random() < 0.5 else ASK)
            if mine is not None:
                log.append(hot.on_closed(now, mine[0]))
    return log


def state(hot):
    return (
        hot.inventory,
        hot.best_bid(),
        hot.best_ask(),
        hot.live(BID),
        hot.live(ASK),
        hot.signals(),
        hot.stats(),
    )


def tape(seed: int, seconds: float = 20.0):
    _, events = synthetic_events(seed=seed, duration_s=seconds, snapshot_interval_ms=5)
    events = list(events)
    # exercise CLEAR, a snapshot flag, a crossed book and a missing local clock
    mid = len(events) // 2
    events.insert(mid, Event(CLEAR, 1, events[mid].local_ts, 0, 0, 0, 0))
    events.insert(mid + 5, Event(DEPTH, -1, -1, 1, 10001, 5, 0))
    return events


@native
@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_native_matches_the_reference_event_by_event(name: str, seed: int) -> None:
    events = tape(seed)
    ref = PyHotPath(CONFIGS[name])
    nat = hp.NativeHotPath(CONFIGS[name])
    assert drive(ref, events, seed) == drive(nat, events, seed)
    assert state(ref) == state(nat)
    # not vacuous: the session placed, replaced and filled, and was throttled
    assert ref.stats()[1] > 5 and ref.stats()[3] > 5 and ref.inventory != 0
    if name == "throttled":
        assert ref.stats()[4] > 0


@native
@pytest.mark.parametrize("name", list(CONFIGS))
def test_native_batch_paths_match_the_reference(name: str) -> None:
    events = tape(5)
    expected = PyHotPath(CONFIGS[name]).process(events)
    assert len(expected) > 20
    nat = hp.NativeHotPath(CONFIGS[name])
    assert nat.process(events) == expected
    packed = hp.NativeHotPath(CONFIGS[name])
    assert packed.process_packed(pack_events(events)) == expected
    assert state(packed) == state(_py_after(CONFIGS[name], events))


def _py_after(cfg, events):
    hot = PyHotPath(cfg)
    hot.process(events)
    return hot


@native
def test_native_rejects_what_the_reference_rejects() -> None:
    bad = [
        lambda h: h.on_depth(0, 2, 100, 1),
        lambda h: h.on_depth(0, BID, 0, 1),
        lambda h: h.on_depth(0, BID, 100, -1),
        lambda h: h.on_trade(0, BID, 100, 0),
        lambda h: h.on_fill(0, ASK, 1, 100, 0),
        lambda h: h.process([Event(8, 0, 0, 1, 1, 1, 0)]),
        lambda h: h.process_packed(b"123"),
    ]
    for call in bad:
        with pytest.raises(ValueError):
            call(hp.NativeHotPath())
    with pytest.raises(ValueError):
        hp.NativeHotPath(HotPathConfig(max_orders_per_sec=0))


@native
def test_native_process_is_timed_by_diagnostics() -> None:
    diag.reset()
    diag.enable()
    try:
        hp.NativeHotPath().process(tape(1, 2.0))
        snap = diag.snapshot()
    finally:
        diag.disable()
        diag.reset()
    assert any(
        (t["component"], t["operation"], t["calls"]) == (hp.__name__, "batch", 1)
        for t in snap["timings"]
    )


# ---- loader ----------------------------------------------------------------------------


def test_loader_falls_back_to_python_when_native_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_native.ENV_VAR, "0")
    assert not hp.native_available()
    assert make_hotpath().backend == "python"
    with pytest.raises(ImportError, match="native hot path"):
        make_hotpath(backend="native")
    with pytest.raises(ValueError, match="backend"):
        make_hotpath(backend="gpu")


@native
def test_loader_prefers_native_when_built() -> None:
    assert make_hotpath().backend == "native"
    assert make_hotpath(backend="python").backend == "python"
