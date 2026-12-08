"""Order-book signals on hft tapes: hand-computed values, no look-ahead, planted and null tapes."""

from __future__ import annotations

import math
import random

import pytest

from vietquant import diagnostics as diag
from vietquant.hft import events as ev
from vietquant.hft.alpha import (
    SIGNALS,
    SignalConfig,
    SignalPanel,
    TopBook,
    audit_causality,
    compute_signals,
    decay_curve,
    evaluate,
    forward_returns_bps,
    planted_events,
    spearman,
)

MS = 1_000_000


def _book(ts_ms: int, side: int, price: int, qty: int) -> ev.Event:
    return ev.depth_event(ts_ms * MS, ts_ms * MS, side, price, qty)


def _trade(ts_ms: int, side: int, price: int, qty: int) -> ev.Event:
    return ev.trade_event(ts_ms * MS, ts_ms * MS, side, price, qty)


def _same(a: float, b: float) -> bool:
    return a == b or (a != a and b != b)


# ------------------------------------------------------------------------- hand-computed
SCRIPT = [
    _book(0, 1, 100, 10),
    _book(0, -1, 102, 8),
    _book(0, -1, 104, 6),
    _book(50, 1, 100, 15),  # bid queue 10 -> 15: +5
    _book(120, -1, 102, 3),  # ask queue 8 -> 3: +5
    _trade(130, 1, 102, 5),
    _book(150, 1, 101, 4),  # new best bid at 101: +4 (the bid improved)
    _book(250, -1, 102, 0),  # best ask 102 (3) leaves, 104 (6) is next: +3
    _trade(280, -1, 101, 2),
    _trade(300, 1, 104, 1),
]


def test_best_level_flow_and_imbalances_match_hand_computation() -> None:
    cfg = SignalConfig(
        signals=("ofi", "queue_imbalance", "trade_imbalance"), sample_ms=100, window_ms=200
    )
    p = compute_signals(SCRIPT, cfg)
    assert p.times_ns == [k * 100 * MS for k in range(4)]
    assert all(
        _same(a, b) for a, b in zip(p.values["ofi"], [math.nan, math.nan, 14.0, 12.0], strict=True)
    )
    # window 2 buckets: (0,100] holds +5, (100,200] holds +5 +4, (200,300] holds +3
    assert p.values["queue_imbalance"][2] == pytest.approx((4 - 3) / 7)
    assert p.values["queue_imbalance"][3] == pytest.approx((4 - 6) / 10)
    assert p.values["trade_imbalance"][2] == 1.0  # five lots bought, none sold
    assert p.values["trade_imbalance"][3] == pytest.approx((5 - 2 + 1) / (5 + 2 + 1))
    assert p.mid[2:] == [101.5, 102.5] and p.spread_ticks[2:] == [1.0, 3.0]


def test_multi_level_flow_averages_the_levels_and_depth_imbalance_sums_them() -> None:
    tape = [
        _book(0, 1, 100, 10),
        _book(0, 1, 99, 7),
        _book(0, -1, 102, 8),
        _book(0, -1, 103, 4),
        _book(50, 1, 99, 12),  # second bid level 7 -> 12: level-2 flow +5, level-1 flow 0
        _book(200, 1, 100, 10),
    ]
    cfg = SignalConfig(
        signals=("ofi", "ofi_ml", "depth_imbalance"),
        sample_ms=100,
        window_ms=100,
        levels=2,
    )
    p = compute_signals(tape, cfg)
    assert p.values["ofi"][1] == 0.0
    assert p.values["ofi_ml"][1] == pytest.approx(2.5)
    assert p.values["depth_imbalance"][1] == pytest.approx((10 + 12 - 8 - 4) / (10 + 12 + 8 + 4))


def test_a_better_level_shifts_every_deeper_level() -> None:
    tape = [
        _book(0, 1, 100, 10),
        _book(0, 1, 99, 7),
        _book(0, -1, 102, 8),
        _book(0, -1, 103, 4),
        _book(50, 1, 101, 3),  # bids become (101,3), (100,10): both levels moved up
        _book(100, -1, 103, 4),
    ]
    cfg = SignalConfig(signals=("ofi_ml",), sample_ms=100, window_ms=100, levels=2)
    p = compute_signals(tape, cfg)
    # level 1: price rises, +q_new = +3. level 2: 99 -> 100, +q_new = +10. mean = 6.5
    assert p.values["ofi_ml"][1] == pytest.approx(6.5)


def test_topbook_keeps_the_best_levels_sorted_and_purges_crossed_levels() -> None:
    book = TopBook()
    for price, qty in ((100, 1), (98, 2), (99, 3), (97, 4)):
        book.set_level(1, price, qty)
    for price, qty in ((102, 5), (101, 6)):
        book.set_level(-1, price, qty)
    bids, asks = book.top(3)
    assert bids == [(100, 1), (99, 3), (98, 2)] and asks == [(101, 6), (102, 5), (1 << 62, 0)]
    book.set_level(1, 101, 9)  # lifts the ask at 101: the stale ask goes
    assert book.top(1)[1] == [(102, 5)] and book.top(1)[0] == [(101, 9)]
    book.set_level(1, 101, 0)
    assert book.top(1)[0] == [(100, 1)]


def test_spearman_handles_ties_and_constants() -> None:
    assert spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    assert spearman([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0)
    assert spearman([1, 1, 1, 1], [1, 2, 3, 4]) is None
    assert spearman([1, 2], [1, 2]) is None


def test_forward_returns_need_a_whole_number_of_steps() -> None:
    p = SignalPanel(SignalConfig(signals=("ofi",), sample_ms=100))
    p.mid = [100.0, 101.0, math.nan, 103.0, 103.0]
    r = forward_returns_bps(p, 200)
    assert r[0] != r[0]  # the horizon ends on the NaN mid
    assert r[1] == pytest.approx((103 - 101) / 101 * 1e4)
    assert r[2] != r[2]  # starts on it
    assert r[3] != r[3] and r[4] != r[4]  # the tape ends first
    assert forward_returns_bps(p, 100)[0] == pytest.approx(100.0)
    with pytest.raises(ValueError, match="multiple"):
        forward_returns_bps(p, 150)


# ------------------------------------------------------------------------------ causality
def _future_scrambled(tape: list[ev.Event], cut_ns: int, seed: int) -> list[ev.Event]:
    """Keep every event up to ``cut_ns``; rewrite the rest: new sizes and prices, new order."""
    rng = random.Random(seed)
    head = [e for e in tape if e.local_ts <= cut_ns]
    tail = [
        e._replace(
            price=e.price + rng.randint(-3, 3),
            qty=rng.randint(0, 50),
            side=e.side if e.kind != ev.TRADE else rng.choice((-1, 1)),
        )
        for e in tape
        if e.local_ts > cut_ns
    ]
    rng.shuffle(tail)
    return head + tail


@pytest.mark.parametrize("cut_fraction", [0.55, 0.9])
def test_changing_future_events_never_changes_a_past_signal(cut_fraction: float) -> None:
    _, tape = planted_events(seed=3, duration_s=60, strength=0.4)
    cfg = SignalConfig(fit_s=20)
    base = compute_signals(tape, cfg)
    cut = int(tape[-1].local_ts * cut_fraction)
    other = compute_signals(_future_scrambled(tape, cut, seed=9), cfg)
    past = [j for j, t in enumerate(base.times_ns) if t <= cut]
    assert len(past) > 200
    assert other.times_ns[: len(past)] == base.times_ns[: len(past)]
    for name in SIGNALS:
        assert any(v == v for v in base.values[name][: len(past)]), name  # something to compare
        for j in past:
            assert _same(base.values[name][j], other.values[name][j]), (name, j)
    assert all(_same(base.mid[j], other.mid[j]) for j in past)
    # and the future really did change, so the comparison is not vacuous
    assert any(
        not _same(a, b) for a, b in zip(base.values["ofi"], other.values["ofi"], strict=True)
    )


def test_a_fitted_signal_stays_empty_until_its_fit_window_has_passed() -> None:
    _, tape = planted_events(seed=3, duration_s=60, strength=0.4)
    p = compute_signals(tape, SignalConfig(signals=("microprice", "hawkes"), fit_s=20))
    first = next(j for j, v in enumerate(p.values["microprice"]) if v == v)
    assert p.times_ns[first] - p.times_ns[0] == 20_000 * MS
    assert all(v != v for v in p.values["hawkes"][:first])
    assert p.fit["microprice"]["transitions"] > 100 and p.fit["hawkes"]["buys"] >= 20


def test_the_audit_passes_on_honest_signals_and_catches_a_peeking_one() -> None:
    _, tape = planted_events(seed=4, duration_s=40, strength=0.4)
    p = compute_signals(tape, SignalConfig(fit_s=10))
    assert audit_causality(tape, p) == []
    p.values["queue_imbalance"][10] += 0.5  # a value that no past event explains
    problems = audit_causality(tape, p, fraction=0.5)
    assert problems == ["queue_imbalance at sample 10 changes when later events are removed"]


def test_tape_order_and_local_only_events() -> None:
    _, tape = planted_events(seed=5, duration_s=30, strength=0.4)
    cfg = SignalConfig(signals=("queue_imbalance", "trade_imbalance"))
    ordered = compute_signals(tape, cfg)
    shuffled = compute_signals(random.Random(1).sample(tape, len(tape)), cfg)
    exch_only = tape[:5] + [ev.Event(ev.DEPTH, 10, -1, 1, 5, 5)] + tape[5:]
    again = compute_signals(exch_only, cfg)
    assert shuffled.values == ordered.values  # ties break the same way within one timestamp
    assert again.values == ordered.values and again.n_skipped == 1


def test_the_grid_is_in_time_not_in_events() -> None:
    cfg = SignalConfig(signals=("queue_imbalance",), sample_ms=250)
    burst = [_book(0, 1, 100, 5), _book(0, -1, 101, 5)]
    burst += [_book(600 + k, 1, 100, 5 + k) for k in range(500)]  # 500 events inside 0.5 s
    burst += [_book(2000, 1, 100, 9)]
    p = compute_signals(burst, cfg)
    assert p.times_ns == [k * 250 * MS for k in range(9)]


def test_a_tape_without_a_two_sided_book_is_refused() -> None:
    with pytest.raises(ValueError, match="both sides"):
        compute_signals([_book(0, 1, 100, 5), _book(10, 1, 99, 5)])


def test_signals_that_cannot_be_fitted_say_why_and_the_rest_still_run() -> None:
    tape = [e for e in planted_events(seed=2, duration_s=30)[1] if e.kind != ev.TRADE]
    p = compute_signals(tape, SignalConfig(signals=("queue_imbalance", "hawkes"), fit_s=10))
    assert "hawkes" in p.notes and "20 buys" in p.notes["hawkes"]
    assert all(v != v for v in p.values["hawkes"])
    assert any(v == v for v in p.values["queue_imbalance"])


def test_signal_config_validation() -> None:
    for bad in (
        {"signals": ("nope",)},
        {"signals": ("ofi", "ofi")},
        {"sample_ms": 0},
        {"window_ms": 150, "sample_ms": 100},
        {"levels": 0},
        {"fit_s": 0.0},
        {"hawkes_method": "x"},
    ):
        with pytest.raises(ValueError):
            SignalConfig(**bad)


# ------------------------------------------------------------------- planted and null tapes
def test_the_planted_predictor_is_recovered_out_of_sample() -> None:
    _, tape = planted_events(seed=11, duration_s=600, strength=0.4)
    panel = compute_signals(tape, SignalConfig(fit_s=120))
    res = evaluate(panel, [100, 1000, 5000], taker_fee_bps=2.0)
    assert res.verdict == "supported" and res.n_tests == 21
    by = {(r.signal, r.horizon_ms): r for r in res.results}
    # the book imbalance carries the hidden state, so it must predict at one second
    for name in ("queue_imbalance", "depth_imbalance", "microprice"):
        r = by[(name, 1000)]
        assert r.ic is not None and r.ic > 0.25
        assert r.p_value is not None and r.p_value < res.threshold
        assert len(r.fold_ics) == 6 and all(v > 0.1 for v in r.fold_ics)
    assert by[("queue_imbalance", 1000)] in res.passing
    # the flow signals carry less of it but the sign is right
    assert by[("ofi", 1000)].ic > 0.05 and by[("trade_imbalance", 1000)].ic > 0.03
    # predictable is not profitable: a taker pays a spread and a fee on a 1 bp tick
    assert all(r.mean_net_bps < 0 for r in res.results if r.mean_net_bps is not None)
    # the decay curve is the IC across the horizons, shortest first
    curve = decay_curve(res, "queue_imbalance")
    assert [h for h, _ in curve] == [100, 1000, 5000] and curve[1][1] > curve[0][1]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_tape_without_a_predictor_is_rejected(seed: int) -> None:
    _, tape = planted_events(seed=seed, duration_s=600, strength=0.0)
    panel = compute_signals(tape, SignalConfig(fit_s=120))
    res = evaluate(panel, [100, 1000, 5000])
    assert res.verdict == "not_supported" and not res.passing
    assert res.best is not None and res.best.p_value > res.threshold
    assert all(abs(r.ic) < 0.2 for r in res.results if r.ic is not None)


def test_hawkes_and_microprice_agree_with_the_book_they_were_fitted_on() -> None:
    _, tape = planted_events(seed=6, duration_s=300, strength=0.4)
    p = compute_signals(
        tape, SignalConfig(signals=("microprice", "queue_imbalance", "hawkes"), fit_s=100)
    )
    pairs = [
        (m, q)
        for m, q in zip(p.values["microprice"], p.values["queue_imbalance"], strict=True)
        if m == m
    ]
    assert len(pairs) > 1500 and (spearman([a for a, _ in pairs], [b for _, b in pairs]) or 0) > 0.9
    h = [v for v in p.values["hawkes"] if v == v]
    assert h and all(-1.0 <= v <= 1.0 for v in h)
    assert 0.0 <= p.fit["hawkes"]["spectral_radius"] < 1.0


# --------------------------------------------------------------------------------- folds
def _panel(n: int = 2000, seed: int = 1) -> SignalPanel:
    """Grid panel with a random-walk mid, a constant 2-tick spread and a perfect predictor."""
    rng = random.Random(seed)
    mid = [10_000.0]
    for _ in range(n - 1):
        mid.append(mid[-1] + rng.choice((-1.0, 1.0)))
    p = SignalPanel(SignalConfig(signals=("ofi", "queue_imbalance"), sample_ms=100))
    p.times_ns = [j * 100 * MS for j in range(n)]
    p.mid = mid
    p.spread_ticks = [2.0] * n
    fwd = forward_returns_bps(p, 100)
    p.values = {
        "ofi": [0.0 if v != v else v for v in fwd],  # knows the next step: a look-ahead oracle
        "queue_imbalance": [rng.random() for _ in range(n)],
    }
    return p


def test_costs_are_half_the_spread_plus_the_fee_for_each_leg() -> None:
    p = _panel()
    base = evaluate(p, [100], taker_fee_bps=0.0, trade_fraction=0.5).results[0]
    assert base.signal == "ofi" and base.ic > 0.9 and base.hit_gross == 1.0
    half_spread_bps = 0.5 * 2.0 / 10_000 * 1e4  # ~1 bp at a mid near 10,000 ticks
    assert base.cost_bps == pytest.approx(half_spread_bps, rel=0.01)
    assert base.mean_net_bps == pytest.approx(base.mean_gross_bps - base.cost_bps)
    paid = evaluate(p, [100], taker_fee_bps=3.0, trade_fraction=0.5).results[0]
    assert paid.cost_bps == pytest.approx(base.cost_bps + 3.0)
    round_trip = evaluate(p, [100], taker_fee_bps=3.0, legs=2, trade_fraction=0.5).results[0]
    assert round_trip.cost_bps == pytest.approx(2 * paid.cost_bps)
    assert round_trip.mean_net_bps < paid.mean_net_bps < base.mean_net_bps
    assert paid.hit_net <= base.hit_net


def test_the_embargo_removes_samples_between_folds() -> None:
    p = _panel(3000)
    narrow = evaluate(p, [500], folds=5, embargo_ms=0).results[1]
    wide = evaluate(p, [500], folds=5, embargo_ms=3000).results[1]
    assert wide.signal == "queue_imbalance" and wide.n < narrow.n
    # folds are blocks of ~600 samples; each drops its last 30 (the embargo) and, but the first,
    # its first 30; the label horizon is 5 samples, so the tail of ``narrow`` is 5
    assert narrow.n == pytest.approx(5 * 600 - 5 * 5, abs=12)
    assert wide.n == pytest.approx(5 * 600 - 5 * 30 - 4 * 30, abs=12)


def test_folds_shorter_than_ten_horizons_are_refused_not_read() -> None:
    p = _panel(1000)
    r = evaluate(p, [5000], folds=6).results[0]  # 50 samples per horizon, folds of ~166
    assert r.n == 0 and r.p_value is None
    assert evaluate(p, [5000], folds=6).verdict == "inconclusive"


def test_a_constant_signal_has_no_information_coefficient() -> None:
    p = _panel()
    p.values["ofi"] = [1.0] * len(p)
    r = evaluate(p, [100]).results[0]
    assert r.ic is None and r.p_value is None


def test_evaluate_validates_its_arguments() -> None:
    p = _panel(500)
    for kwargs in ({"folds": 1}, {"legs": 0}, {"trade_fraction": 0.0}, {"alpha": 1.0}):
        with pytest.raises(ValueError):
            evaluate(p, [100], **kwargs)
    with pytest.raises(ValueError):
        evaluate(p, [])
    with pytest.raises(ValueError, match="multiple"):
        evaluate(p, [150])


# -------------------------------------------------------------------------- diagnostics
def test_signal_computation_is_instrumented() -> None:
    was_on = diag.enabled()
    diag.reset()
    diag.enable()
    try:
        _, tape = planted_events(seed=1, duration_s=30, strength=0.4)
        panel = compute_signals(tape, SignalConfig(fit_s=10))
        evaluate(panel, [100, 1000], min_fold_samples=10)
        snap = diag.snapshot()
    finally:
        diag.reset()
        if not was_on:
            diag.disable()
    timings = {(t["component"], t["operation"]): t for t in snap["timings"]}
    assert timings[("vietquant.hft.alpha", "compute_signals")]["calls"] == 1
    assert timings[("vietquant.hft.alpha", "evaluate")]["calls"] == 1
    assert timings[("vietquant.hft.alpha", "fit")]["calls"] == 1
    assert timings[("vietquant.hft.alpha", "sample")]["calls"] == len(panel)
    counters = {(c["component"], c["metric"]): c["value"] for c in snap["counters"]}
    assert counters[("vietquant.hft.alpha", "samples")] == len(panel)
    assert counters[("vietquant.hft.alpha", "events")] == panel.n_events
    assert counters[("vietquant.hft.alpha", "evaluated_cells")] == 14
