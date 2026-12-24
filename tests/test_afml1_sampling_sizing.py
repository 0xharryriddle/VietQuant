"""AFML-1: concurrency, uniqueness, sequential bootstrap, weights and bet sizing oracles."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.features.labels import triple_barrier
from vietquant.ml.cv import SampleWindows, purged_kfold
from vietquant.ml.sampling import (
    average_uniqueness,
    concurrency,
    sample_weights,
    sequential_bootstrap,
    sequential_bootstrap_probabilities,
    time_decay_factors,
    windows_on_bars,
)
from vietquant.ml.sizing import (
    apply_budget,
    avg_active_signals,
    bet_size_power,
    bet_size_probability,
    bet_size_sigmoid,
    bet_sizes_probability,
    calibrate_sigmoid_width,
    class_bet_size,
    discretize_signal,
    inverse_price_power,
    inverse_price_sigmoid,
    limit_price,
    size_to_quantity,
    target_position,
)

T0 = datetime(2026, 1, 5, tzinfo=UTC)


def windows(spans: list[tuple[int, int]], n_bars: int) -> SampleWindows:
    stamps = tuple(T0 + timedelta(days=i) for i in range(n_bars))
    return SampleWindows(stamps, tuple(s for s, _ in spans), tuple(e for _, e in spans))


AFML = windows([(0, 1), (2, 3), (3, 5)], 6)  # AFML ch. 4 example: only bar 3 is shared


# --------------------------------------------------------------------------------- sampling
def test_concurrency_and_average_uniqueness_on_the_afml_example():
    assert concurrency(AFML) == [1, 1, 1, 2, 1, 1]
    assert average_uniqueness(AFML) == pytest.approx([1.0, 0.75, 5 / 6])


def test_average_uniqueness_is_one_without_overlap_and_matches_brute_force():
    assert average_uniqueness(windows([(0, 1), (2, 3), (4, 5)], 6)) == [1.0, 1.0, 1.0]
    rng = random.Random(1)
    spans = []
    for _ in range(40):
        a = rng.randrange(0, 50)
        spans.append((a, min(59, a + rng.randrange(0, 8))))
    w = windows(spans, 60)
    c = [sum(1 for s, e in spans if s <= t <= e) for t in range(60)]
    brute = [sum(1 / c[t] for t in range(s, e + 1)) / (e - s + 1) for s, e in spans]
    assert average_uniqueness(w) == pytest.approx(brute)


def test_sequential_bootstrap_probabilities_match_the_afml_numbers():
    assert sequential_bootstrap_probabilities(AFML, []) == pytest.approx([1 / 3] * 3)
    # after drawing label 1 (bars 2-3): u = [1, 1/2, 5/6]; p = u / sum(u) = [3, 1.5, 2.5] / 7
    assert sequential_bootstrap_probabilities(AFML, [1]) == pytest.approx([3 / 7, 3 / 14, 5 / 14])


def reference_bootstrap(w: SampleWindows, n: int, seed: int) -> list[int]:
    rng, drawn, out = random.Random(seed), [], []
    for _ in range(n):
        p = sequential_bootstrap_probabilities(w, drawn)
        r, acc, pick = rng.random(), 0.0, len(p) - 1
        for j, pj in enumerate(p):
            acc += pj
            if acc > r:
                pick = j
                break
        drawn.append(pick)
        out.append(pick)
    return out


def test_sequential_bootstrap_equals_the_brute_force_definition_and_is_seeded():
    rng = random.Random(4)
    spans = [(a := rng.randrange(0, 70), min(79, a + rng.randrange(0, 10))) for _ in range(30)]
    w = windows(spans, 80)
    got = sequential_bootstrap(w, 30, seed=11)
    assert got == reference_bootstrap(w, 30, 11)
    assert got == sequential_bootstrap(w, 30, seed=11) and got != sequential_bootstrap(
        w, 30, seed=12
    )
    with pytest.raises(ValueError):
        sequential_bootstrap(w, 0, seed=1)


def test_sequential_bootstrap_beats_the_ordinary_bootstrap_on_uniqueness():
    rng = random.Random(8)
    spans = [(a := rng.randrange(0, 180), min(199, a + rng.randrange(5, 25))) for _ in range(120)]
    w = windows(spans, 200)

    def mean_uniqueness(draw: list[int]) -> float:
        picked = windows([spans[i] for i in draw], 200)
        return sum(average_uniqueness(picked)) / len(draw)

    seq = [mean_uniqueness(sequential_bootstrap(w, 120, seed=s)) for s in range(8)]
    std = [
        mean_uniqueness([random.Random(100 + s * 7 + k).randrange(120) for k in range(120)])
        for s in range(8)
    ]
    assert sum(seq) / 8 > sum(std) / 8


def test_return_attribution_and_uniqueness_weights_closed_form():
    w = windows([(0, 1), (1, 2)], 3)
    r = [0.01, 0.02, 0.03]
    # c = [1, 2, 1]; |.01 + .02/2| = .02 and |.02/2 + .03| = .04; scaled to sum N = 2
    assert sample_weights(w, r) == pytest.approx([2 / 3, 4 / 3])
    assert sample_weights(w, scheme="uniqueness") == pytest.approx([1.0, 1.0])  # symmetric overlap
    assert sample_weights(windows([(0, 0), (1, 1), (2, 2)], 3), scheme="uniqueness") == [
        1.0,
        1.0,
        1.0,
    ]
    with pytest.raises(ValueError):
        sample_weights(w)
    with pytest.raises(ValueError):
        sample_weights(w, [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        sample_weights(w, [0.1, 0.2])


def test_time_decay_factors_closed_form():
    w = windows([(0, 0), (1, 1), (2, 2), (3, 3)], 4)  # uniqueness 1 each: cumulative 1, 2, 3, 4
    assert time_decay_factors(w, 1.0) == [1.0, 1.0, 1.0, 1.0]
    assert time_decay_factors(w, 0.0) == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert time_decay_factors(w, 0.5) == pytest.approx([0.625, 0.75, 0.875, 1.0])
    assert time_decay_factors(w, -0.5) == pytest.approx([0.0, 0.0, 0.5, 1.0])
    out = sample_weights(w, scheme="uniqueness", decay=0.0)
    assert out == pytest.approx([0.25, 0.5, 0.75, 1.0])
    with pytest.raises(ValueError):
        time_decay_factors(w, 1.5)


def test_windows_on_bars_and_labels_feed_the_sampling_functions():
    rng = random.Random(3)
    close = [100.0]
    for _ in range(149):
        close.append(close[-1] * math.exp(rng.gauss(0, 0.01)))
    ts = [T0 + timedelta(days=i) for i in range(150)]
    labels = triple_barrier(close, ts, target=0.012, vertical_bars=6)
    w = windows_on_bars(ts, list(labels["ts"]), list(labels["t1"]))
    assert len(w.start) == len(labels) and all(
        e - s <= 6 for s, e in zip(w.start, w.end, strict=True)
    )
    u = average_uniqueness(w)
    assert all(0 < x <= 1 for x in u) and min(u) < 1
    rets = [0.0] + [math.log(close[i] / close[i - 1]) for i in range(1, 150)]
    assert sum(sample_weights(w, rets)) == pytest.approx(len(labels))
    with pytest.raises(ValueError):
        windows_on_bars(ts, [ts[3]], [ts[2]])
    with pytest.raises(ValueError):
        windows_on_bars(ts, [T0 + timedelta(hours=5)], [ts[2]])
    # the same table purges cross-validation through its label_end column
    assert sum(s.purged for s in purged_kfold(labels, 5, label_end="label_end")) > 0


# ----------------------------------------------------------------------------------- sizing
def test_probability_bet_size_closed_form_and_limits():
    assert bet_size_probability(0.5) == 0.0
    p = 0.8
    z = (p - 0.5) / math.sqrt(p * (1 - p))
    assert bet_size_probability(p) == pytest.approx(math.erf(z / math.sqrt(2)))  # 2*Phi(z) - 1
    assert bet_size_probability(p, side=-1) == pytest.approx(-math.erf(z / math.sqrt(2)))
    p3 = 0.6  # three classes: chance level is 1/3
    z3 = (p3 - 1 / 3) / math.sqrt(p3 * (1 - p3))
    assert bet_size_probability(p3, n_classes=3) == pytest.approx(math.erf(z3 / math.sqrt(2)))
    assert bet_size_probability(1 / 3, n_classes=3) == pytest.approx(0.0, abs=1e-12)
    assert bet_size_probability(1.0) == 1.0 and bet_size_probability(1.0, -1) == -1.0
    grid = [0.5 + i * 0.005 for i in range(1, 100)]
    sizes = bet_sizes_probability(grid)
    assert all(0 < a < b <= 1 for a, b in zip(sizes, sizes[1:], strict=False)) or sizes == sorted(
        sizes
    )
    assert all(0 <= s <= 1 for s in sizes)
    assert bet_size_probability(0.9999) > 0.999
    assert bet_size_probability(0.4) < 0  # worse than chance
    with pytest.raises(ValueError):
        bet_size_probability(1.2)
    with pytest.raises(ValueError):
        bet_size_probability(0.6, n_classes=1)
    label, size = class_bet_size({"up": 0.7, "flat": 0.2, "down": 0.1})
    assert label == "up" and size == pytest.approx(bet_size_probability(0.7, 1.0, 3))
    with pytest.raises(ValueError):
        class_bet_size([0.5, 0.2])


def test_average_active_signals_hand_example():
    out = avg_active_signals([0, 1, 2], [3, 4, None], [1.0, -1.0, 0.5])
    # t=0: {A} 1; t=1: {A, B} 0; t=2: {A, B, C} 1/6; t=3: A ends -> {B, C} -0.25; t=4: {C} 0.5
    assert list(out["ts"]) == [0, 1, 2, 3, 4]
    assert list(out["signal"]) == pytest.approx([1.0, 0.0, 1 / 6, -0.25, 0.5])
    dt = [T0 + timedelta(days=i) for i in range(4)]
    out2 = avg_active_signals([dt[0]], [dt[2]], [1.0])
    assert list(out2["signal"]) == [1.0, 0.0]


def test_discretize_and_dynamic_sizing_roundtrips():
    assert discretize_signal(0.37, 0.1) == pytest.approx(0.4)
    assert discretize_signal([-0.96, 0.02, 1.0], 0.25) == [-1.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        discretize_signal(0.5, 0.0)
    w, f, p = 4.0, 105.0, 103.0
    m = bet_size_sigmoid(f - p, w)
    assert m == pytest.approx(2 / math.sqrt(8)) and 0 < m < 1
    assert inverse_price_sigmoid(f, w, m) == pytest.approx(p)  # price where the size equals m
    assert bet_size_sigmoid(f - p, calibrate_sigmoid_width(f - p, 0.6)) == pytest.approx(0.6)
    assert bet_size_sigmoid(-1.0, 1.0) == -bet_size_sigmoid(1.0, 1.0)
    assert bet_size_power(0.5, 2.0) == 0.25 and bet_size_power(-0.5, 2.0) == -0.25
    assert inverse_price_power(10.0, 2.0, bet_size_power(0.5, 2.0)) == pytest.approx(10.0 - 0.5)
    with pytest.raises(ValueError):
        bet_size_power(1.5, 2.0)


def test_target_position_and_limit_price():
    assert target_position(0.37, 10) == 3 and target_position(-0.37, 10) == -3
    # 0.29 * 100 is 29 units by hand; the float product is 28.999999999999996.
    assert target_position(0.29, 100) == 29 and target_position(-0.29, 100) == -29
    one = limit_price(1, 0, 105.0, 4.0, 10)  # one unit: priced where size == 0.1
    assert one == pytest.approx(inverse_price_sigmoid(105.0, 4.0, 0.1))
    avg = limit_price(3, 0, 105.0, 4.0, 10)
    assert avg == pytest.approx(
        sum(inverse_price_sigmoid(105.0, 4.0, k / 10) for k in (1, 2, 3)) / 3
    )
    sell = limit_price(0, 2, 105.0, 4.0, 10)  # selling from 2 to 0: units 1 and 0
    assert sell == pytest.approx(
        (inverse_price_sigmoid(105.0, 4.0, 0.1) + inverse_price_sigmoid(105.0, 4.0, 0.0)) / 2
    )
    assert limit_price(10, 9, 105.0, 4.0, 10) == pytest.approx(
        inverse_price_sigmoid(105.0, 4.0, 0.9)
    )
    with pytest.raises(ValueError):
        limit_price(2, 2, 105.0, 4.0, 10)


def test_budget_limits_closed_form():
    out = apply_budget([0.8, 0.6, -0.4], per_position=0.7)
    assert out == [0.7, 0.6, -0.4]
    gross = apply_budget({"A": 0.7, "B": 0.6, "C": -0.4}, per_position=0.7, max_gross=1.0)
    assert sum(abs(v) for v in gross.values()) == pytest.approx(1.0)
    assert gross["A"] / gross["B"] == pytest.approx(0.7 / 0.6)
    net = apply_budget([0.5, 0.4, -0.1], max_net=0.3)  # net 0.8 -> longs scaled so net = 0.3
    assert (
        sum(net) == pytest.approx(0.3)
        and net[2] == -0.1
        and net[0] / net[1] == pytest.approx(0.5 / 0.4)
    )
    short = apply_budget([-0.5, -0.4, 0.1], max_net=0.3)
    assert sum(short) == pytest.approx(-0.3) and short[2] == 0.1
    both = apply_budget([0.9, 0.9, -0.2], per_position=0.5, max_gross=0.8, max_net=0.2)
    assert sum(abs(v) for v in both) <= 0.8 + 1e-12 and abs(sum(both)) <= 0.2 + 1e-12
    with pytest.raises(ValueError):
        apply_budget([0.1], per_position=0.0)


def test_size_to_quantity_truncates_to_lots():
    assert size_to_quantity(0.1, 1_000_000_000, 25_000, 100) == 4_000
    assert size_to_quantity(-0.1, 1_000_000_000, 26_000, 100) == -3_800
    assert size_to_quantity(0.001, 1_000_000, 25_000, 100) == 0
    # Exact boundaries: 0.29 * 100,000,000 / 10,000 = 2,900 and 0.29 * 1e8 / 29,000 = 1,000
    # shares by hand; float arithmetic gives 2,899.999... and 999.999... and drops a lot.
    assert size_to_quantity(0.29, 100_000_000, 10_000, 100) == 2_900
    assert size_to_quantity(-0.29, 1e8, 29_000.0, 100) == -1_000
    with pytest.raises(ValueError):
        size_to_quantity(0.1, 1e6, 0.0)


def test_computed_sizes_on_a_whole_boundary_keep_their_unit_or_lot():
    # The expected values are exact rational arithmetic (fractions.Fraction) on the size as
    # meant: 1/k of m*k units is m units, j/100 of m units is floor(j*m/100).
    from fractions import Fraction

    for k in range(2, 51):
        for m in range(1, 101):
            assert target_position(1 / k, m * k) == m and target_position(-1 / k, m * k) == -m
    for j in range(101):
        for m in range(1, 301):
            units = int(Fraction(j, 100) * m)
            assert target_position(j / 100, m) == units
            assert target_position(-j / 100, m) == -units
    for k in range(2, 51):
        for equity in (100_000_000, 300_000_000, 1_000_000_000):
            for price in (5_000, 12_500, 25_000, 100_000):
                for lot in (1, 100):
                    shares = int(Fraction(equity, k * price) // lot) * lot
                    assert size_to_quantity(1 / k, equity, price, lot) == shares
                    assert size_to_quantity(-1 / k, equity, price, lot) == -shares
    for j in range(101):
        for price in (10_000, 12_500, 29_000):
            shares = int(Fraction(j, 100) * 100_000_000 / price // 100) * 100
            assert size_to_quantity(j / 100, 100_000_000, price, 100) == shares
            assert size_to_quantity(-j / 100, 100_000_000, price, 100) == -shares
    # a size really below the boundary (relative 1e-6) is not rounded up
    assert target_position(0.29 * (1 - 1e-6), 100) == 28
    assert target_position(-(1 / 3) * (1 - 1e-6), 300) == -99
    assert size_to_quantity(0.29 * (1 - 1e-6), 100_000_000, 10_000, 100) == 2_800
    assert size_to_quantity((1 / 3) * (1 - 1e-6), 300_000_000, 10_000, 1) == 9_999
