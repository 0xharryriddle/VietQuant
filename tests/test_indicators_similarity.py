from __future__ import annotations

import itertools
import math
import random

import pytest

from vietquant.features import similarity as sim


def brute_dtw(a, b, band=None):
    """Enumerate every monotone warping path (independent of the DP) and take the cheapest."""
    n, m = len(a), len(b)
    best = math.inf

    def walk(i, j, cost):
        nonlocal best
        if band is not None and abs(i - j) > band:
            return
        cost += (a[i] - b[j]) ** 2
        if cost >= best:
            return
        if i == n - 1 and j == m - 1:
            best = cost
            return
        for di, dj in ((1, 0), (0, 1), (1, 1)):
            if i + di < n and j + dj < m:
                walk(i + di, j + dj, cost)

    walk(0, 0, 0.0)
    return math.sqrt(best) if best < math.inf else math.inf


def test_dtw_equals_exhaustive_path_enumeration():
    rng = random.Random(1)
    for _ in range(60):
        n, m = rng.randint(1, 6), rng.randint(1, 6)
        a = [rng.uniform(-2, 2) for _ in range(n)]
        b = [rng.uniform(-2, 2) for _ in range(m)]
        for band in (None, 0, 1, 2, 5):
            assert sim.dtw_distance(a, b, band) == pytest.approx(brute_dtw(a, b, band))


def test_dtw_properties():
    a = [0.0, 1.0, 2.0, 1.0, 0.0]
    shifted = [0.0, 0.0, 1.0, 2.0, 1.0]
    assert sim.dtw_distance(a, a) == 0.0
    # warping absorbs a one-bar shift that lock-step Euclid punishes
    assert sim.dtw_distance(a, shifted, 1) < sim.dtw_distance(a, shifted, 0)
    assert sim.dtw_distance(a, shifted, 0) == pytest.approx(
        math.sqrt(sum((x - y) ** 2 for x, y in zip(a, shifted, strict=True)))
    )
    assert sim.dtw_distance(a, [1.0] * 8, 1) == math.inf  # band too narrow for the lengths
    assert sim.dtw_distance(a, shifted, None) == sim.dtw_distance(a, shifted, 10)
    with pytest.raises(ValueError):
        sim.dtw_distance([], [1.0])
    with pytest.raises(ValueError):
        sim.dtw_distance(a, a, -1)


def test_metric_invariances():
    a = [1.0, 3.0, 2.0, 5.0, 4.0]
    b = [3 * x + 7 for x in a]
    assert sim.distance(a, b, "euclidean") == pytest.approx(0.0, abs=1e-12)
    assert sim.distance(a, b, "pearson") == pytest.approx(0.0, abs=1e-12)
    assert sim.distance(a, b, "dtw", 1) == pytest.approx(0.0, abs=1e-12)
    assert sim.distance(a, [2 * x for x in a], "cosine") == pytest.approx(0.0, abs=1e-12)
    assert sim.distance(a, [-x for x in a], "pearson") == pytest.approx(2.0)
    assert sim.distance(a, [5.0] * 5, "pearson") == 1.0
    assert sim.distance([1.0, 0.0], [0.0, 1.0], "cosine") == pytest.approx(1.0)
    za = sim.znorm(a)
    assert sum(za) == pytest.approx(0.0, abs=1e-12)
    assert sum(z * z for z in za) / len(za) == pytest.approx(1.0)
    assert sim.znorm([4.0, 4.0]) == [0.0, 0.0]
    with pytest.raises(ValueError):
        sim.distance(a, a[:3], "euclidean")
    with pytest.raises(ValueError):
        sim.distance(a, a, "manhattan")
    # dtw band 0 equals lock-step euclidean of z-normalised windows
    c = [1.0, 2.0, 4.0, 3.0, 9.0]
    assert sim.distance(a, c, "dtw", 0) == pytest.approx(sim.distance(a, c, "euclidean"))


def planted_series(seed=2, n=300, start=140):
    rng = random.Random(seed)
    series = [rng.gauss(0, 1) for _ in range(n)]
    query = [math.sin(i / 2.0) * 3 for i in range(20)]
    for i, v in enumerate(query):
        series[start + i] = 5 * v + 100.0 + rng.gauss(0, 0.01)  # same shape, other level and scale
    return series, query


@pytest.mark.parametrize("metric", ["euclidean", "pearson", "dtw"])
def test_find_similar_recovers_a_planted_pattern(metric):
    series, query = planted_series()
    matches = sim.find_similar(series, query, k=3, metric=metric, band=2)
    assert matches[0].start == 140 and matches[0].end == 159
    assert matches[0].distance < matches[1].distance
    assert all(a.distance <= b.distance for a, b in itertools.pairwise(matches))
    starts = [m.start for m in matches]
    assert all(abs(a - b) >= 20 for a, b in itertools.combinations(starts, 2))


def test_find_similar_is_causal_through_as_of():
    series, query = planted_series()
    early = sim.find_similar(series, query, k=4, as_of=100)
    assert all(m.end <= 100 for m in early)
    # data after as_of cannot matter, even when the planted match sits there
    assert early == sim.find_similar(series[:101], query, k=4)
    assert sim.find_similar(series, query, k=1, as_of=200)[0].start == 140


def test_find_similar_with_the_series_own_tail_excludes_the_present():
    rng = random.Random(4)
    series = [rng.gauss(0, 1) for _ in range(150)]
    matches = sim.find_similar(series, window=15, k=5)
    assert all(m.end <= len(series) - 1 - 15 for m in matches)
    hist = sim.find_similar(series, window=15, k=5, as_of=100)
    assert all(m.end <= 100 - 15 for m in hist)
    assert hist == sim.find_similar(series[:101], window=15, k=5)
    overlapping = sim.find_similar(series, window=15, k=5, non_overlapping=False)
    assert len(overlapping) == 5


def test_find_similar_validation():
    series = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    with pytest.raises(ValueError):
        sim.find_similar(series)
    with pytest.raises(ValueError):
        sim.find_similar(series, window=20)
    with pytest.raises(ValueError):
        sim.find_similar(series, window=3, k=0)
    with pytest.raises(ValueError):
        sim.find_similar(series, window=3, as_of=9)
    with pytest.raises(ValueError):
        sim.find_similar([1.0, float("nan")], window=2)
    assert sim.find_similar(series, window=5) == []  # no earlier window fits


def test_analog_forecast_is_a_leak_free_feature():
    rng = random.Random(6)
    prices = [100.0]
    for _ in range(139):
        prices.append(prices[-1] * math.exp(rng.gauss(0, 0.02)))
    window, horizon, k = 10, 3, 2
    full = sim.analog_forecast(prices, window, horizon, k)
    cut = 90
    assert full[:cut] == sim.analog_forecast(prices[:cut], window, horizon, k)
    # outcome of every analog is known by t: recompute at one bar by brute force
    t = 100
    query = prices[t - window + 1 : t + 1]
    candidates = []
    for s in range(0, t - window - window + 2):
        end = s + window - 1
        if end + horizon <= t and end <= t - window:
            candidates.append((sim.distance(query, prices[s : s + window]), s, end))
    candidates.sort()
    picked = []
    for _, s, _e in candidates:
        if all(abs(s - ps) >= window for ps in picked):
            picked.append(s)
            if len(picked) == k:
                break
    expected = (
        sum(prices[s + window - 1 + horizon] / prices[s + window - 1] - 1 for s in picked) / k
    )
    assert full[t] == pytest.approx(expected)
    assert full[10] is None
    with pytest.raises(ValueError):
        sim.analog_forecast([1.0, -1.0, 2.0])
