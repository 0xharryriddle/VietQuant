from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant.features import rotation as rot


def bench_series(n=120, seed=1):
    rng = random.Random(seed)
    out = [100.0]
    for _ in range(n - 1):
        out.append(out[-1] * math.exp(rng.gauss(0.0003, 0.01)))
    return out


BENCH = bench_series()


def test_constant_relative_strength_sits_at_the_origin():
    asset = [2.0 * b for b in BENCH]
    for method in ("pct",):
        result = rot.rrg({"A": asset}, BENCH, window=10, momentum_window=4, method=method)["A"]
        assert result.ratio[-1] == pytest.approx(100.0)
        assert result.momentum[-1] == pytest.approx(100.0)
        assert result.quadrant[-1] == "leading"  # exactly 100 counts as >= 100


def test_pct_method_hand_values():
    n = 30
    growth = 1.01
    asset = [b * growth**i for i, b in enumerate(BENCH[:n])]
    result = rot.rrg({"A": asset}, BENCH[:n], window=5, momentum_window=3, smooth=2)["A"]
    rs = [100.0 * a / b for a, b in zip(asset, BENCH, strict=False)]
    sm = [None] + [(rs[i] + rs[i - 1]) / 2 for i in range(1, n)]
    i = 20
    base = sum(sm[i - 4 : i + 1]) / 5
    assert result.ratio[i] == pytest.approx(100.0 * sm[i] / base)
    base3 = sum(sm[i - 3 - 4 : i - 3 + 1]) / 5
    assert result.momentum[i] == pytest.approx(100.0 * (sm[i] / base) / (sm[i - 3] / base3))
    # warm-up: smooth 2 + window 5 -> first ratio at 5; momentum 3 bars later
    assert result.ratio[4] is None and result.ratio[5] is not None
    assert result.momentum[7] is None and result.momentum[8] is not None


def test_zscore_method_matches_statistics_module():
    asset = [b * (1 + 0.004 * i) for i, b in enumerate(BENCH)]
    window, mom = 12, 4
    result = rot.rrg({"A": asset}, BENCH, window=window, momentum_window=mom, method="zscore")["A"]
    rs = [100.0 * a / b for a, b in zip(asset, BENCH, strict=True)]

    def z_at(series, i):
        chunk = series[i - window + 1 : i + 1]
        return (series[i] - statistics.fmean(chunk)) / statistics.stdev(chunk)

    ratio = [None] * (window - 1) + [100.0 + z_at(rs, i) for i in range(window - 1, len(rs))]
    assert result.ratio[40] == pytest.approx(ratio[40])
    diffs = {i: ratio[i] - ratio[i - mom] for i in range(window - 1 + mom, len(rs))}
    i = 60
    chunk = [diffs[j] for j in range(i - window + 1, i + 1)]
    expected = 100.0 + (diffs[i] - statistics.fmean(chunk)) / statistics.stdev(chunk)
    assert result.momentum[i] == pytest.approx(expected)
    assert result.ratio[window - 2] is None


def test_quadrants():
    assert rot.quadrant(101, 101) == "leading"
    assert rot.quadrant(101, 99) == "weakening"
    assert rot.quadrant(99, 99) == "lagging"
    assert rot.quadrant(99, 101) == "improving"
    assert rot.quadrant(None, 101) is None


def test_trend_in_relative_strength_leads_and_decline_lags():
    # accelerating relative strength (constant growth would sit exactly on momentum 100)
    up = [b * math.exp(0.0003 * i * i) for i, b in enumerate(BENCH)]
    down = [b * math.exp(-0.0003 * i * i) for i, b in enumerate(BENCH)]
    out = rot.rrg({"UP": up, "DOWN": down}, BENCH, window=10, momentum_window=5)
    assert out["UP"].quadrant[-1] == "leading"
    assert out["DOWN"].quadrant[-1] == "lagging"
    assert out["UP"].ratio[-1] > 100.0 > out["DOWN"].ratio[-1]
    # a reversal: strength fades after a run -> weakening (ratio still above, momentum below)
    reversal = [
        b * (1.02**i if i < 80 else 1.02**80 * 0.995 ** (i - 80)) for i, b in enumerate(BENCH)
    ]
    q = rot.rrg({"R": reversal}, BENCH, window=10, momentum_window=3)["R"].quadrant
    assert "weakening" in q[80:]


def test_rrg_is_causal():
    asset = [b * (1 + 0.003 * math.sin(i / 6)) for i, b in enumerate(BENCH)]
    for method in ("pct", "zscore"):
        full = rot.rrg({"A": asset}, BENCH, 10, 4, 3, method)["A"]
        part = rot.rrg({"A": asset[:70]}, BENCH[:70], 10, 4, 3, method)["A"]
        assert full.ratio[:70] == part.ratio
        assert full.momentum[:70] == part.momentum
        assert full.quadrant[:70] == part.quadrant


def test_tail_and_validation():
    asset = [b * 1.005**i for i, b in enumerate(BENCH)]
    series = rot.rrg({"A": asset}, BENCH, 10, 4)["A"]
    tail = rot.rrg_tail(series, 3)
    assert len(tail) == 3 and tail[-1] == (series.ratio[-1], series.momentum[-1])
    with pytest.raises(ValueError):
        rot.rrg({"A": asset}, BENCH, method="jdk")
    with pytest.raises(ValueError):
        rot.rrg({"A": asset[:5]}, BENCH)
    with pytest.raises(ValueError):
        rot.rrg({"A": [-1.0] * len(BENCH)}, BENCH)
    with pytest.raises(ValueError):
        rot.rrg({"A": asset}, BENCH, window=1)
    with pytest.raises(ValueError):
        rot.rrg_tail(series, 0)
    assert rot.relative_strength([2.0, 4.0], [1.0, 2.0]) == [200.0, 200.0]
