"""Inference on backtest statistics: the Sharpe-difference test and the PBO Monte Carlo error."""

from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant.stats.overfitting import cscv, sharpe_difference_test


def _pair(rng: random.Random, n: int, mean_a: float, mean_b: float) -> tuple[list[float], ...]:
    """Two strategies sharing a fat-tailed common factor (correlation 0.5), Sharpe mean/sd."""
    a, b = [], []
    for _ in range(n):
        common = rng.gauss(0, 1) / math.sqrt(rng.gammavariate(2.5, 2) / 5) * 0.7
        a.append(0.01 * (mean_a + common + rng.gauss(0, 0.7)))
        b.append(0.01 * (mean_b + common + rng.gauss(0, 0.7)))
    return a, b


def test_equal_sharpe_ratios_are_rejected_at_the_nominal_rate():
    rng = random.Random(5)
    runs = 300
    rejected = 0
    for seed in range(runs):
        a, b = _pair(rng, 250, 0.05, 0.05)
        rejected += sharpe_difference_test(a, b, n_boot=199, seed=seed).p_value < 0.05
    assert 0.02 <= rejected / runs <= 0.08


def test_standard_error_matches_the_normal_iid_formula():
    # Memmel (2003): for bivariate normal i.i.d. returns with correlation r,
    # T * Var(SR_a - SR_b) = 2 - 2r + (SR_a^2 + SR_b^2 - 2 SR_a SR_b r^2) / 2.
    rng = random.Random(11)
    r, sr_a, sr_b, n = 0.6, 0.10, 0.05, 20_000
    a, b = [], []
    for _ in range(n):
        x = rng.gauss(0, 1)
        y = r * x + math.sqrt(1 - r * r) * rng.gauss(0, 1)
        a.append(sr_a + x)
        b.append(sr_b + y)
    res = sharpe_difference_test(a, b, block_size=1, n_boot=10)
    expected = math.sqrt((2 - 2 * r + (sr_a**2 + sr_b**2 - 2 * sr_a * sr_b * r * r) / 2) / n)
    assert res.std_error == pytest.approx(expected, rel=0.03)
    assert res.difference == pytest.approx(res.sharpe_a - res.sharpe_b)
    assert res.statistic == pytest.approx(res.difference / res.std_error)


def test_a_clearly_better_strategy_is_found_in_either_order():
    rng = random.Random(2)
    base = [rng.gauss(0.0002, 0.01) for _ in range(500)]
    better = [x + 0.0015 + rng.gauss(0, 0.002) for x in base]
    up = sharpe_difference_test(better, base, n_boot=300, seed=1)
    down = sharpe_difference_test(base, better, n_boot=300, seed=1)
    assert up.difference > 0 and up.p_value < 0.01 and up.p_greater < 0.01
    assert down.difference == pytest.approx(-up.difference) and down.p_greater > 0.99
    assert up.to_dict()["n_obs"] == 500 and up.block_size == 10
    again = sharpe_difference_test(better, base, n_boot=300, seed=1)
    assert again == up


def test_sharpe_difference_rejects_bad_input():
    with pytest.raises(ValueError, match="same length"):
        sharpe_difference_test([0.01] * 30, [0.01] * 31)
    with pytest.raises(ValueError, match="series a is constant"):
        sharpe_difference_test([0.01] * 40, [0.01, -0.01] * 20)
    with pytest.raises(ValueError, match="2 blocks"):
        sharpe_difference_test([0.01, -0.01] * 5, [0.02, -0.01] * 5, block_size=6)
    with pytest.raises(ValueError, match="finite"):
        sharpe_difference_test([0.01, float("nan")] * 20, [0.01, -0.01] * 20)


@pytest.mark.parametrize("level", [0.0, 0.001, 0.01, 0.3, 1.0])
def test_a_constant_or_practically_constant_series_is_refused(level: float) -> None:
    rng = random.Random(1)
    noise = [rng.gauss(0, 0.01) for _ in range(500)]
    with pytest.raises(ValueError, match="series b is constant or practically constant"):
        sharpe_difference_test(noise, [level] * 500, n_boot=50)
    # standard deviation 1e-4 of a 0.3 mean: below 0.001 times the mean
    near = [0.3 + 0.01 * x for x in noise]
    with pytest.raises(ValueError, match="series a is constant or practically constant"):
        sharpe_difference_test(near, noise, n_boot=50)


def test_the_result_does_not_depend_on_the_scale_of_the_returns():
    rng = random.Random(4)
    a = [rng.gauss(0.0006, 0.01) for _ in range(400)]
    b = [rng.gauss(0.0001, 0.01) for _ in range(400)]
    base = sharpe_difference_test(a, b, n_boot=200)
    for scale in (1e-11, 1e6):
        res = sharpe_difference_test([scale * x for x in a], [scale * x for x in b], n_boot=200)
        assert res.difference == pytest.approx(base.difference, rel=1e-9)
        assert res.std_error == pytest.approx(base.std_error, rel=1e-9)
        assert (res.p_value, res.p_greater) == (base.p_value, base.p_greater)


def test_series_equal_up_to_a_positive_factor_have_equal_sharpe_ratios():
    rng = random.Random(3)
    a = [rng.gauss(0.0005, 0.01) for _ in range(300)]
    for b in (a, [2.5 * x for x in a]):
        res = sharpe_difference_test(a, b, n_boot=100)
        assert abs(res.difference) < 1e-12 and res.std_error < 1e-9
        assert (res.statistic, res.p_value, res.p_greater, res.n_boot) == (0.0, 1.0, 1.0, 0)
    # a mirrored series has the opposite Sharpe ratio and is tested as usual
    mirrored = sharpe_difference_test(a, [-x for x in a], n_boot=100)
    assert mirrored.n_boot == 100 and mirrored.difference == pytest.approx(2 * mirrored.sharpe_a)


def test_pbo_reports_its_monte_carlo_error():
    rng = random.Random(5)
    trials = [[rng.gauss(0, 0.01) for _ in range(480)] for _ in range(20)]
    full = cscv(trials, n_splits=8)
    assert full.n_combinations == 70 and full.pbo_se == 0.0
    sampled = [cscv(trials, n_splits=16, max_combinations=500, seed=s) for s in range(30)]
    spread = statistics.stdev(r.pbo for r in sampled)
    error = statistics.fmean(r.pbo_se for r in sampled)
    # The seed-to-seed spread of the sampled PBO is what its standard error describes.
    assert 0.01 < error < 0.04 and error / 1.5 < spread < error * 1.5
    assert sampled[0].to_dict()["pbo_se"] == sampled[0].pbo_se
