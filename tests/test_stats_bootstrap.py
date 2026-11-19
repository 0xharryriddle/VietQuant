from __future__ import annotations

import random
import statistics

import pytest

from vietquant.stats import benjamini_hochberg, bootstrap_ci, bootstrap_pvalue


def sample(n=200, mean=0.0, sd=1.0, seed=1):
    rng = random.Random(seed)
    return [rng.gauss(mean, sd) for _ in range(n)]


def test_bootstrap_ci_covers_mean_and_matches_normal_theory():
    x = sample(400, mean=0.3)
    lo, hi = bootstrap_ci(x, n_boot=1000)
    m, se = statistics.fmean(x), statistics.stdev(x) / 400**0.5
    assert lo < m < hi
    assert lo == pytest.approx(m - 1.96 * se, abs=0.03) and hi == pytest.approx(
        m + 1.96 * se, abs=0.03
    )
    assert lo < 0.3 < hi


def test_bootstrap_is_deterministic_and_seed_sensitive():
    x = sample()
    assert bootstrap_ci(x, seed=4, n_boot=300) == bootstrap_ci(x, seed=4, n_boot=300)
    assert bootstrap_ci(x, seed=4, n_boot=300) != bootstrap_ci(x, seed=5, n_boot=300)
    assert bootstrap_pvalue(x, seed=4, n_boot=300) == bootstrap_pvalue(x, seed=4, n_boot=300)


def test_statistics_named_callable_and_block():
    x = sample(300, mean=1.0, sd=2.0)
    lo, hi = bootstrap_ci(x, "median", n_boot=500)
    assert lo < statistics.median(x) < hi
    lo, hi = bootstrap_ci(x, "std", n_boot=500)
    assert lo < 2.0 < hi
    custom = bootstrap_ci(x, lambda v: max(v), n_boot=200)
    assert custom[0] <= max(x) and custom[1] <= max(x)
    iid = bootstrap_ci(x, n_boot=500)
    blocked = bootstrap_ci(x, n_boot=500, block=10)
    assert blocked[0] < statistics.fmean(x) < blocked[1] and blocked != iid


def test_block_bootstrap_widens_interval_for_autocorrelated_data():
    rng = random.Random(2)
    x, v = [], 0.0
    for _ in range(600):
        v = 0.9 * v + rng.gauss(0, 1)
        x.append(v)
    iid = bootstrap_ci(x, n_boot=600)
    blocked = bootstrap_ci(x, n_boot=600, block=30)
    assert blocked[1] - blocked[0] > 1.5 * (iid[1] - iid[0])


def test_pvalue_separates_null_from_effect_and_respects_null_argument():
    null_sample = sample(200, mean=0.0)
    assert bootstrap_pvalue(null_sample, n_boot=1000) > 0.05
    effect = sample(200, mean=0.5)
    assert bootstrap_pvalue(effect, n_boot=1000) < 0.01
    assert bootstrap_pvalue(effect, null=0.5, n_boot=1000) > 0.05
    assert 0.0 < bootstrap_pvalue(effect, n_boot=100) <= 1.0
    assert bootstrap_pvalue([5.0, 5.1, 4.9, 5.2] * 10, n_boot=200) <= 2 / 201 + 1e-12


def test_benjamini_hochberg_hand_cases():
    assert benjamini_hochberg([0.01, 0.04, 0.03, 0.005]) == [True, True, True, True]
    assert benjamini_hochberg([0.001, 0.2, 0.5, 0.9]) == [True, False, False, False]
    # step-up: a large p-value below its own threshold rescues smaller ones above theirs
    assert benjamini_hochberg([0.013, 0.026, 0.036, 0.9]) == [True, True, True, False]
    assert benjamini_hochberg([0.2, 0.3, 0.9]) == [False, False, False]
    assert benjamini_hochberg([0.011, 0.012, 0.9, 0.8], q=0.05) == [True, True, False, False]
    assert benjamini_hochberg([]) == []
    assert benjamini_hochberg([0.2], q=0.25) == [True]


@pytest.mark.parametrize(
    "call",
    [
        lambda: bootstrap_ci([1.0], n_boot=100),
        lambda: bootstrap_ci([1.0, 2.0, 3.0], alpha=0.0),
        lambda: bootstrap_ci([1.0, 2.0, 3.0], n_boot=2),
        lambda: bootstrap_ci([1.0, 2.0, 3.0], "mode"),
        lambda: bootstrap_ci([1.0, 2.0, 3.0], block=4),
        lambda: bootstrap_ci([1.0, 2.0, 3.0], block=0),
        lambda: bootstrap_ci([1.0, float("nan"), 3.0]),
        lambda: bootstrap_pvalue([1.0, 2.0, 3.0], n_boot=1),
        lambda: benjamini_hochberg([0.1, 1.2]),
        lambda: benjamini_hochberg([0.1], q=1.0),
    ],
)
def test_bad_arguments_rejected(call):
    with pytest.raises(ValueError):
        call()
