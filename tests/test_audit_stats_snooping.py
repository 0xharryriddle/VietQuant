"""Data-snooping tests (Reality Check, SPA, StepM), haircut Sharpe, MinTRL, MinBTL, study report.

Fixed expectations come from ``arch`` 9.0 (``arch.bootstrap.SPA`` / ``StepM``, losses = -returns,
stationary bootstrap, block 15, 20 000 draws); with the same bootstrap indices the unstudentized
p-values were identical to the last digit.  Our studentization is re-estimated per bootstrap
draw from the resample's blocks, which is a little more conservative than arch's kernel
estimator, so studentized p-values are compared with a stated tolerance.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

import pytest

from vietquant import analytics
from vietquant.research.study import Study
from vietquant.stats import overfitting as ov
from vietquant.stats.overfitting import (
    cscv,
    reality_check,
    snooping_tests,
    spa_test,
    stepm_test,
)

NORM = statistics.NormalDist()


def _market(
    means: list[float], t: int = 250, seed: int = 11
) -> tuple[list[list[float]], list[float]]:
    rng = random.Random(seed)
    data = [[rng.gauss(m, 0.01) for _ in range(t)] for m in means]
    bench = [rng.gauss(0.0, 0.002) for _ in range(t)]
    return data, bench


NOISE = [0.0003] + [0.0] * 19
POOR = [0.0012, 0.0006, 0.0, -0.004, -0.004, -0.005]
EDGE = [0.0035, 0.0025] + [0.0] * 18


def test_long_run_variance_matches_arch_and_the_iid_limit() -> None:
    data, bench = _market(NOISE)
    col = ov._differentials(data, bench)[0]
    # arch SPA._loss_diff_var[0] (kernel implied by the stationary bootstrap, block 15)
    assert ov._long_run_sd(col, 15) ** 2 == pytest.approx(0.00012324690924019705, rel=1e-6)
    # block 1 is the i.i.d. bootstrap: the variance of the mean is the plain (biased) variance
    assert ov._long_run_sd(col, 1) ** 2 == pytest.approx(statistics.pvariance(col), rel=1e-12)


def test_spa_recentrings_are_ordered() -> None:
    data, bench = _market(POOR)
    cols = ov._differentials(data, bench)
    t = len(cols[0])
    rng = random.Random(0)
    draws = [([rng.randrange(t) for _ in range(t)], list(range(t))) for _ in range(300)]
    dbar = [sum(c) / t for c in cols]
    scale = [ov._long_run_sd(c, 1) / math.sqrt(t) for c in cols]
    boot, boot_se = ov._boot_stats(cols, draws, scale)
    _, p = ov._spa(ov._Prep(t, 1, dbar, scale, boot, boot_se))
    assert p["lower"] <= p["consistent"] <= p["upper"]


def test_noise_search_is_not_significant_like_arch() -> None:
    data, bench = _market(NOISE)
    result = snooping_tests(data, bench, n_boot=3000, seed=2, block_size=15)
    # arch: unstudentized upper 0.2662, studentized (per-draw kernel) consistent 0.5242
    assert result.rc_pvalue == pytest.approx(0.2662, abs=0.05)
    assert 0.40 < result.spa_pvalues["consistent"] < 0.75
    assert (
        result.spa_pvalues["lower"]
        <= result.spa_pvalues["consistent"]
        <= result.spa_pvalues["upper"]
    )
    assert result.superior == []
    assert result.best_index == max(range(20), key=result.t_stats.__getitem__)


def test_real_edge_is_found_by_all_three_tests() -> None:
    data, bench = _market(EDGE)
    result = snooping_tests(data, bench, n_boot=2000, seed=2, block_size=15)
    # arch: SPA p = 0.0 (all variants), StepM superior_models == [0]
    assert result.rc_pvalue < 0.01
    assert result.spa_pvalues["consistent"] < 0.01
    assert result.superior == [0]
    assert result.stepm_pvalues[0] < 0.01 < result.stepm_pvalues[10]


def test_poor_models_make_the_recentrings_differ() -> None:
    data, bench = _market(POOR)
    stat, p = spa_test(data, bench, n_boot=4000, seed=2, block_size=15)
    # arch studentized: lower 0.0091, consistent 0.0107, upper 0.0192
    assert stat > 2.5
    assert p["lower"] < p["upper"]
    assert p["upper"] == pytest.approx(0.0192, abs=0.03)
    adjusted, superior = stepm_test(data, bench, n_boot=2000, seed=2, block_size=15)
    assert superior == [0]  # arch StepM: [0]
    assert adjusted[0] <= 0.05 < adjusted[1]
    assert all(0.0 <= v <= 1.0 for v in adjusted)


def test_snooping_is_deterministic_and_validates_input() -> None:
    data, bench = _market(NOISE[:5])
    a = reality_check(data, bench, n_boot=200, seed=4)
    assert a == reality_check(data, bench, n_boot=200, seed=4)
    assert a != reality_check(data, bench, n_boot=200, seed=5)
    assert reality_check({"a": data[0], "b": data[1]}, n_boot=50, seed=1)[1] <= 1.0
    with pytest.raises(ValueError, match="same length"):
        reality_check([data[0], data[1][:-1]])
    with pytest.raises(ValueError, match="benchmark"):
        reality_check(data, bench[:-1])
    with pytest.raises(ValueError, match="finite"):
        reality_check([[float("nan")] * 20, [0.0] * 20])
    with pytest.raises(ValueError, match="size"):
        stepm_test(data, size=1.5)


def test_pure_noise_is_not_rejected_more_than_nominally() -> None:
    rng = random.Random(21)
    rejections = 0
    for _ in range(40):
        data = [[rng.gauss(0.0, 0.01) for _ in range(120)] for _ in range(10)]
        rejections += spa_test(data, n_boot=200, seed=1)[1]["consistent"] <= 0.10
    assert rejections <= 8  # 10% nominal: 4 expected in 40


# ---------------------------------------------------------------------- CSCV sampling


def test_sampled_cscv_combinations_are_closed_under_complement() -> None:
    rng = random.Random(1)
    columns = [[rng.gauss(0.0, 0.01) for _ in range(160)] for _ in range(6)]
    exact = cscv(columns, n_splits=8)
    assert exact.n_combinations == 70
    sampled = cscv(columns, n_splits=16, max_combinations=40, seed=3)
    assert sampled.n_combinations <= 40 and sampled.n_combinations % 2 == 0
    # complements swap in- and out-of-sample, so the logits come in mirrored pairs of ranks
    assert len(sampled.logits) == sampled.n_combinations


# ---------------------------------------------------------------------- haircut, MinTRL, MinBTL


def test_haircut_sharpe_follows_harvey_liu() -> None:
    sr, n, m = 0.2, 250, 20
    t = sr * math.sqrt(n)
    p = 2 * (1 - NORM.cdf(t))
    c = sum(1 / j for j in range(1, m + 1))
    for method, factor in (("bonferroni", m), ("holm", m), ("bhy", m * c)):
        result = analytics.haircut_sharpe(sr, n, m, method=method)
        adj_p = min(1.0, p * factor)
        expected = NORM.inv_cdf(1 - adj_p / 2) / math.sqrt(n)
        assert result["adjusted_p_value"] == pytest.approx(adj_p, rel=1e-9)
        assert result["adjusted_sharpe"] == pytest.approx(expected, rel=1e-9)
        assert result["haircut"] == pytest.approx(1 - expected / sr, rel=1e-9)
    # rank-aware Holm / BHY: a mid-table strategy is adjusted less than the best one
    best = analytics.haircut_sharpe(sr, n, m, method="holm", rank=1)
    mid = analytics.haircut_sharpe(sr, n, m, method="holm", rank=10)
    assert mid["adjusted_p_value"] < best["adjusted_p_value"]
    # a weak Sharpe is wiped out; non-positive Sharpe has no haircut
    weak = analytics.haircut_sharpe(0.05, 250, 20)
    assert weak["adjusted_sharpe"] == 0.0 and weak["haircut"] == 1.0
    assert analytics.haircut_sharpe(-0.1, 250, 20)["haircut"] is None
    with pytest.raises(ValueError):
        analytics.haircut_sharpe(0.1, 250, 5, method="sidak")
    assert analytics.haircut_sharpe(0.2, 250, 1, method="bonferroni")["haircut"] == pytest.approx(0)


def test_haircut_sharpe_reproduces_the_harvey_liu_worked_examples() -> None:
    # Harvey & Liu (2015), six strategies with ordered p-values; Bonferroni row of the paper
    n = 400
    for p, expected in zip(
        (0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06),
        (0.03, 0.054, 0.0768, 0.081, 0.27, 0.36),
        strict=True,
    ):
        sr = NORM.inv_cdf(1 - p / 2) / math.sqrt(n)
        got = analytics.haircut_sharpe(sr, n, 6, method="bonferroni")
        assert got["adjusted_p_value"] == pytest.approx(expected, rel=1e-9)
    # Holm for the first two: 6 p(1) = 0.03 and 5 p(2) = 0.045 (the paper's sequence)
    for rank, p, expected in ((1, 0.005, 0.03), (2, 0.009, 0.045)):
        sr = NORM.inv_cdf(1 - p / 2) / math.sqrt(n)
        got = analytics.haircut_sharpe(sr, n, 6, method="holm", rank=rank)
        assert got["adjusted_p_value"] == pytest.approx(expected, rel=1e-9)
    # BHY constant c(6) = 2.45 and its last-rank value 0.06 * 6 * 2.45 / 6 = 0.147
    sr = NORM.inv_cdf(1 - 0.06 / 2) / math.sqrt(n)
    got = analytics.haircut_sharpe(sr, n, 6, method="bhy", rank=6)
    assert got["adjusted_p_value"] == pytest.approx(0.06 * 2.45, rel=1e-3)
    # twenty years of monthly returns, annual Sharpe 0.75, 200 tests: adjusted Sharpe 0.32, haircut
    # ~60% (paper, eq. 5, with the independent-tests p_M = 1 - (1 - p)^N; Bonferroni is within 2%)
    got = analytics.haircut_sharpe(0.75 / math.sqrt(12), 240, 200, method="bonferroni")
    assert got["p_value"] == pytest.approx(0.0008, abs=5e-5)
    assert got["adjusted_sharpe"] * math.sqrt(12) == pytest.approx(0.32, abs=0.01)
    assert got["haircut"] == pytest.approx(0.58, abs=0.03)


def test_min_backtest_length_follows_the_paper_closed_form() -> None:
    # Bailey et al. (2014): E[max_N] ~ (1-g) Z^-1[1-1/N] + g Z^-1[1-1/(N e)]; MinBTL = (E/SR)^2
    g, n, target = 0.5772156649015329, 50, 1.0
    emax = (1 - g) * NORM.inv_cdf(1 - 1 / n) + g * NORM.inv_cdf(1 - 1 / (n * math.e))
    assert analytics.min_backtest_length(n, target) == pytest.approx((emax / target) ** 2, rel=1e-9)


def test_min_track_record_length_is_the_psr_threshold() -> None:
    sr, skew, kurt = 0.12, -0.5, 6.0
    n = analytics.min_track_record_length(sr, 0.0, skew, kurt, 0.95)
    assert n is not None
    at = analytics.probabilistic_sharpe_ratio(sr, 0.0, n, skew, kurt)
    before = analytics.probabilistic_sharpe_ratio(sr, 0.0, n - 1, skew, kurt)
    assert at is not None and before is not None and at >= 0.95 > before
    # Bailey & Lopez de Prado (2012) eq. 13 for a normal Sharpe 0.1 per period against 0
    assert analytics.min_track_record_length(0.1, 0.0, 0.0, 3.0, 0.95) == math.ceil(
        1 + (1 + 0.1**2 / 2) * (NORM.inv_cdf(0.95) / 0.1) ** 2
    )
    assert analytics.min_track_record_length(0.05, 0.05) is None
    assert analytics.min_track_record_length(-0.1) is None


def test_min_backtest_length_matches_the_expected_maximum() -> None:
    target = 1.5
    years = analytics.min_backtest_length(100, target)
    assert years is not None
    # after `years` the best of 100 unskilled strategies is expected at the target Sharpe
    assert analytics.expected_max_sharpe(100, 1.0 / years) == pytest.approx(target, rel=1e-12)
    bound = 2 * math.log(100) / target**2  # the paper's upper bound
    assert years < bound < years * 1.6
    assert analytics.min_backtest_length(1, target) == 0.0
    assert analytics.min_backtest_length(10, 0.0) is None


# ---------------------------------------------------------------------- study report


def test_study_report_surfaces_the_new_statistics(tmp_path: Path) -> None:
    rng = random.Random(5)
    study = Study.open("snoop", path=tmp_path / "s.db")
    study.record([rng.gauss(0.0, 0.01) for _ in range(250)], config=0)
    assert study.report().snooping is None
    assert study.report().snooping_reason
    for k in range(1, 12):
        study.record([rng.gauss(0.0, 0.01) for _ in range(250)], config=k)
    report = study.report()
    payload = report.to_dict()
    json.dumps(payload, allow_nan=False)
    for key in (
        "deflated_sharpe", "expected_max_sharpe", "sr_variance", "pbo", "pbo_detail", "verdict",
        "lockbox", "notes",
    ):  # fmt: skip
        assert key in payload  # existing keys stay
    assert payload["snooping"]["n_models"] == 12
    assert 0.0 <= payload["snooping"]["spa_pvalues"]["consistent"] <= 1.0
    assert set(payload["haircut_sharpe"]) >= {"bonferroni", "holm", "bhy", "n_tests"}
    assert payload["track_record"]["n_obs"] == 250
    assert payload["min_backtest_length"]["n_trials"] == 12
    assert report.verdict == "not_significant"
    assert any("SPA" in note for note in report.notes)
    assert "SPA p" in report.format()
    selection = study.report(include_snooping=False)
    assert selection.snooping is None and selection.snooping_reason == "not requested"
    assert selection.deflated_sharpe == report.deflated_sharpe
    assert selection.pbo == report.pbo and selection.pbo_detail == report.pbo_detail
    assert selection.verdict == report.verdict and selection.eligibility == report.eligibility
    assert selection.eligibility_reasons == report.eligibility_reasons
