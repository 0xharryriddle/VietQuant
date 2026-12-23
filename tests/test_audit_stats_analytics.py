"""Audit regressions: analytics inputs, PSR/DSR/PBO references, Ljung-Box, ADF, baselines, study.

Reference values: statsmodels 0.15 (``adfuller``, ``acorr_ljungbox``), and the formulas of Bailey &
Lopez de Prado (2012, 2014) and Bailey, Borwein, Lopez de Prado & Zhu (2017) written out here
independently of the library.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections import Counter
from pathlib import Path

import pytest

from vietquant import analytics
from vietquant.analytics import infer_periods_per_year as _infer_periods_per_year
from vietquant.research.robustness import random_signal_baseline
from vietquant.research.study import Study
from vietquant.stats import adf_test, ljung_box
from vietquant.stats.overfitting import cscv

NAN = float("nan")
NORM = statistics.NormalDist()
DAY = 86_400 * 1_000_000_000


# ------------------------------------------------------------------ non-finite inputs


@pytest.mark.parametrize(
    "fn",
    [
        analytics.sharpe_ratio,
        analytics.sortino_ratio,
        analytics.annualized_return,
        analytics.calmar_ratio,
        analytics.value_at_risk,
        analytics.conditional_value_at_risk,
        analytics.tail_ratio,
        analytics.omega_ratio,
        analytics.gain_to_pain,
        analytics.payoff_ratio,
        analytics.win_loss_ratio,
        analytics.kelly_criterion,
        analytics.stability_of_timeseries,
        analytics.ulcer_index,
        analytics.skewness,
    ],
)
def test_nan_returns_are_rejected_not_turned_into_numbers(fn) -> None:  # type: ignore[no-untyped-def]
    # Before the fix value_at_risk([...nan...]) sorted the NaN into the middle and reported 0.004.
    with pytest.raises(ValueError, match="finite"):
        fn([0.01, -0.02, NAN, 0.015, 0.0, 0.004])


def test_nan_equity_is_rejected_by_drawdown_and_summary() -> None:
    with pytest.raises(ValueError, match="finite"):
        analytics.max_drawdown([1.0, NAN, 0.9])
    with pytest.raises(ValueError, match="finite"):
        analytics.performance_summary([1, 2, 3, 4], [1.0, 1.01, NAN, 1.02])
    with pytest.raises(ValueError, match="finite"):
        analytics.up_capture([0.01, NAN, 0.02], [0.01, 0.02, -0.01])


# ------------------------------------------------------------------ PSR / DSR


def _psr_reference(sr: float, sr0: float, n: int, skew: float, kurt: float) -> float:
    # Bailey & Lopez de Prado (2012) eq. (10): non-excess kurtosis, sqrt(n - 1) numerator.
    z = (sr - sr0) * math.sqrt(n - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr * sr)
    return NORM.cdf(z)


def _emax_reference(n_trials: int, variance: float) -> float:
    # Bailey & Lopez de Prado (2014) eq. (6): Euler-Mascheroni weighted quantiles.
    gamma = 0.5772156649015329
    return math.sqrt(variance) * (
        (1 - gamma) * NORM.inv_cdf(1 - 1 / n_trials)
        + gamma * NORM.inv_cdf(1 - 1 / (n_trials * math.e))
    )


def test_psr_and_dsr_follow_the_papers() -> None:
    for n_trials in (2, 10, 100, 1000):
        assert analytics.expected_max_sharpe(n_trials, 0.04) == pytest.approx(
            _emax_reference(n_trials, 0.04), rel=1e-12
        )
    args = (0.08, 250, -0.4, 5.5)
    assert analytics.probabilistic_sharpe_ratio(args[0], 0.03, *args[1:]) == pytest.approx(
        _psr_reference(args[0], 0.03, *args[1:]), rel=1e-12
    )
    assert analytics.deflated_sharpe_ratio(*args, 50, 0.002) == pytest.approx(
        _psr_reference(args[0], _emax_reference(50, 0.002), *args[1:]), rel=1e-12
    )


def test_study_feeds_per_period_moments_into_dsr(tmp_path: Path) -> None:
    rng = random.Random(3)
    study = Study.open("dsr", path=tmp_path / "s.db")
    series = [[rng.gauss(0.0005 * (k == 0), 0.01) for _ in range(250)] for k in range(8)]
    for k, returns in enumerate(series):
        study.record(returns, config={"k": k})
    report = study.report()
    sharpes = [statistics.fmean(r) / statistics.stdev(r) for r in series]
    best = max(range(8), key=sharpes.__getitem__)
    r = series[best]
    mean = statistics.fmean(r)
    m2 = sum((x - mean) ** 2 for x in r) / len(r)
    skew = sum((x - mean) ** 3 for x in r) / len(r) / m2**1.5
    kurt = sum((x - mean) ** 4 for x in r) / len(r) / m2**2
    expected = _psr_reference(
        sharpes[best], _emax_reference(8, statistics.variance(sharpes)), len(r), skew, kurt
    )
    assert report.deflated_sharpe == pytest.approx(expected, rel=1e-9)
    assert report.expected_max_sharpe == pytest.approx(
        _emax_reference(8, statistics.variance(sharpes)), rel=1e-9
    )


# ------------------------------------------------------------------ PBO / CSCV


def _cscv_reference(columns: list[list[float]], splits: int) -> tuple[float, list[float]]:
    n = len(columns)
    block = len(columns[0]) // splits

    def sharpe(cfg: int, blocks: tuple[int, ...]) -> float:
        xs = [x for j in blocks for x in columns[cfg][j * block : (j + 1) * block]]
        return statistics.fmean(xs) / statistics.stdev(xs)

    logits = []
    for ins in itertools.combinations(range(splits), splits // 2):
        oos = tuple(j for j in range(splits) if j not in ins)
        is_perf = [sharpe(c, ins) for c in range(n)]
        oos_perf = [sharpe(c, oos) for c in range(n)]
        star = is_perf.index(max(is_perf))
        rank = 1 + sum(v < oos_perf[star] for v in oos_perf)  # ascending, 1 = worst
        omega = rank / (n + 1)
        logits.append(math.log(omega / (1 - omega)))
    return sum(lam <= 0 for lam in logits) / len(logits), logits


def test_cscv_matches_an_independent_implementation() -> None:
    rng = random.Random(8)
    columns = [[rng.gauss(0.0002 * (c % 3), 0.01) for _ in range(160)] for c in range(12)]
    result = cscv(columns, n_splits=8)
    pbo, logits = _cscv_reference(columns, 8)
    assert result.pbo == pytest.approx(pbo, abs=1e-12)
    assert result.n_combinations == 70
    assert sorted(result.logits) == pytest.approx(sorted(logits), rel=1e-9)


# ------------------------------------------------------------------ Ljung-Box, ADF


def _ar1(seed: int, phi: float, n: int) -> list[float]:
    rng = random.Random(seed)
    out, prev = [], 0.0
    for _ in range(n):
        prev = phi * prev + rng.gauss(0.0, 1.0)
        out.append(prev)
    return out


def _chi2_sf_even(x: float, df: int) -> float:
    half = x / 2.0
    return math.exp(-half) * sum(half**k / math.factorial(k) for k in range(df // 2))


def test_ljung_box_int_lags_with_model_df() -> None:
    # An int ``lags`` raised "every lag must exceed model_df" for any model_df > 0.
    x = _ar1(5, 0.3, 400)
    table = ljung_box(x, 10, model_df=2)
    assert table.rows().__next__()["lag"] == 1
    p = list(table["p_value"])
    assert math.isnan(p[0]) and math.isnan(p[1]) and not math.isnan(p[2])
    q10 = list(table["q_stat"])[9]
    assert p[9] == pytest.approx(_chi2_sf_even(q10, 8), rel=1e-9)
    # statsmodels.acorr_ljungbox(x, lags=[10], model_df=2): stat 61.83247, p 2.034404e-10
    assert q10 == pytest.approx(61.83247, rel=1e-6)
    assert p[9] == pytest.approx(2.034404e-10, rel=1e-5)
    with pytest.raises(ValueError, match="model_df"):
        ljung_box(x, [1, 5], model_df=2)
    with pytest.raises(ValueError, match="model_df"):
        ljung_box(x, 2, model_df=2)


def test_adf_tstat_autolag_compares_lags_on_one_sample() -> None:
    # statsmodels.adfuller(y, regression="c", autolag="t-stat") -> (-10.683883454847503, lag 0);
    # comparing each lag on its own, longer sample picked lag 1.
    y = _ar1(3, 0.5, 300)
    result = adf_test(y, regression="c", autolag="t-stat")
    assert result.used_lag == 0
    assert result.statistic == pytest.approx(-10.683883454847503, rel=1e-8)


# ------------------------------------------------------------------ random baseline


def test_random_signal_baseline_places_trades_uniformly() -> None:
    # Three bars, two one-bar trades: three equally likely placements.  Sorted i.i.d. cut points
    # gave 1/2, 1/4, 1/4.
    def traded(series: list[float]) -> float:
        return float(sum(1 << i for i, v in enumerate(series) if v != 0.0))

    counts: Counter[float] = Counter()
    for seed in range(3000):
        result = random_signal_baseline([1.0, 10.0, 100.0], 2, 1, n=1, statistic=traded, seed=seed)
        counts[result.null["value"][0]] += 1
    assert set(counts) == {3.0, 5.0, 6.0}
    assert all(0.30 < c / 3000 < 0.37 for c in counts.values()), counts


# ------------------------------------------------------------------ study


def test_intraday_periods_per_year_uses_the_observed_bar_density() -> None:
    # 1-minute bars, 09:00-14:00 on 300 weekdays: 301 bars a session times 252 sessions, not the
    # 363k that scaling 252 days by 24 h would give.
    stamps = []
    for d in range(300):
        day = 4 + d // 5 * 7 + d % 5  # weekdays only: day 4 is Monday 1970-01-05
        stamps += [day * DAY + (9 * 60 + m) * 60 * 1_000_000_000 for m in range(301)]
    assert _infer_periods_per_year(stamps) == 301 * 252
    # 100 consecutive calendar days include weekends: a 24/7 market (crypto) has 365 bars a year
    assert _infer_periods_per_year([i * DAY for i in range(100)]) == 365
    hourly = [i * 3600 * 1_000_000_000 for i in range(24 * 30)]
    assert _infer_periods_per_year(hourly) == 24 * 365


def test_lockbox_flags_trials_without_timestamps(tmp_path: Path) -> None:
    study = Study.open("unstamped", path=tmp_path / "s.db")
    study.seal(100)
    study.record([0.01, -0.01, 0.02], config=1)
    study.record([0.01, -0.01, 0.02], config=2, timestamps=[10, 20, 30])
    report = study.report()
    assert report.lockbox["trials_without_timestamps"] == 1
    assert any("no timestamps" in note for note in report.notes)
