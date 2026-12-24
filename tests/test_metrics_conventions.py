"""One convention per metric: period inference, Sharpe/Sortino/drawdown parity across entry
points, historical VaR/CVaR, PSR/DSR helpers, durable Holdout and VaR forecast alignment."""

from __future__ import annotations

import math
import random
import statistics
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from vietquant import analytics as va
from vietquant.ask import analyses
from vietquant.core.domain import NS_PER_DAY
from vietquant.fund.risk import var_series
from vietquant.hft import stats as hft_stats
from vietquant.portfolio import riskmeasures as rm
from vietquant.portfolio.risk import historical_cvar, historical_var
from vietquant.research import validation
from vietquant.research.robustness import random_signal_baseline
from vietquant.research.study import Study
from vietquant.research.trades import shuffle_trades
from vietquant.research.validation import (
    Holdout,
    HoldoutUsedError,
    evaluate_filter,
    random_filter_benchmark,
    select_threshold,
)
from vietquant.risk.backtest import (
    align_forecasts,
    backtest_report,
    count_violations,
    violation_series,
)
from vietquant.rl.tune import Trial, selection_report
from vietquant.studio.audit import audit
from vietquant.studio.audit.engine import _infer_ppy
from vietquant.tables import Table

DAY = NS_PER_DAY
HOUR = 3600 * 1_000_000_000
# 1970-01-01 was a Thursday: day 2 is a Saturday, day 3 a Sunday.
MONDAY = 4


def _returns(n: int = 120, seed: int = 5) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0.0006, 0.011) for _ in range(n)]


# ------------------------------------------------------------------ Q-1 periods per year


def test_daily_bars_of_a_24_7_market_are_365_and_of_a_5_day_market_252() -> None:
    every_day = [(MONDAY + i) * DAY for i in range(60)]
    weekdays = [(MONDAY + i // 5 * 7 + i % 5) * DAY for i in range(60)]
    assert va.infer_periods_per_year(every_day) == 365
    assert va.infer_periods_per_year(weekdays) == 252


def test_a_weekday_only_sample_cannot_prove_a_24_7_market() -> None:
    assert va.infer_periods_per_year([(MONDAY + i) * DAY for i in range(3)]) == 252


def test_sessions_stamped_at_local_midnight_east_of_utc_stay_a_5_day_market() -> None:
    # Monday..Friday sessions at 00:00 UTC+7 land on Sunday..Thursday 17:00 UTC: Sunday shows up
    # but Saturday never does.
    stamps = [(MONDAY - 1 + i // 5 * 7 + i % 5) * DAY + 17 * HOUR for i in range(60)]
    assert va.infer_periods_per_year(stamps) == 252


def test_weekly_monthly_and_intraday_bars() -> None:
    assert va.infer_periods_per_year([i * 7 * DAY for i in range(30)]) == 52
    assert va.infer_periods_per_year([i * 30 * DAY for i in range(24)]) == 12
    for gap, periods in ((28, 12), (31, 12), (90, 4), (92, 4), (181, 2), (365, 1), (366, 1)):
        assert va.infer_periods_per_year([i * gap * DAY for i in range(9)]) == periods, gap
    hourly = [i * HOUR for i in range(24 * 30)]
    # 24 bars a session, and the weekends prove a 7-day market: 365 sessions a year
    assert va.infer_periods_per_year(hourly) == 24 * 365


@pytest.mark.parametrize("stamps", [[], [5 * DAY], [5 * DAY, 5 * DAY]])
def test_fewer_than_two_distinct_stamps_fall_back_to_the_default(stamps: list[int]) -> None:
    assert va.infer_periods_per_year(stamps) == 252
    assert va.infer_periods_per_year(stamps, default=365) == 365


def test_audit_period_inference_survives_short_series_and_sees_weekends() -> None:
    assert _infer_ppy([]) == 252.0
    assert _infer_ppy([date(2026, 1, 5)]) == 252.0
    crypto = [date(2026, 1, 1) + timedelta(days=i) for i in range(30)]
    assert _infer_ppy(crypto) == 365.0
    sheet = audit(returns=Table({"date": crypto, "return": _returns(30)}, name="returns"))
    assert sheet.value("periods_per_year") == 365


def test_study_records_backtests_with_the_inferred_periods(tmp_path: Path) -> None:
    # A result cannot say whether daily bars on all seven days are real, so record_backtest
    # follows Study.record: 252 with a warning; an explicit 365 is kept.
    study = Study.open("ppy", path=tmp_path / "s.db")
    stamps = [(MONDAY + i) * DAY for i in range(40)]
    equity = [100.0 * 1.001**i for i in range(40)]
    result = SimpleNamespace(equity=equity, timestamps=stamps)
    with pytest.warns(UserWarning, match="every day of the week") as caught:
        trial = study.record_backtest(result, config={"k": 1})
    assert trial.periods_per_year == 252
    assert caught[0].filename == __file__  # the warning points at this call
    trial = study.record_backtest(result, config={"k": 2}, periods_per_year=365)
    assert trial.periods_per_year == 365


# ------------------------------------------------------------------ Q-5 single implementations


def _rank_zero(value: float | None) -> float:
    return 0.0 if value is None else value


def _equity(returns: list[float], start: float = 1.0) -> list[float]:
    return va.equity_from_returns(returns, start)


def test_every_sharpe_entry_point_agrees_with_analytics() -> None:
    r = _returns()
    ppy = 365
    reference = va.sharpe_ratio(r, ppy)
    assert reference == pytest.approx(statistics.fmean(r) / statistics.stdev(r) * math.sqrt(ppy))
    assert analyses.sharpe(r, ppy) == reference
    assert hft_stats.sharpe(r, ppy) == reference
    # validation: a filter that is always in the market is the strategy itself
    score = [0.9] * len(r)
    always_on = evaluate_filter(r, score, sign=1, q=0.1, shift=0, periods_per_year=ppy)
    assert always_on["sharpe"] == pytest.approx(reference)
    assert random_filter_benchmark(r, [True] * len(r), n=2, periods_per_year=ppy)[
        "real_sharpe"
    ] == pytest.approx(reference)
    # robustness: one trade holding the whole sample is the series itself
    base = random_signal_baseline(
        r, 1, len(r), n=1, statistic="sharpe", periods_per_year=ppy, observed=reference
    )
    assert base.null["value"][0] == pytest.approx(reference)
    # rl.tune reports the per-period Sharpe of the winner
    trial = Trial(0, 0, {}, 1, 0, statistics.fmean(r), 0, 0, tuple(r))
    assert selection_report([trial], trial)["sharpe"] == pytest.approx(va.sharpe_ratio(r, 1))


def test_every_sortino_entry_point_agrees_with_analytics() -> None:
    r = _returns()
    assert hft_stats.sortino(r, 252) == va.sortino_ratio(r, 252)
    assert rm.sortino_ratio(r, 0.0) == pytest.approx(va.sortino_ratio(r, 1))
    target = 0.0005
    assert rm.sortino_ratio(r, target) == pytest.approx(va.sortino_ratio(r, 1, target))


def test_every_drawdown_entry_point_agrees_with_analytics() -> None:
    r = _returns()
    depth, peak, trough, _ = va.max_drawdown(_equity(r))
    assert depth < 0
    assert analyses.max_drawdown(r) == depth
    assert shuffle_trades(r, n=1)["observed_max_drawdown"] == depth
    assert rm.max_drawdown(r, compounded=True) == pytest.approx(-depth)
    # currency units: the same event measured in the units of the curve, on a 1000-start account
    curve = _equity(r, 1000.0)
    assert hft_stats.max_drawdown(curve) == pytest.approx(-depth * curve[peak])
    assert va.max_drawdown_amount(curve) == hft_stats.max_drawdown(curve)
    assert va.max_drawdown_amount([]) == 0.0
    assert va.max_drawdown_amount([-5.0, -3.0, -9.0]) == 6.0  # P&L paths may sit below zero


def test_fast_grid_twin_matches_analytics_on_the_same_curve() -> None:
    np = pytest.importorskip("numpy")
    from vietquant.fast.grid import _metrics

    r = _returns()
    equity = np.array([_equity(r, 100.0)])
    out = _metrics(equity, np.zeros((1, len(r))), 252)
    assert out["sharpe"][0] == pytest.approx(va.sharpe_ratio(r, 252))
    assert out["max_drawdown"][0] == pytest.approx(va.max_drawdown(_equity(r, 100.0))[0])
    flat = _metrics(np.full((1, 30), 100.0), np.zeros((1, 29)), 252)
    assert math.isnan(flat["sharpe"][0])  # undefined, reported as None by the sweep


def test_a_flat_series_is_none_everywhere() -> None:
    flat = [0.0] * 40
    assert va.sharpe_ratio(flat, 252) is None
    assert va.sortino_ratio(flat, 252) is None
    assert analyses.sharpe(flat, 252) is None
    assert hft_stats.sharpe(flat, 252) is None
    assert hft_stats.sortino(flat, 252) is None
    assert rm.sortino_ratio([0.01, 0.02, 0.0, 0.03]) is None  # no downside: undefined, not inf
    assert evaluate_filter(flat, [0.9] * 40, sign=1, q=0.1)["sharpe"] is None
    never_on = random_filter_benchmark(_returns(40), [False] * 40, n=3)
    assert never_on["real_sharpe"] is None
    assert never_on["p_value"] == 1.0  # None ranks as 0.0: random timing does equally well
    # a one-observation series has no standard deviation either
    assert hft_stats.sharpe([0.1], 252) is None and hft_stats.sortino([-0.1], 252) is None


def test_threshold_selection_ranks_a_flat_filter_as_zero_but_reports_none() -> None:
    r = _returns(80)
    score = [i / 80 for i in range(80)]
    chosen = select_threshold(r, score, qs=[0.5, 0.999], signs=(1,))
    curve = chosen["curve"]
    assert curve["sharpe"][1] is None  # q = 0.999: never in the market
    assert curve["smoothed"][1] == pytest.approx(
        (_rank_zero(curve["sharpe"][0]) + 0.0) / 2.0
    )  # undefined ranks as 0.0 inside the plateau mean


# ------------------------------------------------------------------ Q-6 VaR / CVaR


LOSSES = [-float(k) for k in range(1, 51)]  # returns -1 .. -50, i.e. losses 1..50


def test_var_cvar_worked_example_losses_1_to_50_at_95() -> None:
    assert va.value_at_risk(LOSSES, 0.95) == 48.0  # ceil(0.95 * 50) = 48th smallest loss
    assert va.conditional_value_at_risk(LOSSES, 0.95) == pytest.approx(49.2)
    # the interpolated (type-7) quantile would say 47.55 and the mean of the worst three 49.0
    assert va.conditional_value_at_risk(LOSSES, 0.95) >= va.value_at_risk(LOSSES, 0.95)


def test_every_historical_var_entry_point_gives_the_same_number() -> None:
    assert historical_var(LOSSES, 0.95) == va.value_at_risk(LOSSES, 0.95)
    assert historical_cvar(LOSSES, 0.95) == pytest.approx(
        va.conditional_value_at_risk(LOSSES, 0.95)
    )
    assert rm.cvar(LOSSES, 0.95) == pytest.approx(49.2)
    # fund.risk: the rolling series of a one-asset book over the whole sample is the same VaR
    series = var_series({"A": 1.0}, {"A": LOSSES}, window=50, level=0.95)
    assert series[-1] == 48.0
    assert series[:49] == [None] * 49


def test_var_cvar_agree_with_the_mean_of_the_tail_when_level_times_t_is_integral() -> None:
    returns = [-float(k) for k in range(1, 101)]  # 100 losses
    assert va.value_at_risk(returns, 0.95) == 95.0
    assert va.conditional_value_at_risk(returns, 0.95) == pytest.approx(
        statistics.fmean([95.0, 96.0, 97.0, 98.0, 99.0, 100.0][1:])
    )
    assert va.value_at_risk([], 0.95) is None and va.conditional_value_at_risk([], 0.95) is None
    with pytest.raises(ValueError):
        va.value_at_risk(returns, 1.0)


def test_var_never_exceeds_cvar_for_random_samples() -> None:
    rng = random.Random(2)
    for n in (7, 33, 250):
        sample = [rng.gauss(0.0, 0.02) for _ in range(n)]
        for level in (0.5, 0.9, 0.95, 0.99):
            var = va.value_at_risk(sample, level)
            assert va.conditional_value_at_risk(sample, level) >= var - 1e-12


# ------------------------------------------------------------------ Q-7 PSR / DSR helpers


def test_psr_and_dsr_take_raw_returns_and_use_non_excess_kurtosis() -> None:
    r = _returns(250, seed=9)
    sr, skew = va.sharpe_ratio(r, 1), va.skewness(r)
    kurt = va.excess_kurtosis(r) + 3.0
    assert va.kurtosis(r) == pytest.approx(kurt)
    assert va.psr(r) == pytest.approx(va.probabilistic_sharpe_ratio(sr, 0.0, len(r), skew, kurt))
    assert va.psr(r, 0.02) == pytest.approx(
        va.probabilistic_sharpe_ratio(sr, 0.02, len(r), skew, kurt)
    )
    assert va.dsr(r, 20, 0.0004) == pytest.approx(
        va.deflated_sharpe_ratio(sr, len(r), skew, kurt, 20, 0.0004)
    )
    # feeding the excess figure by hand is a different (wrong) number: the helper cannot do it
    wrong = va.probabilistic_sharpe_ratio(sr, 0.0, len(r), skew, kurt - 3.0)
    assert va.psr(r) != pytest.approx(wrong, abs=1e-12)
    assert va.dsr(r, 1, 0.0) == pytest.approx(va.psr(r))
    assert va.psr([0.01, 0.02, -0.01]) is None  # too short for a kurtosis
    assert va.psr([0.01] * 10) is None and va.dsr([0.01] * 10, 5, 0.1) is None


def test_audit_labels_the_dsr_approximation_and_accepts_a_real_sr_variance() -> None:
    days = [date(2026, 1, 1) + timedelta(days=i) for i in range(250)]
    table = Table({"date": days, "return": _returns(250, seed=4)}, name="returns")
    approx = audit(returns=table, n_trials=25)
    real = audit(returns=table, n_trials=25, sr_variance=0.0004)
    assert approx.value("dsr_basis") == "approximation"
    assert any("approximation" in note for note in approx.notes)
    assert real.value("dsr_basis") == "supplied"
    assert not any("approximation" in note for note in real.notes)
    assert real.value("dsr") == pytest.approx(va.dsr(_returns(250, seed=4), 25, 0.0004))
    assert real.value("dsr") != pytest.approx(approx.value("dsr"), abs=1e-9)
    zero = audit(returns=table, n_trials=25, sr_variance=0.0)
    assert zero.value("dsr") == pytest.approx(zero.value("psr"))
    with pytest.raises(ValueError, match="sr_variance"):
        audit(returns=table, sr_variance=-1.0)


# ------------------------------------------------------------------ Q-12 durable Holdout


def _holdout_inputs(n: int = 120) -> tuple[list[float], list[float], list[int]]:
    rng = random.Random(1)
    return _returns(n), [rng.random() for _ in range(n)], list(range(n))


def test_holdout_without_a_store_is_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validation, "_USED", {})
    r, score, ts = _holdout_inputs()
    first = Holdout(r, score, ts, start=80)
    first.evaluate(sign=1, q=0.5)
    with pytest.raises(HoldoutUsedError):
        Holdout(r, score, ts, start=80).evaluate(sign=1, q=0.5)
    monkeypatch.setattr(validation, "_USED", {})  # a restarted process
    assert not Holdout(r, score, ts, start=80).used


def test_holdout_with_a_store_survives_a_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(validation, "_USED", {})
    r, score, ts = _holdout_inputs()
    store = tmp_path / "nested" / "holdout.sqlite"
    first = Holdout(r, score, ts, start=80, store=store)
    assert not first.used and first.result is None
    result = first.evaluate(sign=1, q=0.5)
    assert store.exists()
    monkeypatch.setattr(validation, "_USED", {})  # new process: memory is gone, the file is not
    again = Holdout(r, score, ts, start=80, store=store)
    assert again.used and again.result == result
    with pytest.raises(HoldoutUsedError):
        again.evaluate(sign=-1, q=0.3)  # other parameters do not buy a second look
    # other data or another start is a different holdout
    assert not Holdout(r, score, ts, start=81, store=store).used
    assert not Holdout(r, score, ts, start=80, store=tmp_path / "other.sqlite").used


def test_holdout_identity_excludes_score_and_warmup(monkeypatch, tmp_path):
    monkeypatch.setattr(validation, "_USED", {})
    r, score, ts = _holdout_inputs()
    store = tmp_path / "holdout.sqlite"
    Holdout(r, score, ts, start=80, store=store).evaluate(sign=1, q=0.5)
    validation._USED.clear()
    changed = Holdout(r[20:], [1 - s for s in score[20:]], ts[20:], start=60, store=store)
    assert changed.used and changed.result is None
    with pytest.raises(HoldoutUsedError):
        changed.evaluate(sign=1, q=0.5)
    assert not Holdout(r, score, [t + 120 for t in ts], start=80, store=store).used


def test_holdout_store_may_sit_next_to_a_study_database(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(validation, "_USED", {})
    study = Study.open("h", path=tmp_path / "study.db")
    r, score, ts = _holdout_inputs()
    Holdout(r, score, ts, start=80, store=study).evaluate(sign=1, q=0.5)
    assert (tmp_path / "study.db.holdout.sqlite").exists()
    monkeypatch.setattr(validation, "_USED", {})
    assert Holdout(r, score, ts, start=80, store=study).used


def test_two_processes_racing_for_the_same_holdout_cannot_both_win(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(validation, "_USED", {})
    r, score, ts = _holdout_inputs()
    store = tmp_path / "h.sqlite"
    a = Holdout(r, score, ts, start=80, store=store)
    b = Holdout(r, score, ts, start=80, store=store)
    assert not a.used and not b.used  # both looked before either evaluated
    a.evaluate(sign=1, q=0.5)
    monkeypatch.setattr(validation, "_USED", {})
    with pytest.raises(HoldoutUsedError):
        b.evaluate(sign=1, q=0.5)


# ------------------------------------------------------------------ Q-13 forecast alignment


# losses 1, 5, 1, 1, 5, 1; the forecast made through t is stamped at index t
RET = [-1.0, -5.0, -1.0, -1.0, -5.0, -1.0]
VAR = [4.0, 4.0, 1.0, 4.0, 4.0, 1.0]


def test_align_forecasts_pairs_the_forecast_through_t_with_the_next_return() -> None:
    returns, var = align_forecasts(RET, VAR)
    assert returns == RET[1:] and var == VAR[:-1]
    with pytest.raises(ValueError, match="equal length"):
        align_forecasts(RET, VAR[:-1])
    with pytest.raises(ValueError, match="at least two"):
        align_forecasts([-1.0], [1.0])


def test_violation_series_shifts_forecasts_made_through_t() -> None:
    assert violation_series(RET, VAR) == [0, 1, 0, 0, 1, 0]  # positional pairing
    assert violation_series(RET, VAR, forecasts_through_t=True) == [1, 0, 0, 1, 0]
    manual = violation_series(*align_forecasts(RET, VAR))
    assert violation_series(RET, VAR, forecasts_through_t=True) == manual
    counted = count_violations(RET, VAR, 0.9, forecasts_through_t=True)
    assert (counted.n, counted.violations) == (5, 2)
    gaps = [None, 4.0, 1.0, 4.0, None, 1.0]
    assert violation_series(RET, gaps, forecasts_through_t=True) == [0, 0, 1]  # None is skipped


def test_backtest_report_with_forecasts_through_t_equals_the_manual_shift() -> None:
    rng = random.Random(8)
    returns = [rng.gauss(0.0, 0.01) for _ in range(300)]
    var = [0.02 + 0.005 * rng.random() for _ in range(300)]
    es = [v * 1.25 for v in var]
    sigma = [0.01] * 300
    shifted_r, shifted_v = align_forecasts(returns, var)
    shifted_e = align_forecasts(returns, es)[1]
    shifted_s = align_forecasts(returns, sigma)[1]
    kwargs = {"n_sims": 50, "n_boot": 50, "seed": 3}
    manual = backtest_report(shifted_r, shifted_v, 0.95, es=shifted_e, sigma=shifted_s, **kwargs)
    flagged = backtest_report(
        returns, var, 0.95, es=es, sigma=sigma, forecasts_through_t=True, **kwargs
    )
    assert flagged == manual
    assert flagged.counts.n == 299


def test_study_and_rl_moments_are_the_analytics_moments() -> None:
    from vietquant.research.study import _moments as study_moments
    from vietquant.rl.validation import _moments as rl_moments

    r = _returns(200, seed=12)
    expected = (va.sharpe_ratio(r, 1), va.skewness(r), va.kurtosis(r))
    assert study_moments(r) == pytest.approx(expected)
    assert rl_moments(r) == pytest.approx(expected)
    # the trial table stores numbers: a flat series is the normal-flat triple
    assert study_moments([0.01] * 20) == (0.0, 0.0, 3.0)
    assert rl_moments([0.01] * 20) == (0.0, 0.0, 3.0)
