"""Tests for ``vietquant.fund.performance``.

Oracles H1-H9 (hand arithmetic re-verified in the comments), then cross-checks against R
PerformanceAnalytics 2.1.0 (R 4.6.2; ``Return.Geltner``, ``SmoothingIndex``/``arima(method="ML")``,
``UlcerIndex``, ``PainIndex``, ``PainRatio``, ``MartinRatio``, ``CalmarRatio``, ``SterlingRatio``,
``Omega``, ``CDD(method="average")``, ``BurkeRatio``), invariants, causality and rejected input.
"""

from __future__ import annotations

import math
import random
import statistics
from datetime import date

import pytest

from vietquant import analytics
from vietquant.core.domain import NS_PER_SECOND
from vietquant.fund.performance import (
    GLOFit,
    burke_from_drawdowns,
    burke_ratio,
    calmar_36m,
    cdar,
    drawdown_depths,
    drawdown_report,
    fit_glo,
    geltner_unsmooth,
    glo_unsmooth,
    lo_eta,
    lo_sharpe,
    lo_sharpe_bootstrap_se,
    monthly_return_table,
    okunev_white_unsmooth,
    omega_curve,
    pain_index,
    pain_ratio,
    rolling_performance,
    smoothing_adjusted_sharpe,
    sterling_ratio,
)
from vietquant.stats.acf import acf


def _series_a() -> list[float]:
    """60 monthly returns: random.Random(7), 0.006 + 0.03 * gauss, rounded to 6 dp."""
    rng = random.Random(7)
    return [round(0.006 + 0.03 * rng.gauss(0, 1), 6) for _ in range(60)]


def _smoothed(seed: int, n: int, theta: tuple[float, ...], mu: float = 0.007, sd: float = 0.03):
    rng = random.Random(seed)
    true = [mu + sd * rng.gauss(0, 1) for _ in range(n)]
    obs = [sum(theta[j] * true[t - j] for j in range(len(theta)) if t - j >= 0) for t in range(n)]
    return true, obs


def _from_wealth(wealth: list[float]) -> list[float]:
    prev = [1.0, *wealth[:-1]]
    return [w / p - 1.0 for w, p in zip(wealth, prev, strict=True)]


# --------------------------------------------------------------------------- oracles H1-H9


def test_h1_h2_smoothing_index_and_sharpe_correction() -> None:
    third = 1.0 / 3.0
    equal = GLOFit((third, third, third), (1.0, 1.0), 0.0, 1.0, 0.0, 100, True, (False, False))
    assert equal.smoothing_index == pytest.approx(1.0 / 3.0, abs=1e-15)  # H1: 3 * (1/3)^2
    assert smoothing_adjusted_sharpe(1.0, equal.smoothing_index) == pytest.approx(
        1.0 / math.sqrt(3.0), abs=1e-15
    )  # observed SR overstates by sqrt(3) = 1.7320508
    none = GLOFit((1.0, 0.0, 0.0), (0.0, 0.0), 0.0, 1.0, 0.0, 100, True, (True, True))
    assert none.smoothing_index == 1.0  # H2
    with pytest.raises(ValueError, match="smoothing_index"):
        smoothing_adjusted_sharpe(1.0, 0.0)


def test_h3_h4_lo_eta() -> None:
    rho = [0.3**k for k in range(1, 12)]
    # sum_{k=1}^{11} (12-k) 0.3^k = 4.530612...; den = sqrt(12 + 2*4.530612) = 4.589...
    assert sum((12 - k) * 0.3**k for k in range(1, 12)) == pytest.approx(4.530612, abs=1e-6)
    eta = lo_eta(rho, 12)
    assert eta == pytest.approx(2.6148, abs=5e-5)
    assert eta / math.sqrt(12) == pytest.approx(0.7548, abs=5e-5)
    assert lo_eta([0.0] * 11, 12) == pytest.approx(math.sqrt(12.0), abs=1e-14)  # H4: iid
    assert lo_eta([0.0] * 3, 4) == pytest.approx(2.0, abs=1e-15)


def test_h5_omega() -> None:
    r = [0.04, -0.02, 0.01, -0.03, 0.02]
    # gains 0.04 + 0.01 + 0.02 = 0.07; losses 0.02 + 0.03 = 0.05 -> 1.4
    assert omega_curve(r, [0.0])[0] == pytest.approx(1.4, abs=1e-12)
    curve = omega_curve(r, [-0.05, 0.0, 0.01, 0.1])
    assert curve[0] is None  # nothing below -5%
    # L = 0.01: gains 0.03 + 0.01 = 0.04; losses 0.03 (-0.02) + 0.04 (-0.03) = 0.07
    assert curve[2] == pytest.approx(0.04 / 0.07, abs=1e-12)
    assert curve[3] == pytest.approx(0.0, abs=1e-15)  # no gains above 10%


def test_h6_ulcer_and_pain_on_price_path() -> None:
    prices = [100.0, 110.0, 99.0, 104.5, 110.0, 121.0]
    returns = [prices[i] / prices[i - 1] - 1.0 for i in range(1, len(prices))]
    dd = drawdown_depths(returns, include_start=True)
    assert dd == pytest.approx([0.0, 0.0, 0.10, 0.05, 0.0, 0.0], abs=1e-12)
    ulcer_pct = 100.0 * math.sqrt(sum(d * d for d in dd) / len(dd))
    assert ulcer_pct == pytest.approx(4.5644, abs=5e-5)  # sqrt((100+25)/6)
    assert 100.0 * pain_index(returns, include_start=True) == pytest.approx(2.5, abs=1e-12)  # 15/6
    # five-return convention (analytics / R): sqrt(125/5) = 5%, pain 15/5 = 3%
    assert analytics.ulcer_index(returns) == pytest.approx(0.05, abs=1e-12)
    assert pain_index(returns) == pytest.approx(0.03, abs=1e-12)


def test_h7_cdar_and_r_cdd() -> None:
    dd = [0.0, 0.0, 0.02, 0.05, 0.10, 0.08, 0.03, 0.0, 0.0, 0.01]
    returns = _from_wealth([1.0 - d for d in dd])
    assert drawdown_depths(returns) == pytest.approx(dd, abs=1e-12)
    # alpha 0.8 -> worst 20% = 2 observations = (0.10 + 0.08) / 2
    assert cdar(returns, 0.8) == pytest.approx(0.09, abs=1e-12)
    # R PerformanceAnalytics 2.1.0: CDD(xts(returns), p = 0.8, method = "average") = 0.09
    assert cdar(returns, 0.8) == pytest.approx(0.09, abs=1e-12)
    # fractional tail: alpha 0.85 -> 1.5 obs = (0.10 + 0.5 * 0.08) / 1.5
    assert cdar(returns, 0.85) == pytest.approx((0.10 + 0.5 * 0.08) / 1.5, abs=1e-12)
    assert cdar(returns, 0.0) == pytest.approx(sum(dd) / 10, abs=1e-12)


def test_h8_calmar_and_sterling() -> None:
    # annual periods: -20% then +56.8% -> wealth 1.2544 over 2 years, CAGR 12%, max DD 20%
    returns = [-0.2, 1.2544 / 0.8 - 1.0]
    assert analytics.calmar_ratio(returns, 1) == pytest.approx(0.6, abs=1e-12)  # 12 / 20
    assert sterling_ratio(returns, 1) == pytest.approx(0.4, abs=1e-12)  # 12 / (20 + 10)
    assert sterling_ratio(returns, 1, constant=0.0) == pytest.approx(0.6, abs=1e-12)


def test_h9_burke() -> None:
    # D = (10%, 5%), R - rf = 8%: sqrt((0.01 + 0.0025) / 2) = 0.0790569 -> 1.0119
    assert burke_from_drawdowns(0.08, [0.10, 0.05], "rms") == pytest.approx(1.0119, abs=1e-4)
    assert burke_from_drawdowns(0.08, [0.10, 0.05], "classic") == pytest.approx(
        0.08 / math.sqrt(0.0125), abs=1e-12
    )
    assert burke_from_drawdowns(0.08, [0.10, 0.05], "modified", 36) == pytest.approx(
        0.08 / math.sqrt(0.0125) * 6.0, abs=1e-12
    )
    assert burke_from_drawdowns(0.08, [], "classic") is None


# --------------------------------------------------------------------------- GLO MLE


def test_glo_matches_r_arima_and_smoothing_index() -> None:
    _, obs = _smoothed(11, 180, (0.55, 0.30, 0.15), mu=0.008)
    fit = fit_glo(obs, estimate_mean=False)
    # R 4.6.2 / PerformanceAnalytics 2.1.0: SmoothingIndex(obs, verbose = TRUE) ->
    #   SmoothingIndex 0.384751417409, Thetas (0.501561213286, 0.316178913535, 0.182259873178)
    assert fit.smoothing_index == pytest.approx(0.384751417409, abs=2e-5)
    assert fit.thetas == pytest.approx((0.501561213286, 0.316178913535, 0.182259873178), abs=2e-5)
    assert sum(fit.thetas) == pytest.approx(1.0, abs=1e-12)
    # R arima(obs, order = c(0, 0, 2), method = "ML"): ma1 0.63043771, ma2 0.363493443,
    #   intercept 0.012780824, sigma^2 0.000302212228, loglik 473.72
    ml = fit_glo(obs)
    assert ml.ma_coefficients == pytest.approx((0.63043771, 0.363493443), abs=2e-5)
    assert ml.mean == pytest.approx(0.012780824, abs=2e-6)
    assert ml.sigma_eta**2 == pytest.approx(0.000302212228, rel=1e-4)
    assert ml.log_likelihood == pytest.approx(473.72, abs=0.01)
    assert ml.converged and not any(ml.at_bound)
    assert ml.true_sigma == pytest.approx(ml.sigma_eta / ml.thetas[0], abs=1e-15)


def test_glo_converged_flag_reflects_the_optimiser_not_the_objective(monkeypatch) -> None:
    from vietquant.fund import performance
    from vietquant.numerics.optimize import nelder_mead

    _, obs = _smoothed(11, 180, (0.55, 0.30, 0.15), mu=0.008)
    assert fit_glo(obs).converged
    # a three-iteration budget leaves every simplex open although the objective is finite
    monkeypatch.setattr(
        performance, "nelder_mead", lambda f, x0, **kw: nelder_mead(f, x0, **{**kw, "max_iter": 3})
    )
    assert not fit_glo(obs).converged


def test_glo_recovers_theta_on_seeded_smoothed_series() -> None:
    true, obs = _smoothed(5, 600, (0.6, 0.3, 0.1))
    fit = fit_glo(obs)
    assert fit.thetas == pytest.approx((0.6, 0.3, 0.1), abs=0.05)
    assert fit.smoothing_index == pytest.approx(0.46, abs=0.04)  # 0.36 + 0.09 + 0.01
    # unsmoothing restores the true volatility (up to estimation error) and keeps the mean
    un = glo_unsmooth(obs, fit)
    sd = lambda v: math.sqrt(sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1))  # noqa: E731
    assert sd(un) / sd(true) == pytest.approx(1.0, abs=0.12)
    assert sd(obs) < 0.75 * sd(un)
    assert sum(un) / len(un) == pytest.approx(sum(obs) / len(obs), abs=0.003)


def test_glo_unsmooth_inverts_exact_filter() -> None:
    mu = 0.01
    rng = random.Random(3)
    true = [mu + 0.02 * rng.gauss(0, 1) for _ in range(80)]
    theta = (0.5, 0.3, 0.2)
    padded = [mu, mu, *true]
    obs = [sum(theta[j] * padded[t + 2 - j] for j in range(3)) for t in range(80)]
    fit = GLOFit(theta, (0.6, 0.4), mu, 0.01, 0.0, 80, True, (False, False))
    assert glo_unsmooth(obs, fit) == pytest.approx(true, abs=1e-12)


def test_glo_equal_weight_boundary_is_representable() -> None:
    true, obs = _smoothed(21, 400, (1 / 3, 1 / 3, 1 / 3), sd=0.02)
    fit = fit_glo(obs)
    assert fit.smoothing_index == pytest.approx(1.0 / 3.0, abs=0.06)
    assert all(t >= 0.0 for t in fit.thetas)
    assert true  # series generated


def test_glo_no_smoothing_gives_index_near_one() -> None:
    rng = random.Random(9)
    iid = [0.005 + 0.03 * rng.gauss(0, 1) for _ in range(300)]
    fit = fit_glo(iid)
    assert fit.smoothing_index > 0.85 and fit.thetas[0] > 0.9  # no smoothing: th0 -> 1


# --------------------------------------------------------------------------- Geltner / Okunev-White


def test_geltner_matches_r_return_geltner() -> None:
    _, obs = _smoothed(11, 180, (0.55, 0.30, 0.15), mu=0.008)
    out = geltner_unsmooth(obs)
    # R PerformanceAnalytics 2.1.0 Return.Geltner(xts(obs)): [NA, 0.016676069524345,
    #   0.039014214280868, 0.000207458415379, -0.034037827917894, -0.001820922364170],
    #   sum 2.37577989541
    assert out[0] == obs[0]
    assert out[1:6] == pytest.approx(
        [
            0.016676069524345,
            0.039014214280868,
            0.000207458415379,
            -0.034037827917894,
            -0.001820922364170,
        ],
        abs=1e-12,
    )
    assert sum(out[1:]) == pytest.approx(2.37577989541, abs=1e-9)
    c = acf(obs, 1)[1]
    assert out[2] == pytest.approx((obs[2] - c * obs[1]) / (1.0 - c), abs=1e-15)
    assert geltner_unsmooth(obs, rho=0.0) == pytest.approx(obs, abs=1e-15)
    assert abs(acf(out[1:], 1)[1]) < abs(acf(obs, 1)[1])


def test_okunev_white_reduces_serial_correlation() -> None:
    rng = random.Random(14)
    x, prev = [], 0.0
    for _ in range(500):
        prev = 0.6 * prev + 0.02 * rng.gauss(0, 1)
        x.append(prev)
    r = acf(x, 4)
    out = okunev_white_unsmooth(x, order=1)
    # stage 1 on an AR(1)-like series: c solves c^2 a1 - (1 + a2) c + a1 = 0, |c| <= 1
    disc = (1 + r[2]) ** 2 - 4 * r[1] ** 2
    roots = [((1 + r[2]) + s * math.sqrt(disc)) / (2 * r[1]) for s in (-1, 1)]
    c = min((v for v in roots if abs(v) <= 1.0), key=abs)
    assert out[0] == x[0]
    assert out[1] == pytest.approx((x[1] - c * x[0]) / (1 - c), abs=1e-15)
    assert abs(acf(out, 1)[1]) < 0.3 * abs(r[1])
    out2 = okunev_white_unsmooth(x, order=2, iterations=2)
    assert abs(acf(out2, 2)[2]) < abs(r[2])
    with pytest.raises(ValueError, match="order"):
        okunev_white_unsmooth(x, order=0)


# --------------------------------------------------------------------------- Lo (2002)


def test_lo_sharpe_composition_and_iid_limit() -> None:
    a = _series_a()
    res = lo_sharpe(a, 12, 0.001)
    ex = [v - 0.001 for v in a]
    m = sum(ex) / len(ex)
    sd = math.sqrt(sum((v - m) ** 2 for v in ex) / (len(ex) - 1))
    assert res.sharpe_period == pytest.approx(m / sd, abs=1e-12)
    assert res.eta == pytest.approx(lo_eta(acf(ex, 11)[1:], 12), abs=1e-12)
    assert res.annualised == pytest.approx(res.eta * res.sharpe_period, abs=1e-12)
    assert res.naive == pytest.approx(math.sqrt(12) * res.sharpe_period, abs=1e-12)
    assert res.se == pytest.approx(
        res.eta * math.sqrt((1 + res.sharpe_period**2 / 2) / 60), abs=1e-12
    )
    assert len(res.autocorrelations) == 11 and res.n_obs == 60
    # positive serial correlation lowers the annualised Sharpe below sqrt(q) * SR
    _, smooth = _smoothed(4, 240, (0.5, 0.3, 0.2), mu=0.01, sd=0.02)
    sm = lo_sharpe(smooth, 12)
    assert sm.autocorrelations[0] > 0.3 and sm.annualised < 0.9 * sm.naive
    rf_series = [0.001] * 60
    assert lo_sharpe(a, 12, rf_series).annualised == pytest.approx(res.annualised, abs=1e-12)


def test_lo_bootstrap_se_is_seeded_and_close_to_asymptotic_order() -> None:
    a = _series_a()
    s1 = lo_sharpe_bootstrap_se(a, 12, n_boot=120, block_length=3, seed=1)
    s2 = lo_sharpe_bootstrap_se(a, 12, n_boot=120, block_length=3, seed=1)
    assert s1 == s2 and s1 > 0.0
    assert s1 == pytest.approx(lo_sharpe(a, 12).se, rel=0.6)


# --------------------------------------------------------------------------- R cross-checks


def test_drawdown_family_matches_r_performanceanalytics() -> None:
    a = _series_a()
    # R 4.6.2 / PerformanceAnalytics 2.1.0 on xts(a, monthly): UlcerIndex 0.0462596769769,
    # PainIndex 0.0316745103306, PainRatio 1.79612297379, MartinRatio 1.22982518267,
    # CalmarRatio 0.494659039462, SterlingRatio 0.264597021893, SterlingRatio(excess = .05)
    # 0.344772509186, Omega(L = 0) 1.59814661859, Omega(L = .01) 0.608911197708,
    # Return.annualized 0.0568913156884, CDD(p = .95 / .80, method = "average") 0.108145350654 /
    # 0.0871665381618, maxDrawdown 0.115011171635
    assert analytics.ulcer_index(a) == pytest.approx(0.0462596769769, abs=1e-12)
    assert pain_index(a) == pytest.approx(0.0316745103306, abs=1e-12)
    assert pain_ratio(a, 12) == pytest.approx(1.79612297379, abs=1e-9)
    assert analytics.ulcer_performance_index(a, 12) == pytest.approx(1.22982518267, abs=1e-9)
    assert analytics.calmar_ratio(a, 12) == pytest.approx(0.494659039462, abs=1e-9)
    assert sterling_ratio(a, 12) == pytest.approx(0.264597021893, abs=1e-9)
    assert sterling_ratio(a, 12, constant=0.05) == pytest.approx(0.344772509186, abs=1e-9)
    assert omega_curve(a, [0.0, 0.01]) == pytest.approx([1.59814661859, 0.608911197708], abs=1e-9)
    assert analytics.annualized_return(a, 12) == pytest.approx(0.0568913156884, abs=1e-12)
    assert cdar(a, 0.95) == pytest.approx(0.108145350654, abs=1e-9)
    assert cdar(a, 0.80) == pytest.approx(0.0871665381618, abs=1e-9)
    assert max(drawdown_depths(a)) == pytest.approx(0.115011171635, abs=1e-12)


def test_burke_matches_r_when_each_loss_is_recovered_by_next_gain() -> None:
    b = [0.02, -0.05, 0.06, 0.01, -0.03, 0.04, 0.02, -0.02, 0.03, 0.015, -0.01, 0.02]
    # R PerformanceAnalytics 2.1.0 BurkeRatio(xts(b)) 1.67151691683; modified = TRUE 5.79030445131;
    # Rf = 0.02 -> 1.35126060922 (drawdowns -5%, -3%, -2%, -1%, each recovered by the next gain)
    assert burke_ratio(b, 12) == pytest.approx(1.67151691683, abs=1e-9)
    assert burke_ratio(b, 12, variant="modified") == pytest.approx(5.79030445131, abs=1e-9)
    assert burke_ratio(b, 12, risk_free=0.02) == pytest.approx(1.35126060922, abs=1e-9)
    assert burke_ratio(b, 12, n_drawdowns=1) == pytest.approx(
        analytics.annualized_return(b, 12) / 0.05, abs=1e-9
    )


# --------------------------------------------------------------------------- drawdown variants


def test_calmar_36m_window() -> None:
    a = _series_a()
    assert calmar_36m(a[:30]) is None
    assert calmar_36m(a, 12) == pytest.approx(analytics.calmar_ratio(a[-36:], 12), abs=1e-15)
    assert calmar_36m(a, 12, window=24) == pytest.approx(
        analytics.calmar_ratio(a[-24:], 12), abs=1e-15
    )
    assert calmar_36m([0.01] * 40) is None  # no drawdown


def test_sterling_average_annual_variant() -> None:
    returns = [-0.1, 0.3, -0.2, 0.4]
    # blocks of 2 from the end: [-0.2, 0.4] -> 20%; [-0.1, 0.3] -> 10%; mean 15%
    cagr = (0.9 * 1.3 * 0.8 * 1.4) ** 0.5 - 1.0
    got = sterling_ratio(returns, 2, variant="average_annual")
    assert got == pytest.approx(cagr / (0.15 + 0.10), abs=1e-12)
    # one block: its CAGR is that of [-0.2, 0.4] over one year
    assert sterling_ratio(returns, 2, variant="average_annual", years=1) == pytest.approx(
        (0.8 * 1.4 - 1.0) / (0.20 + 0.10), abs=1e-12
    )
    assert sterling_ratio(returns, 8, variant="average_annual") is None  # no complete block
    assert sterling_ratio(returns, 2, risk_free=0.01) == pytest.approx(
        (cagr - 0.01) / (max(drawdown_depths(returns)) + 0.10), abs=1e-12
    )


def test_sterling_average_annual_takes_cagr_over_the_same_years() -> None:
    # two strong years, then three flat-to-losing years: the 3-year Sterling must be negative
    returns = [0.03] * 24 + [0.01, -0.01] * 18
    cagr_3y = 0.9999**6 - 1.0  # (1.01 * 0.99) ** 18 compounded over 3 years
    depth = 1.0 - 0.9999**6 / 1.01  # each 12-month block peaks at 1.01, ends at 0.9999**6
    got = sterling_ratio(returns, 12, variant="average_annual")
    assert got == pytest.approx(cagr_3y / (depth + 0.10), abs=1e-12)  # -0.0054288
    assert got < 0.0


def test_calmar_36m_uses_three_years_of_any_frequency() -> None:
    daily = [0.01] * 300 + [-0.05] + [0.001] * 755  # the last 756 days: -5% then a recovery
    cagr = (0.95 * 1.001**755) ** (252 / 756) - 1.0
    assert calmar_36m(daily, 252) == pytest.approx(cagr / 0.05, rel=1e-12)
    assert drawdown_report(daily, 252).calmar_36m == pytest.approx(cagr / 0.05, rel=1e-12)
    assert calmar_36m(daily[-755:], 252) is None  # under 3 years of days


def test_drawdown_report_collects_every_variant() -> None:
    a = _series_a()
    rep = drawdown_report(a, 12, risk_free=0.02, cdar_alpha=0.9)
    assert rep.cagr == pytest.approx(analytics.annualized_return(a, 12), abs=1e-15)
    assert rep.max_drawdown == pytest.approx(0.115011171635, abs=1e-9)
    assert rep.calmar == pytest.approx(0.494659039462, abs=1e-9)
    assert rep.sterling_max_drawdown == pytest.approx(
        (rep.cagr - 0.02) / (rep.max_drawdown + 0.10), abs=1e-12
    )
    assert rep.burke_rms is not None and rep.burke_classic is not None
    assert rep.burke_rms >= rep.burke_classic  # sqrt(n_d) >= 1
    assert rep.cdar == pytest.approx(cdar(a, 0.9), abs=1e-15) and rep.cdar_alpha == 0.9
    assert rep.pain_index <= rep.ulcer_index  # mean <= rms
    assert rep.cdar >= rep.pain_index and rep.cdar <= rep.max_drawdown


def test_pain_ratio_none_without_drawdown() -> None:
    assert pain_ratio([0.01, 0.02, 0.03]) is None
    assert pain_index([0.01, 0.02]) == 0.0


# --------------------------------------------------------------------------- rolling and table


def test_rolling_performance_matches_window_functions_and_is_causal() -> None:
    a = _series_a()
    roll = rolling_performance(a, 12, 12, 0.02, extra={"worst": lambda w: min(w)})
    assert all(roll[k][:11] == [None] * 11 for k in roll)
    t = 40
    w = a[t - 11 : t + 1]
    assert roll["annual_return"][t] == pytest.approx(analytics.annualized_return(w, 12), abs=1e-15)
    assert roll["volatility"][t] == pytest.approx(analytics.annualized_volatility(w, 12), abs=1e-15)
    excess = [r - 0.02 / 12 for r in w]  # the annual 2% split evenly across months
    sharpe = statistics.mean(excess) / statistics.stdev(excess) * math.sqrt(12)
    assert roll["sharpe"][t] == pytest.approx(sharpe, rel=1e-12)
    assert roll["max_drawdown"][t] == pytest.approx(max(drawdown_depths(w)), abs=1e-15)
    assert roll["worst"][t] == min(w)
    bumped = a[: t + 1] + [x + 0.5 for x in a[t + 1 :]]  # perturb strictly after t
    again = rolling_performance(bumped, 12, 12, 0.02, extra={"worst": lambda w: min(w)})
    for key in roll:
        assert again[key][: t + 1] == roll[key][: t + 1]
    with pytest.raises(ValueError, match="collides"):
        rolling_performance(a, 12, extra={"sharpe": lambda w: 0.0})


def test_monthly_return_table_compounds_and_pads() -> None:
    def ns(y: int, m: int, d: int) -> int:
        return (date(y, m, d) - date(1970, 1, 1)).days * 86_400 * NS_PER_SECOND

    stamps = [ns(2019, 11, 29), ns(2019, 12, 31), ns(2020, 1, 15), ns(2020, 1, 31), ns(2020, 3, 31)]
    rets = [0.02, -0.01, 0.01, 0.02, 0.05]
    rows = monthly_return_table(stamps, rets)
    assert [r.year for r in rows] == [2019, 2020]
    assert rows[0].months[10] == 0.02 and rows[0].months[11] == -0.01
    assert rows[0].months[:10] == (None,) * 10
    assert rows[0].year_total == pytest.approx(1.02 * 0.99 - 1.0, abs=1e-15)
    assert rows[1].months[0] == pytest.approx(1.01 * 1.02 - 1.0, abs=1e-15)  # two Jan returns
    assert rows[1].months[1] is None and rows[1].months[2] == 0.05
    assert rows[1].year_total == pytest.approx(1.01 * 1.02 * 1.05 - 1.0, abs=1e-15)
    by_date = monthly_return_table(
        [
            date(2019, 11, 29),
            date(2019, 12, 31),
            date(2020, 1, 15),
            date(2020, 1, 31),
            date(2020, 3, 31),
        ],
        rets,
    )
    assert by_date == rows
    # total compounds to the product of all returns
    total = 1.0
    for r in rows:
        total *= 1.0 + r.year_total
    assert total == pytest.approx(math.prod(1.0 + r for r in rets), abs=1e-15)


# --------------------------------------------------------------------------- rejected input


def test_rejected_inputs() -> None:
    a = _series_a()
    with pytest.raises(ValueError, match="order"):
        fit_glo(a, order=0)
    with pytest.raises(ValueError, match="at least"):
        fit_glo(a[:5])
    with pytest.raises(ValueError, match="above -1"):
        drawdown_depths([0.01, -1.0])
    with pytest.raises(ValueError, match="finite"):
        pain_index([0.01, float("nan")])
    with pytest.raises(ValueError, match="alpha"):
        cdar(a, 1.0)
    with pytest.raises(ValueError, match="q must"):
        lo_eta([0.1], 1)
    with pytest.raises(ValueError, match="rho_1"):
        lo_eta([0.1], 5)
    with pytest.raises(ValueError, match="not positive"):
        lo_eta([-0.9] * 11, 12)
    with pytest.raises(ValueError, match="zero variance"):
        lo_sharpe([0.01] * 30, 12)
    with pytest.raises(ValueError, match="variant"):
        sterling_ratio(a, 12, variant="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="variant"):
        burke_from_drawdowns(0.1, [0.1], "bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="periods_per_year"):
        sterling_ratio(a, 0)
    with pytest.raises(ValueError, match="rho"):
        geltner_unsmooth(a, rho=1.0)
    with pytest.raises(ValueError, match="equal length"):
        monthly_return_table([date(2020, 1, 31)], [0.1, 0.2])
    with pytest.raises(ValueError, match="non-decreasing"):
        monthly_return_table([date(2020, 2, 28), date(2020, 1, 31)], [0.1, 0.2])
    with pytest.raises(ValueError, match="timestamps"):
        monthly_return_table(["2020-01"], [0.1])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="window"):
        rolling_performance(a, 1)


def test_okunev_white_stage_two_uses_lag_two() -> None:
    rng = random.Random(31)
    e = [0.02 * rng.gauss(0, 1) for _ in range(4000)]
    x = [0.6 * e[t] + 0.4 * e[t - 2] for t in range(2, len(e))]  # smoothing at lag 2
    before = acf(x, 2)
    assert before[2] > 0.25 and abs(before[1]) < 0.05
    out = okunev_white_unsmooth(x, order=2)
    after = acf(out, 2)
    assert abs(after[1]) < 0.03 and abs(after[2]) < 0.03
