from __future__ import annotations

import math

import pytest

from vietquant.pointprocess.diagnostics import (
    bootstrap_ks_pvalue,
    branching_report,
    goodness_of_fit,
    kolmogorov_cdf_exact,
    ks_exp1,
    ks_pvalue,
    multivariate_residuals,
    poisson_residuals,
    qq_exp1,
    residual_ljung_box,
    time_rescaling_residuals,
)
from vietquant.pointprocess.hawkes import (
    ExpHawkes,
    SumExpHawkes,
    fit_exp_mle,
    simulate_exact,
)
from vietquant.pointprocess.multivariate import (
    MultiHawkes,
    fit_multivariate_em,
)
from vietquant.pointprocess.multivariate import (
    simulate as mv_simulate,
)


# --------------------------------------------------------------- KS distribution oracles
@pytest.mark.parametrize(
    ("n", "d", "expected", "method"),
    [
        # scipy 1.17-era scipy.stats.kstwo.sf(d, n), run in a throwaway venv (numpy 2.4.6)
        (10, 0.274, 0.3715203845434957, "exact"),
        (50, 0.1, 0.6623112704658186, "exact"),
        (140, 0.08, 0.31480749911643113, "exact"),
        (20, 0.35, 0.010754963444388532, "exact"),
        (100, 0.2, 0.0005551927327982487, "exact-tail"),
    ],
)
def test_ks_pvalue_exact_matches_scipy_kstwo(n, d, expected, method):
    p, used = ks_pvalue(n, d)
    assert used == method
    assert p == pytest.approx(expected, abs=1e-9)


def test_ks_pvalue_asymptotic_matches_scipy_within_stephens_accuracy():
    # scipy.stats.kstwo.sf(0.06, 300) = 0.221275575895042; kstwo.sf(0.045, 1000) = 0.03378304
    p300, m = ks_pvalue(300, 0.06)
    assert m == "asymptotic" and p300 == pytest.approx(0.221275575895042, abs=3e-3)
    assert ks_pvalue(1000, 0.045)[0] == pytest.approx(0.03378304014546085, abs=1e-4)


def test_kolmogorov_known_values():
    # Kolmogorov limit: Q(1.3581) = 0.05 (classical 5% critical value); n=5, D<0.3 cdf from the
    # closed form 5! * (area of the Durbin square) = 0.336 (scipy kstwo.cdf(0.3, 5)).
    n = 10_000
    assert ks_pvalue(n, 1.3581 / math.sqrt(n))[0] == pytest.approx(0.05, abs=1.5e-3)
    assert kolmogorov_cdf_exact(5, 0.3) == pytest.approx(0.336, abs=1e-12)
    # n = 1: D uniform on (1/2, 1), so P(D < d) = 2 d - 1
    assert kolmogorov_cdf_exact(1, 0.8) == pytest.approx(0.6, abs=1e-12)
    assert ks_pvalue(7, 0.0) == (1.0, "exact")


def test_ks_exp1_statistic_by_hand():
    # residuals 0.5, 1.0: F = 0.3935, 0.6321; D = max(0.5-0.3935, 0.3935-0, 1-0.6321, 0.6321-0.5)
    f1, f2 = 1 - math.exp(-0.5), 1 - math.exp(-1.0)
    expect = max(0.5 - f1, f1, 1.0 - f2, f2 - 0.5)
    res = ks_exp1([1.0, 0.5])
    assert res.statistic == pytest.approx(expect, abs=1e-14)
    assert res.n == 2


def test_qq_exp1_table():
    tab = qq_exp1([3.0, 0.1, 1.0, 2.0])
    emp = list(tab["empirical"])
    assert emp == [0.1, 1.0, 2.0, 3.0]
    theo = list(tab["theoretical"])
    assert theo == sorted(theo)
    assert theo[0] == pytest.approx(-math.log(1 - 0.125))
    # exponential(1) sample: mean of the theoretical quantiles is ~1
    assert sum(theo) / 4 == pytest.approx(1.0, abs=0.3)


# ------------------------------------------------------------------- Hawkes diagnostics
@pytest.fixture(scope="module")
def hawkes_sample():
    true = ExpHawkes.from_branching(0.5, 0.6, 2.0)
    t = simulate_exact(true, 1500.0, seed=1, burn_in=50.0)
    return true, t, 1500.0


def test_true_model_passes_ks_and_poisson_fails(hawkes_sample):
    true, t, horizon = hawkes_sample
    res = time_rescaling_residuals(true, t)
    ks = ks_exp1(res)
    assert ks.p_value > 0.05
    assert sum(res) / len(res) == pytest.approx(1.0, abs=0.08)
    pois = ks_exp1(poisson_residuals(t, horizon))
    assert pois.p_value < 1e-10
    # Ljung-Box: true-model residuals are uncorrelated, Poisson residuals are strongly clustered
    good = residual_ljung_box(res, 10)
    bad = residual_ljung_box(poisson_residuals(t, horizon), 10)
    assert good["p_value"][-1] > 0.01
    assert bad["p_value"][-1] < 1e-3


def test_fitted_model_report_and_wrong_kernel_rejected(hawkes_sample):
    _, t, horizon = hawkes_sample
    fit = fit_exp_mle(t, horizon)
    rep = goodness_of_fit(fit, t, lags=10)
    assert rep.ks.p_value > 0.05
    assert rep.residual_mean == pytest.approx(1.0, abs=0.08)
    assert rep.residual_variance == pytest.approx(1.0, abs=0.2)
    assert rep.bootstrap is None
    # a model with a far-too-slow kernel is rejected
    wrong = ExpHawkes.from_branching(0.5, 0.6, 0.05)
    assert goodness_of_fit(wrong, t).ks.p_value < 1e-6


def test_bootstrap_ks_pvalue_deterministic_and_sensible(hawkes_sample):
    _, t, horizon = hawkes_sample
    fit = fit_exp_mle(t, horizon)
    a = bootstrap_ks_pvalue(fit, t, n_boot=12, seed=3)
    b = bootstrap_ks_pvalue(fit, t, n_boot=12, seed=3)
    assert a == b
    assert a.n_boot + a.n_failed == 12
    assert 1.0 / 13.0 <= a.p_value <= 1.0
    assert a.p_value > 0.05  # correct specification
    # the ks p-value with estimated parameters is conservative: bootstrap is not larger on average
    rep = goodness_of_fit(fit, t, bootstrap=5, seed=1)
    assert rep.bootstrap is not None and rep.bootstrap.statistic == pytest.approx(rep.ks.statistic)
    with pytest.raises(ValueError):
        goodness_of_fit(fit.model, t, bootstrap=5)


def test_branching_report(hawkes_sample):
    _, t, horizon = hawkes_sample
    fit = fit_exp_mle(t, horizon)
    rep = branching_report(fit)
    assert rep.status == "subcritical" and rep.branching == pytest.approx(fit.branching)
    assert rep.ci[0] < fit.branching < rep.ci[1]
    assert rep.half_life[0] == pytest.approx(math.log(2) / fit.beta)
    assert rep.stationary_rate[0] == pytest.approx(fit.mu / (1 - fit.branching))
    assert rep.endogeneity[0] == pytest.approx(fit.branching)
    near = branching_report(ExpHawkes.from_branching(0.2, 0.92, 1.0))
    assert near.status == "near-critical" and math.isnan(near.se)
    crit = branching_report(SumExpHawkes(0.2, (0.6, 0.5), (1.0, 1.0)))
    assert crit.status == "non-stationary" and crit.stationary_rate == (math.inf,)
    mv = branching_report(MultiHawkes([0.3, 0.2], [[1.0, 0.6], [0.4, 1.2]], 2.0))
    assert mv.branching == pytest.approx(0.8) and mv.status == "near-critical"
    assert mv.endogeneity[0] == pytest.approx(1.0 - 0.3 / ((0.4 * 0.3 + 0.3 * 0.2) / 0.14))


def test_multivariate_residuals_pass_ks_for_true_model():
    true = MultiHawkes([0.3, 0.2], [[0.5, 0.3], [0.2, 0.6]], 2.0)
    streams = mv_simulate(true, 800.0, seed=7, burn_in=50.0)
    res = multivariate_residuals(true, streams)
    for r, s in zip(res, streams, strict=True):
        assert len(r) == len(s)
        assert ks_exp1(r).p_value > 0.01
    fit = fit_multivariate_em(streams, 800.0)
    for r in multivariate_residuals(fit, streams):
        assert ks_exp1(r).p_value > 0.01
    # ignoring cross-excitation (diagonal-only model) must be rejected for at least one type
    diag = MultiHawkes([0.3, 0.2], [[0.5, 0.0], [0.0, 0.6]], 2.0)
    assert min(ks_exp1(r).p_value for r in multivariate_residuals(diag, streams)) < 1e-2


def test_diagnostics_rejected_inputs():
    with pytest.raises(ValueError):
        ks_exp1([1.0])
    with pytest.raises(ValueError):
        ks_exp1([-0.1, 1.0])
    with pytest.raises(ValueError):
        ks_pvalue(10, 1.5)
    with pytest.raises(ValueError):
        kolmogorov_cdf_exact(0, 0.1)
    with pytest.raises(ValueError):
        poisson_residuals([1.0], 5.0)
    with pytest.raises(ValueError):
        bootstrap_ks_pvalue(fit_exp_mle([1.0, 2.0, 2.5, 4.0], 5.0), [1.0], n_boot=0)


def test_poisson_residuals_validate_and_goodness_of_fit_short_samples():
    with pytest.raises(ValueError):
        poisson_residuals([1.0, 5.0], 3.0)  # horizon before last event
    with pytest.raises(ValueError):
        poisson_residuals([2.0, 1.0], 3.0)  # not sorted
    model = ExpHawkes(1.0, 0.3, 2.0)
    with pytest.raises(ValueError, match="at least 2"):
        goodness_of_fit(model, [1.0])
    with pytest.raises(ValueError, match="at least 2"):
        goodness_of_fit(model, [])
    rep = goodness_of_fit(model, [0.5, 1.0, 2.0, 2.2], lags=10)  # lags clamped to n - 1
    assert len(rep.ljung_box) == 3
    with pytest.raises(ValueError, match="model_df"):
        goodness_of_fit(model, [0.5, 1.0, 2.0], lags=10, model_df=5)
