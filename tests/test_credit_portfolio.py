"""Vasicek / ASRF loss distribution, Basel IRB capital, default correlation and copula MC tests."""

import math
from statistics import NormalDist

import pytest

from vietquant.credit.portfolio import (
    asrf_expected_loss,
    asrf_unexpected_loss,
    basel_corporate_correlation,
    basel_irb_capital,
    basel_maturity_adjustment,
    default_correlation,
    joint_default_probability,
    simulate_portfolio_loss,
    vasicek_conditional_pd,
    vasicek_loss_cdf,
    vasicek_loss_pdf,
    vasicek_loss_quantile,
    vasicek_loss_std,
)
from vietquant.numerics import gauss_legendre, quad
from vietquant.stats.copulas import bvn_cdf, bvt_cdf, t_ppf

ND = NormalDist()  # independent normal CDF / quantile from the standard library
PD, RHO = 0.02, 0.2


# ---------------------------------------------------------------------------- Vasicek
def test_conditional_pd_averages_to_the_unconditional_pd():
    # identity: E[p(Z)] = PD (law of total probability), by quadrature over the factor
    for pd_, rho in [(0.02, 0.2), (0.3, 0.05), (0.001, 0.6)]:
        mean = quad(
            lambda z, p=pd_, r=rho: vasicek_conditional_pd(p, r, z) * ND.pdf(z), -12.0, 12.0
        )
        assert mean == pytest.approx(pd_, abs=1e-10)
    # hand value: PD = 2%, rho = 20%, a 3-sigma bad year
    arg = (ND.inv_cdf(0.02) + math.sqrt(0.2) * 3.0) / math.sqrt(0.8)
    assert vasicek_conditional_pd(PD, RHO, -3.0) == pytest.approx(ND.cdf(arg), abs=1e-12)
    # a good year lowers the default probability, a bad year raises it
    assert vasicek_conditional_pd(PD, RHO, 2.0) < PD < vasicek_conditional_pd(PD, RHO, -2.0)


def test_loss_quantile_closed_form_and_inverse():
    # closed form (Vasicek 2002): q = N((N^-1(PD) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho)),
    # evaluated with statistics.NormalDist
    for alpha in (0.5, 0.95, 0.999):
        want = ND.cdf((ND.inv_cdf(PD) + math.sqrt(RHO) * ND.inv_cdf(alpha)) / math.sqrt(1 - RHO))
        assert vasicek_loss_quantile(alpha, PD, RHO) == pytest.approx(want, abs=1e-12)
        # round trip: cdf(quantile(alpha)) = alpha
        q = vasicek_loss_quantile(alpha, PD, RHO)
        assert vasicek_loss_cdf(q, PD, RHO) == pytest.approx(alpha, abs=1e-12)
    # the quantile is the conditional PD in the matching factor scenario
    assert vasicek_loss_quantile(0.999, PD, RHO) == pytest.approx(
        vasicek_conditional_pd(PD, RHO, -ND.inv_cdf(0.999)), abs=1e-14
    )
    # documented limits of the CDF outside (0, 1)
    assert vasicek_loss_cdf(0.0, PD, RHO) == 0.0
    assert vasicek_loss_cdf(-0.1, PD, RHO) == 0.0
    assert vasicek_loss_cdf(1.0, PD, RHO) == 1.0


def test_loss_density_integrates_to_the_cdf_and_has_the_right_moments():
    # identity: integral of the density is the CDF
    a, b = 0.005, 0.15
    area = quad(lambda x: vasicek_loss_pdf(x, PD, RHO), a, b)
    assert area == pytest.approx(
        vasicek_loss_cdf(b, PD, RHO) - vasicek_loss_cdf(a, PD, RHO), abs=1e-10
    )
    # finite difference of the CDF
    x, h = 0.03, 1e-6
    slope = (vasicek_loss_cdf(x + h, PD, RHO) - vasicek_loss_cdf(x - h, PD, RHO)) / (2 * h)
    assert vasicek_loss_pdf(x, PD, RHO) == pytest.approx(slope, rel=1e-7)
    # moments by quadrature over the factor: L = p(Z), so E[L] = PD and
    # Var[L] = E[p(Z)^2] - PD^2
    second = quad(lambda z: vasicek_conditional_pd(PD, RHO, z) ** 2 * ND.pdf(z), -12.0, 12.0)
    assert vasicek_loss_std(PD, RHO) == pytest.approx(math.sqrt(second - PD * PD), abs=1e-10)
    # the standard deviation of the pool grows with correlation
    assert vasicek_loss_std(PD, 0.05) < vasicek_loss_std(PD, RHO) < vasicek_loss_std(PD, 0.5)


def test_expected_and_unexpected_loss():
    assert asrf_expected_loss(0.02, 0.45) == pytest.approx(0.009, abs=1e-16)
    assert asrf_expected_loss(0.02, 0.45, 1e6) == pytest.approx(9000.0, abs=1e-9)
    # identity: UL = exposure * LGD * (quantile - PD)
    q = vasicek_loss_quantile(0.999, PD, RHO)
    ul = asrf_unexpected_loss(PD, RHO, 0.45, exposure=1e6)
    assert ul == pytest.approx(1e6 * 0.45 * (q - PD), abs=1e-9)
    assert asrf_unexpected_loss(PD, RHO, 0.45, confidence=0.99) < ul / 1e6
    # EL + UL is the loss quantile
    assert asrf_expected_loss(PD, 0.45) + asrf_unexpected_loss(PD, RHO, 0.45) == pytest.approx(
        0.45 * q, abs=1e-15
    )


# ------------------------------------------------------------------------------ Basel
def test_basel_irb_hand_calculation():
    # Hand calculation of the corporate risk weight for PD = 1%, LGD = 45%, M = 2.5 with the
    # formulas of the BCBS note "An Explanatory Note on the Basel II IRB Risk Weight Functions"
    # (July 2005, https://www.bis.org/publications/explanatory-note-basel-ii-irb-risk-weight-functions.pdf),
    # with statistics.NormalDist for N and N^-1:
    #   w = (1 - e^-0.5) / (1 - e^-50)                 = 0.3934693403
    #   R = 0.12 w + 0.24 (1 - w)                      = 0.1927836792
    #   b = (0.11852 - 0.05478 ln 0.01)^2              = 0.1374861309
    #   G(0.01) = -2.3263478740, G(0.999) = 3.0902323062
    #   (G(PD) + sqrt(R) G(0.999)) / sqrt(1 - R)       = -1.0790950517
    #   N(-1.0790950517)                               = 0.1402726785
    #   K = 0.45 (0.1402726785 - 0.01) / (1 - 1.5 b)   = 0.0738534411   (M = 2.5: numerator 1)
    #   RW = 12.5 K                                    = 92.3168%
    res = basel_irb_capital(0.01, 0.45)
    assert res.correlation == pytest.approx(0.1927836792, abs=1e-10)
    assert res.maturity_adjustment == pytest.approx(0.1374861309, abs=1e-10)
    assert res.capital_requirement == pytest.approx(0.0738534411, abs=1e-10)
    assert res.risk_weight == pytest.approx(0.923168014, abs=1e-9)
    assert res.expected_loss == pytest.approx(0.0045, abs=1e-16)
    # the same steps in code, independent of the module's normal functions
    w = (1 - math.exp(-0.5)) / (1 - math.exp(-50))
    r = 0.12 * w + 0.24 * (1 - w)
    b = (0.11852 - 0.05478 * math.log(0.01)) ** 2
    q = ND.cdf((ND.inv_cdf(0.01) + math.sqrt(r) * ND.inv_cdf(0.999)) / math.sqrt(1 - r))
    assert res.capital_requirement == pytest.approx(0.45 * (q - 0.01) / (1 - 1.5 * b), abs=1e-12)
    assert basel_corporate_correlation(0.01) == pytest.approx(r, abs=1e-15)
    assert basel_maturity_adjustment(0.01) == pytest.approx(b, abs=1e-15)


def test_basel_illustrative_risk_weights_table():
    # Basel Framework CRE99.2-99.3, Table 1 "Illustrative IRB risk weights for UL", read from
    # https://www.bis.org/basel_framework/chapter/CRE/99.htm (version in force 1 Jan 2023):
    # corporate exposures, LGD 40%, maturity 2.5 years, turnover EUR 50 million and EUR 5
    # million (firm-size adjustment).  The table prints two decimals of a percent, so the
    # tolerance is half of the last digit.
    table = [
        # PD, risk weight (50m), risk weight (5m)
        (0.0005, 0.1747, 0.1369),
        (0.0010, 0.2636, 0.2071),
        (0.0025, 0.4397, 0.3468),
        (0.0050, 0.6188, 0.4881),
        (0.0100, 0.8206, 0.6435),
        (0.0200, 1.0209, 0.7871),
        (0.0400, 1.2407, 0.9337),
    ]
    for pd_, large, small in table:
        assert basel_irb_capital(pd_, 0.40).risk_weight == pytest.approx(large, abs=5e-5)
        assert basel_irb_capital(pd_, 0.40, sme_sales=5.0).risk_weight == pytest.approx(
            small, abs=5e-5
        )
        # sales of EUR 50 million or more: no adjustment
        assert basel_irb_capital(pd_, 0.40, sme_sales=50.0) == basel_irb_capital(pd_, 0.40)


def test_basel_irb_rejects_pd_below_the_numerical_limit():
    # Regression: the maturity adjustment divides by 1 - 1.5 b with
    # b = (0.11852 - 0.05478 ln PD)^2.  Hand calculation of the pole: b = 2/3 when
    # ln PD = -(sqrt(2/3) - 0.11852) / 0.05478 = -12.741445, PD = 2.927e-6.  Below it the
    # capital was negative, and just above it very large.
    pole = math.exp(-(math.sqrt(2.0 / 3.0) - 0.11852) / 0.05478)
    assert pole == pytest.approx(2.927e-6, rel=1e-3)
    assert 1.0 - 1.5 * basel_maturity_adjustment(pole) == pytest.approx(0.0, abs=1e-12)
    for pd_ in (1e-6, pole, 2.93e-6, 5e-6, 9.99e-6):
        with pytest.raises(ValueError, match="pd must be at least 1e-05"):
            basel_irb_capital(pd_, 0.45)
    # at and above the limit the capital is positive and the risk weight rises with PD for
    # every maturity allowed
    for maturity in (1.0, 2.5, 5.0):
        grid = [1e-5 * 1.25**k for k in range(40)]  # 1e-5 up to about 6%
        weights = [basel_irb_capital(p, 0.45, maturity).risk_weight for p in grid]
        assert weights[0] > 0.0
        assert weights == sorted(weights)
    # the other Basel helpers have no pole and keep their full domain
    assert basel_maturity_adjustment(1e-6) == pytest.approx(
        (0.11852 - 0.05478 * math.log(1e-6)) ** 2, abs=1e-15
    )


def test_basel_function_properties():
    # correlation falls from 24% (best credits) to 12% (worst)
    assert basel_corporate_correlation(1e-9) == pytest.approx(0.24, abs=1e-8)
    assert basel_corporate_correlation(0.9) == pytest.approx(0.12, abs=1e-15)
    # firm-size adjustment: -4 points at EUR 5m or less, linear to zero at EUR 50m
    base = basel_corporate_correlation(0.01)
    assert basel_corporate_correlation(0.01, sme_sales=5.0) == pytest.approx(base - 0.04, abs=1e-15)
    assert basel_corporate_correlation(0.01, sme_sales=1.0) == pytest.approx(base - 0.04, abs=1e-15)
    assert basel_corporate_correlation(0.01, sme_sales=27.5) == pytest.approx(
        base - 0.02, abs=1e-15
    )
    # maturity: K is linear in M with K(M) / K(2.5) = 1 + (M - 2.5) b
    k25 = basel_irb_capital(0.01, 0.45).capital_requirement
    b = basel_maturity_adjustment(0.01)
    for m in (1.0, 4.0, 5.0):
        ratio = basel_irb_capital(0.01, 0.45, m).capital_requirement / k25
        assert ratio == pytest.approx(1.0 + (m - 2.5) * b, abs=1e-13)
    # at M = 1 the adjustment factor is (1 - 1.5 b) / (1 - 1.5 b) = 1: K is the plain ASRF UL
    k1 = basel_irb_capital(0.01, 0.45, 1.0).capital_requirement
    assert k1 == pytest.approx(asrf_unexpected_loss(0.01, base, 0.45), abs=1e-15)
    # K is linear in LGD; scaling_factor multiplies the risk weight only
    assert basel_irb_capital(0.01, 0.9).capital_requirement == pytest.approx(2 * k25, abs=1e-15)
    scaled = basel_irb_capital(0.01, 0.45, scaling_factor=1.06)
    assert scaled.capital_requirement == k25
    assert scaled.risk_weight == pytest.approx(1.06 * 12.5 * k25, abs=1e-15)


# ------------------------------------------------------------------ pairwise dependence
def test_joint_default_probability_limits():
    p1, p2 = 0.03, 0.08
    # rho = 0: independence
    assert joint_default_probability(p1, p2, 0.0) == pytest.approx(p1 * p2, abs=1e-15)
    assert default_correlation(p1, p2, 0.0) == pytest.approx(0.0, abs=1e-13)
    # rho = 1: comonotone, the safer name defaults only when the riskier one does
    assert joint_default_probability(p1, p2, 1.0) == pytest.approx(min(p1, p2), abs=1e-14)
    # rho = -1: countermonotone, max(p1 + p2 - 1, 0)
    assert joint_default_probability(p1, p2, -1.0) == pytest.approx(0.0, abs=1e-14)
    assert joint_default_probability(0.7, 0.6, -1.0) == pytest.approx(0.3, abs=1e-14)
    # equal PDs and rho = 1: the two indicators are the same variable
    assert default_correlation(p1, p1, 1.0) == pytest.approx(1.0, abs=1e-12)
    # symmetric and increasing in rho
    assert joint_default_probability(p1, p2, 0.3) == joint_default_probability(p2, p1, 0.3)
    js = [joint_default_probability(p1, p2, r) for r in (-0.5, 0.0, 0.3, 0.7, 1.0)]
    assert js == sorted(js)


def test_default_correlation_formula_and_size():
    p1, p2, rho = 0.01, 0.02, 0.2
    # independent method: P(both) = E[p1(Z) p2(Z)] by quadrature over the common factor
    joint = quad(
        lambda z: (
            vasicek_conditional_pd(p1, rho, z) * vasicek_conditional_pd(p2, rho, z) * ND.pdf(z)
        ),
        -12.0,
        12.0,
    )
    assert joint_default_probability(p1, p2, rho) == pytest.approx(joint, abs=1e-11)
    want = (joint - p1 * p2) / math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
    got = default_correlation(p1, p2, rho)
    assert got == pytest.approx(want, abs=1e-9)
    # default correlation is far below the asset correlation for low PDs
    assert 0.0 < got < 0.05
    # identity: the pool variance is the joint default probability of two names minus PD^2
    assert vasicek_loss_std(p1, rho) ** 2 == pytest.approx(
        joint_default_probability(p1, p1, rho) - p1 * p1, abs=1e-15
    )


# ------------------------------------------------------------------------ Monte Carlo
def _pool_loss_cdf(k: int, n: int, pd_: float, rho: float) -> float:
    """Exact P(defaults <= k) in a pool of n equal names: a binomial mixed over the factor."""
    nodes, weights = gauss_legendre(200, -9.0, 9.0)
    log_comb = [
        math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in range(k + 1)
    ]
    total = 0.0
    for z, w in zip(nodes, weights, strict=True):
        p = vasicek_conditional_pd(pd_, rho, z)
        lp, lq = math.log(p), math.log1p(-p)
        cdf = math.fsum(math.exp(log_comb[j] + j * lp + (n - j) * lq) for j in range(k + 1))
        total += w * ND.pdf(z) * min(cdf, 1.0)
    return total


def test_homogeneous_pool_against_asrf_and_exact_finite_pool():
    n = 1000
    res = simulate_portfolio_loss(
        [1.0 / n] * n,
        [PD] * n,
        [1.0] * n,
        [math.sqrt(RHO)] * n,
        n_sims=4000,
        levels=(0.95, 0.99),
        seed=5,
    )
    assert res.n_sims == 4000
    assert res.levels == (0.95, 0.99)
    # expected loss is exactly PD; Monte Carlo within 3 standard errors
    assert abs(res.expected_loss - PD) <= 3.0 * res.expected_loss_stderr
    assert res.expected_loss_stderr == pytest.approx(res.loss_std / math.sqrt(4000), abs=1e-15)
    # loss standard deviation: exact pool variance is rho_D p(1-p) + p(1-p)(1-rho_D)/n with
    # rho_D the default correlation; the sample value has a relative error of a few percent
    rho_d = default_correlation(PD, PD, RHO)
    exact_std = math.sqrt(PD * (1 - PD) * (rho_d + (1 - rho_d) / n))
    assert res.loss_std == pytest.approx(exact_std, rel=0.08)
    for level, var, se, es, es_se in zip(
        res.levels,
        res.var,
        res.var_stderr,
        res.expected_shortfall,
        res.expected_shortfall_stderr,
        strict=True,
    ):
        assert se > 0.0
        assert es_se > 0.0
        # closed form for the infinitely fine pool (ASRF): 1000 names add idiosyncratic risk
        # worth less than 0.004 of loss at these levels, inside 3 standard errors
        assert abs(var - vasicek_loss_quantile(level, PD, RHO)) <= 3.0 * se
        # exact quantile of the 1000-name pool from the binomial mixture
        k = round(var * n)
        lo = next(j for j in range(k + 60) if _pool_loss_cdf(j, n, PD, RHO) >= level)
        assert abs(var - lo / n) <= 3.0 * se
        # expected shortfall of the ASRF distribution by quadrature: E[L | L >= q]
        q = vasicek_loss_quantile(level, PD, RHO)
        tail = quad(lambda x: x * vasicek_loss_pdf(x, PD, RHO), q, 1.0 - 1e-12) / (1.0 - level)
        assert es > var
        assert abs(es - tail) <= 3.0 * es_se + 0.004  # 0.004: finite-pool allowance as above


def test_heterogeneous_portfolio_moments_match_exact_values():
    n = 40
    exposures = [1.0 + (i % 7) for i in range(n)]
    pds = [0.005 + 0.004 * (i % 11) for i in range(n)]
    lgds = [0.3 + 0.01 * (i % 30) for i in range(n)]
    loadings = [0.2 + 0.015 * (i % 25) for i in range(n)]
    res = simulate_portfolio_loss(exposures, pds, lgds, loadings, n_sims=20_000, seed=2)
    # exact mean: sum of exposure * LGD * PD
    amounts = [e * g for e, g in zip(exposures, lgds, strict=True)]
    exact_mean = math.fsum(a * p for a, p in zip(amounts, pds, strict=True))
    assert abs(res.expected_loss - exact_mean) <= 3.0 * res.expected_loss_stderr
    # exact variance: sum over pairs of amounts times the covariance of the default
    # indicators, P(both) - p_i p_j, with asset correlation a_i a_j (bivariate normal CDF)
    var = 0.0
    for i in range(n):
        var += amounts[i] ** 2 * pds[i] * (1 - pds[i])
        for j in range(i):
            joint = joint_default_probability(pds[i], pds[j], loadings[i] * loadings[j])
            var += 2.0 * amounts[i] * amounts[j] * (joint - pds[i] * pds[j])
    # the sample standard deviation of a skewed loss has a relative error of about
    # sqrt((kurtosis - 1) / (4 n)), a few percent at 20000 scenarios
    assert res.loss_std == pytest.approx(math.sqrt(var), rel=0.05)
    # tail measures are ordered
    assert res.var[0] <= res.var[1]
    assert res.var[0] <= res.expected_shortfall[0] <= res.expected_shortfall[1]
    assert res.expected_shortfall[1] <= math.fsum(amounts)


def _both_default_frequency(res) -> float:
    """Two names with unit loss: L^2 - L = 2 * 1{both default}, so E[L^2] - E[L] = 2 P(both)."""
    n = res.n_sims
    second = res.loss_std**2 * (n - 1) / n + res.expected_loss**2
    return 0.5 * (second - res.expected_loss)


def test_two_name_joint_default_under_gaussian_and_t_copula():
    kw = {"exposures": [1.0, 1.0], "pds": [0.1, 0.2], "lgds": [1.0, 1.0], "loadings": [0.6, 0.6]}
    n = 60_000
    # Gaussian copula: P(both) = N2(N^-1(0.1), N^-1(0.2); 0.36)
    gauss = simulate_portfolio_loss(**kw, n_sims=n, seed=1)
    exact_g = bvn_cdf(ND.inv_cdf(0.1), ND.inv_cdf(0.2), 0.36)
    assert joint_default_probability(0.1, 0.2, 0.36) == pytest.approx(exact_g, abs=1e-12)
    se_g = math.sqrt(exact_g * (1 - exact_g) / n)
    assert abs(_both_default_frequency(gauss) - exact_g) <= 3.0 * se_g
    assert abs(gauss.expected_loss - 0.3) <= 3.0 * gauss.expected_loss_stderr
    # Student-t copula with 4 degrees of freedom: the marginal PDs are unchanged and
    # P(both) is the bivariate t CDF at the t quantiles (vietquant.stats.copulas.bvt_cdf)
    t = simulate_portfolio_loss(**kw, n_sims=n, copula="t", dof=4.0, seed=1)
    exact_t = bvt_cdf(t_ppf(0.1, 4.0), t_ppf(0.2, 4.0), 0.36, 4.0)
    se_t = math.sqrt(exact_t * (1 - exact_t) / n)
    assert abs(_both_default_frequency(t) - exact_t) <= 3.0 * se_t
    assert abs(t.expected_loss - 0.3) <= 3.0 * t.expected_loss_stderr
    # the t copula makes joint defaults more likely than the Gaussian one here, by more
    # than the simulation noise
    assert exact_t - exact_g > 3.0 * (se_t + se_g)
    assert _both_default_frequency(t) > _both_default_frequency(gauss)


def test_simulation_is_seeded_and_order_statistics_are_as_documented():
    kw = {
        "exposures": [5.0, 3.0, 2.0],
        "pds": [0.3, 0.4, 0.5],
        "lgds": [1.0, 1.0, 0.5],
        "loadings": [0.5, 0.0, -0.4],
        "n_sims": 500,
        "levels": (0.5, 0.9),
    }
    a = simulate_portfolio_loss(**kw, seed=42)
    assert a == simulate_portfolio_loss(**kw, seed=42)
    assert a != simulate_portfolio_loss(**kw, seed=43)
    # losses are sums of 5, 3 and 1: every quantile is one of the attainable values
    attainable = {0.0, 1.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0}
    assert set(a.var) <= attainable
    # ES = VaR + mean excess / (1 - level) is at least VaR and at most the largest loss
    for var, es in zip(a.var, a.expected_shortfall, strict=True):
        assert var <= es <= 9.0
    # a t copula with a very large number of degrees of freedom is the Gaussian copula in
    # distribution (the random stream differs, so compare within standard errors)
    big = {**kw, "n_sims": 20_000}
    g = simulate_portfolio_loss(**big, seed=3)
    t = simulate_portfolio_loss(**big, copula="t", dof=1e6, seed=3)
    assert abs(g.expected_loss - t.expected_loss) <= 3.0 * math.hypot(
        g.expected_loss_stderr, t.expected_loss_stderr
    )
    assert t.loss_std == pytest.approx(g.loss_std, rel=0.03)


def test_validation_errors():
    with pytest.raises(ValueError, match="pd must be strictly between 0 and 1"):
        vasicek_conditional_pd(0.0, 0.2, 0.0)
    with pytest.raises(ValueError, match="rho must be strictly between 0 and 1"):
        vasicek_loss_cdf(0.1, 0.02, 1.0)
    with pytest.raises(ValueError, match="x must be strictly between 0 and 1"):
        vasicek_loss_pdf(0.0, 0.02, 0.2)
    with pytest.raises(ValueError, match="alpha must be strictly between 0 and 1"):
        vasicek_loss_quantile(1.0, 0.02, 0.2)
    with pytest.raises(ValueError, match="factor must be a finite number"):
        vasicek_conditional_pd(0.02, 0.2, math.nan)
    with pytest.raises(ValueError, match="rho must be strictly between 0 and 1"):
        vasicek_loss_std(0.02, 0.0)
    with pytest.raises(ValueError, match=r"lgd must lie in \[0, 1\]"):
        asrf_expected_loss(0.02, 1.5)
    with pytest.raises(ValueError, match="exposure must be non-negative"):
        asrf_unexpected_loss(0.02, 0.2, 0.45, exposure=-1.0)
    with pytest.raises(ValueError, match="sme_sales must be non-negative"):
        basel_corporate_correlation(0.01, sme_sales=-1.0)
    with pytest.raises(ValueError, match="pd must be strictly between 0 and 1"):
        basel_maturity_adjustment(0.0)
    with pytest.raises(ValueError, match=r"maturity must lie in \[1, 5\] years"):
        basel_irb_capital(0.01, 0.45, 7.0)
    with pytest.raises(ValueError, match="scaling_factor must be positive"):
        basel_irb_capital(0.01, 0.45, scaling_factor=0.0)
    with pytest.raises(ValueError, match=r"rho must lie in \[-1, 1\]"):
        joint_default_probability(0.01, 0.02, 1.5)
    with pytest.raises(ValueError, match="pd2 must be strictly between 0 and 1"):
        default_correlation(0.01, 1.0, 0.2)
    ok = {"exposures": [1.0], "pds": [0.1], "lgds": [0.5], "loadings": [0.3]}
    with pytest.raises(ValueError, match="equal length"):
        simulate_portfolio_loss(**{**ok, "pds": [0.1, 0.2]})
    with pytest.raises(ValueError, match="exposures must be non-negative"):
        simulate_portfolio_loss(**{**ok, "exposures": [-1.0]})
    with pytest.raises(ValueError, match="pds must be strictly between 0 and 1"):
        simulate_portfolio_loss(**{**ok, "pds": [1.0]})
    with pytest.raises(ValueError, match=r"lgds must lie in \[0, 1\]"):
        simulate_portfolio_loss(**{**ok, "lgds": [1.2]})
    with pytest.raises(ValueError, match="loadings must be strictly between -1 and 1"):
        simulate_portfolio_loss(**{**ok, "loadings": [1.0]})
    with pytest.raises(ValueError, match="n_sims must be an integer >= 2"):
        simulate_portfolio_loss(**ok, n_sims=1)
    with pytest.raises(ValueError, match="levels must be strictly between 0 and 1"):
        simulate_portfolio_loss(**ok, levels=(1.0,))
    with pytest.raises(ValueError, match="copula must be 'gaussian' or 't'"):
        simulate_portfolio_loss(**ok, copula="clayton")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dof must be a positive number for the t copula"):
        simulate_portfolio_loss(**ok, copula="t")
    with pytest.raises(ValueError, match="dof must be None for the gaussian copula"):
        simulate_portfolio_loss(**ok, dof=4.0)
