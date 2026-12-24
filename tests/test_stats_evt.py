from __future__ import annotations

import math
import random

import pytest

from vietquant.stats.evt import (
    GPDFit,
    POTFit,
    block_maxima,
    conditional_evt,
    fit_gev,
    fit_gpd,
    fit_pot,
    gev_cdf,
    gev_loglik,
    gev_ppf,
    gev_return_level,
    gpd_cdf,
    gpd_loglik,
    gpd_mom,
    gpd_pdf,
    gpd_ppf,
    gpd_pwm,
    hill_estimator,
    hill_plot,
    mean_excess,
    pot_es,
    pot_return_level,
    pot_var,
    pot_var_ci,
    threshold_stability,
)
from vietquant.stats.volatility import fit_garch


# Synthetic fixtures (no real data).  The reference values below were obtained by writing exactly
# these samples (repr, 17 digits) to disk and fitting them with R and scipy.
def syn_losses():
    """109 GPD(xi=0.5, beta=7) excesses over u=10 plus 1891 below-threshold losses (n=2000)."""
    rng = random.Random(101)
    exc = [gpd_ppf(rng.random(), 0.5, 7.0) for _ in range(109)]
    body = [rng.uniform(0.0, 9.9) for _ in range(1891)]
    return exc, [10.0 + e for e in exc] + body


def syn_maxima():
    """65 GEV(mu=3.87, sigma=0.2, xi=-0.05) block maxima."""
    rng = random.Random(202)
    return [gev_ppf(rng.random(), 3.87, 0.2, -0.05) for _ in range(65)]


SYN_EXCESSES, SYN_LOSSES = syn_losses()
SYN_MAXIMA = syn_maxima()
SYN_N = len(SYN_LOSSES)


def gpd_sample(n, xi, beta, seed):
    rng = random.Random(seed)
    return [gpd_ppf(rng.random(), xi, beta) for _ in range(n)]


# ------------------------------------------------------------------- GPD / POT reference fits
def test_gpd_mle_matches_reference_implementations():
    # R 4.x optim(Nelder-Mead, reltol = 1e-15) on SYN_EXCESSES: xi 0.4280038460, beta 6.7006639729,
    # loglik -362.9929434; evd 2.3.7.1 fpot(excesses, 0, std.err = TRUE) observed-information SEs:
    # beta 1.20308197, xi 0.15729770; evir 1.7-4 gpd(losses, 10, "ml"): 0.4276779 / 6.7015433
    # (looser optimiser); scipy 1.16 genpareto.fit(excesses, floc=0): c 0.42800787, scale 6.70064849
    fit = fit_gpd(SYN_EXCESSES, se="observed")
    assert fit.n == 109 and fit.converged
    assert fit.xi == pytest.approx(0.4280038460, abs=2e-7)
    assert fit.beta == pytest.approx(6.7006639729, abs=2e-5)
    assert fit.loglik == pytest.approx(-362.9929434, abs=1e-6)
    assert fit.se_xi == pytest.approx(0.15729770, abs=1e-5)
    assert fit.se_beta == pytest.approx(1.20308197, abs=2e-5)
    assert fit.xi == pytest.approx(0.4276779, abs=5e-4)
    assert fit.xi == pytest.approx(0.42800787, abs=1e-5)
    assert fit.beta == pytest.approx(6.70064849, abs=2e-5)
    assert abs(fit.xi - 0.5) < 3 * fit.se_xi and abs(fit.beta - 7.0) < 3 * fit.se_beta
    # expected-information SEs (Smith 1987) are close to the observed ones
    exp = fit_gpd(SYN_EXCESSES)
    assert exp.se_xi == pytest.approx((1 + exp.xi) / math.sqrt(109))
    assert exp.se_beta == pytest.approx(exp.beta * math.sqrt(2 * (1 + exp.xi) / 109))
    assert exp.se_xi == pytest.approx(fit.se_xi, rel=0.15)


def test_pot_var_es_matches_evir():
    # evir 1.7-4 riskmeasures(gpd(SYN_LOSSES, 10, "ml"), c(0.99, 0.999)): quantile 26.6896518 /
    # 80.9620104, sfall 50.8706812 / 145.6990240 (loose evir optimum, hence rel 1e-3 / 2e-3)
    pot = fit_pot(SYN_LOSSES, threshold=10.0)
    assert pot.n_exceed == 109 and pot.n == SYN_N
    assert pot_var(pot, 0.99) == pytest.approx(26.6896518, rel=1e-3)
    assert pot_es(pot, 0.99) == pytest.approx(50.8706812, rel=1e-3)
    assert pot_var(pot, 0.999) == pytest.approx(80.9620104, rel=2e-3)
    assert pot_es(pot, 0.999) == pytest.approx(145.699024, rel=2e-3)
    assert pot.exceed_prob == pytest.approx(109 / SYN_N)
    assert pot.gpd.xi == pytest.approx(fit_gpd(SYN_EXCESSES).xi, abs=1e-7)


def test_fit_pot_threshold_selection():
    pot = fit_pot(SYN_LOSSES, threshold=10.0)
    assert pot.threshold == 10.0
    by_k = fit_pot(SYN_LOSSES, n_exceed=50)
    assert by_k.n_exceed == 50
    by_q = fit_pot(SYN_LOSSES, quantile=0.9)
    assert by_q.n_exceed == int(SYN_N * 0.1)


# ------------------------------------------------------------------------ GPD distribution
def test_gpd_distribution_functions():
    # scipy 1.16 genpareto(c=0.3, scale=2): cdf(1.7) = 0.530984084094554,
    # pdf(1.7) = 0.18685893063961995
    assert gpd_cdf(1.7, 0.3, 2.0) == pytest.approx(0.530984084094554, abs=1e-13)
    assert gpd_pdf(1.7, 0.3, 2.0) == pytest.approx(0.18685893063961995, abs=1e-13)
    assert gpd_ppf(0.9, -0.2, 2.0) == pytest.approx(3.690426555198068, abs=1e-12)  # scipy ppf
    assert gpd_cdf(1.3, 0.0, 2.0) == pytest.approx(1 - math.exp(-0.65))  # exponential limit
    assert gpd_cdf(1e-14, 1e-14, 1.0) == pytest.approx(1e-14, rel=1e-6)
    assert gpd_cdf(5.0, -0.5, 1.0) == 1.0  # beyond the finite endpoint beta / |xi| = 2
    assert gpd_pdf(5.0, -0.5, 1.0) == 0.0 and gpd_cdf(-1.0, 0.2, 1.0) == 0.0
    for xi in (-0.4, 0.0, 0.6):
        for p in (0.0, 0.2, 0.99):
            assert gpd_cdf(gpd_ppf(p, xi, 1.7), xi, 1.7) == pytest.approx(p, abs=1e-13)
    # pdf integrates the cdf: central difference
    h = 1e-6
    assert (gpd_cdf(2.0 + h, 0.4, 1.0) - gpd_cdf(2.0 - h, 0.4, 1.0)) / (2 * h) == pytest.approx(
        gpd_pdf(2.0, 0.4, 1.0), rel=1e-7
    )
    # log-likelihood = sum of log pdf
    ys = [0.5, 1.5, 3.0]
    assert gpd_loglik(ys, 0.3, 2.0) == pytest.approx(
        sum(math.log(gpd_pdf(y, 0.3, 2.0)) for y in ys)
    )
    assert gpd_loglik([3.0], -0.5, 1.0) == -math.inf


# scipy 1.16 stats.genpareto.fit(y, floc=0) on y = gpd_sample(n, xi, beta, seed) (scipy's own
# optimiser stops ~1e-5 short of the optimum; loglik agrees to 1e-6)
SCIPY_GPD = [
    (1, 0.3, 1.0, 500, 0.2686700845495556, 1.0317373638508789, -649.9656318342277),
    (2, -0.25, 2.0, 400, -0.25468338333637913, 2.046411277652164, -584.5586421084704),
    (3, 0.0, 1.5, 300, -0.03621540900522662, 1.5788054367959434, -426.1419535346553),
]


@pytest.mark.parametrize(("seed", "xi", "beta", "n", "c", "scale", "ll"), SCIPY_GPD)
def test_gpd_mle_matches_scipy_genpareto(seed, xi, beta, n, c, scale, ll):
    fit = fit_gpd(gpd_sample(n, xi, beta, seed))
    assert fit.xi == pytest.approx(c, abs=2e-4)
    assert fit.beta == pytest.approx(scale, abs=2e-4)
    assert fit.loglik >= ll - 1e-9 and fit.loglik == pytest.approx(ll, abs=5e-6)
    assert abs(fit.xi - xi) < 4 * fit.se_xi and abs(fit.beta - beta) < 4 * fit.se_beta


def test_gpd_mle_is_the_maximum_and_beats_pwm_and_mom():
    y = gpd_sample(400, 0.25, 1.0, 12)
    mle = fit_gpd(y)
    for other in (fit_gpd(y, method="pwm"), fit_gpd(y, method="mom")):
        assert mle.loglik >= other.loglik - 1e-9
    for dxi, db in ((1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3)):
        assert gpd_loglik(y, mle.xi + dxi, mle.beta + db) <= mle.loglik + 1e-9
    assert mle.method == "mle" and fit_gpd(y, method="pwm").method == "pwm"


def test_gpd_exponential_data_has_zero_shape_in_interval():
    rng = random.Random(9)
    y = [rng.expovariate(1 / 3.0) for _ in range(800)]
    fit = fit_gpd(y)
    assert abs(fit.xi) < 3 * fit.se_xi
    assert fit.beta == pytest.approx(3.0, rel=0.12)
    # the exponential limit theta = 0 is a candidate of the profile search
    assert fit.loglik >= -len(y) * (math.log(sum(y) / len(y)) + 1) - 1e-9


def test_gpd_bounded_support_and_boundary():
    fit = fit_gpd(gpd_sample(600, -0.3, 2.0, 5))
    assert -0.45 < fit.xi < -0.15 and fit.se_xi > 0
    # uniform data (xi = -1) sits on the boundary of the bounded-likelihood region
    rng = random.Random(1)
    u = fit_gpd([rng.random() + 1e-9 for _ in range(60)])
    assert u.xi < -0.7
    assert math.isnan(u.se_xi) or u.xi > -0.5


def test_gpd_pwm_and_mom_hand_values():
    y = [float(i) for i in range(1, 11)]
    # a0 = 5.5, a1 = sum((n-i)/(n-1) y_i)/n = 165/90 -> xi = 2 - a0/(a0 - 2 a1) = -1, beta = 11
    xi, beta = gpd_pwm(y)
    assert xi == pytest.approx(-1.0, abs=1e-12) and beta == pytest.approx(11.0, abs=1e-12)
    # m = 5.5, s^2 = 55/6, r = m^2 / s^2 = 3.3 -> xi = (1 - r)/2, beta = m (r + 1)/2
    xi, beta = gpd_mom(y)
    assert xi == pytest.approx(-1.15, abs=1e-12) and beta == pytest.approx(11.825, abs=1e-12)
    big = gpd_sample(20000, 0.2, 1.0, 3)
    assert gpd_pwm(big)[0] == pytest.approx(0.2, abs=0.04)
    assert gpd_pwm(big)[1] == pytest.approx(1.0, abs=0.06)
    assert gpd_mom(big)[0] == pytest.approx(0.2, abs=0.05)


# --------------------------------------------------------------------------------- Hill
def test_hill_hand_example():
    x = [1.0, 2.0, 4.0, 8.0, 16.0]
    h = hill_estimator(x, 2)  # ((ln 16 + ln 8)/2 - ln 4) = 1.5 ln 2
    assert h.xi == pytest.approx(1.5 * math.log(2), abs=1e-14)
    assert h.threshold == 4.0 and h.k == 2
    assert h.se == pytest.approx(h.xi / math.sqrt(2))


def test_hill_estimator_recovers_pareto_tail():
    alpha = 2.0
    rng = random.Random(2)
    x = [(1.0 - rng.random()) ** (-1.0 / alpha) for _ in range(5000)]
    for k in (200, 500):
        h = hill_estimator(x, k)
        assert abs(h.xi - 1 / alpha) < 4 * h.se
    plot = hill_plot(x, k_min=20, k_max=400, step=20)
    assert [p.k for p in plot] == list(range(20, 401, 20))
    assert plot[5].xi == pytest.approx(hill_estimator(x, plot[5].k).xi, abs=1e-12)
    assert all(p.se > 0 and p.threshold > 1.0 for p in plot)
    desc = sorted(x, reverse=True)
    assert plot[0].threshold == desc[20]


def test_hill_plot_flat_for_pareto_and_drifts_for_lognormal():
    rng = random.Random(4)
    ln = [math.exp(rng.gauss(0, 1.5)) for _ in range(4000)]
    plot = hill_plot(ln, k_min=20, k_max=1500, step=100)
    assert plot[-1].xi > plot[0].xi * 1.3  # bias grows with k when the tail is not Pareto


# ------------------------------------------------------------------------------------ GEV
def test_gev_fit_matches_ismev_and_evd():
    # ismev 1.43 gev.fit(SYN_MAXIMA): mu 3.84749389, sigma 0.19092650, xi 0.08909083, SEs
    # 0.02707439 / 0.02049389 / 0.10428778, loglik 1.5609366, return levels 10y 4.3232473 and
    # 100y 4.9330867; evd 2.3.7.1 fgev: 3.84749762 / 0.19093048 / 0.08909519; scipy 1.16
    # genextreme.fit: xi 0.08906994, loc 3.84750752, scale 0.19092363
    fit = fit_gev(SYN_MAXIMA)
    assert fit.n == 65
    assert fit.mu == pytest.approx(3.84749389, abs=2e-5)
    assert fit.sigma == pytest.approx(0.1909265, abs=2e-5)
    assert fit.xi == pytest.approx(0.08909083, abs=5e-5)
    assert fit.loglik == pytest.approx(1.5609366, abs=1e-5)
    assert fit.se == pytest.approx((0.02707439, 0.02049389, 0.10428778), abs=5e-6)
    assert fit.xi == pytest.approx(0.08906994, abs=2e-4)
    z10, se10 = gev_return_level(fit, 10)
    z100, se100 = gev_return_level(fit, 100)
    assert z10 == pytest.approx(4.3232473, abs=1e-4)
    assert z100 == pytest.approx(4.9330867, abs=2e-4)
    assert 0 < se10 < se100
    assert abs(z100 - gev_ppf(0.99, 3.87, 0.2, -0.05)) < 3 * se100


def test_gev_distribution_and_scipy_values():
    # scipy 1.16 genextreme(c = -xi): cdf(11.5; c=-0.2, loc=10, scale=2) = 0.6082454758656212,
    # ppf(0.99) = 25.09365281717156
    assert gev_cdf(11.5, 10.0, 2.0, 0.2) == pytest.approx(0.6082454758656212, abs=1e-13)
    assert gev_ppf(0.99, 10.0, 2.0, 0.2) == pytest.approx(25.09365281717156, abs=1e-10)
    # Gumbel limit
    assert gev_cdf(11.5, 10.0, 2.0, 0.0) == pytest.approx(math.exp(-math.exp(-0.75)))
    assert gev_ppf(0.9, 10.0, 2.0, 0.0) == pytest.approx(10 - 2 * math.log(-math.log(0.9)))
    assert gev_cdf(-1.0, 10.0, 2.0, 0.2) == 0.0 and gev_cdf(30.0, 10.0, 2.0, -0.2) == 1.0
    for xi in (-0.3, 0.0, 0.4):
        assert gev_cdf(gev_ppf(0.37, 1.0, 0.5, xi), 1.0, 0.5, xi) == pytest.approx(0.37, abs=1e-13)
    # Gumbel: -n log sigma - sum(z + exp(-z)), z = 0 and 0.5
    expected = -2 * math.log(2) - (0.0 + 1.0) - (0.5 + math.exp(-0.5))
    assert gev_loglik([10.0, 11.0], 10.0, 2.0, 0.0) == pytest.approx(expected)


def test_gev_fit_matches_scipy_and_is_maximal():
    rng = random.Random(8)
    x = [gev_ppf(rng.random(), 10.0, 2.0, 0.2) for _ in range(150)]
    fit = fit_gev(x)
    # scipy 1.16 genextreme.fit(x): c = -0.29259172 -> xi 0.29259172, loc 9.68395543,
    # scale 1.84677554
    assert fit.xi == pytest.approx(0.29259172, abs=5e-5)
    assert fit.mu == pytest.approx(9.68395543, abs=5e-4)
    assert fit.sigma == pytest.approx(1.84677554, abs=5e-4)
    assert abs(fit.xi - 0.2) < 3 * fit.se[2]
    for d in (1e-3, -1e-3):
        assert gev_loglik(x, fit.mu + d, fit.sigma, fit.xi) <= fit.loglik + 1e-9
        assert gev_loglik(x, fit.mu, fit.sigma + d, fit.xi) <= fit.loglik + 1e-9
        assert gev_loglik(x, fit.mu, fit.sigma, fit.xi + d) <= fit.loglik + 1e-9


def test_gev_gumbel_data_and_return_level_formula():
    rng = random.Random(3)
    x = [gev_ppf(rng.random(), 5.0, 1.0, 0.0) for _ in range(300)]
    fit = fit_gev(x)
    assert abs(fit.xi) < 3.5 * fit.se[2]
    z, se = gev_return_level(fit, 50)
    y = -math.log(1 - 1 / 50)
    assert z == pytest.approx(fit.mu - fit.sigma / fit.xi * (1 - y ** (-fit.xi)), rel=1e-12)
    assert se > 0
    assert z == pytest.approx(5 - math.log(y), abs=4 * se)


def test_block_maxima():
    assert block_maxima([1, 5, 2, 8, 3, 3, 9], 3) == [5, 8]  # trailing partial block dropped
    assert block_maxima([3, 1, 2], 1) == [3, 1, 2]


# ---------------------------------------------------------------- POT formulas and tails
def test_pot_var_es_formulas_by_hand():
    fit = POTFit(10.0, 2000, 100, GPDFit(0.5, 7.0, 0.1, 1.0, 0.0, 0.0, 100, "mle"))
    # VaR = u + beta/xi ((n (1-p)/N_u)^-xi - 1) = 10 + 14 (sqrt(5) - 1)
    var = 10 + 14 * (math.sqrt(5) - 1)
    assert pot_var(fit, 0.99) == pytest.approx(var, abs=1e-12)
    assert pot_es(fit, 0.99) == pytest.approx(var / 0.5 + (7.0 - 0.5 * 10.0) / 0.5, abs=1e-12)
    # exponential limit: VaR = u + beta ln(zeta / (1-p)), ES = VaR + beta
    ex = POTFit(10.0, 2000, 100, GPDFit(0.0, 7.0, 0.1, 1.0, 0.0, 0.0, 100, "mle"))
    assert pot_var(ex, 0.99) == pytest.approx(10 + 7 * math.log(5), abs=1e-12)
    assert pot_es(ex, 0.99) == pytest.approx(10 + 7 * math.log(5) + 7, abs=1e-12)
    tiny = POTFit(10.0, 2000, 100, GPDFit(1e-9, 7.0, 0.1, 1.0, 0.0, 0.0, 100, "mle"))
    assert pot_var(tiny, 0.99) == pytest.approx(pot_var(ex, 0.99), abs=1e-6)
    assert pot_es(tiny, 0.99) == pytest.approx(pot_es(ex, 0.99), abs=1e-6)
    # return level of m = 1/(1-p) observations is VaR_p
    assert pot_return_level(fit, 100.0) == pytest.approx(pot_var(fit, 0.99), abs=1e-12)
    assert pot_return_level(ex, 100.0) == pytest.approx(pot_var(ex, 0.99), abs=1e-12)
    # monotone in p; ES exceeds VaR
    assert pot_var(fit, 0.995) > pot_var(fit, 0.99) and pot_es(fit, 0.99) > pot_var(fit, 0.99)


def test_pot_var_es_on_student_t_losses():
    # true t3: VaR(99%) = 4.540702858568132 (scipy), ES = f(q)/(1-p) (nu + q^2)/(nu - 1)
    nu, q = 3.0, 4.540702858568132
    dens = math.gamma(2) / (math.sqrt(3 * math.pi) * math.gamma(1.5)) * (1 + q * q / nu) ** -2
    es = dens / 0.01 * (nu + q * q) / (nu - 1)
    rng = random.Random(6)
    x = [rng.gauss(0, 1) / math.sqrt(rng.gammavariate(1.5, 2.0) / 3.0) for _ in range(6000)]
    pot = fit_pot(x, quantile=0.92)
    assert pot.gpd.xi == pytest.approx(1 / 3, abs=4 * pot.gpd.se_xi)
    assert pot_var(pot, 0.99) == pytest.approx(q, rel=0.08)
    assert pot_es(pot, 0.99) == pytest.approx(es, rel=0.18)
    v, lo, hi = pot_var_ci(pot, 0.99)
    assert lo < q < hi and v == pot_var(pot, 0.99)
    _, lo2, hi2 = pot_var_ci(pot, 0.99, level=0.5)
    assert hi2 - lo2 < hi - lo


def test_pot_es_requires_finite_mean_and_tail_probability():
    fit = POTFit(1.0, 1000, 100, GPDFit(1.2, 1.0, 0.1, 0.1, 0.0, 0.0, 100, "mle"))
    with pytest.raises(ValueError, match="infinite"):
        pot_es(fit, 0.99)
    assert pot_var(fit, 0.99) > 1.0
    with pytest.raises(ValueError, match="modelled tail"):
        pot_var(fit, 0.8)
    with pytest.raises(ValueError, match="m must exceed"):
        pot_return_level(fit, 5.0)


# -------------------------------------------------------------------- threshold diagnostics
def test_mean_excess_hand_values_and_gpd_linearity():
    x = [float(i) for i in range(1, 41)]
    me = mean_excess(x, [30.0, 20.0], min_exceed=5)
    assert [m.threshold for m in me] == [20.0, 30.0]  # sorted ascending
    last = me[-1]
    assert last.n_exceed == 10 and last.mean_excess == pytest.approx(5.5)
    assert last.se == pytest.approx(math.sqrt(55 / 6) / math.sqrt(10))
    # GPD(xi=0.3, beta=1): e(u) = (beta + xi u) / (1 - xi)
    y = gpd_sample(6000, 0.3, 1.0, 14)
    pts = mean_excess(y, [0.0, 1.0, 2.0])
    for p in pts:
        assert abs(p.mean_excess - (1.0 + 0.3 * p.threshold) / 0.7) < 4 * p.se + 1e-9
    default = mean_excess(y)
    assert len(default) >= 10 and default[0].threshold < default[-1].threshold
    assert all(p.n_exceed >= 10 for p in default)


def test_threshold_stability_constant_modified_scale_for_gpd_data():
    y = [v for v in gpd_sample(6000, 0.2, 1.0, 7)]
    pts = threshold_stability(y, [0.0, 0.5, 1.0, 2.0], min_exceed=20)
    assert [p.threshold for p in pts] == [0.0, 0.5, 1.0, 2.0]
    for p in pts:
        assert abs(p.xi - 0.2) < 4 * p.se_xi
        assert abs(p.beta_star - 1.0) < 4 * p.se_beta_star
        assert p.se_xi > 0 and p.se_beta_star > 0
    assert pts[0].n_exceed > pts[-1].n_exceed
    default = threshold_stability(y)
    assert len(default) >= 10


def test_threshold_stability_flags_non_gpd_body():
    # lognormal: the shape estimate keeps drifting with the threshold
    rng = random.Random(5)
    x = [math.exp(rng.gauss(0, 1)) for _ in range(5000)]
    pts = threshold_stability(x, [1.0, 3.0, 6.0, 12.0], min_exceed=20)
    assert pts[0].xi < pts[-1].xi - 0.1 or abs(pts[0].xi - pts[-1].xi) > 2 * pts[0].se_xi


# ----------------------------------------------------------------------- conditional EVT
def garch_t_returns(n, seed, nu=5.0):
    rng = random.Random(seed)
    omega, a, b = 1e-6, 0.08, 0.9
    s2 = omega / (1 - a - b)
    out = []
    for _ in range(n):
        z = (
            rng.gauss(0, 1)
            / math.sqrt(rng.gammavariate(nu / 2, 2.0) / nu)
            / math.sqrt(nu / (nu - 2))
        )
        e = math.sqrt(s2) * z
        out.append(e)
        s2 = omega + a * e * e + b * s2
    return out


def test_conditional_evt_mcneil_frey():
    r = garch_t_returns(1500, 3)
    res = conditional_evt(r, 0.99)
    assert res.garch == fit_garch(r, mean=True, dist="normal")
    # recompose: VaR = -mu + sigma_{n+1} * VaR_p(Z)
    sigma = res.garch.sigma_path(r)
    assert res.sigma_next == sigma[-1]
    assert res.var == pytest.approx(-res.garch.mu + sigma[-1] * pot_var(res.pot, 0.99), rel=1e-12)
    assert res.es == pytest.approx(-res.garch.mu + sigma[-1] * pot_es(res.pot, 0.99), rel=1e-12)
    assert res.es > res.var > 0
    assert len(res.var_path) == len(res.es_path) == len(r)
    # in-sample violation rate of the 99% VaR is close to 1% (binomial 4 sigma)
    rate = sum(1 for v, q in zip(r, res.var_path, strict=True) if -v > q) / len(r)
    assert abs(rate - 0.01) < 4 * math.sqrt(0.01 * 0.99 / len(r))
    # standardised excess losses: GPD fitted on losses of z above the 90% quantile
    assert res.pot.n_exceed == pytest.approx(0.1 * len(r), abs=2)
    # heavier GARCH-t tail => xi > 0 on the standardised innovations (nu = 5 -> xi = 0.2)
    assert abs(res.pot.gpd.xi - 0.2) < 4 * res.pot.gpd.se_xi + 0.1


def skewed(r):
    """Negative skew: crashes 1.6x larger than rallies, so the long and short tails differ."""
    return [1.6 * v if v < 0 else v for v in r]


def test_conditional_evt_sides_differ_and_are_mirror_images():
    r = skewed(garch_t_returns(1500, 8))
    long = conditional_evt(r, 0.975, n_exceed=120)
    short = conditional_evt(r, 0.975, n_exceed=120, side="short")
    assert long.side == "long" and short.side == "short"
    assert long.pot.n_exceed == short.pot.n_exceed == 120
    # independent expectation 1: the crash tail is the heavier one
    assert long.var > 1.15 * short.var and long.es > short.es
    # independent expectation 2: a short on r is a long on -r (sign symmetry of the model)
    mirror = conditional_evt([-v for v in r], 0.975, n_exceed=120)
    assert short.var == pytest.approx(mirror.var, rel=5e-3)
    assert short.es == pytest.approx(mirror.es, rel=5e-3)
    # independent expectation 3: realised exceedance frequency of each side's 97.5% VaR
    n = len(r)
    sd = math.sqrt(0.025 * 0.975 / n)
    assert abs(sum(1 for v, q in zip(r, long.var_path, strict=True) if -v > q) / n - 0.025) < 4 * sd
    assert abs(sum(1 for v, q in zip(r, short.var_path, strict=True) if v > q) / n - 0.025) < 4 * sd


def test_conditional_evt_scale_equivariance():
    r = skewed(garch_t_returns(1000, 8))
    base = conditional_evt(r, 0.975, n_exceed=80)
    big = conditional_evt([10 * v for v in r], 0.975, n_exceed=80)
    assert big.var == pytest.approx(10 * base.var, rel=2e-3)
    assert big.es == pytest.approx(10 * base.es, rel=2e-3)


def test_gpd_loglik_is_minus_inf_for_negative_excesses():
    # used to be finite for y < 0 when xi >= 0 (log(1 + xi y / beta) is defined)
    for xi in (0.3, 0.0, 1e-15, -0.2):
        assert gpd_loglik([1.0, -0.5, 2.0], xi, 1.0) == -math.inf
    assert gpd_loglik([0.0, 1.0], 0.3, 1.0) > -math.inf  # a zero excess is on the support
    assert gpd_loglik([1.0, 6.0], -0.25, 1.0) == -math.inf  # beyond endpoint beta / |xi| = 4


def test_fit_gev_never_returns_xi_below_minus_one():
    # tail (1 - x)^0.5 => xi = -2 asymptotically; likelihood unbounded for xi <= -1 (Smith 1985)
    rng = random.Random(1)
    x = [1 - rng.random() ** 2 for _ in range(40)]
    fit = fit_gev(x)
    assert fit.xi > -1.0  # used to return xi = -1.149
    assert fit.converged is False
    regular = fit_gev(SYN_MAXIMA)
    assert regular.converged is True


# --------------------------------------------------------------------------- rejected inputs
def test_rejected_inputs():
    good = gpd_sample(50, 0.2, 1.0, 1)
    with pytest.raises(ValueError, match="strictly positive"):
        fit_gpd([0.0] + good)
    with pytest.raises(ValueError, match="at least"):
        fit_gpd(good[:5])
    with pytest.raises(ValueError, match="method"):
        fit_gpd(good, method="bayes")
    with pytest.raises(ValueError, match="se must"):
        fit_gpd(good, se="boot")
    with pytest.raises(ValueError, match="finite"):
        fit_gpd(good + [float("nan")])
    with pytest.raises(ValueError, match="beta"):
        gpd_cdf(1.0, 0.1, 0.0)
    with pytest.raises(ValueError, match="p must"):
        gpd_ppf(1.0, 0.1, 1.0)
    with pytest.raises(ValueError, match="exactly one"):
        fit_pot(good)
    with pytest.raises(ValueError, match="exactly one"):
        fit_pot(good, threshold=1.0, quantile=0.9)
    with pytest.raises(ValueError, match="quantile"):
        fit_pot(good, quantile=1.0)
    with pytest.raises(ValueError, match="exceedances"):
        fit_pot(good, threshold=max(good) - 1e-9)
    with pytest.raises(ValueError, match="k must"):
        hill_estimator([1.0, 2.0, 3.0], 3)
    with pytest.raises(ValueError, match="positive"):
        hill_estimator([-1.0, -2.0, -3.0, -4.0], 2)
    with pytest.raises(ValueError, match="k"):
        hill_estimator(good, 0)
    with pytest.raises(ValueError, match="positive observations"):
        hill_plot([-1.0] * 15, k_min=5)
    with pytest.raises(ValueError, match="at least"):
        fit_gev([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="constant"):
        fit_gev([2.0] * 12)
    with pytest.raises(ValueError, match="constant"):  # constant up to an ulp
        fit_gev([0.3 if i % 2 else 0.1 + 0.2 for i in range(12)])
    with pytest.raises(ValueError, match="sigma"):
        gev_cdf(1.0, 0.0, 0.0, 0.1)
    with pytest.raises(ValueError, match="p must"):
        gev_ppf(0.0, 0.0, 1.0, 0.1)
    with pytest.raises(ValueError, match="period"):
        gev_return_level(fit_gev(SYN_MAXIMA), 1.0)
    with pytest.raises(ValueError, match="block_size"):
        block_maxima([1.0, 2.0], 0)
    with pytest.raises(ValueError, match="larger"):
        block_maxima([1.0, 2.0], 3)
    with pytest.raises(ValueError, match="thresholds"):
        mean_excess(good, [], min_exceed=5)
    with pytest.raises(ValueError, match="no threshold"):
        mean_excess(good, [1e9], min_exceed=5)
    with pytest.raises(ValueError, match="side"):
        conditional_evt(garch_t_returns(300, 1), 0.99, side="flat")
    with pytest.raises(ValueError, match="at least"):
        conditional_evt([0.01] * 100, 0.99)
