"""ARMA / ARIMA: exact likelihood, estimation, forecasts, simulation, psi-weights and ACF.

Reference numbers were produced with statsmodels 0.15.0 (``statsmodels.tsa.arima.model.ARIMA``,
``fit(cov_type="approx")``) and R 4.6.2 (``stats::arima(method = "CSS")``) on the series built
below with ``random.Random(seed)``.
"""

import math
import random
import statistics

import pytest

from vietquant.numerics import cholesky
from vietquant.stats.arima import (
    arma_acf,
    arma_acovf,
    arma_loglik,
    arma_psi_weights,
    arma_root_moduli,
    fit_arima,
    select_arima_order,
    simulate_arima,
)


def arma_series(n, phi, theta, mean, seed, burn=100):
    rng = random.Random(seed)
    e = [rng.gauss(0.0, 1.0) for _ in range(n + burn)]
    x = []
    for t in range(n + burn):
        v = e[t]
        v += sum(phi[i] * x[t - 1 - i] for i in range(len(phi)) if t - 1 - i >= 0)
        v += sum(theta[j] * e[t - 1 - j] for j in range(len(theta)) if t - 1 - j >= 0)
        x.append(v)
    return [mean + v for v in x[burn:]]


def cumsum(x, start=0.0):
    out, acc = [], start
    for v in x:
        acc += v
        out.append(acc)
    return out


Y_ARMA11 = arma_series(250, [0.6], [0.4], 2.0, 11)
Y_AR2 = arma_series(250, [0.5, -0.3], [], 1.0, 12)
Y_MA2 = arma_series(250, [], [0.5, 0.3], 0.0, 13)
Y_ARIMA111 = cumsum([0.2 + v for v in arma_series(250, [0.5], [0.3], 0.0, 14)], 10.0)
Y_ARIMA212 = cumsum(cumsum(arma_series(250, [0.4, 0.2], [-0.5], 0.0, 15)), 5.0)

# statsmodels 0.15.0: (series, order, constant, params, bse, llf, aic, aicc, bic, forecast mean,
# forecast se) with params ordered const, ar, ma, sigma2.  statsmodels stops its L-BFGS at a
# log-likelihood 4e-9 to 1e-8 below ours, so parameters agree to about 1e-5, not to rounding.
SM_STATIONARY = [
    (
        Y_ARMA11,
        (1, 0, 1),
        True,
        [1.9039637846044928, 0.46285291353782543, 0.577326356850298, 1.0806666404193879],
        [0.19212685531406595, 0.06808788179929078, 0.06318926334577647, 0.0966586974297719],
        (-364.9931679440026, 737.9863358880052, 738.1496011941276, 752.0721795594542),
        [1.7250236507143246, 1.8211408222845797, 1.8656289351868875, 1.8862203878615205],
        [1.0395511725833355, 1.4999728914236046, 1.581268742233148, 1.5981472012660551],
    ),
    (
        Y_AR2,
        (2, 0, 0),
        True,
        [0.9987288412192762, 0.33626471596067564, -0.30504964660693684, 0.9499211628153101],
        [0.06370326886761059, 0.06024073579920424, 0.06012314549969708, 0.08496379720332721],
        (-348.44512045102016, 704.8902409020403, 705.0535062081627, 718.9760845734893),
        [0.843532722437584, 1.2458051613040455, 1.1291544110023135, 0.9672158142695773],
        [0.974638991019398, 1.0282667502272032, 1.0451514413865453, 1.0577692610860179],
    ),
    (
        Y_MA2,
        (0, 0, 2),
        False,
        [0.5049530448630626, 0.3558493093416827, 0.9905489178612195],
        [0.0593404679893393, 0.054982926414661765, 0.08859726446556446],
        (-353.75891360219873, 713.5178272043975, 713.6153881800072, 724.0822099579842),
        [0.6937638111929421, 0.1723383225205607, 0.0, 0.0],
        [0.9952632405525355, 1.1149514256111468, 1.1698498338550005, 1.1698498338550005],
    ),
]


# ---------------------------------------------------------------------------- closed forms
def test_psi_weights_closed_forms():
    # AR(1): psi_j = phi^j.  MA(1): psi = (1, theta, 0, ...).
    # ARMA(1,1): psi_j = (phi + theta) phi^(j-1) for j >= 1, from the recursion
    # psi_1 = phi + theta, psi_j = phi psi_{j-1} (hand calculation).
    phi, theta = 0.7, -0.4
    assert arma_psi_weights([phi], [], 6) == pytest.approx([phi**j for j in range(7)], abs=1e-15)
    assert arma_psi_weights([], [theta], 3) == [1.0, theta, 0.0, 0.0]
    expected = [1.0] + [(phi + theta) * phi ** (j - 1) for j in range(1, 7)]
    assert arma_psi_weights([phi], [theta], 6) == pytest.approx(expected, abs=1e-15)
    assert arma_psi_weights([], [], 2) == [1.0, 0.0, 0.0]
    # a random walk has psi_j = 1: the recursion is valid without stationarity
    assert arma_psi_weights([1.0], [], 3) == [1.0, 1.0, 1.0, 1.0]


def test_acf_closed_forms():
    phi, theta = 0.7, -0.4
    # AR(1): rho_k = phi^k, gamma_0 = sigma2 / (1 - phi^2)
    assert arma_acf([phi], [], 5) == pytest.approx([phi**k for k in range(6)], abs=1e-14)
    assert arma_acovf([phi], [], 0, sigma2=2.0)[0] == pytest.approx(2.0 / (1 - phi**2), abs=1e-13)
    # MA(1): rho_1 = theta / (1 + theta^2), zero afterwards
    assert arma_acf([], [theta], 3) == pytest.approx(
        [1.0, theta / (1 + theta**2), 0.0, 0.0], abs=1e-15
    )
    # ARMA(1,1): gamma_0 = (1 + 2 phi theta + theta^2) / (1 - phi^2),
    # rho_1 = (1 + phi theta)(phi + theta) / (1 + 2 phi theta + theta^2), rho_k = phi rho_{k-1}
    g0 = (1 + 2 * phi * theta + theta**2) / (1 - phi**2)
    rho1 = (1 + phi * theta) * (phi + theta) / (1 + 2 * phi * theta + theta**2)
    assert arma_acovf([phi], [theta], 0)[0] == pytest.approx(g0, abs=1e-14)
    assert arma_acf([phi], [theta], 4) == pytest.approx(
        [1.0, rho1, phi * rho1, phi**2 * rho1, phi**3 * rho1], abs=1e-14
    )
    # white noise
    assert arma_acovf([], [], 2, sigma2=3.0) == [3.0, 0.0, 0.0]


def test_acf_psi_and_roots_match_statsmodels_arma_process():
    # statsmodels 0.15.0 ArmaProcess([1, -0.5, 0.3], [1, 0.4, 0.2, -0.1]): acf, acovf, arma2ma
    # and |arroots|, |maroots|.
    ar, ma = [0.5, -0.3], [0.4, 0.2, -0.1]
    acf = [1.0, 0.5925597874224978, 0.050841452612931826, -0.2019486271036315]
    acf += [-0.11622674933569531, 0.0024712134632417972, 0.0361036315323295, 0.017310451727192207]
    assert arma_acf(ar, ma, 7) == pytest.approx(acf, abs=1e-14)
    assert arma_acovf(ar, ma, 3) == pytest.approx(
        [2.0160714285714287, 1.1946428571428573, 0.1025, -0.40714285714285714], abs=1e-14
    )
    assert arma_psi_weights(ar, ma, 7) == pytest.approx(
        [1.0, 0.9, 0.35, -0.195, -0.2025, -0.04275, 0.039375, 0.0325125], abs=1e-15
    )
    ar_mod, ma_mod = arma_root_moduli(ar, ma)
    assert ar_mod == pytest.approx([1.8257418583505534] * 2, abs=1e-12)
    assert ma_mod == pytest.approx(
        [1.6293616804161473, 1.6293616804161473, 3.7667344443600896], abs=1e-12
    )


def test_acovf_equals_sum_of_psi_products():
    # gamma_k = sigma2 sum_j psi_j psi_{j+k}; the truncated sum converges geometrically.
    ar, ma = [0.5, -0.3], [0.4, 0.2]
    psi = arma_psi_weights(ar, ma, 400)
    gamma = arma_acovf(ar, ma, 5, sigma2=1.5)
    for k in range(6):
        direct = 1.5 * math.fsum(psi[j] * psi[j + k] for j in range(400 - k))
        assert gamma[k] == pytest.approx(direct, abs=1e-12)


def test_root_moduli_closed_forms():
    # AR(1): root 1/phi.  MA(1) with theta: root of 1 + theta z is -1/theta.
    assert arma_root_moduli([0.5], [0.25]) == ([pytest.approx(2.0)], [pytest.approx(4.0)])
    # (1 - 0.5 z)(1 - 0.2 z) = 1 - 0.7 z + 0.1 z^2: roots 2 and 5
    assert arma_root_moduli([0.7, -0.1], [])[0] == pytest.approx([2.0, 5.0], abs=1e-12)
    # a trailing zero coefficient lowers the degree
    assert arma_root_moduli([0.5, 0.0], []) == ([pytest.approx(2.0)], [])
    assert arma_root_moduli([], []) == ([], [])


# ---------------------------------------------------------------------------- likelihood
def test_loglik_matches_statsmodels_at_fixed_parameters():
    # statsmodels 0.15.0: ARIMA(Y_ARMA11, order=(2, 0, 2), trend="c").loglike(
    #   [1.5, 0.3, 0.4, 0.5, -0.2, 1.7]) = -395.3701595417772 (both filters are exact).
    ll = arma_loglik(Y_ARMA11, [0.3, 0.4], [0.5, -0.2], 1.7, constant=1.5)
    assert ll == pytest.approx(-395.3701595417772, abs=1e-10)


def test_loglik_equals_multivariate_normal_density():
    # Independent method: the exact likelihood is the N(mu, Gamma) density with Gamma built
    # from the theoretical autocovariances; evaluate it with a dense Cholesky factor.
    ar, ma, sigma2, mu = [0.6, -0.25], [0.5, 0.3, -0.2], 1.3, 0.4
    y = arma_series(40, ar, ma, mu, 5)
    n = len(y)
    gamma = arma_acovf(ar, ma, n - 1, sigma2=sigma2)
    low = cholesky([[gamma[abs(i - j)] for j in range(n)] for i in range(n)])
    z = []
    for i in range(n):  # forward substitution L z = y - mu
        z.append((y[i] - mu - sum(low[i][k] * z[k] for k in range(i))) / low[i][i])
    dense = -0.5 * n * math.log(2 * math.pi) - sum(math.log(low[i][i]) for i in range(n))
    dense -= 0.5 * sum(v * v for v in z)
    assert arma_loglik(y, ar, ma, sigma2, constant=mu) == pytest.approx(dense, abs=1e-10)
    # white noise is the i.i.d. normal log-density
    iid = -0.5 * sum(math.log(2 * math.pi * 2.0) + v * v / 2.0 for v in y)
    assert arma_loglik(y, [], [], 2.0) == pytest.approx(iid, abs=1e-11)


# ---------------------------------------------------------------------------- estimation
@pytest.mark.parametrize("case", SM_STATIONARY, ids=["arma11", "ar2", "ma2"])
def test_exact_mle_matches_statsmodels(case):
    y, order, const, params, bse, (llf, aic, aicc, bic), fc_mean, fc_se = case
    fit = fit_arima(y, order, include_constant=const)
    assert fit.converged and fit.hessian_ok
    assert fit.method == "mle" and fit.nobs == 250
    # observed 1.0e-5 (statsmodels' optimiser tolerance, see the note above the table)
    assert fit.params == pytest.approx(params, abs=5e-5)
    assert fit.stderr == pytest.approx(bse, rel=1e-4)  # two numerical Hessians; observed 2e-5
    assert fit.loglik == pytest.approx(llf, rel=1e-9)  # observed 4e-11
    assert fit.loglik >= llf - 1e-9  # our optimum is not below the reference optimum
    assert (fit.aic, fit.aicc, fit.bic) == pytest.approx((aic, aicc, bic), rel=1e-9)
    fc = fit.forecast(4)
    assert fc.mean == pytest.approx(fc_mean, abs=5e-5)
    assert fc.stderr == pytest.approx(fc_se, abs=5e-5)
    z = 1.959963984540054
    for m, s, lo, hi in zip(fc.mean, fc.stderr, fc.lower, fc.upper, strict=True):
        assert (lo, hi) == pytest.approx((m - z * s, m + z * s), abs=1e-9)
    # the reported likelihood is the exact likelihood at the reported parameters
    k = 1 if const else 0
    p, _, q = order
    again = arma_loglik(
        y,
        fit.params[k : k + p],
        fit.params[k + p : k + p + q],
        fit.sigma2,
        constant=fit.constant,
    )
    assert again == pytest.approx(fit.loglik, abs=1e-9)
    assert fit.param_names[-1] == "sigma2" and len(fit.param_names) == len(fit.params)
    assert [a + b for a, b in zip(fit.fitted, fit.residuals, strict=True)] == pytest.approx(y)


def test_residuals_and_fitted_match_statsmodels():
    # statsmodels 0.15.0: resid[:4], resid[-2:] and fittedvalues[:2] of the ARMA(1,1) fit above.
    # Tolerance 1e-4: the two optimisers stop 1e-5 apart in the parameters (observed 2.7e-5).
    fit = fit_arima(Y_ARMA11, (1, 0, 1))
    assert len(fit.residuals) == 250
    assert fit.residuals[:4] == pytest.approx(
        [1.2583363260063838, 0.393970712249176, 1.4529438785058066, -0.297824302412415], abs=1e-4
    )
    assert fit.residuals[-2:] == pytest.approx(
        [-0.33268033179996603, -0.21847804997066533], abs=1e-4
    )
    assert fit.fitted[:2] == pytest.approx([1.9039637846044928, 2.7920181245250335], abs=1e-4)
    # the concentrated variance is the mean of the squared standardised innovations; with the
    # steady-state variance 1 reached quickly, sigma2 is close to the mean squared residual
    assert fit.sigma2 == pytest.approx(statistics.fmean(v * v for v in fit.residuals), rel=5e-3)


def test_integrated_models_match_statsmodels():
    # statsmodels 0.15.0, ARIMA(Y_ARIMA111, (1,1,1), trend="t") and ARIMA(Y_ARIMA212, (2,2,1),
    # trend="n").  statsmodels handles d > 0 with an approximate diffuse prior (variance 1e6) on
    # the levels, we use the exact likelihood of the differences: log-likelihoods differ by
    # about 6e-6 and parameters by 1e-5 (d = 1) and 1.4e-4 (d = 2, a flat likelihood with
    # standard errors near 0.3), hence the looser tolerances.
    fit = fit_arima(Y_ARIMA111, (1, 1, 1))
    assert fit.params == pytest.approx(
        [0.46543231144150676, 0.5843615455081917, 0.2170872119153066, 1.0134420802884785], abs=1e-4
    )
    assert fit.stderr == pytest.approx(
        [0.18565179523291422, 0.07013935274759102, 0.08242047260353198, 0.09082710225320906],
        rel=2e-4,
    )
    assert fit.loglik == pytest.approx(-355.3317624634365, abs=5e-5)
    assert fit.bic == pytest.approx(732.7333365127319, abs=1e-4)  # uses n - d = 249
    assert fit.nobs == 249 and len(fit.residuals) == 249
    fc = fit.forecast(8)
    assert fc.mean[:3] == pytest.approx(
        [124.13126802598907, 124.97717721898184, 125.66494558895677], abs=2e-4
    )
    assert fc.mean[7] == pytest.approx(128.28339745793565, abs=2e-4)
    assert fc.stderr[:3] == pytest.approx(
        [1.0066986044931614, 2.0741943452310228, 3.0860098551528106], abs=1e-4
    )
    assert fc.stderr[7] == pytest.approx(6.93392405006538, abs=1e-4)

    fit2 = fit_arima(Y_ARIMA212, (2, 2, 1), include_constant=False)
    assert fit2.params == pytest.approx(
        [0.18741363228795677, 0.18335490415441394, -0.2649493856526844, 1.1058068844797613],
        abs=1e-3,
    )
    assert fit2.loglik == pytest.approx(-364.4023361756342, abs=5e-5)
    fc2 = fit2.forecast(8)
    assert fc2.mean[0] == pytest.approx(-328.0733573413974, abs=2e-3)
    assert fc2.mean[7] == pytest.approx(-447.7736392204192, abs=2e-3)
    assert fc2.stderr[0] == pytest.approx(1.0515735279761746, abs=5e-4)
    assert fc2.stderr[7] == pytest.approx(16.07058002838164, abs=5e-4)


def test_arima_is_arma_on_the_differences():
    # identity: fitting (p, 1, q) to y is fitting (p, 0, q) to diff(y)
    diff = [b - a for a, b in zip(Y_ARIMA111, Y_ARIMA111[1:], strict=False)]
    a = fit_arima(Y_ARIMA111, (1, 1, 1))
    b = fit_arima(diff, (1, 0, 1))
    assert a.params == pytest.approx(b.params, abs=1e-12)
    assert a.loglik == pytest.approx(b.loglik, abs=1e-10)
    # forecasts of the level are the last level plus cumulated forecasts of the differences
    fa, fb = a.forecast(5), b.forecast(5)
    assert fa.mean == pytest.approx(cumsum(fb.mean, Y_ARIMA111[-1]), abs=1e-9)
    # a pure random walk with drift: h-step se is sigma sqrt(h), mean is last + h * drift
    rw = fit_arima(Y_ARIMA111, (0, 1, 0))
    f = rw.forecast(4)
    drift = (Y_ARIMA111[-1] - Y_ARIMA111[0]) / 249
    assert rw.constant == pytest.approx(drift, abs=1e-9)
    assert f.mean == pytest.approx([Y_ARIMA111[-1] + h * drift for h in (1, 2, 3, 4)], abs=1e-8)
    assert f.stderr == pytest.approx([math.sqrt(rw.sigma2 * h) for h in (1, 2, 3, 4)], abs=1e-10)


def test_css_matches_r_arima():
    # R 4.6.2: arima(y, order, method = "CSS", optim.control = list(reltol = 1e-14)).
    # R reports var.coef from a Hessian scaled by n - d; ours uses the n - d - p residuals,
    # so standard errors are compared after the factor sqrt((n - d - p) / (n - d)).
    fit = fit_arima(Y_ARMA11, (1, 0, 1), method="css")
    assert fit.method == "css" and fit.converged
    assert fit.constant == pytest.approx(1.887580465572442, abs=5e-6)
    assert fit.ar == pytest.approx([0.462903652554880], abs=5e-6)
    assert fit.ma == pytest.approx([0.580612567166444], abs=5e-6)
    assert fit.sigma2 == pytest.approx(1.08200271833001, abs=1e-9)
    scale = math.sqrt(249 / 250)
    assert [s * scale for s in fit.stderr[:3]] == pytest.approx(
        [0.1931325140335771, 0.0682296216724706, 0.0632225575593213], rel=1e-4
    )
    assert len(fit.residuals) == 249  # aligned with y[1:]; R pads the first with zero
    assert fit.residuals[:3] == pytest.approx(
        [0.708335991530016, 1.241049845028596, -0.213815542488394], abs=5e-6
    )
    # conditional Gaussian log-likelihood of the 249 residuals
    assert fit.loglik == pytest.approx(
        -0.5 * 249 * (math.log(2 * math.pi * fit.sigma2) + 1), abs=1e-10
    )

    ma = fit_arima(Y_MA2, (0, 0, 2), include_constant=False, method="css")
    assert ma.ma == pytest.approx([0.505435419659955, 0.353080684997046], abs=5e-6)
    assert ma.sigma2 == pytest.approx(0.991933632892753, abs=1e-10)
    assert ma.loglik == pytest.approx(-353.722248768521, abs=1e-8)  # p = 0: same convention
    assert ma.stderr[:2] == pytest.approx([0.0594648205781449, 0.0545784592991388], rel=1e-4)

    integrated = fit_arima(Y_ARIMA111, (1, 1, 1), include_constant=False, method="css")
    assert integrated.ar == pytest.approx([0.634630168871443], abs=5e-6)
    assert integrated.ma == pytest.approx([0.189977273075052], abs=5e-6)
    assert integrated.sigma2 == pytest.approx(1.03734181320373, abs=1e-9)


def test_css_ar_is_ordinary_least_squares():
    # Independent closed form: CSS for AR(1) with a mean is OLS of y_t on (1, y_{t-1}).
    y = Y_AR2
    x, z = y[:-1], y[1:]
    mx, mz = statistics.fmean(x), statistics.fmean(z)
    slope = sum((a - mx) * (b - mz) for a, b in zip(x, z, strict=True)) / sum(
        (a - mx) ** 2 for a in x
    )
    intercept = mz - slope * mx
    fit = fit_arima(y, (1, 0, 0), method="css")
    assert fit.ar[0] == pytest.approx(slope, abs=1e-7)
    assert fit.constant == pytest.approx(intercept / (1 - slope), abs=1e-6)
    ssr = sum((b - intercept - slope * a) ** 2 for a, b in zip(x, z, strict=True))
    assert fit.sigma2 == pytest.approx(ssr / 249, abs=1e-10)


def test_parameter_recovery_on_long_series():
    # Round trip: estimates within 3 standard errors of the generating values.
    truth = [1.0, 0.6, -0.2, 0.5, 1.0]
    fit = fit_arima(arma_series(3000, [0.6, -0.2], [0.5], 1.0, 77), (2, 0, 1))
    assert fit.converged
    for est, se, true in zip(fit.params, fit.stderr, truth, strict=True):
        assert abs(est - true) < 3 * se
    assert max(fit.stderr[1:4]) < 0.035  # sqrt(n)-consistent: about 0.03 at n = 3000
    # integrated model simulated by the package itself: drift 0.1, sigma 2
    sim = simulate_arima(4000, ar=[0.7], ma=[-0.3], d=1, constant=0.1, sigma=2.0, seed=3)
    fit2 = fit_arima(sim, (1, 1, 1))
    for est, se, true in zip(fit2.params, fit2.stderr, [0.1, 0.7, -0.3, 4.0], strict=True):
        assert abs(est - true) < 3 * se


def test_estimates_are_stationary_and_invertible():
    # a near-unit-root, near-non-invertible process still returns roots outside the unit circle
    y = arma_series(150, [0.97], [-0.95], 0.0, 8)
    fit = fit_arima(y, (1, 0, 1))
    assert all(m > 1.0 for m in fit.ar_root_moduli + fit.ma_root_moduli)
    assert fit.ar_root_moduli == pytest.approx([1 / abs(fit.ar[0])])
    assert fit.ma_root_moduli == pytest.approx([1 / abs(fit.ma[0])])
    assert math.isfinite(fit.loglik)


def test_white_noise_model_closed_form():
    # (0, 0, 0) with a constant: mean and variance (divisor n) are the ML estimates.
    y = Y_MA2
    fit = fit_arima(y, (0, 0, 0))
    mean = statistics.fmean(y)
    var = statistics.pvariance(y)
    assert fit.params == pytest.approx([mean, var], abs=1e-12)
    # standard errors: sqrt(var / n) and var * sqrt(2 / n)
    assert fit.stderr == pytest.approx([math.sqrt(var / 250), var * math.sqrt(2 / 250)], rel=1e-5)
    assert fit.loglik == pytest.approx(-125 * (math.log(2 * math.pi * var) + 1), abs=1e-10)
    assert fit.aic == pytest.approx(-2 * fit.loglik + 4)
    assert fit.aicc == pytest.approx(fit.aic + 2 * 2 * 3 / (250 - 3))
    assert fit.bic == pytest.approx(-2 * fit.loglik + 2 * math.log(250))


# ---------------------------------------------------------------------------- robustness
def test_exact_mle_leaves_the_css_boundary():
    # Regression: on this 30-point series the CSS estimate sits on the MA boundary
    # (theta = -1) and a single climb from it stayed there (log-likelihood -42.3085).
    # statsmodels 0.15.0, ARIMA(y, (1, 0, 1), trend="c").fit(cov_type="approx"), same optimum
    # from three different start_params: params, bse and llf below.
    y = simulate_arima(30, ar=[0.9], ma=[-0.6], seed=2)
    fit = fit_arima(y, (1, 0, 1))
    assert fit.converged and fit.hessian_ok
    assert fit.params == pytest.approx(
        [0.5997699427258391, 0.8826056200746313, -0.6081426833872918, 0.8021452861414261],
        abs=5e-5,
    )
    assert fit.stderr == pytest.approx(
        [0.48979168788285105, 0.14978302144351985, 0.22625818816119608, 0.20762657694176456],
        rel=2e-4,
    )
    assert fit.loglik == pytest.approx(-39.47743389579561, abs=1e-7)
    # the CSS estimate itself is unchanged and is still the boundary point
    assert fit_arima(y, (1, 0, 1), method="css").ma[0] < -0.99


def test_larger_model_never_has_a_lower_likelihood():
    # Identity: ARMA(1,1) nests ARMA(1,0), ARMA(0,1) and white noise, so its maximised
    # likelihood cannot be below theirs.  A fit stuck in a local maximum breaks this.
    for seed in range(8):
        y = simulate_arima(120, seed=seed)
        big = fit_arima(y, (1, 0, 1)).loglik
        for order in ((0, 0, 0), (1, 0, 0), (0, 0, 1)):
            assert big >= fit_arima(y, order).loglik - 1e-7
    for seed in range(8):
        y = simulate_arima(30, ar=[0.9], ma=[-0.6], seed=seed)
        big = fit_arima(y, (1, 0, 1)).loglik
        for order in ((1, 0, 0), (0, 0, 1)):
            assert big >= fit_arima(y, order).loglik - 1e-7


@pytest.mark.parametrize("method", ["mle", "css"])
def test_fit_is_equivariant_to_the_units_of_the_series(method):
    # Identity: for y -> c y the constant and its standard error scale by c, sigma2 and its
    # standard error by c^2, AR and MA terms do not change, and the log-likelihood moves by
    # -n log c (n = number of residuals in the likelihood).  Regression: the Hessian used to
    # be taken in unscaled parameters and gave nan standard errors at 1e9 and 1e-9.
    # (the CSS estimate of the 30-point series is on the MA boundary, where no Hessian
    # exists, so CSS is checked on the 250-point series)
    y = simulate_arima(30, ar=[0.9], ma=[-0.6], seed=2) if method == "mle" else Y_ARMA11
    base = fit_arima(y, (1, 0, 1), method=method)
    assert base.hessian_ok
    n_lik = len(base.residuals)
    for c in (1e-9, 1e9):
        fit = fit_arima([c * v for v in y], (1, 0, 1), method=method)
        assert fit.hessian_ok and fit.converged
        unit = [c, 1.0, 1.0, c * c]
        for est, se, ref, ref_se, u in zip(
            fit.params, fit.stderr, base.params, base.stderr, unit, strict=True
        ):
            assert est / u == pytest.approx(ref, rel=1e-6)
            assert se / u == pytest.approx(ref_se, rel=1e-6)
        assert fit.loglik == pytest.approx(base.loglik - n_lik * math.log(c), abs=1e-6)
        assert [v / c for v in fit.forecast(3).mean] == pytest.approx(
            base.forecast(3).mean, rel=1e-6
        )
        assert [v / c for v in fit.forecast(3).stderr] == pytest.approx(
            base.forecast(3).stderr, rel=1e-6
        )


def test_exact_trend_is_constant_after_differencing_up_to_rounding():
    # 0.5 * i differences to exactly 0.5; 0.1 * i differences to 0.1 +/- 1e-16 of rounding
    # noise.  Both are a constant series and must raise (the second used to return a fit
    # with sigma2 = 4e-32).
    for slope in (0.5, 0.1, 1e-7, 3e8):
        with pytest.raises(ValueError, match="y is constant after differencing"):
            fit_arima([slope * i for i in range(60)], (1, 1, 0))
    with pytest.raises(ValueError, match="y is constant after differencing"):
        fit_arima([1e6 + 0.1 * i for i in range(60)], (0, 1, 1), include_constant=False)
    # a small but real variation next to a large level is still fitted
    rng = random.Random(1)
    noisy = [1e6 + 1e-3 * rng.gauss(0, 1) for _ in range(60)]
    assert fit_arima(noisy, (1, 0, 0)).sigma2 == pytest.approx(1e-6, rel=0.5)


# ---------------------------------------------------------------------------- selection
def test_order_selection_matches_statsmodels_grid():
    # statsmodels 0.15.0 AICc of ARIMA(Y_ARMA11, (p, 0, q), trend="c") for p, q in 0..2.
    # (statsmodels' default optimiser stops up to 1.3e-6 above our minimum on the larger models.)
    sm = {
        (0, 0): 950.3176326617445,
        (0, 1): 771.0353169577961,
        (0, 2): 741.06329553109,
        (1, 0): 792.4003068065821,
        (1, 1): 738.1496012020131,
        (1, 2): 736.8327703656976,
        (2, 0): 732.5716689648667,
        (2, 1): 732.2680013736774,
        (2, 2): 733.9902318583048,
    }
    sel = select_arima_order(Y_ARMA11, max_p=2, max_q=2, criterion="aicc")
    assert {(p, q): v for p, q, v in sel.table} == pytest.approx(sm, abs=5e-6)
    assert sel.order == (2, 0, 1) and sel.criterion == "aicc"
    assert sel.value == pytest.approx(sm[2, 1], abs=5e-6)
    assert sel.result.order == sel.order and sel.result.hessian_ok
    # BIC penalises more: statsmodels' BIC minimum on the same grid is (2, 0, 0), 746.4942473
    bic = select_arima_order(Y_ARMA11, max_p=2, max_q=2, criterion="bic")
    assert bic.order == (2, 0, 0)
    assert bic.value == pytest.approx(746.4942473301933, abs=5e-6)


# ---------------------------------------------------------------------------- simulation
def test_simulate_arima_is_seeded_and_has_the_right_moments():
    a = simulate_arima(50, ar=[0.5], ma=[0.3], seed=4)
    assert a == simulate_arima(50, ar=[0.5], ma=[0.3], seed=4)
    assert a != simulate_arima(50, ar=[0.5], ma=[0.3], seed=5)
    # sample mean and variance against the theoretical values (20,000 points; the standard
    # error of the mean is sqrt(lrv / n) = 2 * 2.6 / sqrt(20000) = 0.037)
    x = simulate_arima(20000, ar=[0.5], ma=[0.3], constant=3.0, sigma=2.0, seed=1)
    gamma0 = arma_acovf([0.5], [0.3], 0, sigma2=4.0)[0]
    assert statistics.fmean(x) == pytest.approx(3.0, abs=0.11)
    assert statistics.pvariance(x) == pytest.approx(gamma0, rel=0.05)
    # d = 1: differences of the path are the stationary draw with mean `constant`
    lev = simulate_arima(300, ar=[0.5], d=1, constant=0.2, seed=9)
    stat = simulate_arima(300, ar=[0.5], constant=0.2, seed=9)
    assert [b - a for a, b in zip(lev, lev[1:], strict=False)] == pytest.approx(stat[1:], abs=1e-9)
    assert lev[0] == pytest.approx(stat[0])
    # burn = 0 with no dynamics is the raw seeded Gaussian stream
    rng = random.Random(2)
    assert simulate_arima(3, sigma=1.5, seed=2, burn=0) == [rng.gauss(0.0, 1.5) for _ in range(3)]


def test_fitted_simulate_averages_to_the_forecast():
    # Monte Carlo vs the closed-form forecast: mean within 3 se / sqrt(N), sd within 5%.
    fit = fit_arima(Y_ARIMA111, (1, 1, 1))
    fc = fit.forecast(3)
    n_paths = 3000
    paths = [fit.simulate(3, seed=s) for s in range(n_paths)]
    assert paths[0] == fit.simulate(3, seed=0)
    for h in range(3):
        draws = [p[h] for p in paths]
        assert abs(statistics.fmean(draws) - fc.mean[h]) < 3 * fc.stderr[h] / math.sqrt(n_paths)
        assert statistics.pstdev(draws) == pytest.approx(fc.stderr[h], rel=0.05)


# ---------------------------------------------------------------------------- validation
def test_validation_errors():
    with pytest.raises(ValueError, match="y must contain only finite"):
        fit_arima([1.0, float("nan"), 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="order must be"):
        fit_arima(Y_AR2, (1, 0))
    with pytest.raises(ValueError, match="order p must be an integer"):
        fit_arima(Y_AR2, (-1, 0, 0))
    with pytest.raises(ValueError, match="method must be"):
        fit_arima(Y_AR2, (1, 0, 0), method="ols")
    with pytest.raises(ValueError, match="include_constant must be a bool"):
        fit_arima(Y_AR2, (1, 0, 0), include_constant=1)
    with pytest.raises(ValueError, match="y needs more observations"):
        fit_arima([1.0, 2.0, 1.5, 2.5, 1.0, 2.0], (2, 0, 2))
    with pytest.raises(ValueError, match="y is constant after differencing"):
        fit_arima([float(i) for i in range(30)], (1, 1, 0))
    with pytest.raises(ValueError, match="steps must be an integer"):
        fit_arima(Y_AR2, (1, 0, 0)).forecast(0)
    with pytest.raises(ValueError, match="alpha must be strictly between"):
        fit_arima(Y_AR2, (1, 0, 0)).forecast(2, alpha=1.5)
    with pytest.raises(ValueError, match="seed must be an integer"):
        fit_arima(Y_AR2, (1, 0, 0)).simulate(2, seed=1.5)
    with pytest.raises(ValueError, match="criterion must be"):
        select_arima_order(Y_AR2, criterion="hq")
    with pytest.raises(ValueError, match="max_p must be an integer"):
        select_arima_order(Y_AR2, max_p=-1)
    with pytest.raises(ValueError, match="ar must describe a stationary"):
        arma_acovf([1.1], [], 3)
    with pytest.raises(ValueError, match="ar must describe a stationary"):
        arma_loglik(Y_AR2, [0.5, 0.6], [], 1.0)
    with pytest.raises(ValueError, match="sigma2 must be positive"):
        arma_loglik(Y_AR2, [0.5], [], 0.0)
    with pytest.raises(ValueError, match="constant must be finite"):
        arma_loglik(Y_AR2, [0.5], [], 1.0, constant=float("inf"))
    with pytest.raises(ValueError, match="ma must contain only finite"):
        arma_psi_weights([0.5], [float("nan")], 3)
    with pytest.raises(ValueError, match="n must be an integer"):
        arma_psi_weights([0.5], [], -1)
    with pytest.raises(ValueError, match="nlags must be an integer"):
        arma_acf([0.5], [], -1)
    with pytest.raises(ValueError, match="ar must contain only finite"):
        arma_root_moduli([float("inf")], [])
    with pytest.raises(ValueError, match="sigma must be positive"):
        simulate_arima(10, sigma=-1.0)
    with pytest.raises(ValueError, match="ar must describe a stationary"):
        simulate_arima(10, ar=[1.0])
    with pytest.raises(ValueError, match="burn must be an integer"):
        simulate_arima(10, burn=-1)
