"""VAR(p): estimation, criteria, forecasts, causality, impulse responses, FEVD, eigenvalues.

Reference numbers were produced with statsmodels 0.15.0 (``statsmodels.tsa.api.VAR``), numpy
2.5.5 (``numpy.linalg.eigvals``) and scipy 1.18.1 (``scipy.stats.f.sf``) on the series built
below with ``random.Random(seed)``.
"""

import cmath
import math
import random
import statistics

import pytest

from vietquant.stats.distributions import chi2_sf
from vietquant.stats.varmodel import (
    _f_sf,
    eigenvalues,
    fit_var,
    select_var_order,
    simulate_var,
)

A1 = [[0.5, 0.1, 0.0], [0.2, 0.3, 0.1], [0.0, -0.2, 0.4]]
A2 = [[0.1, 0.0, 0.05], [0.0, 0.1, 0.0], [0.1, 0.0, -0.1]]
MIX = [[1.0, 0.0, 0.0], [0.4, 0.8, 0.0], [-0.2, 0.3, 0.6]]
C = [0.5, -0.2, 0.1]


def var_series(n, seed, burn=50):
    rng = random.Random(seed)
    y = [[0.0] * 3, [0.0] * 3]
    for _ in range(n + burn):
        z = [rng.gauss(0.0, 1.0) for _ in range(3)]
        row = []
        for i in range(3):
            v = C[i] + sum(MIX[i][j] * z[j] for j in range(3))
            v += sum(A1[i][j] * y[-1][j] + A2[i][j] * y[-2][j] for j in range(3))
            row.append(v)
        y.append(row)
    return y[-n:]


DATA = var_series(200, 21)
FIT = fit_var(DATA, 2)


def flat(m):
    return [v for row in m for v in row]


# ---------------------------------------------------------------------------- eigenvalues
def test_eigenvalues_known_matrices():
    # diagonal and triangular: the diagonal
    assert eigenvalues([[2.0, 0.0], [0.0, -3.0]]) == [complex(-3.0), complex(2.0)]
    tri = eigenvalues([[1.0, 5.0, 7.0], [0.0, 4.0, 2.0], [0.0, 0.0, -2.5]])
    assert [z.real for z in tri] == pytest.approx([4.0, -2.5, 1.0], abs=1e-13)
    assert all(z.imag == 0.0 for z in tri)
    # rotation by 90 degrees: +/- i
    rot = eigenvalues([[0.0, -1.0], [1.0, 0.0]])
    assert rot == [pytest.approx(1j), pytest.approx(-1j)]
    # rotation-scaling r [[cos, -sin], [sin, cos]]: r exp(+/- i t)
    r, t = 0.9, 0.7
    pair = eigenvalues([[r * math.cos(t), -r * math.sin(t)], [r * math.sin(t), r * math.cos(t)]])
    assert pair[0] == pytest.approx(cmath.rect(r, t), abs=1e-14)
    assert pair[1] == pytest.approx(cmath.rect(r, -t), abs=1e-14)
    # companion matrix of (x - 1)(x - 2)(x - 3) = x^3 - 6 x^2 + 11 x - 6
    comp = eigenvalues([[6.0, -11.0, 6.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert [z.real for z in comp] == pytest.approx([3.0, 2.0, 1.0], abs=1e-12)
    # companion of x^4 - 1: the four roots of unity (equal moduli, so compare as a set)
    unity = eigenvalues([[0.0, 0.0, 0.0, 1.0], [1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    ordered = sorted(unity, key=lambda z: (round(z.real, 9), round(z.imag, 9)))
    assert ordered == [pytest.approx(z, abs=1e-13) for z in (-1, -1j, 1j, 1)]
    # a defective matrix (Jordan block): repeated eigenvalue 2
    assert eigenvalues([[2.0, 1.0], [0.0, 2.0]]) == [complex(2.0), complex(2.0)]
    assert eigenvalues([[7.5]]) == [complex(7.5)]
    assert eigenvalues([[0.0, 0.0], [0.0, 0.0]]) == [0j, 0j]


def test_eigenvalues_match_numpy_and_invariants():
    # numpy 2.5.5: numpy.linalg.eigvals of the 6 x 6 uniform(-1, 1) matrix from Random(5).
    rng = random.Random(5)
    m = [[rng.uniform(-1, 1) for _ in range(6)] for _ in range(6)]
    expected = [
        0.7316396660008566 + 1.5442310200032414j,
        0.7316396660008566 - 1.5442310200032414j,
        -1.3779310671628857 + 0.3630177393510839j,
        -1.3779310671628857 - 0.3630177393510839j,
        0.7299188319472513 + 0j,
        -0.07898346840822229 + 0j,
    ]
    got = eigenvalues(m)
    assert got == [pytest.approx(z, abs=1e-13) for z in expected]
    # invariants on badly scaled random matrices: sum = trace, conjugate pairs
    for seed in range(5):
        rng = random.Random(seed)
        n = 12
        a = [[rng.gauss(0, 1) * 10 ** rng.uniform(-2, 2) for _ in range(n)] for _ in range(n)]
        ev = eigenvalues(a)
        trace = sum(a[i][i] for i in range(n))
        scale = max(abs(z) for z in ev)
        assert sum(ev).real == pytest.approx(trace, abs=1e-10 * scale)
        assert abs(sum(ev).imag) < 1e-10 * scale
        assert [abs(z) for z in ev] == sorted((abs(z) for z in ev), reverse=True)


def test_f_survival_function_matches_scipy():
    # scipy 1.18.1: scipy.stats.f.sf(x, dfn, dfd)
    cases = [
        (0.5, 2, 10, 0.6209213230591552),
        (2.3, 4, 573, 0.05762718644506352),
        (1.0, 6, 30, 0.44352072204564186),
        (7.5, 1, 3, 0.07142153823145014),
        (0.01, 12, 500, 0.999999999934749),
    ]
    for x, dfn, dfd, expected in cases:
        assert _f_sf(x, dfn, dfd) == pytest.approx(expected, abs=1e-12)
    assert _f_sf(0.0, 3, 9) == 1.0
    # F(1, d) is the square of a Student t: sf(1, 1, inf-ish) -> 2 * (1 - Phi(1)) = 0.3173
    assert _f_sf(1.0, 1, 10**7) == pytest.approx(0.31731050786291415, abs=1e-6)


# ---------------------------------------------------------------------------- estimation
def test_coefficients_and_covariance_match_statsmodels():
    # statsmodels 0.15.0: VAR(DATA).fit(2, trend="c"): params.T, stderr.T, sigma_u.
    params = [
        [
            0.5752727141063714,
            0.49542054769119104,
            0.07820152057179797,
            0.16654306115060008,
            0.09859817252797363,
            0.0036311204831540487,
            -0.15058574118724177,
        ],
        [
            -0.27043437362319955,
            0.16915670796744878,
            0.3201939399251207,
            0.1645668837386041,
            -0.01654910496010964,
            0.1057891300770099,
            0.05074488852466484,
        ],
        [
            0.04765892218386426,
            0.09032726299441758,
            -0.16726913750490202,
            0.41342477495034885,
            0.022756184501131548,
            -0.0012577612090788196,
            -0.09571403817651654,
        ],
    ]
    stderr = [
        [
            0.15052570539592866,
            0.08371635429825731,
            0.08952706274531055,
            0.10833816562646735,
            0.08507159162585416,
            0.09086398555308624,
            0.10670650970566004,
        ],
        [
            0.14312614187306166,
            0.07960101413158337,
            0.08512607896611385,
            0.10301246304035203,
            0.08088963051448685,
            0.08639728113690408,
            0.10146101628781747,
        ],
        [
            0.11056389902058301,
            0.06149120190905429,
            0.06575927413159059,
            0.07957637516391879,
            0.0624866486511454,
            0.06674126852203988,
            0.07837789388133677,
        ],
    ]
    sigma_u = [
        [0.858074384511321, 0.34108470084580084, -0.1476884442308573],
        [0.34108470084580084, 0.7757852612298693, 0.15333717920163747],
        [-0.1476884442308573, 0.15333717920163747, 0.4629459473171398],
    ]
    assert (FIT.neqs, FIT.lags, FIT.nobs, FIT.n_total, FIT.trend) == (3, 2, 198, 200, "c")
    assert flat(FIT.params) == pytest.approx(flat(params), abs=1e-12)
    assert flat(FIT.stderr) == pytest.approx(flat(stderr), abs=1e-13)
    assert flat(FIT.sigma_u) == pytest.approx(flat(sigma_u), abs=1e-13)
    # layout: intercept, then A_1 and A_2 row by row
    assert FIT.intercept == pytest.approx([row[0] for row in params], abs=1e-12)
    assert FIT.coefs[0][1] == pytest.approx(params[1][1:4], abs=1e-12)
    assert FIT.coefs[1][2] == pytest.approx(params[2][4:7], abs=1e-12)
    assert FIT.trend_coef == (0.0, 0.0, 0.0)
    # identities: t = b / se, two-sided normal p-value, ML covariance = df-adjusted * (T - m) / T
    for b, se, t, p in zip(
        flat(FIT.params), flat(FIT.stderr), flat(FIT.tvalues), flat(FIT.pvalues), strict=True
    ):
        assert t == pytest.approx(b / se)
        assert p == pytest.approx(math.erfc(abs(t) / math.sqrt(2.0)), abs=1e-15)
    assert flat(FIT.sigma_u_mle) == pytest.approx(
        [v * (198 - 7) / 198 for v in flat(FIT.sigma_u)], abs=1e-15
    )
    # OLS residuals are orthogonal to the constant and to the lagged data
    for i in range(3):
        assert abs(sum(r[i] for r in FIT.residuals)) < 1e-10
        assert abs(sum(r[i] * y[0] for r, y in zip(FIT.residuals, DATA[1:], strict=False))) < 1e-9
    assert FIT.last_obs == tuple(tuple(r) for r in DATA[-2:])


def test_information_criteria_match_statsmodels():
    # statsmodels 0.15.0: llf, aic, bic, hqic, fpe of the fit above.
    expected = [
        -673.6977470809691,
        -1.4964822388142067,
        -1.1477266446496348,
        -1.3553175663503316,
        0.22393626526955418,
    ]
    got = [FIT.loglik, FIT.aic, FIT.bic, FIT.hqic, FIT.fpe]
    assert got == pytest.approx(expected, abs=1e-12)


def test_trend_model_matches_statsmodels():
    # statsmodels 0.15.0: VAR(DATA).fit(2, trend="ct"): first equation of params.T and the
    # 3-step forecast.  The trend regressor is the date index 3..200 and continues at 201.
    eq0 = [
        0.7653455606180333,
        -0.0014296391880789733,
        0.4821990670333399,
        0.09087367630188317,
        0.15296093675786177,
        0.08647087178479353,
        0.01095512456711527,
        -0.16617827671066768,
    ]
    fc = [
        [1.0376540426090028, 0.6500891807950621, 0.4662851656215399],
        [0.8773000330624013, 0.4990168130090409, 0.023852477818524287],
        [0.9665202449267323, 0.19656559259864625, -0.011684690101440664],
    ]
    fit = fit_var(DATA, 2, trend="ct")
    assert fit.params[0] == pytest.approx(eq0, abs=1e-12)
    assert fit.trend_coef[0] == pytest.approx(eq0[1], abs=1e-13)
    assert flat(fit.forecast(3).mean) == pytest.approx(flat(fc), abs=1e-12)
    # trend="n": no deterministic terms, so parameters are exactly the lag coefficients
    none = fit_var(DATA, 1, trend="n")
    assert none.intercept == (0.0, 0.0, 0.0) and len(none.params[0]) == 3
    assert none.params == none.coefs[0]


def test_univariate_var_is_autoregression_by_ols():
    # K = 1, p = 1 is the simple regression of y_t on (1, y_{t-1})
    y = [row[0] for row in DATA]
    x, z = y[:-1], y[1:]
    mx, mz = statistics.fmean(x), statistics.fmean(z)
    slope = sum((a - mx) * (b - mz) for a, b in zip(x, z, strict=True)) / sum(
        (a - mx) ** 2 for a in x
    )
    fit = fit_var([[v] for v in y], 1)
    assert fit.coefs[0][0][0] == pytest.approx(slope, abs=1e-12)
    assert fit.intercept[0] == pytest.approx(mz - slope * mx, abs=1e-12)
    ssr = sum((b - mz - slope * (a - mx)) ** 2 for a, b in zip(x, z, strict=True))
    assert fit.sigma_u[0][0] == pytest.approx(ssr / (199 - 2), abs=1e-12)
    # lag 0 with a constant: the sample mean and covariance
    zero = fit_var(DATA, 0)
    assert zero.intercept == pytest.approx(
        [statistics.fmean(r[i] for r in DATA) for i in range(3)], abs=1e-12
    )
    assert zero.sigma_u[1][1] == pytest.approx(statistics.variance(r[1] for r in DATA))
    assert zero.spectral_radius == 0.0 and zero.is_stable
    assert zero.forecast(2).mean[1] == pytest.approx(zero.intercept)


def test_lag_order_selection_matches_statsmodels():
    # statsmodels 0.15.0: VAR(DATA).select_order(5, trend="c"): ics["aic"], ics["bic"] and
    # selected_orders = {aic: 2, bic: 1, hqic: 1, fpe: 2}.
    aic = [
        -0.7826539610666671,
        -1.4725591914416327,
        -1.4823132474064393,
        -1.4203642139997055,
        -1.3744408149879597,
        -1.3661042285514893,
    ]
    bic = [
        -0.7323001217041479,
        -1.271143833991556,
        -1.1298363718688051,
        -0.9168258203745138,
        -0.7198409032752102,
        -0.5604427987511824,
    ]
    sel = select_var_order(DATA, 5)
    assert sel.aic == pytest.approx(aic, abs=1e-12)
    assert sel.bic == pytest.approx(bic, abs=1e-12)
    assert sel.selected == {"aic": 2, "bic": 1, "hqic": 1, "fpe": 2}
    assert (sel.max_lags, sel.nobs) == (5, 195)
    # with max_lags equal to the fitted lag the common sample is the fit sample
    same = select_var_order(DATA, 2)
    assert (same.aic[2], same.bic[2], same.hqic[2], same.fpe[2]) == pytest.approx(
        (FIT.aic, FIT.bic, FIT.hqic, FIT.fpe), abs=1e-12
    )
    # FPE = exp(AIC) to first order: ((T + m) / (T - m))^K vs exp(2 K m / T)
    assert math.log(FIT.fpe) == pytest.approx(FIT.aic, abs=5e-3)


# ---------------------------------------------------------------------------- dynamics
def test_forecast_and_mse_match_statsmodels():
    # statsmodels 0.15.0: forecast(DATA[-2:], 3) and mse(3)[2].
    fc = [
        [1.1697121913413788, 0.5630648448472892, 0.5134358940139017],
        [1.0760817743229882, 0.4140596646684304, 0.11707142651243896],
        [1.2003231813203468, 0.12970024954730236, 0.10076623134950233],
    ]
    mse3 = [
        [1.2212722158971423, 0.5652693187940332, -0.14121780462564787],
        [0.5652693187940332, 1.0227683335153135, 0.15171556393883182],
        [-0.14121780462564787, 0.15171556393883182, 0.5359151246622827],
    ]
    out = FIT.forecast(3, alpha=0.1)
    assert flat(out.mean) == pytest.approx(flat(fc), abs=1e-12)
    assert flat(out.mse[2]) == pytest.approx(flat(mse3), abs=1e-12)
    assert flat(FIT.forecast_mse(3)[2]) == pytest.approx(flat(mse3), abs=1e-12)
    # one step ahead the MSE is sigma_u; intervals are mean -/+ z sqrt(diag)
    assert flat(out.mse[0]) == pytest.approx(flat(FIT.sigma_u), abs=1e-15)
    z = 1.6448536269514722
    for h in range(3):
        for i in range(3):
            se = math.sqrt(out.mse[h][i][i])
            assert out.stderr[h][i] == pytest.approx(se)
            assert out.lower[h][i] == pytest.approx(out.mean[h][i] - z * se, abs=1e-9)
            assert out.upper[h][i] == pytest.approx(out.mean[h][i] + z * se, abs=1e-9)
    # far ahead a stable VAR forecasts its unconditional mean (I - A1 - A2)^-1 c
    far = FIT.forecast(300).mean[-1]
    for i in range(3):
        implied = FIT.intercept[i] + sum(
            (FIT.coefs[0][i][j] + FIT.coefs[1][i][j]) * far[j] for j in range(3)
        )
        assert far[i] == pytest.approx(implied, abs=1e-10)


def test_impulse_responses_match_statsmodels():
    # statsmodels 0.15.0: ma_rep(3)[3] and orth_ma_rep(4)[4].
    irf3 = [
        [0.2437176973393355, 0.04936073201766623, -0.012418586782046867],
        [0.13349401564458704, 0.07366545380595044, 0.11218818306230323],
        [0.04489929163255049, -0.059824594804834895, -0.04221872171341012],
    ]
    oirf4 = [
        [0.16974163746219875, 0.03085076034185184, -0.007142351956470038],
        [0.1010175523416953, 0.042330740429502585, 0.030878724624206547],
        [0.017065421394637355, -0.028074385185248272, -0.0262331985167662],
    ]
    irf = FIT.irf(4)
    assert len(irf) == 5
    assert flat(irf[3]) == pytest.approx(flat(irf3), abs=1e-13)
    assert flat(FIT.irf(4, orthogonalised=True)[4]) == pytest.approx(flat(oirf4), abs=1e-13)
    # Psi_0 = I, Psi_1 = A_1, Psi_2 = A_1^2 + A_2
    assert irf[0] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert flat(irf[1]) == pytest.approx(flat(FIT.coefs[0]), abs=1e-15)
    a1, a2 = FIT.coefs
    psi2 = [
        [sum(a1[i][k] * a1[k][j] for k in range(3)) + a2[i][j] for j in range(3)] for i in range(3)
    ]
    assert flat(irf[2]) == pytest.approx(flat(psi2), abs=1e-14)
    # Theta_0 is the lower Cholesky factor of sigma_u: Theta_0 Theta_0' = sigma_u
    theta0 = FIT.irf(0, orthogonalised=True)[0]
    assert theta0[0][1] == theta0[0][2] == theta0[1][2] == 0.0
    rebuilt = [
        [sum(theta0[i][k] * theta0[j][k] for k in range(3)) for j in range(3)] for i in range(3)
    ]
    assert flat(rebuilt) == pytest.approx(flat(FIT.sigma_u), abs=1e-14)


def test_fevd_matches_statsmodels_and_rows_sum_to_one():
    # statsmodels 0.15.0: fevd(6).decomp[:, 4, :] (horizon 5).
    fevd5 = [
        [0.9807635228285563, 0.011343014068734005, 0.007893463102709455],
        [0.23702237696221606, 0.7346782028258989, 0.028299420211884994],
        [0.0527961566729276, 0.149327492422584, 0.7978763509044885],
    ]
    out = FIT.fevd(8)
    assert len(out) == 8
    assert flat(out[4]) == pytest.approx(flat(fevd5), abs=1e-13)
    for horizon in out:
        for row in horizon:
            assert math.fsum(row) == pytest.approx(1.0, abs=1e-14)
            assert all(0.0 <= v <= 1.0 for v in row)
    # horizon 1 with a recursive ordering: the first variable is explained by its own shock
    assert out[0][0] == pytest.approx([1.0, 0.0, 0.0], abs=1e-15)
    # the shares are the orthogonalised MSE contributions over the MSE diagonal
    theta = FIT.irf(4, orthogonalised=True)
    mse = FIT.forecast_mse(5)[4]
    for i in range(3):
        for j in range(3):
            share = sum(t[i][j] ** 2 for t in theta) / mse[i][i]
            assert out[4][i][j] == pytest.approx(share, abs=1e-13)


def test_granger_causality_matches_statsmodels():
    # statsmodels 0.15.0: test_causality(caused, causing, kind="wald") and kind="f":
    # (statistic, p-value, F statistic, F p-value, df, F df).
    cases = [
        (0, 1, 0.9435748227032156, 0.6238861299299294, 0.4717874113516078, 0.624128261388204, 2),
        (
            2,
            [0, 1],
            7.92161701811181,
            0.09449203103170609,
            1.9804042545279525,
            0.09603351827083677,
            4,
        ),
        (
            [0, 1],
            2,
            7.246744132818095,
            0.12340943113916601,
            1.8116860332045237,
            0.12500985878794355,
            4,
        ),
    ]
    for caused, causing, wald, p_wald, f_stat, p_f, df in cases:
        g = FIT.granger_causality(caused, causing)
        assert g.statistic == pytest.approx(wald, abs=1e-11)
        assert g.pvalue == pytest.approx(p_wald, abs=1e-12)
        assert g.f_statistic == pytest.approx(f_stat, abs=1e-11)
        assert g.f_pvalue == pytest.approx(p_f, abs=1e-12)
        assert g.df == df and g.f_df == (df, 573)  # 573 = K (T - m) = 3 * (198 - 7)
        assert g.pvalue == pytest.approx(chi2_sf(g.statistic, df))
    # one restriction: the Wald statistic is the squared t-ratio of that coefficient
    one = fit_var(DATA, 1)
    g = one.granger_causality(0, 2)
    assert g.statistic == pytest.approx(one.tvalues[0][3] ** 2, abs=1e-10)
    assert g.caused == (0,) and g.causing == (2,)


def test_granger_detects_a_one_way_link():
    # x leads y by construction and y never enters x: reject one direction only.
    rng = random.Random(3)
    x, y = [0.0], [0.0]
    for _ in range(400):
        x.append(0.5 * x[-1] + rng.gauss(0, 1))
        y.append(0.3 * y[-1] + 0.6 * x[-2] + rng.gauss(0, 1))
    fit = fit_var(list(zip(x, y, strict=True)), 1)
    assert fit.granger_causality(1, 0).pvalue < 1e-10
    assert fit.granger_causality(0, 1).pvalue > 0.05


# ---------------------------------------------------------------------------- conditioning
def _bivariate():
    return simulate_var(
        [[[0.5, 0.1], [0.2, 0.3]]], [[1.0, 0.3], [0.3, 0.5]], 200, intercept=[0.2, -0.1], seed=17
    )


# statsmodels 0.15.0, VAR(_bivariate()).fit(2, trend="c"): sigma_u and the Wald statistic of
# test_causality(0, 1, kind="wald").
BIV_SIGMA_U = [
    [0.8947562876889925, 0.23199909142535516],
    [0.23199909142535516, 0.4716051935389245],
]
BIV_WALD = 8.739508857642257


def test_var_is_invariant_to_level_shifts():
    # Identity: with a constant in the model, adding a level to one series changes only the
    # intercepts.  Regression: Z'Z was inverted without centring, and a shift of 1e6 moved
    # sigma_u[0][0] from 0.9576 to 860.41 on the reviewer's data.  The oracle is the
    # statsmodels fit of the unshifted data; at 1e6 the shifted data themselves carry
    # 1e-10 of rounding, hence rel 1e-8.
    data = _bivariate()
    base = fit_var(data, 2)
    assert flat(base.sigma_u) == pytest.approx(flat(BIV_SIGMA_U), abs=1e-13)
    assert base.granger_causality(0, 1).statistic == pytest.approx(BIV_WALD, abs=1e-11)
    for shift in (1e5, 1e6):
        fit = fit_var([[r[0] + shift, r[1]] for r in data], 2)
        assert flat(fit.sigma_u) == pytest.approx(flat(BIV_SIGMA_U), rel=1e-8)
        assert fit.granger_causality(0, 1).statistic == pytest.approx(BIV_WALD, rel=1e-8)
        assert fit.granger_causality(1, 0).statistic == pytest.approx(
            base.granger_causality(1, 0).statistic, rel=1e-8
        )
        assert flat(fit.coefs[0]) == pytest.approx(flat(base.coefs[0]), abs=1e-8)
        assert flat(fit.coefs[1]) == pytest.approx(flat(base.coefs[1]), abs=1e-8)
        assert [row[1:] for row in fit.stderr] == [
            pytest.approx(row[1:], rel=1e-8) for row in base.stderr
        ]
        assert (fit.loglik, fit.aic, fit.bic) == pytest.approx(
            (base.loglik, base.aic, base.bic), abs=1e-7
        )
        # intercepts move by (I - A_1 - A_2) applied to the shift vector (shift, 0)
        for i in range(2):
            lag_sum = base.coefs[0][i][0] + base.coefs[1][i][0]
            moved = base.intercept[i] + ((1.0 if i == 0 else 0.0) - lag_sum) * shift
            assert fit.intercept[i] == pytest.approx(moved, rel=1e-9, abs=1e-4)
        fc, ref = fit.forecast(3), base.forecast(3)
        assert [r[0] - shift for r in fc.mean] == pytest.approx([r[0] for r in ref.mean], abs=1e-4)
        assert [r[1] for r in fc.mean] == pytest.approx([r[1] for r in ref.mean], abs=1e-6)
    # the same holds for lag selection
    sel = select_var_order([[r[0] + 1e6, r[1]] for r in data], 4)
    assert sel.aic == pytest.approx(select_var_order(data, 4).aic, abs=1e-7)


def test_var_is_equivariant_to_column_units():
    # Identity: y_i -> c_i y_i gives A[i][j] c_i / c_j, sigma_u[i][j] c_i c_j, unchanged
    # t-values, Granger statistics, spectral radius and FEVD, and a log-likelihood lower by
    # T * sum(log c_i).  Regression: a return (1e-2) beside a value of order 2e13 raised
    # "collinear".
    data = _bivariate()
    base = fit_var(data, 2)
    c = (1e-2, 5e12)
    fit = fit_var([[r[0] * c[0], r[1] * c[1]] for r in data], 2)
    for i in range(2):
        for j in range(2):
            assert fit.sigma_u[i][j] == pytest.approx(BIV_SIGMA_U[i][j] * c[i] * c[j], rel=1e-10)
            for lag in range(2):
                assert fit.coefs[lag][i][j] == pytest.approx(
                    base.coefs[lag][i][j] * c[i] / c[j], rel=1e-9
                )
        assert fit.intercept[i] == pytest.approx(base.intercept[i] * c[i], rel=1e-9)
    assert flat(fit.tvalues) == pytest.approx(flat(base.tvalues), rel=1e-9)
    assert fit.granger_causality(0, 1).statistic == pytest.approx(BIV_WALD, rel=1e-10)
    assert fit.spectral_radius == pytest.approx(base.spectral_radius, rel=1e-10)
    assert flat(fit.fevd(5)[4]) == pytest.approx(flat(base.fevd(5)[4]), abs=1e-10)
    shift = 198 * (math.log(c[0]) + math.log(c[1]))
    assert fit.loglik == pytest.approx(base.loglik - shift, abs=1e-8)
    assert fit.aic == pytest.approx(base.aic + 2 * shift / 198, abs=1e-10)
    # a column without variation is reported as such, whatever its level
    with pytest.raises(ValueError, match="column 1 has no variation"):
        fit_var([[r[0], 3e9] for r in data], 1)
    with pytest.raises(ValueError, match="collinear"):
        fit_var([[r[0], 2.0 * r[0] + 1e7] for r in data], 1)


def test_eigenvalues_are_scale_equivariant():
    # numpy 2.5.5: numpy.linalg.eigvals([[1, 2, .5], [3, 4, 1], [.2, .1, 7]]).
    # Regression: 1e-160 * B returned wrong moduli and 1e160 * B did not converge.
    b = [[1.0, 2.0, 0.5], [3.0, 4.0, 1.0], [0.2, 0.1, 7.0]]
    expected = [7.113017019540789, 5.259844411480249, -0.37286143102103875]
    for c in (1e-160, 1e-8, 1.0, 1e8, 1e160):
        got = eigenvalues([[c * v for v in row] for row in b])
        assert [z.real / c for z in got] == pytest.approx(expected, rel=1e-13)
        assert all(z.imag == 0.0 for z in got)
    # a complex pair scales the same way: c * 0.9 exp(+/- i pi / 2)
    for c in (1e-200, 1e200):
        pair = eigenvalues([[0.0, -0.81 * c], [c, 0.0]])
        assert [z / c for z in pair] == [pytest.approx(0.9j), pytest.approx(-0.9j)]


# ---------------------------------------------------------------------------- stability
def test_stability_matches_statsmodels_roots():
    # statsmodels 0.15.0: sorted 1 / |roots| of the fit (companion eigenvalue moduli).
    moduli = [
        0.693353656682777,
        0.43026466474202685,
        0.43026466474202685,
        0.24532823729634054,
        0.17355584853958372,
        0.11604927603741332,
    ]
    assert FIT.eigenvalue_moduli() == pytest.approx(moduli, abs=1e-12)
    assert FIT.spectral_radius == pytest.approx(moduli[0], abs=1e-12)
    assert FIT.is_stable
    comp = FIT.companion()
    assert len(comp) == 6 and comp[3][:3] == [1.0, 0.0, 0.0] and comp[5][2] == 1.0
    assert comp[0][3:] == pytest.approx(FIT.coefs[1][0])
    # the true process: companion radius of (A1, A2) is below one
    true_fit_like = max(abs(z) for z in eigenvalues(_companion_of(A1, A2)))
    assert true_fit_like < 1.0


def _companion_of(a1, a2):
    out = [[0.0] * 6 for _ in range(6)]
    for i in range(3):
        out[i][:3] = a1[i]
        out[i][3:] = a2[i]
        out[3 + i][i] = 1.0
    return out


def test_unstable_var_is_detected():
    # An explosive bivariate system: x grows by 3% a period, y follows x.
    rng = random.Random(7)
    x, y = [1.0], [0.0]
    for _ in range(120):
        x.append(1.03 * x[-1] + rng.gauss(0, 0.1))
        y.append(0.5 * y[-1] + 0.2 * x[-2] + rng.gauss(0, 0.1))
    fit = fit_var(list(zip(x, y, strict=True)), 1)
    assert fit.spectral_radius == pytest.approx(1.03, abs=0.01)
    assert not fit.is_stable
    with pytest.raises(ValueError, match="unstable VAR"):
        simulate_var([[[1.03, 0.0], [0.2, 0.5]]], [[1.0, 0.0], [0.0, 1.0]], 10)
    # a random walk sits on the boundary and is rejected as well
    with pytest.raises(ValueError, match="unstable VAR"):
        simulate_var([[[1.0]]], [[1.0]], 10)


# ---------------------------------------------------------------------------- simulation
def test_simulate_var_round_trip():
    sigma = [[sum(MIX[i][k] * MIX[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
    a = simulate_var([A1, A2], sigma, 30, intercept=C, seed=4)
    assert a == simulate_var([A1, A2], sigma, 30, intercept=C, seed=4)
    assert a != simulate_var([A1, A2], sigma, 30, intercept=C, seed=5)
    # recover the generating coefficients from a long path: every estimate within 4 standard
    # errors (63 coefficients tested at once, so 3 would fail by chance too often)
    path = simulate_var([A1, A2], sigma, 3000, intercept=C, seed=1)
    fit = fit_var(path, 2)
    truth = [[C[i], *A1[i], *A2[i]] for i in range(3)]
    for b, se, t in zip(flat(fit.params), flat(fit.stderr), flat(truth), strict=True):
        assert abs(b - t) < 4 * se
    assert flat(fit.sigma_u) == pytest.approx(flat(sigma), abs=0.08)
    assert max(flat(fit.stderr)) < 0.06
    # no dynamics: rows are Cholesky-mixed seeded normals plus the intercept
    rng = random.Random(9)
    z = [rng.gauss(0.0, 1.0) for _ in range(2)]
    row = simulate_var([], [[4.0, 2.0], [2.0, 5.0]], 1, intercept=[1.0, -1.0], seed=9, burn=0)[0]
    assert row == pytest.approx([1.0 + 2.0 * z[0], -1.0 + z[0] + 2.0 * z[1]], abs=1e-14)


def test_fitted_simulate_averages_to_the_forecast():
    # Monte Carlo vs closed form: mean within 3 standard errors, variance within 10%.
    fc = FIT.forecast(2)
    n_paths = 2000
    paths = [FIT.simulate(2, seed=s) for s in range(n_paths)]
    assert paths[0] == FIT.simulate(2, seed=0)
    for h in range(2):
        for i in range(3):
            draws = [p[h][i] for p in paths]
            se = fc.stderr[h][i]
            assert abs(statistics.fmean(draws) - fc.mean[h][i]) < 3 * se / math.sqrt(n_paths)
            assert statistics.pvariance(draws) == pytest.approx(se * se, rel=0.1)
    assert len(FIT.simulate(4, seed=1, burn=3)) == 4


# ---------------------------------------------------------------------------- validation
def test_validation_errors():
    with pytest.raises(ValueError, match="data must contain only finite"):
        fit_var([[1.0, 2.0], [float("nan"), 1.0], [0.0, 1.0]], 1)
    with pytest.raises(ValueError, match="data must be rectangular"):
        fit_var([[1.0, 2.0], [1.0], [0.0, 1.0]], 1)
    with pytest.raises(ValueError, match="data must be a sequence of rows"):
        fit_var([1.0, 2.0, 3.0, 4.0], 1)
    with pytest.raises(ValueError, match="lags must be an integer"):
        fit_var(DATA, -1)
    with pytest.raises(ValueError, match="trend must be"):
        fit_var(DATA, 1, trend="ctt")
    with pytest.raises(ValueError, match="data has too few rows"):
        fit_var(DATA[:12], 3)
    with pytest.raises(ValueError, match="collinear"):
        fit_var([[float(t % 7), 2.0 * (t % 7)] for t in range(40)], 1)
    with pytest.raises(ValueError, match="max_lags must be an integer"):
        select_var_order(DATA, 0)
    with pytest.raises(ValueError, match="data has too few rows"):
        select_var_order(DATA[:20], 6)
    with pytest.raises(ValueError, match="steps must be an integer"):
        FIT.forecast(0)
    with pytest.raises(ValueError, match="alpha must be strictly between"):
        FIT.forecast(2, alpha=0.0)
    with pytest.raises(ValueError, match="steps must be an integer"):
        FIT.irf(-1)
    with pytest.raises(ValueError, match="steps must be an integer"):
        FIT.fevd(0)
    with pytest.raises(ValueError, match="caused and causing must not overlap"):
        FIT.granger_causality(0, [0, 1])
    with pytest.raises(ValueError, match="causing must hold column indices"):
        FIT.granger_causality(0, 3)
    with pytest.raises(ValueError, match="caused must be one or more"):
        FIT.granger_causality([], 1)
    with pytest.raises(ValueError, match="lags must be >= 1"):
        fit_var(DATA, 0).granger_causality(0, 1)
    with pytest.raises(ValueError, match="lags must be >= 1"):
        fit_var(DATA, 0).companion()
    with pytest.raises(ValueError, match="n must be an integer"):
        FIT.simulate(0)
    with pytest.raises(ValueError, match="matrix must be square"):
        eigenvalues([[1.0, 2.0]])
    with pytest.raises(ValueError, match="matrix must contain only finite"):
        eigenvalues([[1.0, float("inf")], [0.0, 1.0]])
    with pytest.raises(ValueError, match="sigma_u must be symmetric positive definite"):
        simulate_var([], [[1.0, 2.0], [2.0, 1.0]], 5)
    with pytest.raises(ValueError, match="coefs must be a 2 x 2 matrix"):
        simulate_var([[[0.5]]], [[1.0, 0.0], [0.0, 1.0]], 5)
    with pytest.raises(ValueError, match="intercept must hold 2 finite"):
        simulate_var([], [[1.0, 0.0], [0.0, 1.0]], 5, intercept=[1.0])
    with pytest.raises(ValueError, match="seed must be an integer"):
        simulate_var([], [[1.0]], 5, seed="a")
