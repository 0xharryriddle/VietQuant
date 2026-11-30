"""Tests for ``vietquant.stats.cointegration`` (Engle-Granger, Johansen, VECM).

Reference values marked "statsmodels 0.15.0" were produced with ``coint_johansen``,
``VECM(...).fit()`` and ``coint`` on the synthetic data of :func:`_system` (generated here with
``random.Random``, so the reference run and the tests see identical numbers).
"""

from __future__ import annotations

import math
import random

import pytest

from vietquant.numerics import lstsq
from vietquant.stats.adf import mackinnon_pvalue
from vietquant.stats.cointegration import (
    JOHANSEN_CASES,
    engle_granger,
    johansen,
    johansen_critical_values,
    johansen_vecm,
    mackinnon_coint_critical_values,
    mackinnon_coint_pvalue,
)


def _random_walk(rng: random.Random, n: int) -> list[float]:
    out = [0.0]
    for _ in range(n - 1):
        out.append(out[-1] + rng.gauss(0.0, 1.0))
    return out


def _system(seed: int = 11, n: int = 250) -> tuple[list[float], list[float], list[float]]:
    """x1, x3 independent random walks; x2 = 0.5 x1 + AR(1) noise + 3 (cointegrated with x1)."""
    rng = random.Random(seed)
    x1, x3, u = [0.0], [0.0], [0.0]
    for _ in range(n - 1):
        x1.append(x1[-1] + rng.gauss(0.0, 1.0))
        x3.append(x3[-1] + rng.gauss(0.0, 1.0))
        u.append(0.6 * u[-1] + rng.gauss(0.0, 1.0))
    x2 = [0.5 * a + b + 3.0 for a, b in zip(x1, u, strict=True)]
    return x1, x2, x3


@pytest.fixture(scope="module")
def system() -> tuple[list[float], list[float], list[float]]:
    return _system()


@pytest.fixture(scope="module")
def table(system: tuple[list[float], list[float], list[float]]) -> list[list[float]]:
    x1, x2, x3 = system
    return [[a, b, c] for a, b, c in zip(x1, x2, x3, strict=True)]


# ---------------------------------------------------------------------------------------------
# Published critical values
# ---------------------------------------------------------------------------------------------
def test_mackinnon_2010_asymptotic_critical_values() -> None:
    # Dickey-Fuller / Engle-Granger asymptotic values, MacKinnon (2010), rounded as in the paper
    # and in textbooks: N=1 (-3.43, -2.86, -2.57), N=2 (-3.90, -3.34, -3.04), N=3 (-4.29,
    # -3.74, -3.45), with a constant.
    expected = {
        1: (-3.43035, -2.86154, -2.56677),
        2: (-3.89644, -3.33613, -3.04445),
        3: (-4.29374, -3.74066, -3.45218),
    }
    for n_series, values in expected.items():
        got = mackinnon_coint_critical_values(math.inf, n_series, "c")
        assert [got["1%"], got["5%"], got["10%"]] == pytest.approx(values, abs=1e-12)
        rounded = [round(v, 2) for v in values]
        assert [round(got[k], 2) for k in ("1%", "5%", "10%")] == rounded
    finite = mackinnon_coint_critical_values(100, 2, "c")
    assert finite["5%"] < expected[2][1]  # finite samples are more demanding (more negative)


def test_pvalue_matches_critical_values_and_adf_tables() -> None:
    # The approximate p-value at a tabulated asymptotic critical value is close to its level.
    for n_series in (1, 2, 3):
        crit = mackinnon_coint_critical_values(math.inf, n_series, "c")
        for level, p in (("1%", 0.01), ("5%", 0.05), ("10%", 0.10)):
            assert mackinnon_coint_pvalue(crit[level], n_series, "c") == pytest.approx(p, abs=0.004)
    # N = 1 coincides with the ADF p-values already in the package.
    for regression in ("n", "c", "ct"):
        for stat in (-5.0, -3.1, -2.2, -1.0, 0.3):
            assert mackinnon_coint_pvalue(stat, 1, regression) == pytest.approx(
                mackinnon_pvalue(stat, regression), abs=1e-12
            )
    assert mackinnon_coint_pvalue(-100.0, 2, "c") == 0.0
    assert mackinnon_coint_pvalue(50.0, 2, "c") == 1.0


def test_johansen_critical_values_published_tables() -> None:
    # MacKinnon-Haug-Michelis (1999), Table 2 (case I, k = 0): 5% values, top row max eigenvalue
    # and bottom row trace, for p - r = 1..4.
    mhm_max = [4.13, 11.23, 17.80, 24.16]
    mhm_trace = [4.13, 12.32, 24.28, 40.17]
    for i in range(4):
        assert johansen_critical_values(i + 1, "n", "max_eig")[1] == pytest.approx(
            mhm_max[i], abs=0.006
        )
        assert johansen_critical_values(i + 1, "n", "trace")[1] == pytest.approx(
            mhm_trace[i], abs=0.006
        )
    # Osterwald-Lenum (1992) Table 1* (restricted constant) 95% trace: 9.24, 19.96, 34.91, 53.12;
    # 95% maximum eigenvalue 9.24, 15.67, 22.00, 28.14.  MHM (1999) Table 3 gives 9.17, 20.25,
    # 35.19, 54.09: the older tables are slightly low.
    ol_trace = [9.24, 19.96, 34.91, 53.12]
    ol_max = [9.24, 15.67, 22.00, 28.14]
    mhm_rc = [9.17, 20.25, 35.19, 54.09]
    for i in range(4):
        assert johansen_critical_values(i + 1, "rc", "trace")[1] == ol_trace[i]
        assert johansen_critical_values(i + 1, "rc", "max_eig")[1] == ol_max[i]
        assert abs(ol_trace[i] - mhm_rc[i]) < 1.0
    # Osterwald-Lenum (1992) Table 2* (restricted trend) 95% trace: 12.25, 25.32, 42.44.
    assert [johansen_critical_values(k, "rt", "trace")[1] for k in (1, 2, 3)] == [
        12.25,
        25.32,
        42.44,
    ]
    # For a single remaining variable the trace and maximum-eigenvalue values coincide, and the
    # 'uc' value is the chi-square(1) quantile of the squared Dickey-Fuller limit.
    assert johansen_critical_values(1, "uc", "trace") == johansen_critical_values(
        1, "uc", "max_eig"
    )
    assert johansen_critical_values(1, "uc")[1] == pytest.approx(3.8415, abs=1e-4)
    assert johansen_critical_values(12, "ut")[1] > johansen_critical_values(6, "ut")[1]
    assert set(JOHANSEN_CASES) == {"n", "rc", "uc", "rt", "ut"}


# ---------------------------------------------------------------------------------------------
# Engle-Granger against statsmodels
# ---------------------------------------------------------------------------------------------
def test_engle_granger_matches_statsmodels(
    system: tuple[list[float], list[float], list[float]],
) -> None:
    x1, x2, x3 = system
    # statsmodels 0.15.0: coint(y, x, trend=..., method="aeg", autolag="aic") (statistic,
    # p-value, critical values at 1/5/10%).
    cases = [
        (
            x2,
            [x1],
            "c",
            -6.317554584439715,
            3.2523752913857825e-07,
            (-3.940964283479299, -3.360778600829019, -3.0615268019870645),
        ),
        (
            x1,
            [x3],
            "c",
            -1.9170488764005191,
            0.5713354523537291,
            (-3.940964283479299, -3.360778600829019, -3.0615268019870645),
        ),
        (
            x2,
            [x1],
            "ct",
            -6.514283083847113,
            6.72217490729136e-07,
            (-4.390198269705327, -3.818959919517427, -3.5248699196838964),
        ),
        (
            x1,
            [x3],
            "ct",
            -1.9709011836542216,
            0.783523151277935,
            (-4.390198269705327, -3.818959919517427, -3.5248699196838964),
        ),
        (
            x2,
            [x1],
            "ctt",
            -6.5839596690052415,
            2.726966336958331e-06,
            (-4.775039860585226, -4.207782815397653, -3.915759365860727),
        ),
        (
            x1,
            [x3],
            "ctt",
            -3.6343199412900353,
            0.16699402963585597,
            (-4.775039860585226, -4.207782815397653, -3.915759365860727),
        ),
        (
            x2,
            [x1, x3],
            "c",
            -6.418232183498584,
            9.600495194036238e-07,
            (-4.3522458161323865, -3.775223578369542, -3.477196994887179),
        ),
    ]
    for y, xs, trend, stat, pval, crit in cases:
        res = engle_granger(y, xs, trend=trend)
        assert res.statistic == pytest.approx(stat, abs=1e-8)
        assert res.pvalue == pytest.approx(pval, abs=1e-8)
        got = res.critical_values
        assert [got["1%"], got["5%"], got["10%"]] == pytest.approx(crit, abs=1e-8)
        assert res.n_series == len(xs) + 1
    # fixed lag: coint(x2, x1, trend="c", maxlag=2, autolag=None)
    fixed = engle_granger(x2, x1, trend="c", lags=2)
    assert fixed.used_lag == 2
    assert fixed.statistic == pytest.approx(-5.4671892922204455, abs=1e-8)
    assert fixed.pvalue == pytest.approx(2.0851545761037556e-05, abs=1e-8)
    # trend="n": coint(x1, x3, trend="n") has no tabulated critical values
    plain = engle_granger(x1, x3, trend="n")
    assert plain.statistic == pytest.approx(-1.031157326508616, abs=1e-8)
    assert plain.pvalue == pytest.approx(0.688158329034201, abs=1e-8)
    assert plain.critical_values == {}


def test_engle_granger_regression_stage_is_ols(
    system: tuple[list[float], list[float], list[float]],
) -> None:
    x1, x2, x3 = system
    res = engle_granger(x2, [x1, x3], trend="ct")
    n = len(x2)
    rows = [[x1[t], x3[t], 1.0, (t + 1) / n] for t in range(n)]
    assert res.coefficients == pytest.approx(lstsq(rows, x2), abs=1e-10)
    assert sum(res.residuals) == pytest.approx(0.0, abs=1e-8)  # intercept in the regression
    assert res.coefficients[0] == pytest.approx(0.5, abs=0.1)  # super-consistent slope
    assert len(res.residuals) == n


def test_engle_granger_size_and_power_on_random_walks() -> None:
    rng = random.Random(31415)
    reps = 150
    rejections = sum(
        engle_granger(_random_walk(rng, 200), _random_walk(rng, 200)).pvalue < 0.05
        for _ in range(reps)
    )
    # nominal 5%; binomial standard error 1.8%, so 11% is about three standard errors above
    assert rejections / reps < 0.11
    rng = random.Random(16180)
    hits = 0
    for _ in range(40):
        x = _random_walk(rng, 150)
        noise = [0.0]
        for _ in range(149):
            noise.append(0.5 * noise[-1] + rng.gauss(0.0, 1.0))
        y = [0.8 * a + b for a, b in zip(x, noise, strict=True)]
        hits += engle_granger(y, x).pvalue < 0.05
    assert hits >= 36  # cointegrated pairs are detected


# ---------------------------------------------------------------------------------------------
# Johansen against statsmodels
# ---------------------------------------------------------------------------------------------
def test_johansen_matches_coint_johansen(table: list[list[float]]) -> None:
    # statsmodels 0.15.0: coint_johansen(data, det_order, k_ar_diff) -> lr1, lr2, eig
    # (det_order -1 -> case "n", 0 -> case "uc").
    ref = {
        ("n", 1): (
            [22.87272258737718, 1.5841310243726734, 0.01961403549909729],
            [21.288591563004506, 1.5645169888735762, 0.01961403549909729],
            [0.08225994689404792, 0.0062886792088985965, 7.908572537808305e-05],
        ),
        ("n", 2): (
            [18.416184391901893, 1.4915112533458093, 0.008993174972470286],
            [16.924673138556084, 1.4825180783733392, 0.008993174972470286],
            [0.06622609695059069, 0.0059841208799506175, 3.640895245111354e-05],
        ),
        ("uc", 1): (
            [47.769732736912715, 8.48306521700665, 0.44419004607188134],
            [39.28666751990607, 8.038875170934771, 0.44419004607188134],
            [0.14650362325980923, 0.031895089766465844, 0.0017894858529421244],
        ),
        ("uc", 2): (
            [40.293209437995365, 9.831996368905328, 0.14864689869082195],
            [30.46121306909004, 9.683349470214505, 0.14864689869082195],
            [0.11602345479283697, 0.038445317993653375, 0.0006016282555410743],
        ),
    }
    for (case, lags), (trace, max_eig, eig) in ref.items():
        res = johansen(table, case=case, k_ar_diff=lags)  # type: ignore[arg-type]
        assert res.trace_stats == pytest.approx(trace, abs=1e-8)
        assert res.max_eig_stats == pytest.approx(max_eig, abs=1e-8)
        assert res.eigenvalues == pytest.approx(eig, abs=1e-10)
        assert res.nobs == len(table) - 1 - lags
    # critical values: cvt / cvm of coint_johansen (90, 95, 99%), rows r = 0, 1, 2
    uc = johansen(table, case="uc", k_ar_diff=1)
    assert uc.trace_crit == [
        pytest.approx((27.0669, 29.7961, 35.4628)),
        pytest.approx((13.4294, 15.4943, 19.9349)),
        pytest.approx((2.7055, 3.8415, 6.6349)),
    ]
    assert uc.max_eig_crit == [
        pytest.approx((18.8928, 21.1314, 25.865)),
        pytest.approx((12.2971, 14.2639, 18.52)),
        pytest.approx((2.7055, 3.8415, 6.6349)),
    ]
    none = johansen(table, case="n", k_ar_diff=1)
    assert none.trace_crit[0] == pytest.approx((21.7781, 24.2761, 29.5147))


def test_johansen_restricted_and_trend_cases_match_vecm_likelihood(
    table: list[list[float]],
) -> None:
    # statsmodels 0.15.0: VECM(data, k_ar_diff=1, coint_rank=r, deterministic=...).fit().llf for
    # r = 0..3; trace_r = 2 (llf_3 - llf_r).  "ci" restricted constant, "coli" unrestricted
    # constant + restricted trend, "colo" unrestricted constant + unrestricted trend.
    ref = {
        "rc": (
            [-1063.0821212147132, -1043.3734610376418, -1038.9774373440478, -1038.2311814514856],
            [49.701879526455286, 10.284559172312584, 1.4925117851244067],
        ),
        "rt": (
            [-1062.1160478199422, -1041.9726672197887, -1037.8941152461384, -1035.2475442419172],
            [53.73700715604991, 13.450245955742957, 5.2931420084423735],
        ),
        "ut": (
            [-1060.4835122373256, -1040.3673054748792, -1037.2018809454976, -1035.2475442419159],
            [50.471935990819475, 10.239522465926711, 3.9086734071634055],
        ),
    }
    for case, (llf, trace) in ref.items():
        res = johansen(table, case=case, k_ar_diff=1)  # type: ignore[arg-type]
        assert res.trace_stats == pytest.approx(trace, abs=1e-8)
        for rank in range(4):
            fit = johansen_vecm(table, rank, case=case, k_ar_diff=1)  # type: ignore[arg-type]
            assert fit.llf == pytest.approx(llf[rank], abs=1e-8)
    # restricted cases carry the restricted term as an extra row of beta
    assert len(johansen_vecm(table, 1, case="rc").beta) == 4
    assert len(johansen_vecm(table, 1, case="rt").beta) == 4
    assert len(johansen_vecm(table, 1, case="uc").beta) == 3


def test_johansen_vecm_estimates_match_statsmodels(table: list[list[float]]) -> None:
    # statsmodels 0.15.0: VECM(data, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
    fit = johansen(table, case="uc", k_ar_diff=1, rank=1).vecm
    assert fit.rank == 1
    assert [row[0] for row in fit.alpha] == pytest.approx(
        [0.027455711769726443, 0.18863594588027818, 0.0077354827272210405], abs=1e-10
    )
    assert [row[0] for row in fit.beta] == pytest.approx(
        [1.0, -2.1527470071766963, -0.08793480133900869], abs=1e-10
    )
    gamma = [
        [-0.12340866299063377, 0.026775712248277482, -0.11086676508873106],
        [0.07437825099425217, -0.10632589874236202, 0.010990449067759145],
        [-0.11270792474605326, -0.0464581525859989, -0.11639302228571492],
    ]
    for i in range(3):
        assert fit.gamma[0][i] == pytest.approx(gamma[i], abs=1e-10)
    assert fit.llf == pytest.approx(-1042.472714059989, abs=1e-8)
    assert fit.nobs == len(table) - 2


def test_johansen_structure_and_identities(table: list[list[float]]) -> None:
    res = johansen(table, case="uc", k_ar_diff=1)
    n = 3
    # sequential 5% trace tests: rank 1 (the data are built that way)
    assert res.rank == 1
    assert res.trace_stats[0] > res.trace_crit[0][1] > res.trace_stats[1]
    # the normalised cointegrating vector recovers x2 - 0.5 x1 (up to scale) and ignores x3
    beta = johansen_vecm(table, 1, case="uc", k_ar_diff=1).beta
    assert beta[0][0] == pytest.approx(1.0)
    assert beta[1][0] == pytest.approx(-2.0, abs=0.35)
    assert abs(beta[2][0]) < 0.35
    # trace_r = 2 (llf_n - llf_r)
    llf = [johansen_vecm(table, r, case="uc", k_ar_diff=1).llf for r in range(n + 1)]
    assert [2.0 * (llf[n] - llf[r]) for r in range(n)] == pytest.approx(res.trace_stats, abs=1e-8)
    assert llf == sorted(llf)  # more cointegrating vectors fit at least as well
    # trace = reverse cumulative sum of -T ln(1 - lambda)
    t = res.nobs
    pieces = [-t * math.log(1.0 - lam) for lam in res.eigenvalues]
    assert res.max_eig_stats == pytest.approx(pieces, abs=1e-12)
    assert res.trace_stats == pytest.approx([sum(pieces[r:]) for r in range(n)], abs=1e-12)
    # eigenvectors satisfy V' S11 V = I: check through the identity alpha = S01 V and orthogonality
    vecm = johansen_vecm(table, n, case="uc", k_ar_diff=1)
    # full rank VECM equals unrestricted OLS of the differences on levels, lag, constant
    levels = table
    rows, targets = [], [[], [], []]
    for s in range(2, len(levels)):
        rows.append([*levels[s - 1], *(levels[s - 1][j] - levels[s - 2][j] for j in range(3)), 1.0])
        for j in range(3):
            targets[j].append(levels[s][j] - levels[s - 1][j])
    coefs = [lstsq(rows, targets[j]) for j in range(3)]
    resid = [
        [
            targets[j][i] - sum(c * v for c, v in zip(coefs[j], rows[i], strict=True))
            for i in range(len(rows))
        ]
        for j in range(3)
    ]
    sigma_ols = [
        [sum(a * b for a, b in zip(resid[i], resid[j], strict=True)) / len(rows) for j in range(3)]
        for i in range(3)
    ]
    for i in range(3):
        assert vecm.sigma[i] == pytest.approx(sigma_ols[i], rel=1e-9, abs=1e-12)
    # Pi = alpha beta' equals the OLS coefficient matrix on the lagged levels
    for i in range(3):
        for j in range(3):
            pi_ij = sum(vecm.alpha[i][k] * vecm.beta[j][k] for k in range(n))
            assert pi_ij == pytest.approx(coefs[i][j], abs=1e-9)
    # beta normalisation for rank 2
    two = johansen_vecm(table, 2, case="n", k_ar_diff=1)
    for i in range(2):
        for j in range(2):
            assert two.beta[i][j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-10)
    # rank 0 has no adjustment coefficients
    zero = johansen_vecm(table, 0, case="uc", k_ar_diff=1)
    assert zero.alpha == [[], [], []]


def test_johansen_size_on_random_walks() -> None:
    rng = random.Random(16180)
    reps = 120
    rejections = 0
    for _ in range(reps):
        data = [[a, b] for a, b in zip(_random_walk(rng, 250), _random_walk(rng, 250), strict=True)]
        res = johansen(data, case="n", k_ar_diff=1)
        rejections += res.trace_stats[0] > res.trace_crit[0][1]
    # asymptotic 5% critical values; the finite-sample size is a little above nominal
    assert rejections / reps < 0.13
    hits = 0
    for seed in range(20):
        x1, x2, x3 = _system(seed=100 + seed, n=250)
        res = johansen([[a, b, c] for a, b, c in zip(x1, x2, x3, strict=True)], case="uc")
        hits += res.rank == 1
    assert hits >= 17  # the true rank is found in most replications


def test_johansen_lag_zero_uses_lagged_levels(table: list[list[float]]) -> None:
    # k_ar_diff = 0 is a VAR(1): dy_t on y_{t-1} with a constant.  Check against direct OLS.
    res = johansen_vecm(table, 3, case="uc", k_ar_diff=0)
    rows = [[*table[s - 1], 1.0] for s in range(1, len(table))]
    targets = [[table[s][j] - table[s - 1][j] for s in range(1, len(table))] for j in range(3)]
    coefs = [lstsq(rows, targets[j]) for j in range(3)]
    for i in range(3):
        for j in range(3):
            pi_ij = sum(res.alpha[i][k] * res.beta[j][k] for k in range(3))
            assert pi_ij == pytest.approx(coefs[i][j], abs=1e-9)
    assert res.gamma == []


# ---------------------------------------------------------------------------------------------
# Rejected input
# ---------------------------------------------------------------------------------------------
def test_rejected_inputs(system: tuple[list[float], list[float], list[float]]) -> None:
    x1, x2, _ = system
    with pytest.raises(ValueError, match="trend"):
        engle_granger(x2, x1, trend="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="equal length"):
        engle_granger(x2, x1[:-1])
    with pytest.raises(ValueError, match="at least"):
        engle_granger(x2[:5], x1[:5])
    with pytest.raises(ValueError, match="at most"):
        mackinnon_coint_pvalue(-3.0, 7, "c")
    with pytest.raises(ValueError, match="at most"):
        mackinnon_coint_critical_values(100, 13, "c")
    with pytest.raises(ValueError):
        mackinnon_coint_critical_values(100, 2, "n")
    with pytest.raises(ValueError, match="nobs"):
        mackinnon_coint_critical_values(0, 2, "c")
    with pytest.raises(ValueError, match="case"):
        johansen_critical_values(2, "zz")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at most"):
        johansen_critical_values(12, "rc")
    with pytest.raises(ValueError, match="statistic"):
        johansen_critical_values(2, "uc", "lr")  # type: ignore[arg-type]
    good = [[a, b] for a, b in zip(x1, x2, strict=True)]
    with pytest.raises(ValueError, match="rectangular"):
        johansen([[1.0, 2.0], [1.0]] * 20)
    with pytest.raises(ValueError, match="columns"):
        johansen([[v] for v in x1])
    with pytest.raises(ValueError, match="case"):
        johansen(good, case="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rank"):
        johansen(good, rank=3)
    with pytest.raises(ValueError, match="rank"):
        johansen_vecm(good, -1)
    with pytest.raises(ValueError, match="too few"):
        johansen(good[:6], k_ar_diff=2)
    with pytest.raises(ValueError, match="k_ar_diff"):
        johansen(good, k_ar_diff=-1)
    with pytest.raises(ValueError, match="finite"):
        johansen([[1.0, math.inf]] * 30)
    with pytest.raises(ValueError):
        johansen([[float(i), 2.0 * i] for i in range(60)])  # perfectly collinear columns
