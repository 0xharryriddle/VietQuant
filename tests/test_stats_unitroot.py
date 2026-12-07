"""KPSS, Phillips-Perron and Zivot-Andrews tests against statsmodels and arch.

Reference numbers were produced with statsmodels 0.15.0 (``statsmodels.tsa.stattools.kpss``,
``zivot_andrews``, ``statsmodels.tsa.adfvalues.mackinnonp``) and arch 9.0.0
(``arch.unitroot.PhillipsPerron``, ``arch.unitroot.unitroot.cov_nw``) on the series built below
with ``random.Random(seed)``.
"""

import math
import random
import statistics

import pytest

from vietquant.stats.adf import mackinnon_critical_values, mackinnon_pvalue
from vietquant.stats.unitroot import (
    kpss_test,
    newey_west_variance,
    phillips_perron,
    zivot_andrews,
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


SERIES = {
    "stationary": arma_series(200, [0.5], [], 1.0, 31),
    "random_walk": cumsum(arma_series(200, [], [], 0.0, 32), 20.0),
    "trend_stat": [0.05 * t + v for t, v in enumerate(arma_series(200, [0.6], [], 3.0, 33))],
    "break": [
        v + (4.0 if t >= 120 else 0.0) for t, v in enumerate(arma_series(200, [0.5], [], 1.0, 34))
    ],
}

# statsmodels 0.15.0 kpss(x, regression, nlags): (series, regression, nlags, statistic, p-value,
# lags used).  P-values of 0.1 and 0.01 are the clipped table ends, as statsmodels reports.
KPSS_CASES = [
    ("stationary", "c", "auto", 0.09866340939639327, 0.1, 7),
    ("stationary", "c", 4, 0.11299610626550076, 0.1, 4),
    ("stationary", "ct", "auto", 0.08202926811845941, 0.1, 7),
    ("stationary", "ct", 4, 0.09380514927488035, 0.1, 4),
    ("random_walk", "c", "auto", 0.5252603870396403, 0.03597739030638732, 9),
    ("random_walk", "c", 4, 0.9836446460570969, 0.01, 4),
    ("random_walk", "ct", "auto", 0.3519708338515938, 0.01, 9),
    ("random_walk", "ct", 4, 0.6606085265483407, 0.01, 4),
    ("trend_stat", "c", "auto", 1.9791240832624748, 0.01, 9),
    ("trend_stat", "c", 4, 3.7507047831314466, 0.01, 4),
    ("trend_stat", "ct", "auto", 0.08984822660278095, 0.1, 6),
    ("trend_stat", "ct", 4, 0.10289656723182415, 0.1, 4),
    ("break", "ct", "auto", 0.19978728721661887, 0.01607976729376792, 8),
]

# arch 9.0.0 PhillipsPerron(x, trend, lags=None): (series, trend, Z_tau, Z_alpha, lags,
# statsmodels mackinnonp(Z_tau, trend, N=1), arch p-value of Z_tau, arch p-value of Z_alpha).
PP_CASES = [
    (
        "stationary",
        "n",
        -6.581716606197513,
        -78.38106792370978,
        15,
        5.147930871625922e-10,
        8.213548744992766e-12,
        3.279490500379803e-10,
    ),
    (
        "stationary",
        "c",
        -8.097537316978778,
        -100.43690220924476,
        15,
        1.3265953297694571e-12,
        6.906503931381496e-15,
        1.5811815042538654e-11,
    ),
    (
        "stationary",
        "ct",
        -8.091504151836059,
        -100.43276193591231,
        15,
        4.3900599270645614e-11,
        2.406258003452594e-13,
        5.37948772179066e-10,
    ),
    (
        "random_walk",
        "n",
        0.36662582635235114,
        0.17585026984640786,
        15,
        0.7924426481976703,
        0.7928208564177379,
        0.7372009725977279,
    ),
    (
        "random_walk",
        "c",
        -2.143468721235356,
        -6.684156182503013,
        15,
        0.2273984602909056,
        0.2278598609038195,
        0.29672675444190755,
    ),
    (
        "random_walk",
        "ct",
        -1.9289200939765814,
        -6.338864622754637,
        15,
        0.639554221841677,
        0.6407795632901161,
        0.7171525927840703,
    ),
    (
        "trend_stat",
        "c",
        -2.12338680219568,
        -8.61781434848201,
        15,
        0.23521521744871554,
        0.23574730323257576,
        0.1883804572592116,
    ),
    (
        "trend_stat",
        "ct",
        -7.365428167888889,
        -84.42584630782116,
        15,
        2.0765557414119404e-09,
        1.207680717264149e-10,
        2.701984573263105e-08,
    ),
    (
        "break",
        "c",
        -3.441441884810825,
        -22.245627308412214,
        15,
        0.009624681983430555,
        0.00965650282321546,
        0.006695496129712532,
    ),
]

# statsmodels 0.15.0 zivot_andrews(x, regression=..., maxlag=..., autolag=...):
# (series, regression, our keyword arguments, statistic, p-value, lag, break index).
ZA_CASES = [
    ("stationary", "c", {}, -8.607709182571769, 1e-05, 0, 166),
    ("stationary", "t", {"lags": 2}, -6.157073357630145, 0.0032349000743716718, 2, 143),
    ("stationary", "ct", {"autolag": None}, -4.832242786095162, 0.09865438168960751, 14, 137),
    ("random_walk", "c", {}, -3.893536609902608, 0.41746371160089224, 0, 111),
    ("random_walk", "t", {"lags": 2}, -2.8185383770973576, 0.759053401348957, 2, 84),
    ("random_walk", "ct", {"lags": 2}, -4.128038153357568, 0.41943555179192565, 2, 111),
    ("trend_stat", "c", {"lags": 2}, -6.6102066607827945, 0.00019107213209977258, 2, 132),
    ("trend_stat", "t", {}, -7.7182302063141925, 0.0025037823388905423, 0, 111),
    ("break", "c", {}, -9.260061692106746, 1e-05, 0, 119),
    ("break", "c", {"autolag": None}, -5.8524856718760345, 0.000978624656002862, 14, 119),
    ("break", "t", {"lags": 2}, -4.787209948785295, 0.019804961410592483, 2, 62),
    ("break", "ct", {"lags": 2}, -8.098632801290087, 0.0009479985254234919, 2, 119),
]


# ---------------------------------------------------------------------------- long-run variance
def test_newey_west_variance():
    # arch 9.0.0: cov_nw(x, 5) and cov_nw(x, 3, demean=False) on this series.
    x = arma_series(60, [0.4], [], 0.0, 35)
    assert newey_west_variance(x, 5) == pytest.approx(1.851486471257205, abs=1e-13)
    assert newey_west_variance(x, 3, demean=False) == pytest.approx(1.913420404745348, abs=1e-13)
    # lags = 0 is the variance with divisor n
    assert newey_west_variance(x, 0) == pytest.approx(statistics.pvariance(x), abs=1e-14)
    # hand computation with one lag: (c0 + 2 * (1/2) * c1) / n
    y = [1.0, -1.0, 2.0, 0.0]
    d = [v - 0.5 for v in y]
    c0 = sum(v * v for v in d)
    c1 = sum(a * b for a, b in zip(d[1:], d, strict=False))
    assert newey_west_variance(y, 1) == pytest.approx((c0 + c1) / 4, abs=1e-15)
    # the Bartlett kernel keeps the estimate non-negative even for an alternating series
    assert newey_west_variance([1.0, -1.0] * 20, 6) >= 0.0


# ---------------------------------------------------------------------------- KPSS
@pytest.mark.parametrize("case", KPSS_CASES, ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}")
def test_kpss_matches_statsmodels(case):
    name, regression, nlags, statistic, pvalue, lags = case
    out = kpss_test(SERIES[name], regression=regression, nlags=nlags)
    assert out.statistic == pytest.approx(statistic, abs=1e-12)
    assert out.pvalue == pytest.approx(pvalue, abs=1e-12)
    assert out.lags == lags
    assert (out.nobs, out.regression) == (200, regression)
    expected_bound = {0.1: "upper", 0.01: "lower"}.get(pvalue, "none")
    assert out.pvalue_bound == expected_bound


def test_kpss_table_and_bandwidth_rules():
    out = kpss_test(SERIES["stationary"])
    # the table used by statsmodels 0.15.0 kpss (attributed there to Kwiatkowski et al. 1992)
    assert out.critical_values == {"10%": 0.347, "5%": 0.463, "2.5%": 0.574, "1%": 0.739}
    trend = kpss_test(SERIES["stationary"], regression="ct")
    assert trend.critical_values == {"10%": 0.119, "5%": 0.146, "2.5%": 0.176, "1%": 0.216}
    # "legacy" is ceil(12 (n / 100)^0.25) = 15 at n = 200 (statsmodels reports 15 as well)
    assert kpss_test(SERIES["stationary"], nlags="legacy").lags == 15
    # the statistic falls as the bandwidth grows on a persistent series (more long-run variance)
    stats = [kpss_test(SERIES["random_walk"], nlags=k).statistic for k in (0, 4, 12)]
    assert stats[0] > stats[1] > stats[2]
    # level shift and linear trend leave the "ct" statistic unchanged
    shifted = [5.0 + 0.3 * t + v for t, v in enumerate(SERIES["stationary"])]
    a = kpss_test(SERIES["stationary"], regression="ct", nlags=4)
    b = kpss_test(shifted, regression="ct", nlags=4)
    assert a.statistic == pytest.approx(b.statistic, abs=1e-9)
    # hand computation with nlags = 0: eta / s2 with s2 the variance (divisor n)
    y = [1.0, 3.0, 2.0, 5.0, 4.0, 6.0]
    e = [v - 3.5 for v in y]
    partial = cumsum(e)
    eta = sum(s * s for s in partial) / 36
    manual = eta / (sum(v * v for v in e) / 6)
    assert kpss_test(y, nlags=0).statistic == pytest.approx(manual, abs=1e-14)


def test_kpss_reads_the_three_textbook_cases():
    # stationary: not rejected; random walk: rejected; trending series: level stationarity
    # rejected, trend stationarity not rejected.
    assert kpss_test(SERIES["stationary"]).pvalue == 0.10
    assert kpss_test(SERIES["random_walk"]).pvalue < 0.05
    assert kpss_test(SERIES["trend_stat"], regression="c").pvalue == 0.01
    assert kpss_test(SERIES["trend_stat"], regression="ct").pvalue == 0.10


# ---------------------------------------------------------------------------- Phillips-Perron
@pytest.mark.parametrize("case", PP_CASES, ids=lambda c: f"{c[0]}-{c[1]}")
def test_phillips_perron_matches_arch(case):
    name, regression, z_tau, z_alpha, lags, p_mackinnon, p_tau_arch, p_alpha = case
    out = phillips_perron(SERIES[name], regression=regression)
    assert out.z_tau == pytest.approx(z_tau, rel=1e-11)
    assert out.z_alpha == pytest.approx(z_alpha, rel=1e-11)
    assert (out.lags, out.nobs, out.regression) == (lags, 199, regression)
    # Z_tau p-value: MacKinnon (1994), identical to statsmodels' mackinnonp
    assert out.pvalue_tau == pytest.approx(p_mackinnon, rel=1e-9, abs=1e-15)
    assert out.pvalue_tau == mackinnon_pvalue(out.z_tau, regression)
    # arch 9 uses re-simulated response surfaces for Z_tau: same reading, not the same digits
    if p_tau_arch > 1e-4:
        assert out.pvalue_tau == pytest.approx(p_tau_arch, abs=2e-3)
    else:
        assert out.pvalue_tau < 1e-6
    # Z_alpha p-value: the arch 9.0.0 response surface itself
    assert out.pvalue_alpha == pytest.approx(p_alpha, rel=1e-9, abs=1e-15)
    assert out.critical_values_tau == mackinnon_critical_values(199, regression)


def test_phillips_perron_critical_values_and_identities():
    # arch 9.0.0: PhillipsPerron(..., test_type="rho").critical_values at nobs = 199.
    crit = {
        "n": (-13.382388947823637, -7.909985423836436, -5.637558322264589),
        "c": (-20.04062191244219, -13.806395411446514, -11.060994605407535),
        "ct": (-28.224147616601226, -21.072687690636208, -17.786264414021066),
    }
    for regression, values in crit.items():
        out = phillips_perron(SERIES["random_walk"], regression=regression)
        got = [out.critical_values_alpha[k] for k in ("1%", "5%", "10%")]
        assert got == pytest.approx(list(values), abs=1e-11)
    # with lags = 0 the long-run variance is the residual variance, so Z_tau is the plain
    # Dickey-Fuller t-ratio and Z_alpha is n (rho - 1)
    y = SERIES["random_walk"]
    out = phillips_perron(y, regression="c", lags=0)
    assert out.long_run_variance == pytest.approx(out.residual_variance, abs=1e-15)
    assert out.z_alpha == pytest.approx(199 * (out.rho - 1.0), abs=1e-10)
    x, z = y[:-1], y[1:]
    mx, mz = statistics.fmean(x), statistics.fmean(z)
    sxx = sum((a - mx) ** 2 for a in x)
    rho = sum((a - mx) * (b - mz) for a, b in zip(x, z, strict=True)) / sxx
    ssr = sum((b - mz - rho * (a - mx)) ** 2 for a, b in zip(x, z, strict=True))
    t_ratio = (rho - 1.0) / math.sqrt(ssr / 197 / sxx)
    assert out.rho == pytest.approx(rho, abs=1e-12)
    assert out.z_tau == pytest.approx(t_ratio, abs=1e-9)
    # with a constant the statistics do not depend on the level of the series
    moved = phillips_perron([v + 1e4 for v in y], regression="c")
    base = phillips_perron(y, regression="c")
    assert moved.z_tau == pytest.approx(base.z_tau, abs=1e-7)
    assert moved.z_alpha == pytest.approx(base.z_alpha, abs=1e-6)
    # the p-value of Z_alpha is continuous at the switch between the two polynomials
    from vietquant.stats.unitroot import _Z_ALPHA, _z_alpha_pvalue

    for regression, spec in _Z_ALPHA.items():
        star = spec["star"]
        below = _z_alpha_pvalue(star - 1e-9, regression)
        above = _z_alpha_pvalue(star + 1e-9, regression)
        assert below == pytest.approx(above, abs=2e-3)
        grid = [_z_alpha_pvalue(-60.0 + 0.5 * i, regression) for i in range(130)]
        assert all(b >= a - 1e-12 for a, b in zip(grid, grid[1:], strict=False))  # monotone


def test_phillips_perron_reads_the_three_textbook_cases():
    assert phillips_perron(SERIES["stationary"]).pvalue_tau < 0.01
    assert phillips_perron(SERIES["stationary"]).pvalue_alpha < 0.01
    assert phillips_perron(SERIES["random_walk"]).pvalue_tau > 0.10
    assert phillips_perron(SERIES["random_walk"]).pvalue_alpha > 0.10
    # a trending series needs the trend regression to reject the unit root
    assert phillips_perron(SERIES["trend_stat"], regression="c").pvalue_tau > 0.10
    assert phillips_perron(SERIES["trend_stat"], regression="ct").pvalue_tau < 0.01


# ---------------------------------------------------------------------------- Zivot-Andrews
@pytest.mark.parametrize("case", ZA_CASES, ids=lambda c: f"{c[0]}-{c[1]}-{c[2]}")
def test_zivot_andrews_matches_statsmodels(case):
    name, regression, kwargs, statistic, pvalue, lag, break_index = case
    out = zivot_andrews(SERIES[name], regression=regression, **kwargs)
    assert out.statistic == pytest.approx(statistic, rel=1e-10)
    assert out.pvalue == pytest.approx(pvalue, rel=1e-8)
    assert out.used_lag == lag
    assert out.break_index == break_index
    assert (out.nobs, out.regression) == (200, regression)


def test_zivot_andrews_tables_and_break_location():
    # statsmodels 0.15.0 critical values (the 1%, 5%, 10% rows of its simulated table)
    expected = {
        "c": {"1%": -5.27644, "5%": -4.81067, "10%": -4.56618},
        "t": {"1%": -5.03421, "5%": -4.4058, "10%": -4.13678},
        "ct": {"1%": -5.57556, "5%": -5.07332, "10%": -4.82668},
    }
    for regression, crit in expected.items():
        out = zivot_andrews(SERIES["break"], regression=regression, lags=1)
        assert out.critical_values == pytest.approx(crit, abs=1e-12)
    # the level shift was placed at index 120: the last pre-break observation is 119
    out = zivot_andrews(SERIES["break"], regression="c")
    assert out.break_index == 119
    assert out.pvalue == 1e-05  # clipped at the lower end of the table
    # ADF on the same series is far less decisive than the break-aware test
    assert out.statistic < -9.0
    # trimming changes the candidate set, not the answer, when the break is interior
    assert zivot_andrews(SERIES["break"], regression="c", trim=0.25).break_index == 119
    # statsmodels 0.15.0, trim=0.1, maxlag=3, autolag=None on the random walk, regression "c":
    wide = zivot_andrews(SERIES["random_walk"], regression="c", lags=3, trim=0.1)
    narrow = zivot_andrews(SERIES["random_walk"], regression="c", lags=3, trim=0.3)
    assert wide.statistic <= narrow.statistic  # the minimum over a superset is not larger
    assert zivot_andrews(SERIES["random_walk"]).pvalue > 0.10


# ---------------------------------------------------------------------------- units and level
def _persistent():
    from vietquant.stats.arima import simulate_arima

    return simulate_arima(250, ar=[0.9], seed=5)


def test_phillips_perron_is_invariant_to_units_and_level():
    # arch 9.0.0: PhillipsPerron(x, trend=...) with test_type "tau" and "rho" (lags 16).
    # Regression: phillips_perron([1e-8 * v for v in x], regression="n") raised
    # "regression is singular (constant series)" although the statistics are scale-free.
    x = _persistent()
    arch = {
        "n": (-3.946130127614142, -29.04554307088932),
        "c": (-3.937689857927329, -29.03787282782241),
        "ct": (-3.857435390339538, -28.585003508400572),
    }
    for regression, (z_tau, z_alpha) in arch.items():
        base = phillips_perron(x, regression=regression)
        for c in (1e-200, 1e-8, 1.0, 1e8, 1e200):
            out = phillips_perron([c * v for v in x], regression=regression)
            assert out.lags == 16
            assert out.z_tau == pytest.approx(z_tau, rel=1e-11)
            assert out.z_alpha == pytest.approx(z_alpha, rel=1e-11)
            if 1e-100 < c < 1e100:  # the variances are in squared units of x
                assert out.long_run_variance == pytest.approx(
                    base.long_run_variance * c * c, rel=1e-11
                )
                assert out.residual_variance == pytest.approx(
                    base.residual_variance * c * c, rel=1e-11
                )
        if regression != "n":  # with a constant the level does not matter either
            moved = phillips_perron([1e7 + v for v in x], regression=regression)
            assert moved.z_tau == pytest.approx(z_tau, rel=1e-8)
            assert moved.z_alpha == pytest.approx(z_alpha, rel=1e-8)


def test_kpss_is_invariant_to_units_and_level():
    # statsmodels 0.15.0: kpss(x, regression, nlags="auto") statistic (9 lags).
    x = _persistent()
    for regression, statistic in (("c", 0.14454324918562958), ("ct", 0.08441298018275648)):
        for c in (1e-200, 1e-8, 1.0, 1e8, 1e200):
            out = kpss_test([c * v for v in x], regression=regression)
            assert out.statistic == pytest.approx(statistic, rel=1e-12)
            assert out.lags == 9
        moved = kpss_test([1e7 + v for v in x], regression=regression)
        assert moved.statistic == pytest.approx(statistic, rel=1e-8)
        assert moved.lags == 9


def test_zivot_andrews_is_invariant_to_units_and_level():
    # statsmodels 0.15.0: zivot_andrews(x, regression=..., autolag="AIC"):
    # statistic, lag, break index.
    x = _persistent()
    cases = {
        "c": (-4.49725609074719, 0, 120),
        "t": (-4.459741556843548, 0, 212),
        "ct": (-4.814351514173071, 0, 204),
    }
    for regression, (statistic, lag, break_index) in cases.items():
        for c in (1e-200, 1e-8, 1e8, 1e200):
            out = zivot_andrews([c * v for v in x], regression=regression)
            assert out.statistic == pytest.approx(statistic, rel=1e-11)
            assert (out.used_lag, out.break_index) == (lag, break_index)
        moved = zivot_andrews([1e7 + v for v in x], regression=regression)
        assert moved.statistic == pytest.approx(statistic, rel=1e-8)
        assert (moved.used_lag, moved.break_index) == (lag, break_index)


# ---------------------------------------------------------------------------- validation
def test_validation_errors():
    y = SERIES["stationary"]
    with pytest.raises(ValueError, match="x must contain only finite"):
        kpss_test([1.0, float("nan"), 2.0, 3.0])
    with pytest.raises(ValueError, match="x needs at least 4"):
        kpss_test([1.0, 2.0])
    with pytest.raises(ValueError, match="regression must be 'c' or 'ct'"):
        kpss_test(y, regression="n")
    with pytest.raises(ValueError, match="nlags must be an integer, 'auto' or 'legacy'"):
        kpss_test(y, nlags="aic")
    with pytest.raises(ValueError, match="nlags must be an integer >= 0"):
        kpss_test(y, nlags=-1)
    with pytest.raises(ValueError, match="nlags must be < len"):
        kpss_test(y, nlags=200)
    with pytest.raises(ValueError, match="x has no variation"):
        kpss_test([2.0] * 20)
    with pytest.raises(ValueError, match="regression must be 'n' or 'c' or 'ct'"):
        phillips_perron(y, regression="ctt")
    with pytest.raises(ValueError, match="lags must be an integer"):
        phillips_perron(y, lags=-2)
    with pytest.raises(ValueError, match="lags must be < len"):
        phillips_perron(y, lags=199)
    with pytest.raises(ValueError, match="x needs at least 8"):
        phillips_perron([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="singular|zero residual variance"):
        phillips_perron([3.0] * 30)
    with pytest.raises(ValueError, match="regression must be 'c' or 't' or 'ct'"):
        zivot_andrews(y, regression="n")
    with pytest.raises(ValueError, match="trim must be between 0 and 1/3"):
        zivot_andrews(y, trim=0.5)
    with pytest.raises(ValueError, match="trim must be finite"):
        zivot_andrews(y, trim=float("nan"))
    with pytest.raises(ValueError, match="autolag must be"):
        zivot_andrews(y, autolag="hq")
    with pytest.raises(ValueError, match="lags must be an integer"):
        zivot_andrews(y, lags=-1)
    with pytest.raises(ValueError, match="x has too few observations"):
        zivot_andrews(y[:14], lags=5)
    with pytest.raises(ValueError, match="x is constant"):
        zivot_andrews([1.0] * 40, lags=0)
    with pytest.raises(ValueError, match="lags must be < len"):
        newey_west_variance([1.0, 2.0, 3.0], 3)
    with pytest.raises(ValueError, match="x must contain only finite"):
        newey_west_variance([1.0, float("inf")], 0)
