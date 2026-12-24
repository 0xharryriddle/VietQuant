"""AFML-1: fractional differentiation and the ADF test against closed forms."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.features.fracdiff import (
    ffd_weights,
    frac_diff,
    frac_diff_ffd,
    frac_diff_weights,
    min_ffd,
)
from vietquant.stats.adf import adf_test, mackinnon_critical_values, mackinnon_pvalue


def walk(n: int, seed: int, phi: float = 1.0) -> list[float]:
    rng = random.Random(seed)
    x = [0.0]
    for _ in range(n - 1):
        x.append(phi * x[-1] + rng.gauss(0, 1))
    return x


# --------------------------------------------------------------------------------- fracdiff
def test_weights_follow_the_binomial_series_and_recurrence():
    d = 0.4
    w = frac_diff_weights(d, 8)
    for k, wk in enumerate(w):  # w_k = (-1)^k Gamma(d+1) / (Gamma(k+1) Gamma(d-k+1))
        assert wk == pytest.approx(
            (-1) ** k * math.gamma(d + 1) / (math.gamma(k + 1) * math.gamma(d - k + 1))
        )
    assert w[1] == pytest.approx(-0.4) and w[2] == pytest.approx(-0.12)
    assert all(w[k] == pytest.approx(-w[k - 1] * (d - k + 1) / k) for k in range(1, 8))
    assert frac_diff_weights(1.0, 4) == [1.0, -1.0, 0.0, 0.0]


def test_ffd_with_d_one_is_the_first_difference_and_d_zero_the_identity():
    x = walk(50, 1)
    first = frac_diff_ffd(x, 1.0)
    assert math.isnan(first[0])
    assert first[1:] == pytest.approx([x[i] - x[i - 1] for i in range(1, 50)], abs=1e-12)
    assert frac_diff_ffd(x, 0.0) == pytest.approx(x)
    assert ffd_weights(1.0) == [1.0, -1.0]


def test_ffd_output_is_the_explicit_windowed_sum_and_is_causal():
    x = walk(120, 2)
    d, thres = 0.5, 1e-3
    w = ffd_weights(d, thres)
    out = frac_diff_ffd(x, d, thres)
    width = len(w)
    assert width > 3 and all(math.isnan(v) for v in out[: width - 1])
    for t in (width - 1, width + 10, 119):
        assert out[t] == pytest.approx(sum(w[k] * x[t - k] for k in range(width)))
    assert abs(w[-1]) >= thres and abs(-w[-1] * (d - width + 1) / width) < thres
    mangled = x[:100] + [v + 50 for v in x[100:]]
    again = frac_diff_ffd(mangled, d, thres)[:100]
    assert all(
        a == b or (math.isnan(a) and math.isnan(b)) for a, b in zip(again, out[:100], strict=True)
    )


def test_expanding_fracdiff_uses_all_weights_and_skips_by_weight_loss():
    x = walk(40, 3)
    d = 0.3
    full = frac_diff(x, d, thres=1.0)
    w = frac_diff_weights(d, 40)
    assert not any(math.isnan(v) for v in full)
    assert full[39] == pytest.approx(sum(w[k] * x[39 - k] for k in range(40)))
    cut = frac_diff(x, d, thres=0.05)
    skip = sum(math.isnan(v) for v in cut)
    assert 0 < skip < 40 and cut[skip:] == pytest.approx(full[skip:])
    with pytest.raises(ValueError):
        frac_diff(x, d, thres=0.0)
    with pytest.raises(ValueError):
        frac_diff_ffd(x, -0.1)


def test_min_ffd_finds_a_fractional_d_for_a_random_walk_and_zero_for_stationary():
    rw = [100 + v for v in walk(1200, 5)]
    res = min_ffd(rw, [i / 10 for i in range(0, 11)], thres=1e-3)
    assert res.d is not None and 0.0 < res.d <= 1.0
    stats = res.table
    passing = [d for d, ok in zip(stats["d"], stats["stationary"], strict=True) if ok]
    assert (
        res.d == min(passing) and stats["stationary"][-1] is True
    )  # d = 1 differences a random walk
    assert stats["corr"][0] == pytest.approx(1.0)  # d = 0 is the series itself
    assert res.result is not None and res.result.statistic < res.result.critical_values["5%"]
    assert min_ffd(walk(1200, 6, 0.3), [0.0, 0.5, 1.0], thres=1e-3).d == 0.0


# ------------------------------------------------------------------------------------- ADF
def closed_form_df(y: list[float]) -> float:
    """Dickey-Fuller t-ratio from the textbook simple-regression formulas (no lags, constant)."""
    dy = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    lag = y[:-1]
    n = len(dy)
    mx, my = sum(lag) / n, sum(dy) / n
    sxx = sum((v - mx) ** 2 for v in lag)
    slope = sum((a - mx) * (b - my) for a, b in zip(lag, dy, strict=True)) / sxx
    icpt = my - slope * mx
    ssr = sum((b - icpt - slope * a) ** 2 for a, b in zip(lag, dy, strict=True))
    return slope / math.sqrt(ssr / (n - 2) / sxx)


def test_adf_statistic_equals_the_closed_form_ols_t_ratio():
    y = [1.0, 1.4, 0.9, 1.8, 1.2, 2.2, 1.7, 2.9, 2.0, 3.1, 2.5, 3.3]
    res = adf_test(y, lags=0, regression="c")
    assert res.statistic == pytest.approx(closed_form_df(y), rel=1e-10)
    assert res.nobs == len(y) - 1 and res.used_lag == 0
    z = walk(300, 9)
    assert adf_test(z, lags=0).statistic == pytest.approx(closed_form_df(z), rel=1e-9)


def test_adf_with_lags_and_trend_matches_numpy_least_squares():
    np = pytest.importorskip("numpy")
    y = walk(200, 12, 0.9)
    lag = 2
    res = adf_test(y, lags=lag, regression="ct")
    arr = np.asarray(y)
    dy = np.diff(arr)
    rows, target = [], []
    n = len(arr)
    for t in range(lag, n - 1):
        rows.append([arr[t], dy[t - 1], dy[t - 2], 1.0, (t + 1) / n])
        target.append(dy[t])
    X, Y = np.asarray(rows), np.asarray(target)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    cov = (resid @ resid) / (len(Y) - X.shape[1]) * np.linalg.inv(X.T @ X)
    assert res.statistic == pytest.approx(beta[0] / math.sqrt(cov[0, 0]), rel=1e-8)
    assert res.nobs == len(Y)


def test_critical_values_and_pvalues_match_published_numbers():
    big = 10**7  # asymptotic MacKinnon (2010) values (also the textbook 1/5/10% levels)
    c = mackinnon_critical_values(big, "c")
    assert (c["1%"], c["5%"], c["10%"]) == pytest.approx((-3.43035, -2.86154, -2.56677), abs=1e-4)
    ct = mackinnon_critical_values(big, "ct")
    assert (ct["1%"], ct["5%"], ct["10%"]) == pytest.approx(
        (-3.95877, -3.41049, -3.12705), abs=1e-4
    )
    n = mackinnon_critical_values(big, "n")
    assert (n["1%"], n["5%"], n["10%"]) == pytest.approx((-2.56574, -1.94100, -1.61682), abs=1e-4)
    assert mackinnon_critical_values(25, "c")["5%"] == pytest.approx(
        -2.86154 - 2.8903 / 25 - 4.234 / 625 - 40.04 / 25**3
    )
    # the p-value polynomial and the critical-value surface agree at the tabulated levels
    for reg, tab in (("c", c), ("ct", ct), ("n", n)):
        assert mackinnon_pvalue(tab["1%"], reg) == pytest.approx(0.01, abs=0.002)
        assert mackinnon_pvalue(tab["5%"], reg) == pytest.approx(0.05, abs=0.003)
        assert mackinnon_pvalue(tab["10%"], reg) == pytest.approx(0.10, abs=0.004)
    assert mackinnon_pvalue(3.0, "c") == 1.0 and mackinnon_pvalue(-40.0, "c") == 0.0
    grid = [mackinnon_pvalue(t / 10, "c") for t in range(-60, 20)]
    assert grid == sorted(grid)


def test_adf_separates_random_walks_from_stationary_series():
    rw = adf_test(walk(500, 21))
    assert not rw.reject_unit_root and rw.pvalue > 0.1
    ar = adf_test(walk(500, 22, 0.5))
    assert ar.reject_unit_root and ar.pvalue < 0.001
    assert ar.statistic < ar.critical_values["1%"]
    assert adf_test(walk(500, 23, 0.5), autolag="bic").used_lag >= 0
    assert adf_test(walk(500, 24), autolag="t-stat").used_lag >= 0
    with pytest.raises(ValueError):
        adf_test([1.0] * 30)  # constant series: singular regression
    with pytest.raises(ValueError):
        adf_test([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        adf_test(walk(50, 1), regression="ctt")  # type: ignore[arg-type]


# statsmodels 0.15.0: adfuller(walk(300, 41), maxlag=2, autolag=None, regression=r)[0]
_ADFULLER_WALK_300_41 = {
    "n": -1.3807609519874497,
    "c": -2.492152110030294,
    "ct": -3.3189303376752295,
}


@pytest.mark.parametrize(
    ("regression", "scale", "shift"),
    [
        ("c", 1.0, 1e8),  # used to raise "singular"
        ("ct", 1.0, 1e7),  # used to return -3.346
        ("ct", 1.0, 1e8),  # used to return -2.366
        ("ct", 1e-150, 0.0),  # used to raise "singular"
        ("n", 1e-160, 0.0),  # used to raise "singular"
        ("n", 1e150, 0.0),
    ],
)
def test_adf_does_not_depend_on_units_or_level(regression, scale, shift):
    # With a constant the t-ratio is invariant to a shift of the level, and every statistic is
    # invariant to the units; a large level with little variation must not cost accuracy.
    x = [shift + scale * v for v in walk(300, 41)]
    got = adf_test(x, regression=regression, lags=2)
    assert got.statistic == pytest.approx(_ADFULLER_WALK_300_41[regression], rel=1e-9)


def test_adf_default_lag_cap_fits_a_short_series_without_deterministic_terms():
    # With regression="n" and an odd n up to 21 the default lag cap left the largest regression
    # one residual degree of freedom, which the size check refused although every regression
    # has more rows than parameters.  Frozen from statsmodels 0.15.0 adfuller(walk(21, 7),
    # regression="n"), whose default lag cap is the same 9 here.
    x = walk(21, 7)
    got = adf_test(x, regression="n")
    assert (got.used_lag, got.nobs) == (8, 12)
    assert got.statistic == pytest.approx(-3.0492620646727855, rel=1e-9)
    assert got.pvalue == pytest.approx(0.002271076868198005, rel=1e-9)
    fixed = adf_test(x, regression="n", autolag=None)
    assert (fixed.used_lag, fixed.nobs) == (9, 11)
    assert fixed.statistic == pytest.approx(-2.477792910848256, rel=1e-9)


@pytest.mark.parametrize("regression", ["c", "ct", "n"])
@pytest.mark.parametrize("phi", [1.0, 0.8])
def test_adf_matches_statsmodels_adfuller(regression, phi):
    pytest.importorskip("scipy")
    adfuller = pytest.importorskip("statsmodels.tsa.stattools").adfuller
    x = walk(400, 31, phi)
    for lags, autolag in (
        (0, None),
        (1, None),
        (3, None),
        (None, "aic"),
        (None, "bic"),
        (None, "t-stat"),
    ):
        if lags is not None:
            ref = adfuller(x, maxlag=lags, regression=regression, autolag=None)
            got = adf_test(x, regression=regression, lags=lags)
        else:
            ref = adfuller(
                x,
                maxlag=8,
                regression=regression,
                autolag=autolag.upper() if autolag == "aic" or autolag == "bic" else autolag,
            )
            got = adf_test(x, regression=regression, maxlag=8, autolag=autolag)
        assert got.used_lag == ref[2], (lags, autolag)
        assert got.nobs == ref[3]
        assert got.statistic == pytest.approx(ref[0], rel=1e-8)
        assert got.pvalue == pytest.approx(ref[1], abs=1e-9)
        for key in ("1%", "5%", "10%"):
            assert got.critical_values[key] == pytest.approx(ref[4][key], abs=1e-9)
    # default maxlag rule
    ref = adfuller(x, regression=regression, autolag="AIC")
    got = adf_test(x, regression=regression)
    assert (got.used_lag, got.nobs) == (ref[2], ref[3])
    assert got.statistic == pytest.approx(ref[0], rel=1e-8)
