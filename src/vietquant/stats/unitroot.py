"""Unit-root and stationarity tests: KPSS, Phillips-Perron and Zivot-Andrews.

The three tests complement :func:`vietquant.stats.adf.adf_test`.

KPSS (null: stationary around a level ``"c"`` or a linear trend ``"ct"``).  With ``e_t`` the
residuals of the series on a constant (or constant and trend) and ``S_t`` their partial sums::

    statistic = sum_t S_t^2 / (n^2 * lrv)
    lrv       = (1/n) [ sum e_t^2 + 2 sum_{j=1..l} (1 - j/(l+1)) sum_t e_t e_{t-j} ]

``lrv`` is the Newey-West (Bartlett kernel) long-run variance with ``l`` lags.  ``l`` is fixed
by the caller, ``"legacy"`` (``ceil(12 (n/100)^0.25)``) or ``"auto"`` (the data-dependent rule
of Hobijn, Franses and Ooms 2004).  Large values reject stationarity.  The p-value is linearly
interpolated in four tabulated critical values and clipped to ``[0.01, 0.10]``;
``pvalue_bound`` says when it was clipped.  The critical values are the table used by
statsmodels 0.15.0 ``kpss``, which attributes it to Kwiatkowski et al. (1992).

Phillips-Perron (null: unit root).  The regression ``y_t = [c + b t] + rho y_{t-1} + u_t`` is
run without lagged differences and the statistics are corrected for serial correlation with
the long-run variance ``lam2`` of ``u`` (Bartlett kernel, ``l`` lags, no demeaning)::

    Z_tau   = sqrt(g0 / lam2) * (rho - 1) / se(rho) - (lam2 - g0) / (2 lam) * n se(rho) / s
    Z_alpha = n (rho - 1) - n^2 se(rho)^2 / (2 s^2) * (lam2 - g0)

with ``g0 = u'u / n``, ``s^2 = u'u / (n - k)`` and ``n`` the number of regression rows.
``Z_tau`` has the Dickey-Fuller t distribution and uses the MacKinnon (1994) p-value of
:func:`vietquant.stats.adf.mackinnon_pvalue` and the MacKinnon (2010) critical values.
``Z_alpha`` has the Dickey-Fuller normalised-bias distribution; its p-value and critical
values use response surfaces of the same functional form fitted to the simulations that ship
with the ``arch`` package (version 9.0.0).  More negative values reject the unit root.

Zivot-Andrews (null: unit root without a break; alternative: trend-stationary with one break
at an unknown date).  For every candidate break date in the trimmed sample an ADF regression
with a level-shift dummy (``"c"``), a trend-shift term (``"t"``) or both (``"ct"``) is run; the
statistic is the smallest t-ratio of the lagged level.  P-values and critical values are
interpolated in the simulated quantile table of ``statsmodels`` (100,000 replications,
2,000 observations) and clipped to its range ``[0.00001, 0.999]``.

* :func:`kpss_test` -- a :class:`KPSSResult` (statistic, p-value, lags, critical values).
* :func:`phillips_perron` -- a :class:`PhillipsPerronResult` with ``Z_tau`` and ``Z_alpha``.
* :func:`zivot_andrews` -- a :class:`ZivotAndrewsResult` with the statistic and break index.
* :func:`newey_west_variance` -- the Bartlett-kernel long-run variance used by the tests.

Conventions: observations are equally spaced, complete and ordered oldest first.  All three
are whole-sample diagnostics.  P-values are approximations from tabulated or fitted
asymptotic distributions; they are not exact in small samples.

References:
    * Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., Shin, Y. (1992). Testing the null
      hypothesis of stationarity against the alternative of a unit root. Journal of
      Econometrics 54(1-3), 159-178. DOI 10.1016/0304-4076(92)90104-Y.
    * Hobijn, B., Franses, P. H., Ooms, M. (2004). Generalizations of the KPSS-test for
      stationarity. Statistica Neerlandica 58(4), 483-502.
      DOI 10.1111/j.1467-9574.2004.00272.x.
    * Newey, W. K., West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity
      and autocorrelation consistent covariance matrix. Econometrica 55(3), 703.
      DOI 10.2307/1913610.
    * Phillips, P. C. B., Perron, P. (1988). Testing for a unit root in time series
      regression. Biometrika 75(2), 335-346. DOI 10.1093/biomet/75.2.335.
    * MacKinnon, J. G. (1994). Approximate asymptotic distribution functions for unit-root and
      cointegration tests. Journal of Business & Economic Statistics 12(2), 167-176.
      DOI 10.1080/07350015.1994.10510005.
    * Zivot, E., Andrews, D. W. K. (1992). Further evidence on the great crash, the oil-price
      shock, and the unit-root hypothesis. Journal of Business & Economic Statistics 10(3),
      251-270. DOI 10.1080/07350015.1992.10509904.
    * Schwert, G. W. (1989). Tests for unit roots: a Monte Carlo investigation. Journal of
      Business & Economic Statistics 7(2), 147-159. DOI 10.1080/07350015.1989.10509723.
    * Sheppard, K. et al. ``arch`` 9.0.0 (``arch.unitroot``), and Seabold, S., Perktold, J.
      ``statsmodels`` 0.15.0 (``statsmodels.tsa.stattools``): reference implementations and the
      source of the ``Z_alpha`` response surfaces and the Zivot-Andrews quantile table.

Not covered: DF-GLS, ERS point-optimal and variance-ratio tests, tests with more than one
break, panel unit-root tests, and seasonal unit roots.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.stats._validate import finite_series, int_at_least
from vietquant.stats.adf import _ols, adf_test, mackinnon_critical_values, mackinnon_pvalue
from vietquant.stats.distributions import normal_cdf

__all__ = [
    "KPSSResult",
    "PhillipsPerronResult",
    "ZivotAndrewsResult",
    "kpss_test",
    "newey_west_variance",
    "phillips_perron",
    "zivot_andrews",
]

_KPSS_PVALUES = (0.10, 0.05, 0.025, 0.01)
# Upper-tail critical values at 10%, 5%, 2.5%, 1%, copied from statsmodels 0.15.0 `kpss`
# (its source attributes them to Kwiatkowski et al. 1992).
_KPSS_CRIT = {"c": (0.347, 0.463, 0.574, 0.739), "ct": (0.119, 0.146, 0.176, 0.216)}

# Dickey-Fuller normalised-bias (Z_alpha) distribution, one unit root; arch 9.0.0
# (arch.unitroot.critical_values.dickey_fuller: adf_z_star, adf_z_small_p, adf_z_large_p,
# adf_z_cv_approx).  p = Phi(polynomial); at or below `star` the polynomial is in log|z|,
# above it in z.  Coefficients in ascending powers.
_Z_ALPHA = {
    "n": {
        "star": -1.83702,
        "small": (-0.1780983743, -0.2224742066, -0.2985627781, 0.05499834644, -0.01080878312),
        "large": (0.5060346197, 0.7114864934, 0.116003454, 0.0005506503572),
    },
    "c": {
        "star": -3.14129,
        "small": (1.186687586, -0.3554158055, -0.4073498794, 0.0877299448, -0.01356550117),
        "large": (1.719416611, 0.5435502671, 0.0349093361, 6.449528063e-05),
    },
    "ct": {
        "star": -5.93276,
        "small": (2.370196501, -0.208289258, -0.5926765005, 0.1269131906, -0.0162693314),
        "large": (2.683617312, 0.4310766477, 0.01600015499, 7.659418533e-05),
    },
}
# Response surface c = b0 + b1/n + b2/n^2 + b3/n^3 for the 1%, 5% and 10% levels.
_Z_ALPHA_CRIT = {
    "n": (
        (-13.69457, 63.35494, -247.92292, 591.36974),
        (-8.03939, 26.15035, -80.25024, 175.36092),
        (-5.71369, 15.32536, -34.85607, 0.0),
    ),
    "c": (
        (-20.62498, 118.92923, -532.7576, 1394.08562),
        (-14.09288, 57.97266, -193.30391, 362.3315),
        (-11.25026, 38.20468, -108.45849, 164.38619),
    ),
    "ct": (
        (-29.3556, 231.91837, -1368.25043, 4604.98636),
        (-21.71045, 129.97569, -618.20581, 1804.67391),
        (-18.24487, 93.2048, -391.76978, 1045.62368),
    ),
}

# Zivot-Andrews simulated quantiles (statsmodels 0.15.0, ZivotAndrewsUnitRoot): pairs of
# (percent, statistic), statistics ascending.
# fmt: off
_ZA_TABLE = {
    "c": (
        (0.001, -6.78442), (0.1, -5.83192), (0.2, -5.68139), (0.3, -5.58461), (0.4, -5.51308),
        (0.5, -5.45043), (0.6, -5.39924), (0.7, -5.36023), (0.8, -5.33219), (0.9, -5.30294),
        (1.0, -5.27644), (2.5, -5.0334), (5.0, -4.81067), (7.5, -4.67636), (10.0, -4.56618),
        (12.5, -4.4813), (15.0, -4.40507), (17.5, -4.33947), (20.0, -4.28155), (22.5, -4.22683),
        (25.0, -4.1783), (27.5, -4.13101), (30.0, -4.08586), (32.5, -4.04455), (35.0, -4.0038),
        (37.5, -3.96144), (40.0, -3.92078), (42.5, -3.88178), (45.0, -3.84503), (47.5, -3.80549),
        (50.0, -3.77031), (52.5, -3.73209), (55.0, -3.696), (57.5, -3.65985), (60.0, -3.62126),
        (65.0, -3.5458), (70.0, -3.46848), (75.0, -3.38533), (80.0, -3.29112), (85.0, -3.17832),
        (90.0, -3.04165), (92.5, -2.95146), (95.0, -2.83179), (96.0, -2.76465), (97.0, -2.68624),
        (98.0, -2.57884), (99.0, -2.40044), (99.9, -1.88932),
    ),
    "t": (
        (0.001, -83.9094), (0.1, -13.8837), (0.2, -9.13205), (0.3, -6.32564), (0.4, -5.60803),
        (0.5, -5.38794), (0.6, -5.26585), (0.7, -5.18734), (0.8, -5.12756), (0.9, -5.07984),
        (1.0, -5.03421), (2.5, -4.65634), (5.0, -4.4058), (7.5, -4.25214), (10.0, -4.13678),
        (12.5, -4.03765), (15.0, -3.95185), (17.5, -3.87945), (20.0, -3.81295), (22.5, -3.75273),
        (25.0, -3.69836), (27.5, -3.64785), (30.0, -3.59819), (32.5, -3.55146), (35.0, -3.50522),
        (37.5, -3.45987), (40.0, -3.41672), (42.5, -3.37465), (45.0, -3.33394), (47.5, -3.29393),
        (50.0, -3.25316), (52.5, -3.21244), (55.0, -3.17124), (57.5, -3.13211), (60.0, -3.09204),
        (65.0, -3.01135), (70.0, -2.92897), (75.0, -2.83614), (80.0, -2.73893), (85.0, -2.6284),
        (90.0, -2.49611), (92.5, -2.41337), (95.0, -2.3082), (96.0, -2.25797), (97.0, -2.19648),
        (98.0, -2.1132), (99.0, -1.99138), (99.9, -1.67466),
    ),
    "ct": (
        (0.001, -38.178), (0.1, -6.43107), (0.2, -6.07279), (0.3, -5.95496), (0.4, -5.86254),
        (0.5, -5.77081), (0.6, -5.72541), (0.7, -5.68406), (0.8, -5.65163), (0.9, -5.60419),
        (1.0, -5.57556), (2.5, -5.29704), (5.0, -5.07332), (7.5, -4.93003), (10.0, -4.82668),
        (12.5, -4.73711), (15.0, -4.6602), (17.5, -4.5897), (20.0, -4.52855), (22.5, -4.471),
        (25.0, -4.42011), (27.5, -4.37387), (30.0, -4.32705), (32.5, -4.28126), (35.0, -4.23793),
        (37.5, -4.19822), (40.0, -4.158), (42.5, -4.11946), (45.0, -4.08064), (47.5, -4.04286),
        (50.0, -4.00489), (52.5, -3.96837), (55.0, -3.932), (57.5, -3.89496), (60.0, -3.85577),
        (65.0, -3.77795), (70.0, -3.69794), (75.0, -3.61852), (80.0, -3.52485), (85.0, -3.41665),
        (90.0, -3.28527), (92.5, -3.19724), (95.0, -3.08769), (96.0, -3.03088), (97.0, -2.96091),
        (98.0, -2.85581), (99.0, -2.71015), (99.9, -2.28767),
    ),
}
# fmt: on


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class KPSSResult:
    """Outcome of :func:`kpss_test` (null hypothesis: the series is stationary).

    ``critical_values`` maps ``"10%"``, ``"5%"``, ``"2.5%"`` and ``"1%"`` to the tabulated
    values; reject stationarity when ``statistic`` is above one.  ``pvalue`` lies in
    ``[0.01, 0.10]``.  ``pvalue_bound`` is ``"lower"`` when the true p-value is below the
    reported 0.01, ``"upper"`` when it is above the reported 0.10 and ``"none"`` otherwise.
    """

    statistic: float
    pvalue: float
    lags: int
    nobs: int
    regression: str
    critical_values: dict[str, float]
    pvalue_bound: str


@dataclass(frozen=True, slots=True)
class PhillipsPerronResult:
    """Outcome of :func:`phillips_perron` (null hypothesis: the series has a unit root).

    ``z_tau`` / ``z_alpha`` are the two statistics with p-values ``pvalue_tau`` /
    ``pvalue_alpha`` and 1%, 5%, 10% critical values in ``critical_values_tau`` /
    ``critical_values_alpha``.  ``rho`` is the estimated autoregressive coefficient,
    ``long_run_variance`` the Newey-West ``lam2`` and ``residual_variance`` ``g0``.
    ``nobs`` is the number of regression rows (``len(x) - 1``).
    """

    z_tau: float
    z_alpha: float
    pvalue_tau: float
    pvalue_alpha: float
    lags: int
    nobs: int
    regression: str
    rho: float
    long_run_variance: float
    residual_variance: float
    critical_values_tau: dict[str, float]
    critical_values_alpha: dict[str, float]


@dataclass(frozen=True, slots=True)
class ZivotAndrewsResult:
    """Outcome of :func:`zivot_andrews` (null hypothesis: unit root without a break).

    ``break_index`` is the 0-based position in ``x`` of the last observation before the break
    that minimises the statistic.  ``pvalue`` is interpolated in the simulated table and lies
    in ``[0.00001, 0.999]``.  ``critical_values`` maps ``"1%"``, ``"5%"``, ``"10%"``.
    """

    statistic: float
    pvalue: float
    used_lag: int
    break_index: int
    nobs: int
    regression: str
    critical_values: dict[str, float]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _interp(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Piecewise-linear interpolation on ascending ``xs``, constant outside the range."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / (xs[hi] - xs[lo])


def _autocov_sum(e: list[float], lag: int) -> float:
    return math.fsum(e[t] * e[t - lag] for t in range(lag, len(e)))


def _bartlett_lrv(e: list[float], lags: int) -> float:
    total = _autocov_sum(e, 0)
    for j in range(1, lags + 1):
        total += 2.0 * (1.0 - j / (lags + 1.0)) * _autocov_sum(e, j)
    return total / len(e)


def newey_west_variance(x: Sequence[float], lags: int, *, demean: bool = True) -> float:
    """Newey-West long-run variance of ``x`` with the Bartlett kernel.

    ``(1/n) [ sum e_t^2 + 2 sum_{j=1..lags} (1 - j/(lags+1)) sum_t e_t e_{t-j} ]`` with
    ``e = x - mean(x)`` (or ``x`` itself when ``demean`` is false).  ``lags = 0`` gives the
    plain variance with divisor ``n``.  The estimate is non-negative.
    """
    values = finite_series(x, "x", minimum=2)
    int_at_least(lags, "lags", 0)
    if lags >= len(values):
        raise ValueError(f"lags must be < len(x) = {len(values)}, got {lags}")
    if demean:
        mean = math.fsum(values) / len(values)
        values = [v - mean for v in values]
    return _bartlett_lrv(values, lags)


def _check_regression(regression: str, allowed: tuple[str, ...]) -> None:
    if regression not in allowed:
        raise ValueError("regression must be " + " or ".join(repr(a) for a in allowed))


def _unit_scale(values: list[float], centre: bool) -> tuple[list[float], float]:
    """``values`` (minus their mean when ``centre``) divided by their largest absolute value.

    Returns the rescaled series and the divisor; the divisor is 0.0 for a series without
    variation (``centre``) or an all-zero series, and the series is then returned unscaled.
    The test statistics do not depend on the units, and the rescaling keeps the regressions
    and their singularity checks independent of the units as well.
    """
    if centre:
        mean = math.fsum(values) / len(values)
        values = [v - mean for v in values]
    scale = max(abs(v) for v in values)
    if scale == 0.0:
        return values, 0.0
    return [v / scale for v in values], scale


def _detrend(values: list[float], with_trend: bool) -> list[float]:
    n = len(values)
    mean = math.fsum(values) / n
    if not with_trend:
        return [v - mean for v in values]
    t_mean = (n + 1) / 2.0
    sxx = math.fsum((t - t_mean) ** 2 for t in range(1, n + 1))
    sxy = math.fsum((t - t_mean) * (v - mean) for t, v in zip(range(1, n + 1), values, strict=True))
    slope = sxy / sxx
    return [v - mean - slope * (t - t_mean) for t, v in zip(range(1, n + 1), values, strict=True)]


# --------------------------------------------------------------------------------------
# KPSS
# --------------------------------------------------------------------------------------
def _kpss_auto_lags(e: list[float]) -> int:
    """Automatic Bartlett bandwidth, as statsmodels ``_kpss_autolag`` (Hobijn et al. 2004)."""
    n = len(e)
    cov_lags = int(n ** (2.0 / 9.0))
    s0 = _autocov_sum(e, 0) / n
    s1 = 0.0
    for j in range(1, cov_lags + 1):
        product = _autocov_sum(e, j) / (n / 2.0)
        s0 += product
        s1 += j * product
    ratio = s1 / s0
    gamma = 1.1447 * (ratio * ratio) ** (1.0 / 3.0)
    return int(gamma * n ** (1.0 / 3.0))


def kpss_test(
    x: Sequence[float],
    *,
    regression: Literal["c", "ct"] = "c",
    nlags: int | Literal["auto", "legacy"] = "auto",
) -> KPSSResult:
    """KPSS test of the null "``x`` is stationary" around a level or a linear trend.

    ``regression="c"`` tests level stationarity, ``"ct"`` trend stationarity.  ``nlags`` is the
    Newey-West bandwidth: an integer, ``"auto"`` (Hobijn-Franses-Ooms) or ``"legacy"``
    (``ceil(12 (n/100)^0.25)``); automatic choices are capped at ``n - 1``.  A constant series
    has no variance and raises ``ValueError``.
    """
    values = finite_series(x, "x", minimum=4)
    _check_regression(regression, ("c", "ct"))
    n = len(values)
    values, scale = _unit_scale(values, True)
    if scale == 0.0:
        raise ValueError("x has no variation around the deterministic terms")
    resid = _detrend(values, regression == "ct")
    if not _autocov_sum(resid, 0) > 0.0:
        raise ValueError("x has no variation around the deterministic terms")
    if nlags == "auto":
        lags = min(_kpss_auto_lags(resid), n - 1)
    elif nlags == "legacy":
        lags = min(int(math.ceil(12.0 * (n / 100.0) ** 0.25)), n - 1)
    elif isinstance(nlags, str):
        raise ValueError("nlags must be an integer, 'auto' or 'legacy'")
    else:
        lags = int_at_least(nlags, "nlags", 0)
        if lags >= n:
            raise ValueError(f"nlags must be < len(x) = {n}, got {lags}")
    partial = 0.0
    squares = []
    for v in resid:
        partial += v
        squares.append(partial * partial)
    eta = math.fsum(squares) / (n * n)
    lrv = _bartlett_lrv(resid, lags)
    if not lrv > 0.0:
        raise ValueError("x: the long-run variance estimate is not positive")
    statistic = eta / lrv
    crit = _KPSS_CRIT[regression]
    pvalue = _interp(statistic, crit, _KPSS_PVALUES)
    bound = "lower" if statistic >= crit[-1] else "upper" if statistic <= crit[0] else "none"
    return KPSSResult(
        statistic=statistic,
        pvalue=pvalue,
        lags=lags,
        nobs=n,
        regression=regression,
        critical_values=dict(zip(("10%", "5%", "2.5%", "1%"), crit, strict=True)),
        pvalue_bound=bound,
    )


# --------------------------------------------------------------------------------------
# Phillips-Perron
# --------------------------------------------------------------------------------------
def _z_alpha_pvalue(statistic: float, regression: str) -> float:
    spec = _Z_ALPHA[regression]
    if statistic <= spec["star"]:
        coefficients = spec["small"]
        arg = math.log(abs(statistic))
    else:
        coefficients = spec["large"]
        arg = statistic
    poly = 0.0
    for c in reversed(coefficients):
        poly = poly * arg + c
    return normal_cdf(poly)


def phillips_perron(
    x: Sequence[float],
    *,
    regression: Literal["n", "c", "ct"] = "c",
    lags: int | None = None,
) -> PhillipsPerronResult:
    """Phillips-Perron test of the null "``x`` has a unit root".

    ``regression``: ``"n"`` no deterministic term, ``"c"`` constant, ``"ct"`` constant and
    linear trend.  ``lags`` is the Newey-West bandwidth of the long-run variance; the default
    is ``ceil(12 (n/100)^0.25)`` with ``n = len(x)``.  Returns both ``Z_tau`` and ``Z_alpha``.
    """
    values = finite_series(x, "x", minimum=8)
    _check_regression(regression, ("n", "c", "ct"))
    total = len(values)
    if lags is None:
        lags = int(math.ceil(12.0 * (total / 100.0) ** 0.25))
        lags = min(lags, total - 2)
    else:
        int_at_least(lags, "lags", 0)
    n = total - 1
    if lags >= n:
        raise ValueError(f"lags must be < len(x) - 1 = {n}, got {lags}")
    # the statistics do not depend on the units, nor on the level when there is a constant;
    # centring and rescaling keep the regression accurate
    values, scale = _unit_scale(values, regression != "n")
    if scale == 0.0:
        raise ValueError("x: the Phillips-Perron regression is singular (constant series)")
    rows = []
    for t in range(n):
        row = [values[t]]
        if regression != "n":
            row.append(1.0)
        if regression == "ct":
            row.append((t + 1) / n)
        rows.append(row)
    k = len(rows[0])
    try:
        beta, inverse, ssr = _ols(rows, values[1:])
    except ValueError:
        raise ValueError(
            "x: the Phillips-Perron regression is singular (constant series)"
        ) from None
    resid = [
        y - math.fsum(b * v for b, v in zip(beta, row, strict=True))
        for row, y in zip(rows, values[1:], strict=True)
    ]
    if not ssr > 0.0 or not inverse[0][0] > 0.0:
        raise ValueError("x: the Phillips-Perron regression has zero residual variance")
    lam2 = _bartlett_lrv(resid, lags)
    if not lam2 > 0.0:
        raise ValueError("x: the long-run variance estimate is not positive")
    lam = math.sqrt(lam2)
    s2 = ssr / (n - k)
    g0 = ssr / n
    se = math.sqrt(s2 * inverse[0][0])
    rho = beta[0]
    z_tau = math.sqrt(g0 / lam2) * (rho - 1.0) / se - 0.5 * (lam2 - g0) / lam * (
        n * se / math.sqrt(s2)
    )
    z_alpha = n * (rho - 1.0) - 0.5 * (n * n * se * se / s2) * (lam2 - g0)
    crit_alpha = {
        level: b0 + b1 / n + b2 / n**2 + b3 / n**3
        for level, (b0, b1, b2, b3) in zip(
            ("1%", "5%", "10%"), _Z_ALPHA_CRIT[regression], strict=True
        )
    }
    return PhillipsPerronResult(
        z_tau=z_tau,
        z_alpha=z_alpha,
        pvalue_tau=mackinnon_pvalue(z_tau, regression),
        pvalue_alpha=_z_alpha_pvalue(z_alpha, regression),
        lags=lags,
        nobs=n,
        regression=regression,
        rho=rho,
        long_run_variance=lam2 * scale * scale,
        residual_variance=g0 * scale * scale,
        critical_values_tau=mackinnon_critical_values(n, regression),
        critical_values_alpha=crit_alpha,
    )


# --------------------------------------------------------------------------------------
# Zivot-Andrews
# --------------------------------------------------------------------------------------
def zivot_andrews(
    x: Sequence[float],
    *,
    regression: Literal["c", "t", "ct"] = "c",
    trim: float = 0.15,
    lags: int | None = None,
    autolag: Literal["aic", "bic", "t-stat"] | None = "aic",
) -> ZivotAndrewsResult:
    """Zivot-Andrews test of a unit root against stationarity with one structural break.

    ``regression``: break in the level (``"c"``), in the trend slope (``"t"``) or in both
    (``"ct"``); every regression has a constant and a trend.  ``trim`` is the share of the
    sample excluded from each end as break dates (0 to 1/3).  ``lags`` fixes the number of
    lagged differences; otherwise ``autolag`` picks it with
    ``adf_test(x, regression="ct", autolag=...)``, and ``autolag=None`` uses
    ``int(12 (n/100)^0.25)``.  The break date is searched over all trimmed dates, so the cost
    is one regression per candidate.
    """
    values = finite_series(x, "x", minimum=12)
    _check_regression(regression, ("c", "t", "ct"))
    if isinstance(trim, bool) or not isinstance(trim, int | float) or not math.isfinite(trim):
        raise ValueError("trim must be finite")
    if not 0.0 <= trim <= 1.0 / 3.0:
        raise ValueError("trim must be between 0 and 1/3")
    if autolag not in {"aic", "bic", "t-stat", None}:
        raise ValueError("autolag must be 'aic', 'bic', 't-stat' or None")
    n = len(values)
    # every regression has a constant, so the statistic depends neither on level nor on units
    values, scale = _unit_scale(values, True)
    if scale == 0.0:
        raise ValueError("x is constant; the Zivot-Andrews regression is singular")
    if lags is not None:
        base = int_at_least(lags, "lags", 0)
    elif autolag is not None:
        base = adf_test(values, regression="ct", autolag=autolag).used_lag
    else:
        base = int(12.0 * (n / 100.0) ** 0.25)
    cols = 5 if regression == "ct" else 4
    n_rows = n - 1 - base
    if n_rows <= cols + base + 1:
        raise ValueError(f"x has too few observations ({n}) for lags={base}")
    trim_count = int(n * trim)
    start, end = trim_count, n - trim_count
    # standardised data and deterministic terms, as statsmodels does
    diff = [values[i + 1] - values[i] for i in range(n - 1)]
    diff_norm = math.sqrt(math.fsum(v * v for v in diff))
    level_norm = math.sqrt(math.fsum(v * v for v in values))
    if not (diff_norm > 0.0 and level_norm > 0.0):
        raise ValueError("x is constant; the Zivot-Andrews regression is singular")
    dy = [v / diff_norm for v in diff]
    level = [v / level_norm for v in values]
    const = 1.0 / math.sqrt(n)
    trend_scale = math.sqrt(3.0) / n**1.5
    target = dy[base:]
    fixed = [[dy[base + i - 1 - j] for j in range(base)] for i in range(n_rows)]
    best = math.inf
    best_period = -1
    for period in range(start + 1, end + 1):
        cutoff = period - (base + 1)
        rows = []
        for i in range(n_rows):
            time = (base + 3 + i) * trend_scale
            if regression == "t":
                shift = (i - (cutoff - 1) + 1) * trend_scale if i >= cutoff - 1 else 0.0
                row = [const, time, shift, level[base + i]]
            else:
                row = [const, const if i >= cutoff else 0.0, time]
                if regression == "ct":
                    row.append((i - cutoff + 2) * trend_scale if i >= cutoff else 0.0)
                row.append(level[base + i])
            row.extend(fixed[i])
            rows.append(row)
        try:
            beta, inverse, ssr = _ols(rows, target)
        except ValueError:
            raise ValueError(
                "x: the Zivot-Andrews regression is singular; lower lags or raise trim"
            ) from None
        dof = n_rows - len(beta)
        idx = cols - 1
        stat = beta[idx] / math.sqrt(ssr / dof * inverse[idx][idx])
        if stat < best:
            best, best_period = stat, period
    if best_period < 0:
        raise ValueError("trim leaves no candidate break dates")
    table = _ZA_TABLE[regression]
    percents = [p for p, _ in table]
    stats = [s for _, s in table]
    return ZivotAndrewsResult(
        statistic=best,
        pvalue=_interp(best, stats, percents) / 100.0,
        used_lag=base,
        break_index=best_period - 1,
        nobs=n,
        regression=regression,
        critical_values={
            level_name: _interp(pct, percents, stats)
            for level_name, pct in (("1%", 1.0), ("5%", 5.0), ("10%", 10.0))
        },
    )
