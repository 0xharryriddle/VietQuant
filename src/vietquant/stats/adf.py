"""Augmented Dickey-Fuller unit-root test in pure Python (ordinary least squares, no numpy).

The regression is ``dy_t = a + b*t + g*y_{t-1} + sum_i d_i*dy_{t-i} + e_t`` (constant ``a`` and
trend ``b`` per ``regression``); the statistic is the t-ratio of ``g`` and the null is a unit
root (``g = 0``), so *more negative is stationary-er*.

Reference values come from MacKinnon:

* approximate p-values: J. G. MacKinnon (1994), "Approximate Asymptotic Distribution Functions
  for Unit-Root and Cointegration Tests", *Journal of Business & Economic Statistics* 12(2),
  167-176 (Table 5 and 6 coefficients, single series ``N = 1``; the same polynomials as
  ``statsmodels.tsa.adfvalues.mackinnonp``);
* finite-sample critical values: J. G. MacKinnon (2010), "Critical Values for Cointegration
  Tests", Queen's Economics Department Working Paper 1227 (response surface
  ``c = b0 + b1/T + b2/T^2 + b3/T^3``; the numbers of ``statsmodels.tsa.adfvalues.mackinnoncrit``).

Lag selection (``autolag``) follows the usual convention: fit every lag ``0..maxlag`` on the
sample that the largest lag allows, pick the information-criterion minimum, then refit that lag
on all usable observations.  ``maxlag`` defaults to ``12*(n/100)**0.25`` (Schwert's rule).

The test is a whole-sample diagnostic (it uses every observation), not a decision signal.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.stats._validate import finite_series, int_at_least
from vietquant.stats.distributions import normal_cdf

Regression = Literal["n", "c", "ct"]

# MacKinnon (1994) Table 5/6, N = 1, per regression: (star, min, max, small, large).  Below `min`
# the p-value is 0, above `max` it is 1; the polynomial coefficients (ascending powers of the
# statistic, already scaled: small-p last coefficient x1e-2; large-p x(1, 1e-1, 1e-1, 1e-2)) are
# "small" at or below `star`, "large" above it.
_TAU: dict[str, tuple[float, float, float, tuple[float, ...], tuple[float, ...]]] = {
    "n": (
        -1.04,
        -19.04,
        math.inf,
        (0.6344, 1.2378, 3.2496e-2),
        (0.4797, 9.3557e-1, -6.999e-2, 3.3066e-2),
    ),
    "c": (
        -1.61,
        -18.83,
        2.74,
        (2.1659, 1.4412, 3.8269e-2),
        (1.7339, 9.3202e-1, -1.2745e-1, -1.0368e-2),
    ),
    "ct": (
        -2.89,
        -16.18,
        0.7,
        (3.2512, 1.6047, 4.9588e-2),
        (2.5261, 6.1654e-1, -3.7956e-1, -6.0285e-2),
    ),
}
# MacKinnon (2010) response surface for N = 1: rows are the 1%, 5%, 10% levels.
_CRIT = {
    "n": (
        (-2.56574, -2.2358, -3.627, 0.0),
        (-1.94100, -0.2686, -3.365, 31.223),
        (-1.61682, 0.2656, -2.714, 25.364),
    ),
    "c": (
        (-3.43035, -6.5393, -16.786, -79.433),
        (-2.86154, -2.8903, -4.234, -40.040),
        (-2.56677, -1.5384, -2.809, 0.0),
    ),
    "ct": (
        (-3.95877, -9.0531, -28.428, -134.155),
        (-3.41049, -4.3904, -9.036, -45.374),
        (-3.12705, -2.5856, -3.925, -22.380),
    ),
}


@dataclass(frozen=True, slots=True)
class ADFResult:
    """Outcome of :func:`adf_test`.

    ``critical_values`` maps ``"1%"``, ``"5%"``, ``"10%"`` to MacKinnon (2010) finite-sample
    values for ``nobs`` observations.  ``reject_unit_root`` is true when ``pvalue`` is below the
    ``alpha`` that was passed.
    """

    statistic: float
    pvalue: float
    used_lag: int
    nobs: int
    regression: str
    critical_values: dict[str, float]
    alpha: float

    @property
    def reject_unit_root(self) -> bool:
        return self.pvalue < self.alpha


def mackinnon_pvalue(statistic: float, regression: Regression = "c") -> float:
    """MacKinnon (1994) approximate p-value of an ADF t-statistic (single series)."""
    if regression not in _TAU:
        raise ValueError("regression must be 'n', 'c' or 'ct'")
    star, low, high, small, large = _TAU[regression]
    if statistic > high:
        return 1.0
    if statistic < low:
        return 0.0
    coefficients = small if statistic <= star else large
    poly = 0.0
    for c in reversed(coefficients):
        poly = poly * statistic + c
    return normal_cdf(poly)


def mackinnon_critical_values(nobs: int, regression: Regression = "c") -> dict[str, float]:
    """MacKinnon (2010) 1%, 5% and 10% critical values for ``nobs`` observations."""
    int_at_least(nobs, "nobs", 1)
    if regression not in _CRIT:
        raise ValueError("regression must be 'n', 'c' or 'ct'")
    out = {}
    for level, (b0, b1, b2, b3) in zip(("1%", "5%", "10%"), _CRIT[regression], strict=True):
        out[level] = b0 + b1 / nobs + b2 / nobs**2 + b3 / nobs**3
    return out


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


def _ols(rows: list[list[float]], y: list[float]) -> tuple[list[float], list[list[float]], float]:
    """Least squares by Gauss-Jordan on the normal equations.

    Returns ``(coefficients, (X'X)^-1, SSR)``.  The design is small (a handful of columns), so
    the normal equations with partial pivoting are accurate enough; columns should be of
    comparable scale (the callers centre and rescale the series and scale the trend).
    """
    k = len(rows[0])
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for row, target in zip(rows, y, strict=True):
        for i in range(k):
            xi = row[i]
            xty[i] += xi * target
            xtx_i = xtx[i]
            for j in range(i, k):
                xtx_i[j] += xi * row[j]
    for i in range(k):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
    aug = [xtx[i] + [1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    for col in range(k):
        pivot = max(range(col, k), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12 * max(1.0, abs(xtx[col][col])):
            raise ValueError("ADF regression is singular (constant or collinear series)")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for r in range(k):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                aug[r] = [a - factor * b for a, b in zip(aug[r], aug[col], strict=True)]
    inverse = [row[k:] for row in aug]
    beta = [sum(inverse[i][j] * xty[j] for j in range(k)) for i in range(k)]
    ssr = 0.0
    for row, target in zip(rows, y, strict=True):
        resid = target - sum(b * x for b, x in zip(beta, row, strict=True))
        ssr += resid * resid
    return beta, inverse, ssr


def _design(
    y: list[float], dy: list[float], lag: int, first: int, regression: str
) -> tuple[list[list[float]], list[float]]:
    """Rows for ``dy[t] = y[t+1] - y[t]`` (``t = first..n-2``) with ``lag`` lagged differences."""
    n = len(y)
    rows, target = [], []
    for t in range(first, n - 1):
        row = [y[t]]
        row.extend(dy[t - i] for i in range(1, lag + 1))
        if regression != "n":
            row.append(1.0)
        if regression == "ct":
            row.append((t + 1) / n)
        rows.append(row)
        target.append(dy[t])
    return rows, target


def adf_test(
    x: Sequence[float],
    *,
    regression: Regression = "c",
    maxlag: int | None = None,
    lags: int | None = None,
    autolag: Literal["aic", "bic", "t-stat"] | None = "aic",
    alpha: float = 0.05,
) -> ADFResult:
    """Augmented Dickey-Fuller test of the null "``x`` has a unit root".

    ``regression``: ``"n"`` no deterministic term, ``"c"`` constant, ``"ct"`` constant and
    linear trend.  Pass ``lags`` to fix the number of lagged differences, otherwise ``autolag``
    (``"aic"``, ``"bic"`` or ``"t-stat"``: the largest lag whose t-ratio is significant at 5%,
    searching down from ``maxlag``) chooses it; ``autolag=None`` uses ``maxlag``.  Needs
    enough observations that every candidate regression has more rows than parameters.

    The default ``maxlag`` is Schwert's ``ceil(12*(n/100)**0.25)``, capped at
    ``(n-1)//2 - k - 1`` for ``k`` deterministic terms.  ``statsmodels.tsa.stattools.adfuller``
    caps at ``n//2 - k - 1``, one lag more for an even ``n``; the two defaults differ only for
    an even ``n`` of 24 or fewer observations (``n = 20``: 7 here, 8 in statsmodels).
    """
    values = finite_series(x, "x", minimum=8)
    if regression not in _CRIT:
        raise ValueError("regression must be 'n', 'c' or 'ct'")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    if autolag not in {"aic", "bic", "t-stat", None}:
        raise ValueError("autolag must be 'aic', 'bic', 't-stat' or None")
    n = len(values)
    # the statistic depends neither on the units nor, with a constant, on the level; centring
    # and rescaling keep the normal equations accurate for a large level with little variation
    values, _ = _unit_scale(values, regression != "n")
    dy = [values[i + 1] - values[i] for i in range(n - 1)]
    n_det = {"n": 0, "c": 1, "ct": 2}[regression]
    if maxlag is None:
        maxlag = int(math.ceil(12.0 * (n / 100.0) ** 0.25))
        maxlag = min(maxlag, (n - 1) // 2 - n_det - 1)
    int_at_least(maxlag, "maxlag", 0)
    if lags is not None:
        int_at_least(lags, "lags", 0)
        maxlag = lags
    if n - 1 - maxlag <= maxlag + 1 + n_det:  # rows of the largest regression <= parameters
        raise ValueError(f"{n} observations are too few for {maxlag} lagged differences")

    def fit(lag: int, first: int) -> tuple[float, float, int, float]:
        rows, target = _design(values, dy, lag, first, regression)
        beta, inverse, ssr = _ols(rows, target)
        nobs = len(target)
        dof = nobs - len(beta)
        if dof <= 0:
            raise ValueError("too few observations for the ADF regression")
        se = math.sqrt(ssr / dof * inverse[0][0])
        return beta[0] / se, ssr, nobs, len(beta)

    chosen = maxlag
    if lags is None and autolag is not None and maxlag > 0:
        if autolag == "t-stat":
            for lag in range(maxlag, 0, -1):
                rows, target = _design(values, dy, lag, maxlag, regression)
                beta, inverse, ssr = _ols(rows, target)
                dof = len(target) - len(beta)
                last = 1 + lag - 1  # index of the highest lagged difference
                se = math.sqrt(ssr / dof * inverse[last][last])
                if abs(beta[last] / se) >= 1.6448536269514722:
                    chosen = lag
                    break
            else:
                chosen = 0
        else:
            best = math.inf
            for lag in range(maxlag + 1):
                _, ssr, nobs, k = fit(lag, maxlag)
                penalty = 2.0 * k if autolag == "aic" else k * math.log(nobs)
                score = nobs * math.log(max(ssr, 1e-300) / nobs) + penalty
                if score < best:
                    best, chosen = score, lag
    statistic, _, nobs, _ = fit(chosen, chosen)
    return ADFResult(
        statistic=statistic,
        pvalue=mackinnon_pvalue(statistic, regression),
        used_lag=chosen,
        nobs=nobs,
        regression=regression,
        critical_values=mackinnon_critical_values(nobs, regression),
        alpha=alpha,
    )
