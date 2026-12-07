"""Vector autoregression VAR(p): OLS estimation, lag selection, forecasts, causality and IRFs.

Model, for a ``K``-dimensional series ``y_t`` (rows are dates, columns are variables)::

    y_t = c + d * t + A_1 y_{t-1} + ... + A_p y_{t-p} + u_t,     u_t ~ (0, Sigma_u)

``A_l[i][j]`` is the effect of variable ``j`` at lag ``l`` on variable ``i``.  Every equation
has the same regressors, so equation-wise OLS is the Gaussian conditional maximum likelihood
estimator.  The regression is computed on standardised columns (centred when there is a
constant) and mapped back, so a large level or mixed units do not cost accuracy.  With ``T``
usable rows (``T = n - p``) and ``m = K p + (number of deterministic terms)`` regressors per
equation::

    Sigma_u (df adjusted) = U'U / (T - m)          Sigma_u (ML) = U'U / T
    cov(vec B)            = (Z'Z)^-1 (x) Sigma_u    (df adjusted Sigma_u)
    loglik                = -T K / 2 * log(2 pi) - T / 2 * (log det Sigma_ML + K)
    AIC  = log det Sigma_ML + 2 k / T               k = K * m free coefficients
    BIC  = log det Sigma_ML + log(T) k / T
    HQ   = log det Sigma_ML + 2 log(log T) k / T
    FPE  = ((T + m) / (T - m))^K * det Sigma_ML

These are the per-observation criteria that ``statsmodels.tsa.api.VAR`` (0.15.0) prints; the
formulas were checked against its output.  Luetkepohl (2005) is the textbook treatment.
The linear trend regressor is the 1-based date index in the sample that was passed
(``p + 1 .. n``).

Moving-average form ``y_t = mu + sum_i Psi_i u_{t-i}`` with ``Psi_0 = I`` and
``Psi_i = sum_{l=1..min(i,p)} Psi_{i-l} A_l``.  The h-step forecast mean-squared-error matrix
is ``sum_{i<h} Psi_i Sigma_u Psi_i'`` (parameter uncertainty is ignored).  Orthogonalised
responses are ``Theta_i = Psi_i P`` with ``P`` the lower Cholesky factor of the df-adjusted
``Sigma_u``; they depend on the order of the columns.  The forecast-error variance
decomposition at horizon ``h`` is
``omega[i][j] = sum_{s<h} Theta_s[i][j]^2 / sum_{s<h} sum_k Theta_s[i][k]^2``.

A VAR is stable when every eigenvalue of the companion matrix has modulus below one.

* :func:`fit_var` -- a :class:`VARResult` with coefficients, standard errors, covariance
  matrices, log-likelihood and information criteria.
* :func:`select_var_order` -- a :class:`VAROrderSelection`: the criteria for lags
  ``0..max_lags`` on a common sample and the minimising lag of each.
* :func:`simulate_var` -- a seeded Gaussian VAR path.
* :func:`eigenvalues` -- all eigenvalues of a real square matrix (Hessenberg form, shifted QR).
* :meth:`VARResult.forecast` -- a :class:`VARForecast` with means, MSE matrices and intervals.
* :meth:`VARResult.irf`, :meth:`VARResult.fevd` -- impulse responses and variance shares.
* :meth:`VARResult.granger_causality` -- a :class:`GrangerResult` (Wald chi-square and F form).
* :meth:`VARResult.companion`, :meth:`VARResult.eigenvalue_moduli`,
  :attr:`VARResult.spectral_radius`, :attr:`VARResult.is_stable`, :meth:`VARResult.simulate`.

Conventions: observations are equally spaced and complete; index 0 is the oldest row; the
units are those of the input.  P-values of coefficients use the standard normal distribution.
Granger causality here is a statement about linear predictive content in the fitted VAR, not
about cause and effect.

References:
    * Luetkepohl, H. (2005). *New Introduction to Multiple Time Series Analysis*. Springer.
      DOI 10.1007/978-3-540-27752-1.
    * Sims, C. A. (1980). Macroeconomics and reality. Econometrica 48(1), 1.
      DOI 10.2307/1912017.
    * Granger, C. W. J. (1969). Investigating causal relations by econometric models and
      cross-spectral methods. Econometrica 37(3), 424. DOI 10.2307/1912791.
    * Hannan, E. J., Quinn, B. G. (1979). The determination of the order of an autoregression.
      Journal of the Royal Statistical Society B 41(2), 190-195.
      DOI 10.1111/j.2517-6161.1979.tb01072.x.
    * Francis, J. G. F. (1961). The QR transformation: a unitary analogue to the LR
      transformation, part 1. The Computer Journal 4(3), 265-271. DOI 10.1093/comjnl/4.3.265.
      (The method; the routine here was written for this module and checked against
      ``numpy.linalg.eigvals``, numpy 2.5.5.)

Not covered: exogenous regressors, seasonal dummies, structural (non-recursive) identification,
bootstrap or asymptotic confidence bands for impulse responses, Bayesian priors, and
cointegrated systems (use :func:`vietquant.stats.cointegration.johansen_vecm`).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul
from typing import Literal

from vietquant.numerics import cholesky, inv, matmul, normal_ppf, solve, transpose
from vietquant.stats._validate import int_at_least, open_unit
from vietquant.stats.distributions import _betainc, chi2_sf, normal_sf

__all__ = [
    "GrangerResult",
    "VARForecast",
    "VAROrderSelection",
    "VARResult",
    "eigenvalues",
    "fit_var",
    "select_var_order",
    "simulate_var",
]

Trend = Literal["n", "c", "ct"]
Matrix = list[list[float]]
_TRENDS = ("n", "c", "ct")
_EPS = 2.220446049250313e-16


# --------------------------------------------------------------------------------------
# Eigenvalues of a general real matrix
# --------------------------------------------------------------------------------------
def _balance(a: Matrix) -> None:
    """Scale rows and columns by powers of two so their norms are comparable (in place)."""
    n = len(a)
    done = False
    while not done:
        done = True
        for i in range(n):
            c = math.fsum(abs(a[j][i]) for j in range(n) if j != i)
            r = math.fsum(abs(a[i][j]) for j in range(n) if j != i)
            if c == 0.0 or r == 0.0:
                continue
            g = r / 2.0
            f = 1.0
            s = c + r
            while c < g:
                f *= 2.0
                c *= 4.0
            g = r * 2.0
            while c > g:
                f /= 2.0
                c /= 4.0
            if (c + r) / f < 0.95 * s:
                done = False
                for j in range(n):
                    a[i][j] /= f
                for j in range(n):
                    a[j][i] *= f


def _hessenberg(a: Matrix) -> None:
    """Reduce to upper Hessenberg form by stabilised elimination (in place)."""
    n = len(a)
    for m in range(1, n - 1):
        pivot = max(range(m, n), key=lambda j: abs(a[j][m - 1]))
        x = a[pivot][m - 1]
        if pivot != m:
            a[pivot], a[m] = a[m], a[pivot]
            for row in a:
                row[pivot], row[m] = row[m], row[pivot]
        if x != 0.0:
            am = a[m]
            for i in range(m + 1, n):
                y = a[i][m - 1]
                if y != 0.0:
                    y /= x
                    ai = a[i]
                    for j in range(m - 1, n):
                        ai[j] -= y * am[j]
                    for row in a:
                        row[m] += y * row[i]
    for i in range(2, n):
        for j in range(i - 1):
            a[i][j] = 0.0


def _hqr(a: Matrix) -> list[complex]:
    """Eigenvalues of an upper Hessenberg matrix by the Francis double-shift QR iteration."""
    n = len(a)
    out: list[complex] = [0j] * n
    anorm = math.fsum(abs(a[i][j]) for i in range(n) for j in range(max(i - 1, 0), n))
    nn = n - 1
    t = 0.0
    while nn >= 0:
        its = 0
        while True:
            low = 0
            for cand in range(nn, 0, -1):
                s = abs(a[cand - 1][cand - 1]) + abs(a[cand][cand])
                if s == 0.0:
                    s = anorm
                if abs(a[cand][cand - 1]) <= _EPS * s:
                    a[cand][cand - 1] = 0.0
                    low = cand
                    break
            x = a[nn][nn]
            if low == nn:  # one real eigenvalue split off
                out[nn] = complex(x + t, 0.0)
                nn -= 1
                break
            y = a[nn - 1][nn - 1]
            w = a[nn][nn - 1] * a[nn - 1][nn]
            if low == nn - 1:  # a 2x2 block: two real or a complex pair
                p = 0.5 * (y - x)
                q = p * p + w
                z = math.sqrt(abs(q))
                x += t
                if q >= 0.0:
                    z = p + math.copysign(z, p)
                    first = x + z
                    second = x - w / z if z != 0.0 else first
                    out[nn - 1], out[nn] = complex(first, 0.0), complex(second, 0.0)
                else:
                    out[nn - 1], out[nn] = complex(x + p, z), complex(x + p, -z)
                nn -= 2
                break
            if its == 60:
                raise ValueError("matrix: QR iteration did not converge")
            if its in (10, 20, 30, 40, 50):  # exceptional shift
                t += x
                for i in range(nn + 1):
                    a[i][i] -= x
                s = abs(a[nn][nn - 1]) + abs(a[nn - 1][nn - 2])
                x = y = 0.75 * s
                w = -0.4375 * s * s
            its += 1
            p = q = r = 0.0
            m = nn - 2
            while True:
                z = a[m][m]
                r = x - z
                s = y - z
                p = (r * s - w) / a[m + 1][m] + a[m][m + 1]
                q = a[m + 1][m + 1] - z - r - s
                r = a[m + 2][m + 1]
                s = abs(p) + abs(q) + abs(r)
                p /= s
                q /= s
                r /= s
                if m == low:
                    break
                u = abs(a[m][m - 1]) * (abs(q) + abs(r))
                v = abs(p) * (abs(a[m - 1][m - 1]) + abs(z) + abs(a[m + 1][m + 1]))
                if u <= _EPS * v:
                    break
                m -= 1
            for i in range(m, nn - 1):
                a[i + 2][i] = 0.0
                if i != m:
                    a[i + 2][i - 1] = 0.0
            for k in range(m, nn):
                last = k + 1 == nn
                if k != m:
                    p = a[k][k - 1]
                    q = a[k + 1][k - 1]
                    r = 0.0 if last else a[k + 2][k - 1]
                    x = abs(p) + abs(q) + abs(r)
                    if x != 0.0:
                        p /= x
                        q /= x
                        r /= x
                s = math.copysign(math.sqrt(p * p + q * q + r * r), p)
                if s == 0.0:
                    continue
                if k == m:
                    if low != m:
                        a[k][k - 1] = -a[k][k - 1]
                else:
                    a[k][k - 1] = -s * x
                p += s
                x = p / s
                y = q / s
                z = r / s
                q /= p
                r /= p
                for j in range(k, nn + 1):
                    p = a[k][j] + q * a[k + 1][j]
                    if not last:
                        p += r * a[k + 2][j]
                        a[k + 2][j] -= p * z
                    a[k + 1][j] -= p * y
                    a[k][j] -= p * x
                for i in range(low, min(nn, k + 3) + 1):
                    p = x * a[i][k] + y * a[i][k + 1]
                    if not last:
                        p += z * a[i][k + 2]
                        a[i][k + 2] -= p * r
                    a[i][k + 1] -= p * q
                    a[i][k] -= p
    return out


def eigenvalues(matrix: Sequence[Sequence[float]]) -> list[complex]:
    """All eigenvalues of a real square matrix, sorted by decreasing modulus.

    The matrix is balanced, reduced to Hessenberg form and iterated with the Francis
    double-shift QR algorithm.  Complex eigenvalues come in conjugate pairs
    (positive imaginary part first).  Eigenvalues whose moduli agree only up to rounding may
    appear in either order.  Eigenvectors are not computed.  For symmetric matrices
    :func:`vietquant.numerics.eigh` is more accurate.
    """
    n = len(matrix)
    if n == 0 or any(len(row) != n for row in matrix):
        raise ValueError("matrix must be square and non-empty")
    a: Matrix = []
    for row in matrix:
        for v in row:
            if isinstance(v, bool) or not math.isfinite(v):
                raise ValueError("matrix must contain only finite numbers")
        a.append([float(v) for v in row])
    # work on a matrix with entries of order one: the iteration's tolerances and the
    # intermediate products are then independent of the units of the input
    size = max(abs(v) for row in a for v in row)
    if size == 0.0:
        return [0j] * n
    a = [[v / size for v in row] for row in a]
    _balance(a)
    _hessenberg(a)
    values = [z * size for z in _hqr(a)]
    values.sort(key=lambda z: (-abs(z), -z.real, -z.imag))
    return values


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _f_sf(x: float, dfn: float, dfd: float) -> float:
    """Survival function of the F distribution: ``I_{dfd / (dfd + dfn x)}(dfd / 2, dfn / 2)``."""
    if x <= 0.0:
        return 1.0
    return _betainc(dfd / 2.0, dfn / 2.0, dfd / (dfd + dfn * x))


def _check_panel(data: Sequence[Sequence[float]], name: str, minimum: int) -> Matrix:
    rows: Matrix = []
    for row in data:
        try:
            values = list(row)
        except TypeError:
            raise ValueError(f"{name} must be a sequence of rows (one row per date)") from None
        for v in values:
            if v is None or isinstance(v, bool) or not math.isfinite(v):
                raise ValueError(f"{name} must contain only finite numbers")
        rows.append([float(v) for v in values])
    if len(rows) < minimum:
        raise ValueError(f"{name} needs at least {minimum} rows, got {len(rows)}")
    k = len(rows[0])
    if k == 0 or any(len(r) != k for r in rows):
        raise ValueError(f"{name} must be rectangular with at least one column")
    return rows


def _check_trend(trend: str) -> int:
    if trend not in _TRENDS:
        raise ValueError("trend must be 'n', 'c' or 'ct'")
    return _TRENDS.index(trend)


def _check_square(matrix: Sequence[Sequence[float]], name: str, k: int) -> Matrix:
    out = [[float(v) for v in row] for row in matrix]
    if len(out) != k or any(len(row) != k for row in out):
        raise ValueError(f"{name} must be a {k} x {k} matrix")
    if any(not math.isfinite(v) for row in out for v in row):
        raise ValueError(f"{name} must contain only finite numbers")
    return out


def _freeze(m: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(row) for row in m)


def _logdet_spd(a: Matrix, name: str) -> float:
    try:
        low = cholesky(a)
    except ValueError:
        raise ValueError(
            f"{name}: residual covariance is singular (collinear or constant columns)"
        ) from None
    return 2.0 * math.fsum(math.log(low[i][i]) for i in range(len(a)))


def _ma_rep(coefs: Sequence[Sequence[Sequence[float]]], k: int, steps: int) -> list[Matrix]:
    """``Psi_0 .. Psi_steps`` of the moving-average form."""
    psi: list[Matrix] = [[[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]]
    for i in range(1, steps + 1):
        acc = [[0.0] * k for _ in range(k)]
        for lag in range(1, min(i, len(coefs)) + 1):
            term = matmul(psi[i - lag], coefs[lag - 1])
            for r in range(k):
                for c in range(k):
                    acc[r][c] += term[r][c]
        psi.append(acc)
    return psi


def _companion(coefs: Sequence[Sequence[Sequence[float]]], k: int) -> Matrix:
    p = len(coefs)
    size = k * p
    out = [[0.0] * size for _ in range(size)]
    for lag, a in enumerate(coefs):
        for i in range(k):
            for j in range(k):
                out[i][lag * k + j] = a[i][j]
    for i in range(k, size):
        out[i][i - k] = 1.0
    return out


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class VARForecast:
    """Forecasts from :meth:`VARResult.forecast`.

    ``mean[h][i]`` is the forecast of variable ``i`` at horizon ``h + 1``; ``mse[h]`` is the
    ``K x K`` forecast mean-squared-error matrix at that horizon; ``stderr[h][i]`` is the
    square root of its diagonal; ``lower`` / ``upper`` are the Gaussian ``1 - alpha``
    interval ``mean -/+ z * stderr``.  Estimation error of the coefficients is not included.
    """

    mean: tuple[tuple[float, ...], ...]
    mse: tuple[tuple[tuple[float, ...], ...], ...]
    stderr: tuple[tuple[float, ...], ...]
    lower: tuple[tuple[float, ...], ...]
    upper: tuple[tuple[float, ...], ...]
    alpha: float


@dataclass(frozen=True, slots=True)
class GrangerResult:
    """Outcome of :meth:`VARResult.granger_causality`.

    Null hypothesis: every coefficient of the ``causing`` variables (all lags) in the equations
    of the ``caused`` variables is zero.  ``statistic`` is the Wald statistic, chi-square with
    ``df`` restrictions under the null (``pvalue``).  ``f_statistic = statistic / df`` is
    referred to ``F(df, K * (T - m))`` (``f_pvalue``), the form that statsmodels
    ``test_causality(kind="f")`` reports.
    """

    caused: tuple[int, ...]
    causing: tuple[int, ...]
    statistic: float
    df: int
    pvalue: float
    f_statistic: float
    f_df: tuple[int, int]
    f_pvalue: float


@dataclass(frozen=True, slots=True)
class VAROrderSelection:
    """Outcome of :func:`select_var_order`.

    ``aic``, ``bic``, ``hqic`` and ``fpe`` hold one value per lag ``0..max_lags``, all computed
    on the same ``nobs`` rows (the first ``max_lags`` rows are pre-sample for every lag).
    ``selected`` maps each criterion name to its minimising lag.
    """

    max_lags: int
    nobs: int
    aic: tuple[float, ...]
    bic: tuple[float, ...]
    hqic: tuple[float, ...]
    fpe: tuple[float, ...]
    selected: dict[str, int]


@dataclass(frozen=True, slots=True)
class VARResult:
    """A fitted VAR(p) from :func:`fit_var`.

    Fields:
        neqs: number of variables ``K``.
        lags: lag order ``p``.
        nobs: usable rows ``T = n - p``.
        n_total: rows passed in (``n``); the trend regressor of the last row is ``n``.
        trend: ``"n"`` (none), ``"c"`` (constant) or ``"ct"`` (constant and linear trend).
        intercept: ``c`` per equation (zeros when ``trend == "n"``).
        trend_coef: ``d`` per equation (zeros unless ``trend == "ct"``).
        coefs: ``coefs[l][i][j]`` is ``A_{l+1}[i][j]``.
        params: ``params[i]`` is the coefficient row of equation ``i`` in regressor order
            ``const, trend, L1.y1 .. L1.yK, L2.y1 ..``.
        stderr, tvalues, pvalues: same shape as ``params``; p-values are two-sided normal.
        sigma_u: residual covariance divided by ``T - m``.
        sigma_u_mle: residual covariance divided by ``T``.
        loglik: Gaussian log-likelihood conditional on the first ``p`` rows.
        aic, bic, hqic, fpe: information criteria (see the module docstring).
        residuals: ``residuals[t][i]``, ``T`` rows.
        zz_inv: ``(Z'Z)^-1`` of the common regressor matrix.
        last_obs: the final ``p`` rows of the data, oldest first (forecast origin).
    """

    neqs: int
    lags: int
    nobs: int
    n_total: int
    trend: str
    intercept: tuple[float, ...]
    trend_coef: tuple[float, ...]
    coefs: tuple[tuple[tuple[float, ...], ...], ...]
    params: tuple[tuple[float, ...], ...]
    stderr: tuple[tuple[float, ...], ...]
    tvalues: tuple[tuple[float, ...], ...]
    pvalues: tuple[tuple[float, ...], ...]
    sigma_u: tuple[tuple[float, ...], ...]
    sigma_u_mle: tuple[tuple[float, ...], ...]
    loglik: float
    aic: float
    bic: float
    hqic: float
    fpe: float
    residuals: tuple[tuple[float, ...], ...]
    zz_inv: tuple[tuple[float, ...], ...]
    last_obs: tuple[tuple[float, ...], ...]

    # ---------------------------------------------------------------- stability
    def companion(self) -> Matrix:
        """The ``Kp x Kp`` companion matrix ``[[A_1 .. A_p], [I 0]]``."""
        if self.lags == 0:
            raise ValueError("lags must be >= 1 for a companion matrix")
        return _companion(self.coefs, self.neqs)

    def eigenvalue_moduli(self) -> list[float]:
        """Moduli of the companion eigenvalues, largest first (empty for ``lags == 0``)."""
        if self.lags == 0:
            return []
        return [abs(z) for z in eigenvalues(self.companion())]

    @property
    def spectral_radius(self) -> float:
        """Largest companion eigenvalue modulus (0.0 for ``lags == 0``)."""
        moduli = self.eigenvalue_moduli()
        return moduli[0] if moduli else 0.0

    @property
    def is_stable(self) -> bool:
        """True when the spectral radius is below one."""
        return self.spectral_radius < 1.0

    # ---------------------------------------------------------------- dynamics
    def irf(self, steps: int, *, orthogonalised: bool = False) -> list[Matrix]:
        """Impulse responses ``[R_0 .. R_steps]`` with ``R_h[i][j]`` the response of ``i`` to ``j``.

        Reduced form (default): ``R_h = Psi_h``, the response to a unit shock in the residual
        of variable ``j``.  ``orthogonalised=True``: ``R_h = Psi_h P`` with ``P`` the lower
        Cholesky factor of ``sigma_u``, the response to a one-standard-deviation recursive
        shock; the result depends on the column order of the data.
        """
        int_at_least(steps, "steps", 0)
        psi = _ma_rep(self.coefs, self.neqs, steps)
        if not orthogonalised:
            return psi
        low = cholesky([list(row) for row in self.sigma_u])
        return [matmul(m, low) for m in psi]

    def fevd(self, steps: int) -> list[Matrix]:
        """Forecast-error variance decomposition for horizons ``1..steps``.

        ``out[h - 1][i][j]`` is the share of the ``h``-step forecast-error variance of variable
        ``i`` attributed to the orthogonalised shock ``j``.  Each row sums to one.  The
        decomposition uses the Cholesky ordering of the data columns.
        """
        int_at_least(steps, "steps", 1)
        theta = self.irf(steps - 1, orthogonalised=True)
        k = self.neqs
        acc = [[0.0] * k for _ in range(k)]
        out: list[Matrix] = []
        for m in theta:
            for i in range(k):
                for j in range(k):
                    acc[i][j] += m[i][j] * m[i][j]
            shares = []
            for i in range(k):
                total = math.fsum(acc[i])
                shares.append([v / total for v in acc[i]])
            out.append(shares)
        return out

    def forecast_mse(self, steps: int) -> list[Matrix]:
        """MSE matrices ``sum_{i<h} Psi_i sigma_u Psi_i'`` for ``h = 1..steps``."""
        int_at_least(steps, "steps", 1)
        psi = _ma_rep(self.coefs, self.neqs, steps - 1)
        sigma = [list(row) for row in self.sigma_u]
        k = self.neqs
        acc = [[0.0] * k for _ in range(k)]
        out: list[Matrix] = []
        for m in psi:
            term = matmul(matmul(m, sigma), transpose(m))
            acc = [[acc[i][j] + term[i][j] for j in range(k)] for i in range(k)]
            out.append([row[:] for row in acc])
        return out

    def forecast(self, steps: int, *, alpha: float = 0.05) -> VARForecast:
        """Forecast ``steps`` periods past the end of the sample.

        The mean follows the VAR recursion from ``last_obs`` (the trend term continues at
        ``n_total + 1``); intervals are Gaussian with the MSE matrices of
        :meth:`forecast_mse`.
        """
        int_at_least(steps, "steps", 1)
        open_unit(alpha, "alpha")
        k = self.neqs
        history = [list(row) for row in self.last_obs]
        mean: Matrix = []
        for h in range(1, steps + 1):
            t = self.n_total + h
            row = []
            for i in range(k):
                terms = [self.intercept[i], self.trend_coef[i] * t]
                for lag in range(1, self.lags + 1):
                    a = self.coefs[lag - 1][i]
                    past = history[-lag]
                    terms.extend(a[j] * past[j] for j in range(k))
                row.append(math.fsum(terms))
            history.append(row)
            mean.append(row)
        mse = self.forecast_mse(steps)
        z = normal_ppf(1.0 - alpha / 2.0)
        stderr = [[math.sqrt(m[i][i]) for i in range(k)] for m in mse]
        lower = [[mean[h][i] - z * stderr[h][i] for i in range(k)] for h in range(steps)]
        upper = [[mean[h][i] + z * stderr[h][i] for i in range(k)] for h in range(steps)]
        return VARForecast(
            mean=_freeze(mean),
            mse=tuple(_freeze(m) for m in mse),
            stderr=_freeze(stderr),
            lower=_freeze(lower),
            upper=_freeze(upper),
            alpha=alpha,
        )

    # ---------------------------------------------------------------- causality
    def granger_causality(
        self, caused: int | Sequence[int], causing: int | Sequence[int]
    ) -> GrangerResult:
        """Wald test that the ``causing`` columns do not help predict the ``caused`` columns.

        ``caused`` and ``causing`` are column indices (an int or a sequence) and must not
        overlap.  The statistic is ``(C b)' [C ((Z'Z)^-1 (x) sigma_u) C']^-1 (C b)`` with
        ``C b`` the restricted coefficients.
        """
        if self.lags == 0:
            raise ValueError("lags must be >= 1 for a Granger causality test")
        ed = self._indices(caused, "caused")
        ing = self._indices(causing, "causing")
        if set(ed) & set(ing):
            raise ValueError("caused and causing must not overlap")
        k = self.neqs
        n_det = len(self.params[0]) - k * self.lags
        picks = [
            (e, n_det + lag * k + c) for lag in range(self.lags) for c in ing for e in ed
        ]  # (equation, regressor column)
        b = [self.params[e][c] for e, c in picks]
        cov = [[self.zz_inv[c1][c2] * self.sigma_u[e1][e2] for e2, c2 in picks] for e1, c1 in picks]
        statistic = math.fsum(x * y for x, y in zip(b, solve(cov, b), strict=True))
        df = len(picks)
        dfd = k * (self.nobs - len(self.params[0]))
        return GrangerResult(
            caused=ed,
            causing=ing,
            statistic=statistic,
            df=df,
            pvalue=chi2_sf(statistic, df),
            f_statistic=statistic / df,
            f_df=(df, dfd),
            f_pvalue=_f_sf(statistic / df, df, dfd),
        )

    def _indices(self, value: int | Sequence[int], name: str) -> tuple[int, ...]:
        items = (value,) if isinstance(value, int) else tuple(value)
        if not items or len(set(items)) != len(items):
            raise ValueError(f"{name} must be one or more distinct column indices")
        for v in items:
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < self.neqs:
                raise ValueError(f"{name} must hold column indices in 0..{self.neqs - 1}")
        return items

    # ---------------------------------------------------------------- simulation
    def simulate(self, n: int, *, seed: int = 0, burn: int = 0) -> Matrix:
        """Simulate ``n`` rows from the fitted VAR, starting from ``last_obs``.

        Shocks are Gaussian with covariance ``sigma_u``; the trend term continues after the
        sample.  ``burn`` extra rows are generated first and dropped.
        """
        return _simulate(
            self.coefs,
            self.intercept,
            self.trend_coef,
            [list(row) for row in self.sigma_u],
            n,
            seed,
            burn,
            [list(row) for row in self.last_obs],
            self.n_total,
        )


# --------------------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------------------
def _ols_var(
    rows: Matrix, lags: int, n_det: int, first: int
) -> tuple[Matrix, Matrix, Matrix, Matrix, float]:
    """OLS on rows ``first .. n-1``.

    Returns ``(B, residuals, U'U, (Z'Z)^-1, log det(U'U / T))`` in the units of the data.
    ``B[i]`` is the coefficient row of equation ``i``.  The trend regressor is the 1-based
    index inside ``rows[first - lags:]``.

    The regression is run on standardised columns (each variable divided by its scale and,
    when there is a constant, centred; the trend centred and scaled) and mapped back, so the
    estimates do not lose accuracy when a series has a large level or the columns have very
    different units.  The model is unchanged: with a constant the centring only moves the
    intercept.
    """
    n = len(rows)
    k = len(rows[0])
    offset = first - lags
    nobs = n - first
    m = n_det + k * lags
    sample = rows[offset:]
    loc = [math.fsum(r[j] for r in sample) / len(sample) if n_det else 0.0 for j in range(k)]
    scale = [
        math.sqrt(math.fsum((r[j] - loc[j]) ** 2 for r in sample) / len(sample)) for j in range(k)
    ]
    for j in range(k):
        if not scale[j] > 1e-13 * max(abs(r[j]) for r in sample):
            raise ValueError(
                f"data: column {j} has no variation; VAR regressors are collinear"
                if n_det
                else f"data: column {j} is zero; VAR regressors are collinear"
            )
    std = [[(r[j] - loc[j]) / scale[j] for j in range(k)] for r in rows]
    times = [float(t + 1 - offset) for t in range(first, n)]
    t_loc = math.fsum(times) / nobs
    t_scale = math.sqrt(math.fsum((t - t_loc) ** 2 for t in times) / nobs) or 1.0
    design: Matrix = []
    for t in range(first, n):
        z: list[float] = []
        if n_det >= 1:
            z.append(1.0)
        if n_det == 2:
            z.append((times[t - first] - t_loc) / t_scale)
        for lag in range(1, lags + 1):
            z.extend(std[t - lag])
        design.append(z)
    target = std[first:]
    if m == 0:
        resid_std = [row[:] for row in target]
        beta: Matrix = [[] for _ in range(k)]
        zz_inv: Matrix = []
    else:
        zt = transpose(design)
        zz = [[math.fsum(map(mul, zt[i], zt[j])) for j in range(m)] for i in range(m)]
        try:
            zz_inv_std = inv(zz)
        except ValueError:
            raise ValueError("data: VAR regressors are collinear") from None
        # columns have unit scale, so nobs * diagonal is the variance inflation 1 / (1 - R^2)
        if any(not 0.0 < zz_inv_std[i][i] * nobs < 1e11 for i in range(m)):
            raise ValueError("data: VAR regressors are collinear")
        yt = transpose(target)
        zy = [[math.fsum(map(mul, zt[i], yt[e])) for i in range(m)] for e in range(k)]
        beta_std = [[math.fsum(map(mul, zz_inv_std[i], zy[e])) for i in range(m)] for e in range(k)]
        resid_std = [
            [y[e] - math.fsum(map(mul, beta_std[e], z)) for e in range(k)]
            for z, y in zip(design, target, strict=True)
        ]
        # standardised regressors are z~ = L z; then (Z'Z)^-1 = L' (Z~'Z~)^-1 L
        link = [[0.0] * m for _ in range(m)]
        if n_det >= 1:
            link[0][0] = 1.0
        if n_det == 2:
            link[1][0] = -t_loc / t_scale
            link[1][1] = 1.0 / t_scale
        for lag in range(lags):
            for j in range(k):
                col = n_det + lag * k + j
                link[col][col] = 1.0 / scale[j]
                if n_det >= 1:
                    link[col][0] = -loc[j] / scale[j]
        zz_inv = matmul(transpose(link), matmul(zz_inv_std, link))
        # coefficients in the units of the data: b = scale_e * L' b~, plus the level of y_e
        beta = []
        for e in range(k):
            row = [
                scale[e] * math.fsum(link[i][c] * beta_std[e][i] for i in range(m))
                for c in range(m)
            ]
            if n_det >= 1:
                row[0] += loc[e]
            beta.append(row)
    resid = [[scale[e] * r[e] for e in range(k)] for r in resid_std]
    rt = transpose(resid_std)
    uu_std = [[math.fsum(map(mul, rt[i], rt[j])) for j in range(k)] for i in range(k)]
    logdet = _logdet_spd([[v / nobs for v in row] for row in uu_std], "data")
    logdet += 2.0 * math.fsum(math.log(v) for v in scale)
    uu = [[scale[i] * scale[j] * uu_std[i][j] for j in range(k)] for i in range(k)]
    return beta, resid, uu, zz_inv, logdet


def _criteria(logdet: float, k: int, nobs: int, m: int) -> tuple[float, float, float, float, float]:
    """``(loglik, aic, bic, hqic, fpe)`` from ``log det`` of the ML residual covariance."""
    free = k * m
    loglik = -0.5 * nobs * k * math.log(2.0 * math.pi) - 0.5 * nobs * (logdet + k)
    aic = logdet + 2.0 * free / nobs
    bic = logdet + math.log(nobs) * free / nobs
    hqic = logdet + 2.0 * math.log(math.log(nobs)) * free / nobs
    fpe = ((nobs + m) / (nobs - m)) ** k * math.exp(logdet)
    return loglik, aic, bic, hqic, fpe


def fit_var(data: Sequence[Sequence[float]], lags: int, *, trend: Trend = "c") -> VARResult:
    """Fit a VAR(``lags``) by equation-wise OLS.

    ``data[t][i]`` is variable ``i`` at date ``t`` (oldest first).  ``trend`` adds a constant
    (``"c"``), a constant and a linear trend (``"ct"``) or nothing (``"n"``).  Needs more
    usable rows than regressors plus variables; raises ``ValueError`` when the regressors are
    collinear or the residual covariance is singular.
    """
    rows = _check_panel(data, "data", 3)
    int_at_least(lags, "lags", 0)
    n_det = _check_trend(trend)
    n, k = len(rows), len(rows[0])
    m = n_det + k * lags
    nobs = n - lags
    if nobs <= m + k:
        raise ValueError(
            f"data has too few rows ({n}) for lags={lags} with {k} variables and trend={trend!r}"
        )
    beta, resid, uu, zz_inv, logdet = _ols_var(rows, lags, n_det, lags)
    loglik, aic, bic, hqic, fpe = _criteria(logdet, k, nobs, m)
    dof = nobs - m
    sigma_u = [[v / dof for v in row] for row in uu]
    sigma_mle = [[v / nobs for v in row] for row in uu]
    stderr = [[math.sqrt(zz_inv[j][j] * sigma_u[e][e]) for j in range(m)] for e in range(k)]
    tvalues = [[beta[e][j] / stderr[e][j] for j in range(m)] for e in range(k)]
    pvalues = [[2.0 * normal_sf(abs(t)) for t in row] for row in tvalues]
    coefs = tuple(
        tuple(tuple(beta[e][n_det + lag * k + j] for j in range(k)) for e in range(k))
        for lag in range(lags)
    )
    return VARResult(
        neqs=k,
        lags=lags,
        nobs=nobs,
        n_total=n,
        trend=trend,
        intercept=tuple(beta[e][0] if n_det >= 1 else 0.0 for e in range(k)),
        trend_coef=tuple(beta[e][1] if n_det == 2 else 0.0 for e in range(k)),
        coefs=coefs,
        params=_freeze(beta),
        stderr=_freeze(stderr),
        tvalues=_freeze(tvalues),
        pvalues=_freeze(pvalues),
        sigma_u=_freeze(sigma_u),
        sigma_u_mle=_freeze(sigma_mle),
        loglik=loglik,
        aic=aic,
        bic=bic,
        hqic=hqic,
        fpe=fpe,
        residuals=_freeze(resid),
        zz_inv=_freeze(zz_inv),
        last_obs=_freeze(rows[n - lags :]) if lags else (),
    )


def select_var_order(
    data: Sequence[Sequence[float]], max_lags: int, *, trend: Trend = "c"
) -> VAROrderSelection:
    """Information criteria for VAR lags ``0..max_lags`` on a common sample.

    Every candidate is estimated on rows ``max_lags .. n-1`` so the criteria are comparable
    (as statsmodels ``select_order`` does).  With ``trend="n"`` the lag-0 model has no
    parameters and is still included.
    """
    rows = _check_panel(data, "data", 3)
    int_at_least(max_lags, "max_lags", 1)
    n_det = _check_trend(trend)
    n, k = len(rows), len(rows[0])
    nobs = n - max_lags
    if nobs <= n_det + k * max_lags + k:
        raise ValueError(f"data has too few rows ({n}) for max_lags={max_lags}")
    table: dict[str, list[float]] = {"aic": [], "bic": [], "hqic": [], "fpe": []}
    for p in range(max_lags + 1):
        *_, logdet = _ols_var(rows, p, n_det, max_lags)
        _, aic, bic, hqic, fpe = _criteria(logdet, k, nobs, n_det + k * p)
        for key, value in zip(table, (aic, bic, hqic, fpe), strict=True):
            table[key].append(value)
    selected = {
        key: min(range(max_lags + 1), key=values.__getitem__) for key, values in table.items()
    }
    return VAROrderSelection(
        max_lags=max_lags,
        nobs=nobs,
        aic=tuple(table["aic"]),
        bic=tuple(table["bic"]),
        hqic=tuple(table["hqic"]),
        fpe=tuple(table["fpe"]),
        selected=selected,
    )


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------
def _simulate(
    coefs: Sequence[Sequence[Sequence[float]]],
    intercept: Sequence[float],
    trend_coef: Sequence[float],
    sigma_u: Matrix,
    n: int,
    seed: int,
    burn: int,
    history: Matrix,
    t0: int,
) -> Matrix:
    int_at_least(n, "n", 1)
    int_at_least(burn, "burn", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    k = len(intercept)
    try:
        low = cholesky(sigma_u)
    except ValueError:
        raise ValueError("sigma_u must be symmetric positive definite") from None
    rng = random.Random(seed)
    p = len(coefs)
    out: Matrix = []
    for step in range(1, n + burn + 1):
        z = [rng.gauss(0.0, 1.0) for _ in range(k)]
        t = t0 + step
        row = []
        for i in range(k):
            terms = [intercept[i], trend_coef[i] * t]
            terms.extend(low[i][j] * z[j] for j in range(i + 1))
            for lag in range(1, p + 1):
                a = coefs[lag - 1][i]
                past = history[-lag]
                terms.extend(a[j] * past[j] for j in range(k))
            row.append(math.fsum(terms))
        if p:
            history.append(row)
            del history[0]
        if step > burn:
            out.append(row)
    return out


def simulate_var(
    coefs: Sequence[Sequence[Sequence[float]]],
    sigma_u: Sequence[Sequence[float]],
    n: int,
    *,
    intercept: Sequence[float] | None = None,
    seed: int = 0,
    burn: int = 200,
) -> Matrix:
    """Simulate ``n`` rows of a Gaussian VAR with ``coefs = [A_1 .. A_p]``.

    The path starts at the unconditional mean ``(I - A_1 - .. - A_p)^-1 intercept`` and the
    first ``burn`` rows are dropped, so a stable VAR is close to its stationary law.  Raises
    ``ValueError`` for an unstable VAR (spectral radius >= 1), where no such mean exists.
    """
    k = len(sigma_u)
    if k == 0:
        raise ValueError("sigma_u must be a non-empty square matrix")
    sigma = _check_square(sigma_u, "sigma_u", k)
    mats = [_check_square(a, "coefs", k) for a in coefs]
    if intercept is None:
        c = [0.0] * k
    else:
        c = [float(v) for v in intercept]
        if len(c) != k or any(not math.isfinite(v) for v in c):
            raise ValueError(f"intercept must hold {k} finite numbers")
    mean = c[:]
    if mats:
        if abs(eigenvalues(_companion(mats, k))[0]) >= 1.0:
            raise ValueError("coefs describe an unstable VAR (spectral radius >= 1)")
        lhs = [
            [(1.0 if i == j else 0.0) - math.fsum(a[i][j] for a in mats) for j in range(k)]
            for i in range(k)
        ]
        mean = solve(lhs, c)
    history = [mean[:] for _ in mats]
    return _simulate(mats, c, [0.0] * k, sigma, n, seed, burn, history, 0)
