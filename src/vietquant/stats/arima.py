"""ARMA and ARIMA models for one series: exact Gaussian likelihood, forecasts, simulation.

Model.  With ``w_t = (1 - L)^d y_t`` the ``d``-th difference of the data and ``mu`` its mean::

    (w_t - mu) = phi_1 (w_{t-1} - mu) + ... + phi_p (w_{t-p} - mu)
                 + e_t + theta_1 e_{t-1} + ... + theta_q e_{t-q},      e_t ~ N(0, sigma2)

``mu`` is the field ``constant``: the mean of the series when ``d = 0`` and the drift per
period when ``d = 1``.  The moving-average polynomial is ``1 + theta_1 z + ...`` (plus signs,
as in R and statsmodels).

Exact likelihood (``method="mle"``).  The ARMA part is written in Harvey's state-space form
with state dimension ``r = max(p, q + 1)``, transition ``T`` (``phi`` in the first column,
ones on the superdiagonal), loading ``R = (1, theta_1, .., theta_{r-1})`` and observation
``w_t - mu = alpha_t[0]``.  The initial state covariance solves ``P = T P T' + R R'``, so the
likelihood is the exact one of a stationary process.  The Kalman recursion gives innovations
``v_t`` and scaled variances ``F_t``::

    loglik = -n/2 log(2 pi sigma2) - 1/2 sum log F_t - 1/(2 sigma2) sum v_t^2 / F_t

``sigma2`` is concentrated out while optimising.  Stationarity and invertibility are enforced
by optimising over partial autocorrelations ``r_k = tanh(u_k)`` and mapping them to
coefficients with the Durbin-Levinson recursion (Jones 1980; Monahan 1984).  For ``d > 0`` the
likelihood is that of the differenced series (the exact diffuse likelihood of the levels).

Conditional sum of squares (``method="css"``).  Residuals are computed by the ARMA recursion
from observation ``p`` on, with earlier residuals set to zero, and the sum of squares is
minimised.  It is the starting point of the exact estimator and is available on its own.

The likelihood can have several local maxima (near-cancelling roots, the invertibility
boundary).  The exact estimator scans a grid of first partial autocorrelations and climbs from
the conditional estimate, the origin and three grid points, keeping the highest likelihood.
The series is standardised before estimation, so the results are equivariant to its units.

Standard errors come from a central-difference Hessian of the log-likelihood in the natural
parameters ``(constant, phi, theta, sigma2)``.

* :func:`fit_arima` -- an :class:`ARIMAResult` (estimates, standard errors, log-likelihood,
  AIC / AICc / BIC, residuals, fitted values).
* :meth:`ARIMAResult.forecast` -- an :class:`ARIMAForecast` on the scale of the data.
* :meth:`ARIMAResult.simulate` -- a seeded path that continues the sample.
* :func:`select_arima_order` -- an :class:`ARIMAOrderSelection` over a ``(p, q)`` grid.
* :func:`arma_loglik` -- the exact log-likelihood at given parameters.
* :func:`arma_psi_weights` -- MA(infinity) weights ``psi_0 .. psi_n``.
* :func:`arma_acovf`, :func:`arma_acf` -- theoretical autocovariances and autocorrelations.
* :func:`arma_root_moduli` -- moduli of the AR and MA polynomial roots.
* :func:`simulate_arima` -- a seeded Gaussian ARIMA path from given parameters.

Conventions: observations are equally spaced, complete and ordered oldest first.
``AIC = -2 loglik + 2 k``, ``AICc = AIC + 2 k (k + 1) / (n - k - 1)`` and
``BIC = -2 loglik + k log n``, with ``k`` the number of estimated parameters including
``sigma2`` and ``n`` the number of observations after differencing.  Roots with modulus above
one mean a stationary AR part and an invertible MA part.

References:
    * Harvey, A. C. (1990). *Forecasting, Structural Time Series Models and the Kalman
      Filter*. Cambridge University Press. DOI 10.1017/CBO9781107049994.
    * Gardner, G., Harvey, A. C., Phillips, G. D. A. (1980). Algorithm AS 154: an algorithm
      for exact maximum likelihood estimation of autoregressive-moving average models by means
      of Kalman filtering. Applied Statistics 29(3), 311. DOI 10.2307/2346910.
    * Jones, R. H. (1980). Maximum likelihood fitting of ARMA models to time series with
      missing observations. Technometrics 22(3), 389-395.
      DOI 10.1080/00401706.1980.10486171.
    * Monahan, J. F. (1984). A note on enforcing stationarity in autoregressive-moving average
      models. Biometrika 71(2), 403-404. DOI 10.1093/biomet/71.2.403.
    * Brockwell, P. J., Davis, R. A. (1991). *Time Series: Theory and Methods*.
      Springer. DOI 10.1007/978-1-4419-0320-4.  (Autocovariance function of an ARMA
      process.)
    * Hurvich, C. M., Tsai, C.-L. (1989). Regression and time series model selection in small
      samples. Biometrika 76(2), 297-307. DOI 10.1093/biomet/76.2.297.

Not covered: seasonal (SARIMA) terms, exogenous regressors, missing observations, fractional
differencing, non-Gaussian likelihoods, and parameter uncertainty in forecast intervals.
The references name the methods; the numerical checks are against statsmodels 0.15.0 and R
4.6.2 output (see ``tests/test_stats_arima.py``), not against tables in these sources.
Conditional variance models are in :mod:`vietquant.stats.volatility`.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics import inv, normal_ppf, solve
from vietquant.numerics.optimize import bfgs_minimize
from vietquant.stats._validate import finite_series, int_at_least, open_unit
from vietquant.stats.varmodel import eigenvalues

__all__ = [
    "ARIMAForecast",
    "ARIMAOrderSelection",
    "ARIMAResult",
    "arma_acf",
    "arma_acovf",
    "arma_loglik",
    "arma_psi_weights",
    "arma_root_moduli",
    "fit_arima",
    "select_arima_order",
    "simulate_arima",
]

Method = Literal["mle", "css"]
Criterion = Literal["aic", "aicc", "bic"]
_LOG_2PI = math.log(2.0 * math.pi)
_PACF_CAP = 1.0 - 1e-9
# Extra optimiser starts: a grid of first partial autocorrelations (as atanh values), denser
# towards the MA invertibility boundary where a second maximum is common; the best
# grid point of each region (below -0.9, interior, above 0.9) is climbed from.
_AR_GRID = tuple(math.atanh(r) for r in (-0.95, -0.8, -0.4, 0.0, 0.4, 0.8, 0.95))
_MA_GRID = tuple(math.atanh(r) for r in (-0.99, -0.95, -0.8, -0.4, 0.0, 0.4, 0.8, 0.95, 0.99))
_GRID_EDGE = math.atanh(0.9)


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def _check_coefs(values: Sequence[float], name: str) -> list[float]:
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise ValueError(f"{name} must contain only finite numbers")
        out.append(float(v))
    return out


def _check_positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _check_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _check_order(order: Sequence[int]) -> tuple[int, int, int]:
    if len(order) != 3:
        raise ValueError("order must be (p, d, q)")
    p, d, q = order
    int_at_least(p, "order p", 0)
    int_at_least(d, "order d", 0)
    int_at_least(q, "order q", 0)
    return p, d, q


def _check_stationary(ar: list[float], name: str) -> None:
    if ar and _coefs_to_pacf(ar) is None:
        raise ValueError(f"{name} must describe a stationary AR polynomial (roots outside 1)")


# --------------------------------------------------------------------------------------
# Polynomial helpers
# --------------------------------------------------------------------------------------
def _pacf_to_coefs(pacf: Sequence[float]) -> list[float]:
    """Durbin-Levinson map from partial autocorrelations in (-1, 1) to AR coefficients."""
    phi: list[float] = []
    for k, a in enumerate(pacf):
        phi = [phi[j] - a * phi[k - 1 - j] for j in range(k)] + [a]
    return phi


def _coefs_to_pacf(coefs: Sequence[float]) -> list[float] | None:
    """Inverse of :func:`_pacf_to_coefs`; ``None`` when the polynomial is not stationary."""
    phi = list(coefs)
    out = [0.0] * len(phi)
    for k in range(len(phi), 0, -1):
        a = phi[k - 1]
        if not abs(a) < 1.0:
            return None
        out[k - 1] = a
        denom = 1.0 - a * a
        phi = [(phi[j] + a * phi[k - 2 - j]) / denom for j in range(k - 1)]
    return out


def _difference(y: list[float], d: int) -> list[float]:
    for _ in range(d):
        y = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    return y


def _psi(ar: Sequence[float], ma: Sequence[float], n: int) -> list[float]:
    p, q = len(ar), len(ma)
    psi = [1.0]
    for j in range(1, n + 1):
        value = ma[j - 1] if j <= q else 0.0
        value += math.fsum(ar[i - 1] * psi[j - i] for i in range(1, min(j, p) + 1))
        psi.append(value)
    return psi


def arma_psi_weights(ar: Sequence[float], ma: Sequence[float], n: int) -> list[float]:
    """MA(infinity) weights ``psi_0 .. psi_n`` of ``y_t = sum_j psi_j e_{t-j}``.

    ``psi_0 = 1`` and ``psi_j = theta_j + sum_{i=1..min(j,p)} phi_i psi_{j-i}``.  The recursion
    is also valid for a non-stationary ``ar`` (the weights then do not decay), so no
    stationarity check is made.
    """
    phi = _check_coefs(ar, "ar")
    theta = _check_coefs(ma, "ma")
    int_at_least(n, "n", 0)
    return _psi(phi, theta, n)


def _acovf(ar: list[float], ma: list[float], nlags: int) -> list[float]:
    """Autocovariances ``gamma_0 .. gamma_nlags`` for ``sigma2 = 1`` (stationary ``ar``)."""
    p, q = len(ar), len(ma)
    psi = _psi(ar, ma, q)
    theta = [1.0, *ma]
    # gamma_k - sum_i phi_i gamma_|k-i| = sum_{j=k..q} theta_j psi_{j-k},  k = 0..p
    rhs = [
        math.fsum(theta[j] * psi[j - k] for j in range(k, q + 1)) if k <= q else 0.0
        for k in range(p + 1)
    ]
    lhs = [[0.0] * (p + 1) for _ in range(p + 1)]
    for k in range(p + 1):
        lhs[k][k] += 1.0
        for i in range(1, p + 1):
            lhs[k][abs(k - i)] -= ar[i - 1]
    gamma = solve(lhs, rhs) if p else [rhs[0]]
    for k in range(p + 1, nlags + 1):
        value = math.fsum(ar[i - 1] * gamma[k - i] for i in range(1, p + 1))
        if k <= q:
            value += math.fsum(theta[j] * psi[j - k] for j in range(k, q + 1))
        gamma.append(value)
    return gamma[: nlags + 1]


def arma_acovf(
    ar: Sequence[float], ma: Sequence[float], nlags: int, *, sigma2: float = 1.0
) -> list[float]:
    """Theoretical autocovariances ``gamma_0 .. gamma_nlags`` of a stationary ARMA process.

    Solves ``gamma_k - sum_i phi_i gamma_|k-i| = sigma2 sum_{j>=k} theta_j psi_{j-k}`` for
    ``k = 0..p`` (the linear system of Brockwell and Davis 1991) and continues by recursion.
    """
    phi = _check_coefs(ar, "ar")
    theta = _check_coefs(ma, "ma")
    int_at_least(nlags, "nlags", 0)
    _check_positive(sigma2, "sigma2")
    _check_stationary(phi, "ar")
    return [sigma2 * g for g in _acovf(phi, theta, nlags)]


def arma_acf(ar: Sequence[float], ma: Sequence[float], nlags: int) -> list[float]:
    """Theoretical autocorrelations ``rho_0 .. rho_nlags`` (``rho_0 = 1``) of a stationary ARMA."""
    gamma = arma_acovf(ar, ma, nlags)
    return [g / gamma[0] for g in gamma]


def _root_moduli(coefs: list[float]) -> list[float]:
    """Moduli of the roots of ``1 - c_1 z - .. - c_k z^k`` (smallest first)."""
    while coefs and coefs[-1] == 0.0:
        coefs = coefs[:-1]
    k = len(coefs)
    if k == 0:
        return []
    # the roots are the reciprocals of the eigenvalues of the companion matrix
    companion = [[0.0] * k for _ in range(k)]
    companion[0] = coefs[:]
    for i in range(1, k):
        companion[i][i - 1] = 1.0
    return sorted(1.0 / abs(z) for z in eigenvalues(companion))


def arma_root_moduli(ar: Sequence[float], ma: Sequence[float]) -> tuple[list[float], list[float]]:
    """Moduli of the roots of the AR and MA polynomials, each sorted ascending.

    The AR polynomial is ``1 - phi_1 z - .. - phi_p z^p`` and the MA polynomial
    ``1 + theta_1 z + .. + theta_q z^q``.  All AR moduli above one: stationary.  All MA moduli
    above one: invertible.  Trailing zero coefficients lower the degree, so a list may be
    shorter than its order.
    """
    phi = _check_coefs(ar, "ar")
    theta = _check_coefs(ma, "ma")
    return _root_moduli(phi), _root_moduli([-t for t in theta])


# --------------------------------------------------------------------------------------
# Exact likelihood: Kalman recursion on Harvey's representation
# --------------------------------------------------------------------------------------
def _initial_cov(phi: list[float], load: list[float]) -> list[list[float]]:
    """Solve ``P = T P T' + R R'`` for the stationary state covariance (unit ``sigma2``)."""
    r = len(load)
    if r == 1:
        return [[load[0] * load[0] / (1.0 - phi[0] * phi[0])]]
    index = {}
    for i in range(r):
        for j in range(i, r):
            index[i, j] = len(index)
    m = len(index)
    lhs = [[0.0] * m for _ in range(m)]
    rhs = [0.0] * m

    def col(i: int, j: int) -> int:
        return index[(i, j) if i <= j else (j, i)]

    for (i, j), row in index.items():
        lhs[row][row] += 1.0
        rhs[row] = load[i] * load[j]
        lhs[row][col(0, 0)] -= phi[i] * phi[j]
        if j + 1 < r:
            lhs[row][col(0, j + 1)] -= phi[i]
        if i + 1 < r:
            lhs[row][col(i + 1, 0)] -= phi[j]
        if i + 1 < r and j + 1 < r:
            lhs[row][col(i + 1, j + 1)] -= 1.0
    x = solve(lhs, rhs)
    return [[x[col(i, j)] for j in range(r)] for i in range(r)]


@dataclass(slots=True)
class _Filter:
    """Output of the Kalman pass (unit ``sigma2``)."""

    sum_log_f: float
    ssq: float  # sum v_t^2 / F_t
    innovations: list[float]
    variances: list[float]
    state: list[float]  # predicted state for the first out-of-sample period
    cov: list[list[float]]  # its covariance


def _kalman(z: list[float], ar: list[float], ma: list[float]) -> _Filter:
    """Exact filter for a zero-mean ARMA series ``z``; raises ``ValueError`` if not stationary."""
    p, q = len(ar), len(ma)
    r = max(p, q + 1)
    phi = ar + [0.0] * (r - p)
    load = [1.0, *ma] + [0.0] * (r - q - 1)
    n = len(z)
    innovations = [0.0] * n
    variances = [1.0] * n
    try:
        cov = _initial_cov(phi, load)
    except (ValueError, ZeroDivisionError):
        raise ValueError("ar must describe a stationary AR polynomial") from None
    if not all(math.isfinite(cov[i][i]) and cov[i][i] >= 0.0 for i in range(r)) or cov[0][0] <= 0:
        raise ValueError("ar must describe a stationary AR polynomial")
    state = [0.0] * r
    rr = [[load[i] * load[j] for j in range(r)] for i in range(r)]
    log_terms: list[float] = []
    sq_terms: list[float] = []
    t = 0
    steady = False
    while t < n and not steady:
        f = cov[0][0]
        if not f > 0.0:
            raise ValueError("ar must describe a stationary AR polynomial")
        v = z[t] - state[0]
        innovations[t] = v
        variances[t] = f
        log_terms.append(math.log(f))
        sq_terms.append(v * v / f)
        gain = [cov[i][0] / f for i in range(r)]
        vf = v
        state = [
            phi[i] * z[t] + (state[i + 1] + gain[i + 1] * vf if i + 1 < r else 0.0)
            for i in range(r)
        ]
        new = [row[:] for row in rr]
        change = 0.0
        for i in range(r - 1):
            ci = cov[i + 1]
            gi = gain[i + 1] * f
            ni = new[i]
            for j in range(r - 1):
                ni[j] += ci[j + 1] - gi * gain[j + 1]
        for i in range(r):
            for j in range(r):
                change = max(change, abs(new[i][j] - cov[i][j]))
        cov = new
        steady = change <= 1e-15
        t += 1
    if t < n:
        # steady state: F is constant and the gain is fixed, so only the mean recursion runs
        f = cov[0][0]
        gain = [cov[i][0] / f for i in range(r)]
        log_f = math.log(f)
        for s in range(t, n):
            zs = z[s]
            v = zs - state[0]
            innovations[s] = v
            variances[s] = f
            sq_terms.append(v * v / f)
            state = [
                phi[i] * zs + (state[i + 1] + gain[i + 1] * v if i + 1 < r else 0.0)
                for i in range(r)
            ]
        log_terms.append((n - t) * log_f)
    return _Filter(math.fsum(log_terms), math.fsum(sq_terms), innovations, variances, state, cov)


def _loglik(z: list[float], ar: list[float], ma: list[float], sigma2: float) -> float:
    flt = _kalman(z, ar, ma)
    n = len(z)
    return -0.5 * (n * (_LOG_2PI + math.log(sigma2)) + flt.sum_log_f + flt.ssq / sigma2)


def arma_loglik(
    y: Sequence[float],
    ar: Sequence[float],
    ma: Sequence[float],
    sigma2: float,
    *,
    constant: float = 0.0,
) -> float:
    """Exact Gaussian log-likelihood of a stationary ARMA with mean ``constant`` at ``y``.

    ``ar`` must be stationary; ``ma`` may be any finite coefficients (a non-invertible MA has
    a valid likelihood).  For an integrated model pass the differenced series.
    """
    values = finite_series(y, "y", minimum=1)
    phi = _check_coefs(ar, "ar")
    theta = _check_coefs(ma, "ma")
    _check_positive(sigma2, "sigma2")
    mu = _check_finite(constant, "constant")
    _check_stationary(phi, "ar")
    return _loglik([v - mu for v in values], phi, theta, sigma2)


# --------------------------------------------------------------------------------------
# Conditional sum of squares
# --------------------------------------------------------------------------------------
def _css_residuals(z: list[float], ar: list[float], ma: list[float]) -> list[float]:
    """Residuals for ``t >= p`` with pre-sample residuals zero; ``len(z) - p`` values."""
    p, q = len(ar), len(ma)
    n = len(z)
    e = [0.0] * n
    for t in range(p, n):
        value = z[t]
        for i in range(p):
            value -= ar[i] * z[t - 1 - i]
        for j in range(min(q, t - p)):
            value -= ma[j] * e[t - 1 - j]
        e[t] = value
    return e[p:]


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ARIMAForecast:
    """Forecasts from :meth:`ARIMAResult.forecast`, on the scale of the data.

    ``mean[h - 1]`` is the forecast ``h`` periods ahead, ``stderr`` its prediction standard
    error and ``lower`` / ``upper`` the Gaussian ``1 - alpha`` interval.  The standard errors
    treat the estimated parameters as known.
    """

    mean: tuple[float, ...]
    stderr: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    alpha: float


@dataclass(frozen=True, slots=True)
class ARIMAOrderSelection:
    """Outcome of :func:`select_arima_order`.

    ``table`` holds ``(p, q, value)`` for every fitted order (``value`` is the criterion);
    ``order`` is the ``(p, d, q)`` with the smallest value and ``result`` its full fit.
    """

    order: tuple[int, int, int]
    criterion: str
    value: float
    table: tuple[tuple[int, int, float], ...]
    result: ARIMAResult


@dataclass(frozen=True, slots=True)
class ARIMAResult:
    """A fitted ARIMA(p, d, q) from :func:`fit_arima`.

    Fields:
        order: ``(p, d, q)``.
        method: ``"mle"`` or ``"css"``.
        include_constant: whether ``constant`` was estimated.
        constant: mean of the ``d``-th difference (0.0 when not estimated).
        ar, ma: ``phi_1..phi_p`` and ``theta_1..theta_q``.
        sigma2: innovation variance (``mle``: sum of squares over ``n``; ``css``: over the
            ``n - p`` residuals used).
        param_names: names of ``params`` in order: ``const``, ``ar.L1..``, ``ma.L1..``,
            ``sigma2``.
        params: the estimates in that order.
        stderr: standard errors from the inverse numerical Hessian; ``nan`` for every entry
            when ``hessian_ok`` is false.
        cov: covariance matrix of ``params`` (empty when ``hessian_ok`` is false).
        hessian_ok: false when the observed information is not positive definite, which
            happens for estimates on the stationarity or invertibility boundary, or when the
            Hessian was not requested.
        loglik: exact log-likelihood of the differenced series (``mle``) or the conditional
            Gaussian log-likelihood of the ``n - p`` residuals (``css``).
        aic, aicc, bic: information criteria; not comparable between the two methods.
        nobs: observations after differencing, ``len(y) - d``.
        residuals: one-step-ahead innovations.  ``mle``: one per differenced observation
            (``nobs`` values, aligned with ``y[d:]``).  ``css``: ``nobs - p`` values aligned
            with ``y[d + p:]``.
        fitted: one-step-ahead predictions of the data, aligned like ``residuals``
            (``y - residuals`` on the original scale).
        converged: whether the optimiser met its gradient tolerance.
        endog: the data that were fitted.
    """

    order: tuple[int, int, int]
    method: str
    include_constant: bool
    constant: float
    ar: tuple[float, ...]
    ma: tuple[float, ...]
    sigma2: float
    param_names: tuple[str, ...]
    params: tuple[float, ...]
    stderr: tuple[float, ...]
    cov: tuple[tuple[float, ...], ...]
    hessian_ok: bool
    loglik: float
    aic: float
    aicc: float
    bic: float
    nobs: int
    residuals: tuple[float, ...]
    fitted: tuple[float, ...]
    converged: bool
    endog: tuple[float, ...]

    @property
    def ar_root_moduli(self) -> list[float]:
        """Moduli of the AR polynomial roots (ascending); all above one by construction."""
        return _root_moduli(list(self.ar))

    @property
    def ma_root_moduli(self) -> list[float]:
        """Moduli of the MA polynomial roots (ascending); all above one by construction."""
        return _root_moduli([-t for t in self.ma])

    def _origin(self) -> tuple[list[float], list[float], list[list[float]]]:
        """Differenced tail values, predicted state and excess state covariance at the end."""
        d = self.order[1]
        w = _difference(list(self.endog), d)
        ar, ma = list(self.ar), list(self.ma)
        flt = _kalman([v - self.constant for v in w], ar, ma)
        r = len(flt.state)
        load = [1.0, *ma] + [0.0] * (r - len(ma) - 1)
        excess = [[flt.cov[i][j] - load[i] * load[j] for j in range(r)] for i in range(r)]
        return w, flt.state, excess

    def forecast(self, steps: int, *, alpha: float = 0.05) -> ARIMAForecast:
        """Forecast ``steps`` periods ahead on the scale of the data.

        The differenced series is forecast from the exact Kalman state at the end of the
        sample and then integrated ``d`` times.  The error variance at horizon ``h`` is
        ``sigma2 * sum_{j<h} psi*_j^2`` with ``psi*`` the weights of the integrated model, plus
        the (usually negligible) uncertainty about the final state.  Both ``mle`` and ``css``
        fits are forecast through the exact filter at their own parameters.
        """
        int_at_least(steps, "steps", 1)
        open_unit(alpha, "alpha")
        p, d, _ = self.order
        ar = list(self.ar)
        _, state, excess = self._origin()
        r = len(state)
        phi = ar + [0.0] * (r - p)
        # mean of the differenced series, and the loading of the final-state error on it
        w_mean: list[float] = []
        loads: list[list[float]] = []
        g = [1.0] + [0.0] * (r - 1)
        a = state[:]
        for _ in range(steps):
            w_mean.append(self.constant + a[0])
            loads.append(g)
            a = [phi[i] * a[0] + (a[i + 1] if i + 1 < r else 0.0) for i in range(r)]
            g = [math.fsum(g[i] * phi[i] for i in range(r)), *g[: r - 1]]
        psi = _psi(ar, list(self.ma), steps - 1)
        # integrate d times: forecasts, psi-weights and state loadings
        mean = w_mean
        levels = list(self.endog)
        tails = [_difference(levels, k)[-1] for k in range(d)]  # last value of each difference
        for k in range(d - 1, -1, -1):
            total = tails[k]
            integrated = []
            for value in mean:
                total += value
                integrated.append(total)
            mean = integrated
            acc = 0.0
            cumulative = []
            for value in psi:
                acc += value
                cumulative.append(acc)
            psi = cumulative
            running = [0.0] * r
            summed = []
            for g in loads:
                running = [x + y for x, y in zip(running, g, strict=True)]
                summed.append(running)
            loads = summed
        z = normal_ppf(1.0 - alpha / 2.0)
        stderr = []
        acc = 0.0
        for h in range(steps):
            acc += psi[h] * psi[h]
            g = loads[h]
            extra = math.fsum(g[i] * excess[i][j] * g[j] for i in range(r) for j in range(r))
            stderr.append(math.sqrt(self.sigma2 * max(acc + extra, 0.0)))
        return ARIMAForecast(
            mean=tuple(mean),
            stderr=tuple(stderr),
            lower=tuple(m - z * s for m, s in zip(mean, stderr, strict=True)),
            upper=tuple(m + z * s for m, s in zip(mean, stderr, strict=True)),
            alpha=alpha,
        )

    def simulate(self, n: int, *, seed: int = 0) -> list[float]:
        """Simulate ``n`` future values that continue the sample (a draw, not a forecast).

        Future shocks are Gaussian with variance ``sigma2``; the starting point is the end of
        the data with the fitted residuals as shock history, so the average over many seeds
        approaches :meth:`forecast`.
        """
        int_at_least(n, "n", 1)
        _check_seed(seed)
        p, d, q = self.order
        w = [v - self.constant for v in _difference(list(self.endog), d)]
        shocks = _kalman(w, list(self.ar), list(self.ma)).innovations
        rng = random.Random(seed)
        sd = math.sqrt(self.sigma2)
        path: list[float] = []
        for _ in range(n):
            e = rng.gauss(0.0, sd)
            value = e
            value += math.fsum(self.ar[i] * w[-1 - i] for i in range(min(p, len(w))))
            value += math.fsum(self.ma[j] * shocks[-1 - j] for j in range(min(q, len(shocks))))
            w.append(value)
            shocks.append(e)
            path.append(value + self.constant)
        levels = list(self.endog)
        tails = [_difference(levels, k)[-1] for k in range(d)]
        for k in range(d - 1, -1, -1):
            total = tails[k]
            integrated = []
            for value in path:
                total += value
                integrated.append(total)
            path = integrated
        return path


# --------------------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------------------
def _check_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")


def _numeric_fg(
    f: Callable[[list[float]], float], h: float = 1e-6
) -> Callable[[list[float]], tuple[float, list[float]]]:
    """Wrap ``f`` as ``x -> (f(x), central-difference gradient)`` for the BFGS routine."""

    def fg(x: list[float]) -> tuple[float, list[float]]:
        value = f(x)
        if not math.isfinite(value):
            return math.inf, [0.0] * len(x)
        grad = []
        for i in range(len(x)):
            up = x[:]
            dn = x[:]
            up[i] += h
            dn[i] -= h
            fu, fd = f(up), f(dn)
            if not (math.isfinite(fu) and math.isfinite(fd)):
                return math.inf, [0.0] * len(x)
            grad.append((fu - fd) / (2.0 * h))
        return value, grad

    return fg


def _unpack(
    x: Sequence[float], p: int, q: int, with_mean: bool
) -> tuple[float, list[float], list[float]]:
    """Unconstrained vector -> ``(mean, phi, theta)`` through the tanh / Durbin-Levinson map."""
    k = 1 if with_mean else 0
    mean = x[0] if with_mean else 0.0
    cap = _PACF_CAP
    ar = _pacf_to_coefs([max(-cap, min(cap, math.tanh(u))) for u in x[k : k + p]])
    ma = [-c for c in _pacf_to_coefs([max(-cap, min(cap, math.tanh(u))) for u in x[k + p :]])]
    return mean, ar, ma


def _pack(mean: float, ar: Sequence[float], ma: Sequence[float], with_mean: bool) -> list[float]:
    x = [mean] if with_mean else []
    for coefs in (list(ar), [-t for t in ma]):
        pacf = _coefs_to_pacf(coefs) or [0.0] * len(coefs)
        x.extend(math.atanh(max(-0.97, min(0.97, r))) for r in pacf)
    return x


def _hessian(
    f: Callable[[list[float]], float], x: list[float], steps: list[float]
) -> list[list[float]]:
    """Central-difference Hessian of ``f`` at ``x`` (may contain non-finite entries)."""
    k = len(x)
    f0 = f(x)
    out = [[0.0] * k for _ in range(k)]

    def at(shifts: dict[int, float]) -> float:
        point = x[:]
        for i, s in shifts.items():
            point[i] += s
        try:
            return f(point)
        except ValueError:
            return math.nan

    for i in range(k):
        hi = steps[i]
        out[i][i] = (at({i: hi}) - 2.0 * f0 + at({i: -hi})) / (hi * hi)
        for j in range(i):
            hj = steps[j]
            value = (
                at({i: hi, j: hj})
                - at({i: hi, j: -hj})
                - at({i: -hi, j: hj})
                + at({i: -hi, j: -hj})
            ) / (4.0 * hi * hj)
            out[i][j] = out[j][i] = value
    return out


def _covariance(
    f: Callable[[list[float]], float], x: list[float], steps: list[float]
) -> list[list[float]] | None:
    """Inverse of minus the Hessian of the log-likelihood ``f``; ``None`` if not usable."""
    hess = _hessian(f, x, steps)
    k = len(x)
    if any(not math.isfinite(v) for row in hess for v in row):
        return None
    try:
        cov = inv([[-v for v in row] for row in hess])
    except (ValueError, ZeroDivisionError):
        return None
    if any(not (math.isfinite(cov[i][i]) and cov[i][i] > 0.0) for i in range(k)):
        return None
    return cov


def _fit(
    values: list[float],
    order: tuple[int, int, int],
    include_constant: bool,
    method: str,
    want_hessian: bool,
) -> ARIMAResult:
    p, d, q = order
    w = _difference(values, d)
    n = len(w)
    k_mean = 1 if include_constant else 0
    k_params = k_mean + p + q + 1
    if n < max(k_params + p + 3, 2 * (p + q) + 3):
        raise ValueError(f"y needs more observations for order {order}, got {len(values)}")
    center = math.fsum(w) / n
    scale = math.sqrt(math.fsum((v - center) ** 2 for v in w) / n)
    # differencing leaves rounding noise of the order eps * max|y|: that is not variation
    if not scale > 1e-13 * max(abs(v) for v in values):
        raise ValueError("y is constant after differencing; an ARMA model is not identified")
    shift = center if include_constant else 0.0
    # standardised working series: estimation and the Hessian are done on this scale, so
    # the results are equivariant to the units of y
    u = [(v - shift) / scale for v in w]

    # ---- conditional sum of squares (also the starting point of the exact estimator)
    m = n - p

    def css_objective(x: list[float]) -> float:
        mean, ar, ma = _unpack(x, p, q, include_constant)
        e = _css_residuals([v - mean for v in u], ar, ma)
        ss = math.fsum(v * v for v in e)
        return 0.5 * math.log(ss / m) if ss > 0.0 else -math.inf

    x0 = [0.0] * (k_mean + p + q)
    converged = True
    if x0:
        css = bfgs_minimize(_numeric_fg(css_objective), x0, gtol=1e-7, max_iter=200)
        x_css, converged = css.x, css.converged
    else:
        x_css = x0
    mean_u, ar, ma = _unpack(x_css, p, q, include_constant)

    if method == "mle":

        def objective(x: list[float]) -> float:
            mean, phi, theta = _unpack(x, p, q, include_constant)
            try:
                flt = _kalman([v - mean for v in u], phi, theta)
            except ValueError:
                return math.inf
            if not flt.ssq > 0.0:
                return math.inf
            return 0.5 * (math.log(flt.ssq / n) + flt.sum_log_f / n)

        if x0:
            # The likelihood can have several local maxima (near-cancelling roots, the MA
            # boundary).  Scan a grid of first partial autocorrelations, then climb from the
            # CSS estimate, the origin and three grid points, and keep the highest.
            # best grid point in each of three regions of the leading coefficient (near the
            # lower boundary, interior, near the upper boundary)
            regional: dict[int, tuple[float, list[float]]] = {}
            for a_start in _AR_GRID if p else (0.0,):
                for b_start in _MA_GRID if q else (0.0,):
                    point = x0[:]
                    if p:
                        point[k_mean] = a_start
                    if q:
                        point[k_mean + p] = b_start
                    value = objective(point)
                    lead = b_start if q else a_start
                    region = (lead > _GRID_EDGE) - (lead < -_GRID_EDGE)
                    if math.isfinite(value) and (
                        region not in regional or value < regional[region][0]
                    ):
                        regional[region] = (value, point)
            starts = [_pack(mean_u, ar, ma, include_constant), x0]
            starts.extend(point for _, point in regional.values())
            fg = _numeric_fg(objective)
            best = None
            for start in starts:
                if not math.isfinite(objective(start)):
                    continue
                run = bfgs_minimize(fg, start, gtol=1e-8, max_iter=300)
                if best is None or run.fun < best.fun:
                    best = run
            if best is None:
                raise ValueError("y: the exact likelihood could not be evaluated")
            converged = best.converged
            mean_u, ar, ma = _unpack(best.x, p, q, include_constant)

    centred = [v - mean_u for v in u]
    if method == "mle":
        flt = _kalman(centred, ar, ma)
        sigma2_u = flt.ssq / n
        n_ic = n
        loglik_u = -0.5 * (n * (_LOG_2PI + math.log(sigma2_u) + 1.0) + flt.sum_log_f)
        residuals_u = flt.innovations

        def full_loglik(theta: list[float]) -> float:
            mu = theta[0] if include_constant else 0.0
            phi = theta[k_mean : k_mean + p]
            th = theta[k_mean + p : k_mean + p + q]
            return _loglik([v - mu for v in u], phi, th, theta[-1])

    else:
        residuals_u = _css_residuals(centred, ar, ma)
        sigma2_u = math.fsum(v * v for v in residuals_u) / m
        n_ic = m
        loglik_u = -0.5 * m * (_LOG_2PI + math.log(sigma2_u) + 1.0) if sigma2_u > 0.0 else 0.0

        def full_loglik(theta: list[float]) -> float:
            mu = theta[0] if include_constant else 0.0
            phi = theta[k_mean : k_mean + p]
            th = theta[k_mean + p : k_mean + p + q]
            e = _css_residuals([v - mu for v in u], phi, th)
            s2 = theta[-1]
            if not s2 > 0.0:
                return math.nan
            return -0.5 * (m * (_LOG_2PI + math.log(s2)) + math.fsum(v * v for v in e) / s2)

    if not sigma2_u > 0.0:
        raise ValueError("y is fitted exactly; the innovation variance is zero")
    # back to the units of y: the density of w is the density of u divided by scale
    constant = shift + scale * mean_u if include_constant else 0.0
    sigma2 = scale * scale * sigma2_u
    loglik = loglik_u - n_ic * math.log(scale)
    residuals = [scale * v for v in residuals_u]
    params = ([constant] if include_constant else []) + ar + ma + [sigma2]
    names = (
        (["const"] if include_constant else [])
        + [f"ar.L{i + 1}" for i in range(p)]
        + [f"ma.L{j + 1}" for j in range(q)]
        + ["sigma2"]
    )
    cov = None
    if want_hessian:
        point = ([mean_u] if include_constant else []) + ar + ma + [sigma2_u]
        steps = [1e-4] * (k_mean + p + q) + [1e-4 * sigma2_u]
        cov_u = _covariance(full_loglik, point, steps)
        if cov_u is not None:
            unit = ([scale] if include_constant else []) + [1.0] * (p + q) + [scale * scale]
            cov = [
                [unit[i] * cov_u[i][j] * unit[j] for j in range(k_params)] for i in range(k_params)
            ]
    stderr = [math.sqrt(cov[i][i]) for i in range(k_params)] if cov else [math.nan] * k_params
    aic = -2.0 * loglik + 2.0 * k_params
    denom = n_ic - k_params - 1
    aicc = aic + 2.0 * k_params * (k_params + 1) / denom if denom > 0 else math.inf
    bic = -2.0 * loglik + k_params * math.log(n_ic)
    tail = values[len(values) - len(residuals) :]
    return ARIMAResult(
        order=order,
        method=method,
        include_constant=include_constant,
        constant=constant,
        ar=tuple(ar),
        ma=tuple(ma),
        sigma2=sigma2,
        param_names=tuple(names),
        params=tuple(params),
        stderr=tuple(stderr),
        cov=tuple(tuple(row) for row in cov) if cov else (),
        hessian_ok=cov is not None,
        loglik=loglik,
        aic=aic,
        aicc=aicc,
        bic=bic,
        nobs=n,
        residuals=tuple(residuals),
        fitted=tuple(y - e for y, e in zip(tail, residuals, strict=True)),
        converged=converged,
        endog=tuple(values),
    )


def fit_arima(
    y: Sequence[float],
    order: Sequence[int] = (1, 0, 0),
    *,
    include_constant: bool = True,
    method: Method = "mle",
) -> ARIMAResult:
    """Fit an ARIMA(``p``, ``d``, ``q``) to ``y`` (``order = (p, d, q)``; ``d = 0`` is ARMA).

    ``include_constant`` estimates the mean of the ``d``-th difference (the mean for ``d = 0``,
    the drift for ``d = 1``).  ``method="mle"`` maximises the exact Gaussian likelihood from a
    conditional-sum-of-squares start; ``method="css"`` stops at the conditional estimate.
    Estimates are always stationary and invertible.  Check ``converged`` and ``hessian_ok`` on
    the result: an over-parameterised model (common AR and MA roots) has a flat likelihood.
    """
    values = finite_series(y, "y", minimum=4)
    checked = _check_order(order)
    if not isinstance(include_constant, bool):
        raise ValueError("include_constant must be a bool")
    if method not in ("mle", "css"):
        raise ValueError("method must be 'mle' or 'css'")
    return _fit(values, checked, include_constant, method, True)


def select_arima_order(
    y: Sequence[float],
    *,
    d: int = 0,
    max_p: int = 2,
    max_q: int = 2,
    criterion: Criterion = "aicc",
    include_constant: bool = True,
) -> ARIMAOrderSelection:
    """Fit every ARIMA(``p``, ``d``, ``q``) with ``p <= max_p``, ``q <= max_q`` by exact ML.

    Returns the order with the smallest ``criterion`` and the table of all values.  ``d`` is
    fixed by the caller (criteria of models with different ``d`` are not comparable); use a
    unit-root test from :mod:`vietquant.stats.unitroot` to choose it.  The search is exhaustive
    and each fit is an optimisation, so keep the grid small.
    """
    values = finite_series(y, "y", minimum=4)
    int_at_least(d, "d", 0)
    int_at_least(max_p, "max_p", 0)
    int_at_least(max_q, "max_q", 0)
    if criterion not in ("aic", "aicc", "bic"):
        raise ValueError("criterion must be 'aic', 'aicc' or 'bic'")
    if not isinstance(include_constant, bool):
        raise ValueError("include_constant must be a bool")
    table: list[tuple[int, int, float]] = []
    best: tuple[float, tuple[int, int, int]] | None = None
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            fit = _fit(values, (p, d, q), include_constant, "mle", False)
            value = getattr(fit, criterion)
            table.append((p, q, value))
            if best is None or value < best[0]:
                best = (value, (p, d, q))
    assert best is not None
    return ARIMAOrderSelection(
        order=best[1],
        criterion=criterion,
        value=best[0],
        table=tuple(table),
        result=_fit(values, best[1], include_constant, "mle", True),
    )


def simulate_arima(
    n: int,
    *,
    ar: Sequence[float] = (),
    ma: Sequence[float] = (),
    d: int = 0,
    constant: float = 0.0,
    sigma: float = 1.0,
    seed: int = 0,
    burn: int = 200,
) -> list[float]:
    """Simulate ``n`` values of a Gaussian ARIMA(``len(ar)``, ``d``, ``len(ma)``).

    ``constant`` is the mean of the ``d``-th difference and ``sigma`` the innovation standard
    deviation.  The ARMA part starts from zero shocks and the first ``burn`` values are
    dropped; the integrated path starts at the first simulated difference (levels are cumulative
    sums from zero).  ``ar`` must be stationary.
    """
    int_at_least(n, "n", 1)
    phi = _check_coefs(ar, "ar")
    theta = _check_coefs(ma, "ma")
    int_at_least(d, "d", 0)
    mu = _check_finite(constant, "constant")
    sd = _check_positive(sigma, "sigma")
    _check_seed(seed)
    int_at_least(burn, "burn", 0)
    _check_stationary(phi, "ar")
    p, q = len(phi), len(theta)
    rng = random.Random(seed)
    total = n + burn
    x = [0.0] * total
    e = [0.0] * total
    for t in range(total):
        e[t] = rng.gauss(0.0, sd)
        value = e[t]
        for i in range(min(p, t)):
            value += phi[i] * x[t - 1 - i]
        for j in range(min(q, t)):
            value += theta[j] * e[t - 1 - j]
        x[t] = value
    path = [v + mu for v in x[burn:]]
    for _ in range(d):
        acc = 0.0
        integrated = []
        for value in path:
            acc += value
            integrated.append(acc)
        path = integrated
    return path
