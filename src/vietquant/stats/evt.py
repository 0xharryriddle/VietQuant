"""Extreme value theory: GPD / GEV fitting, Hill estimator, POT risk measures, return levels.

Convention: ``losses`` are positive numbers for bad outcomes (a loss series is ``-returns``);
``xi`` is the shape (``xi > 0`` heavy tail, tail index ``1 / xi``) and ``beta`` / ``sigma`` the
scale.  Everything here is a whole-sample estimator (thresholds, fits and risk measures use all
the data given); ``conditional_evt`` documents which of its outputs are look-ahead.

* **Generalised Pareto** excesses ``y = x - u``: ``G(y) = 1 - (1 + xi y / beta)^(-1/xi)``.
  ``fit_gpd`` maximises the likelihood through the one-dimensional profile of Grimshaw (1993):
  with ``theta = xi / beta`` the maximiser satisfies ``xi(theta) = mean log(1 + theta y)``,
  ``beta = xi(theta) / theta`` and the profile log-likelihood is
  ``-n log(xi / theta) - n (1 + xi)``; the search is a grid scan plus golden-section refinement
  over ``theta`` (including the exponential limit ``theta = 0``), restricted to ``xi > -1``
  where the likelihood is bounded.  Probability-weighted-moment (Hosking and Wallis 1987)
  and method-of-moments estimators are available as ``method="pwm"`` / ``"mom"``.
* **GEV** for block maxima: ``fit_gev`` maximises the likelihood with Nelder-Mead from
  L-moment starting values (Hosking, Wallis and Wood 1985).
* **POT** risk measures (McNeil and Frey 2000; McNeil, Frey and Embrechts 2015, ch. 5):
  ``VaR_p = u + beta/xi * (((n / N_u) (1 - p))^(-xi) - 1)`` and
  ``ES_p = VaR_p / (1 - xi) + (beta - xi u) / (1 - xi)``.  ``conditional_evt`` is the two-step
  GARCH-filtered version.

References
----------
* Pickands, J. (1975). Statistical inference using extreme order statistics. Annals of
  Statistics 3, 119-131.  Balkema, A., de Haan, L. (1974). Residual life time at great age.
  Annals of Probability 2, 792-804.
* Grimshaw, S. D. (1993). Computing maximum likelihood estimates for the generalized Pareto
  distribution. Technometrics 35, 185-191. DOI 10.1080/00401706.1993.10485040.
* Hosking, J. R. M., Wallis, J. R. (1987). Parameter and quantile estimation for the
  generalized Pareto distribution. Technometrics 29, 339-349.
* Hosking, J. R. M., Wallis, J. R., Wood, E. F. (1985). Estimation of the generalized
  extreme-value distribution by the method of probability-weighted moments. Technometrics 27,
  251-261.
* Smith, R. L. (1987). Estimating tails of probability distributions. Annals of Statistics
  15, 1174-1207.  (Asymptotic covariance of the GPD MLE.)
* Hill, B. M. (1975). A simple general approach to inference about the tail of a
  distribution. Annals of Statistics 3, 1163-1174.
* Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer.
* McNeil, A. J., Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic
  financial time series: an extreme value approach. Journal of Empirical Finance 7, 271-300.
  DOI 10.1016/S0927-5398(00)00012-8.
* McNeil, A. J., Frey, R., Embrechts, P. (2015). *Quantitative Risk Management*, 2nd ed.
  Princeton University Press.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics import brentq, inv, normal_ppf
from vietquant.numerics.optimize import nelder_mead
from vietquant.stats._validate import finite_series, int_at_least, is_flat, open_unit
from vietquant.stats.volatility import GarchModel, fit_garch

_EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------------------
# Generalised Pareto distribution
# --------------------------------------------------------------------------------------
def _check_gpd(xi: float, beta: float) -> None:
    if not math.isfinite(xi):
        raise ValueError(f"xi must be finite, got {xi!r}")
    if not (math.isfinite(beta) and beta > 0.0):
        raise ValueError(f"beta must be positive, got {beta!r}")


def gpd_cdf(y: float, xi: float, beta: float) -> float:
    """GPD distribution function of an excess ``y`` (``y >= 0``; same units as ``beta``)."""
    _check_gpd(xi, beta)
    if y <= 0.0:
        return 0.0
    if xi >= 0.0:
        z = y / beta
        return -math.expm1(-math.log1p(xi * z) / xi) if xi > 1e-12 else -math.expm1(-z)
    if y >= -beta / xi:
        return 1.0
    return -math.expm1(-math.log1p(xi * y / beta) / xi)


def gpd_pdf(y: float, xi: float, beta: float) -> float:
    """GPD density of an excess ``y``."""
    _check_gpd(xi, beta)
    if y < 0.0 or (xi < 0.0 and y >= -beta / xi):
        return 0.0
    if abs(xi) < 1e-12:
        return math.exp(-y / beta) / beta
    return math.exp(-(1.0 + 1.0 / xi) * math.log1p(xi * y / beta)) / beta


def gpd_ppf(p: float, xi: float, beta: float) -> float:
    """GPD quantile function: the excess ``y`` with ``G(y) = p`` for ``0 <= p < 1``."""
    _check_gpd(xi, beta)
    if not 0.0 <= p < 1.0:
        raise ValueError(f"p must lie in [0, 1), got {p!r}")
    q = -math.log1p(-p)
    if abs(xi) < 1e-12:
        return beta * q
    return beta * math.expm1(xi * q) / xi


def gpd_loglik(excesses: Sequence[float], xi: float, beta: float) -> float:
    """GPD log-likelihood of excesses (``-inf`` if any ``y < 0`` or beyond the upper endpoint)."""
    _check_gpd(xi, beta)
    y = finite_series(excesses, "excesses")
    n = len(y)
    if min(y) < 0.0:
        return -math.inf
    if abs(xi) < 1e-12:
        return -n * math.log(beta) - sum(y) / beta
    acc = 0.0
    for v in y:
        z = 1.0 + xi * v / beta
        if z <= 0.0:
            return -math.inf
        acc += math.log(z)
    return -n * math.log(beta) - (1.0 + 1.0 / xi) * acc


@dataclass(frozen=True, slots=True)
class GPDFit:
    """Fitted GPD: shape ``xi``, scale ``beta`` (units of the excesses), standard errors.

    ``se_*`` are NaN when ``xi <= -0.5`` (expected information) or the observed Hessian is not
    positive definite.  ``cov_xi_beta`` is the estimated covariance of the two estimators.
    ``converged`` is False if the ML solution sits on the ``xi = -1`` boundary.
    """

    xi: float
    beta: float
    se_xi: float
    se_beta: float
    cov_xi_beta: float
    loglik: float
    n: int
    method: str
    converged: bool = True


def _positive_excesses(excesses: Sequence[float], minimum: int = 10) -> list[float]:
    y = finite_series(excesses, "excesses", minimum=minimum)
    if min(y) <= 0.0:
        raise ValueError("excesses must be strictly positive (exceedances minus threshold)")
    return y


def gpd_pwm(excesses: Sequence[float]) -> tuple[float, float]:
    """Probability-weighted-moment estimate ``(xi, beta)`` (Hosking and Wallis 1987).

    ``a_s = E[Y (1 - F)^s]`` with the unbiased sample version of ``a_1``;
    ``xi = 2 - a0 / (a0 - 2 a1)``, ``beta = 2 a0 a1 / (a0 - 2 a1)``.  Needs ``xi < 1``.
    """
    y = sorted(_positive_excesses(excesses))
    n = len(y)
    a0 = sum(y) / n
    a1 = sum((n - 1 - i) / (n - 1) * v for i, v in enumerate(y)) / n
    den = a0 - 2.0 * a1
    if den <= 0.0:
        raise ValueError("PWM estimator undefined: a0 - 2 a1 <= 0 (xi >= 1 or degenerate data)")
    return 2.0 - a0 / den, 2.0 * a0 * a1 / den


def gpd_mom(excesses: Sequence[float]) -> tuple[float, float]:
    """Method-of-moments estimate ``(xi, beta)``: ``xi = (1 - m^2/s^2) / 2``,
    ``beta = m (m^2/s^2 + 1) / 2``.  Requires ``xi < 1/2`` (finite variance)."""
    y = _positive_excesses(excesses)
    n = len(y)
    m = sum(y) / n
    s2 = sum((v - m) ** 2 for v in y) / (n - 1)
    if s2 <= 0.0:
        raise ValueError("excesses have zero variance")
    r = m * m / s2
    return 0.5 * (1.0 - r), 0.5 * m * (r + 1.0)


def _profile(y: list[float], ymax: float, ybar: float, theta: float) -> tuple[float, float, float]:
    """Profile log-likelihood at ``theta``: returns ``(loglik, xi, beta)`` or ``-inf`` entries."""
    n = len(y)
    if abs(theta) * ymax < 1e-9:
        return -n * (math.log(ybar) + 1.0), 0.0, ybar
    if theta * ymax <= -1.0:
        return -math.inf, math.nan, math.nan
    xi = sum(math.log1p(theta * v) for v in y) / n
    if xi <= -1.0 or xi / theta <= 0.0:
        return -math.inf, math.nan, math.nan
    beta = xi / theta
    return -n * math.log(beta) - n * (1.0 + xi), xi, beta


def _grimshaw(y: list[float]) -> tuple[float, float, float, bool]:
    n = len(y)
    ymax = max(y)
    ybar = sum(y) / n

    def ll(theta: float) -> float:
        return _profile(y, ymax, ybar, theta)[0]

    # lower end of the theta range: xi(theta) = -1 (likelihood unbounded below that)
    def xi_minus_lower(theta: float) -> float:
        return sum(math.log1p(theta * v) for v in y) / n + 1.0

    lo_edge = -1.0 / ymax
    eps = 1e-12 * abs(lo_edge)
    if xi_minus_lower(lo_edge + eps) < 0.0:
        theta_low = brentq(xi_minus_lower, lo_edge + eps, -1e-9 / ymax, xtol=1e-15)
    else:
        theta_low = lo_edge + eps
    candidates: list[tuple[float, float]] = [(0.0, ll(0.0))]
    for side, bound in (("neg", abs(theta_low)), ("pos", 1e3 / ybar)):
        small = 1e-4 / ybar
        count = 160
        if bound <= small:
            grid = [bound * (i + 1) / count for i in range(count)]
        else:
            ratio = (bound / small) ** (1.0 / (count - 1))
            grid = [small * ratio**i for i in range(count)]
        if side == "neg":
            grid = [-g for g in grid]
            grid[-1] = theta_low * (1.0 - 1e-9) if theta_low < 0 else grid[-1]
        vals = [ll(t) for t in grid]
        i = max(range(count), key=vals.__getitem__)
        if vals[i] == -math.inf:
            continue
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, count - 1)]
        if a > b:
            a, b = b, a
        gr = 0.5 * (math.sqrt(5.0) - 1.0)
        c, d = b - gr * (b - a), a + gr * (b - a)
        fc, fd = ll(c), ll(d)
        for _ in range(200):
            if b - a <= 1e-13 * (abs(a) + abs(b)) + 1e-300:
                break
            if fc > fd:
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc = ll(c)
            else:
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd = ll(d)
        mid = 0.5 * (a + b)
        candidates.append((mid, ll(mid)))
        candidates.append((grid[i], vals[i]))
    theta, best = max(candidates, key=lambda c: c[1])
    _, xi, beta = _profile(y, ymax, ybar, theta)
    on_edge = theta < 0 and theta_low < 0 and abs(theta - theta_low) < 1e-6 * abs(theta_low)
    return xi, beta, best, not on_edge


def _gpd_cov(y: list[float], xi: float, beta: float, se: str) -> tuple[float, float, float] | None:
    n = len(y)
    if se == "expected":
        if xi <= -0.5:
            return None
        return (1.0 + xi) ** 2 / n, 2.0 * beta * beta * (1.0 + xi) / n, -beta * (1.0 + xi) / n

    def f(p: tuple[float, float]) -> float:
        if p[1] <= 0.0:
            return -math.inf
        return gpd_loglik(y, p[0], p[1])

    h = (max(1e-4, 1e-3 * abs(xi)), 1e-4 * beta)
    f0 = f((xi, beta))
    hxx = (f((xi + h[0], beta)) - 2.0 * f0 + f((xi - h[0], beta))) / h[0] ** 2
    hbb = (f((xi, beta + h[1])) - 2.0 * f0 + f((xi, beta - h[1]))) / h[1] ** 2
    hxb = (
        f((xi + h[0], beta + h[1]))
        - f((xi + h[0], beta - h[1]))
        - f((xi - h[0], beta + h[1]))
        + f((xi - h[0], beta - h[1]))
    ) / (4.0 * h[0] * h[1])
    if not all(math.isfinite(v) for v in (hxx, hbb, hxb)):
        return None
    d = hxx * hbb - hxb * hxb
    if d <= 0.0 or hxx >= 0.0:
        return None
    return -hbb / d, -hxx / d, hxb / d


def fit_gpd(
    excesses: Sequence[float],
    *,
    method: Literal["mle", "pwm", "mom"] = "mle",
    se: Literal["expected", "observed"] = "expected",
) -> GPDFit:
    """Fit a GPD to strictly positive excesses ``y = x - u`` (at least 10).

    ``method="mle"`` is the Grimshaw profile maximum likelihood (starting values are not
    needed); ``"pwm"`` and ``"mom"`` are the closed-form estimators.  Standard errors:
    ``se="expected"`` uses the Fisher information (Smith 1987,
    ``Var(xi) = (1 + xi)^2 / n``, ``Var(beta) = 2 beta^2 (1 + xi) / n``; valid for
    ``xi > -1/2``), ``se="observed"`` the numerical Hessian of the log-likelihood.
    """
    if method not in ("mle", "pwm", "mom"):
        raise ValueError("method must be 'mle', 'pwm' or 'mom'")
    if se not in ("expected", "observed"):
        raise ValueError("se must be 'expected' or 'observed'")
    y = _positive_excesses(excesses)
    converged = True
    if method == "mle":
        xi, beta, ll, converged = _grimshaw(y)
    elif method == "pwm":
        xi, beta = gpd_pwm(y)
        ll = gpd_loglik(y, xi, beta) if beta > 0 else -math.inf
    else:
        xi, beta = gpd_mom(y)
        ll = gpd_loglik(y, xi, beta) if beta > 0 else -math.inf
    cov = _gpd_cov(y, xi, beta, se) if beta > 0 else None
    if cov is None:
        nan = math.nan
        return GPDFit(xi, beta, nan, nan, nan, ll, len(y), method, converged)
    return GPDFit(
        xi, beta, math.sqrt(cov[0]), math.sqrt(cov[1]), cov[2], ll, len(y), method, converged
    )


# --------------------------------------------------------------------------------------
# Hill estimator
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class HillPoint:
    """One point of a Hill plot: ``k`` upper order statistics, tail index ``xi = 1 / alpha``."""

    k: int
    xi: float
    se: float
    threshold: float


def _hill_sorted(desc: list[float], k: int) -> float:
    return sum(math.log(v) for v in desc[:k]) / k - math.log(desc[k])


def hill_estimator(x: Sequence[float], k: int) -> HillPoint:
    """Hill (1975) estimator of ``xi = 1 / alpha`` from the ``k`` largest of positive ``x``.

    ``xi_k = (1/k) sum_{i<=k} log x_(i) - log x_(k+1)`` (descending order statistics), with
    asymptotic standard error ``xi_k / sqrt(k)`` (valid for Pareto-type tails).  Returns a
    ``HillPoint`` whose ``threshold`` is ``x_(k+1)``.  Units: ``xi`` is dimensionless.
    """
    xs = finite_series(x, "x", minimum=3)
    int_at_least(k, "k")
    if k >= len(xs):
        raise ValueError(f"k must be smaller than the sample size ({len(xs)}), got {k!r}")
    desc = sorted(xs, reverse=True)
    if desc[k] <= 0.0:
        raise ValueError("Hill estimator needs positive data in the upper k + 1 order statistics")
    h = _hill_sorted(desc, k)
    return HillPoint(k, h, h / math.sqrt(k), desc[k])


def hill_plot(
    x: Sequence[float], k_min: int = 5, k_max: int | None = None, step: int = 1
) -> list[HillPoint]:
    """Hill plot data: ``hill_estimator`` for every ``k`` in ``k_min..k_max`` (default
    ``n - 1`` capped to the positive observations) in steps of ``step``.

    Look for a stable region in ``k`` (an approximately flat ``xi``); the standard error band
    is ``xi +- 1.96 se``.
    """
    xs = finite_series(x, "x", minimum=10)
    int_at_least(k_min, "k_min", 2)
    int_at_least(step, "step")
    desc = sorted(xs, reverse=True)
    positive = sum(1 for v in desc if v > 0.0)
    hi = positive - 1 if k_max is None else min(k_max, positive - 1)
    if hi < k_min:
        raise ValueError("not enough positive observations for the requested k range")
    out: list[HillPoint] = []
    logs = [math.log(v) for v in desc[: hi + 1]]
    cum = 0.0
    for k in range(1, hi + 1):
        cum += logs[k - 1]
        if k >= k_min and (k - k_min) % step == 0:
            h = cum / k - logs[k]
            out.append(HillPoint(k, h, h / math.sqrt(k), desc[k]))
    return out


# --------------------------------------------------------------------------------------
# GEV for block maxima
# --------------------------------------------------------------------------------------
def gev_cdf(x: float, mu: float, sigma: float, xi: float) -> float:
    """GEV distribution function ``exp(-(1 + xi (x - mu) / sigma)^(-1/xi))``."""
    if not sigma > 0.0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")
    z = (x - mu) / sigma
    if abs(xi) < 1e-12:
        return math.exp(-math.exp(-z))
    t = 1.0 + xi * z
    if t <= 0.0:
        return 0.0 if xi > 0 else 1.0
    return math.exp(-(t ** (-1.0 / xi)))


def gev_ppf(p: float, mu: float, sigma: float, xi: float) -> float:
    """GEV quantile for ``0 < p < 1``."""
    if not sigma > 0.0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must lie strictly in (0, 1), got {p!r}")
    ell = -math.log(p)
    if abs(xi) < 1e-12:
        return mu - sigma * math.log(ell)
    return mu + sigma * (ell ** (-xi) - 1.0) / xi


def gev_loglik(data: Sequence[float], mu: float, sigma: float, xi: float) -> float:
    """GEV log-likelihood (``-inf`` when an observation is outside the support)."""
    if not sigma > 0.0:
        raise ValueError(f"sigma must be positive, got {sigma!r}")
    x = finite_series(data, "data")
    n = len(x)
    if abs(xi) < 1e-12:
        acc = 0.0
        for v in x:
            z = (v - mu) / sigma
            acc += z + math.exp(-z)
        return -n * math.log(sigma) - acc
    acc_log = acc_pow = 0.0
    for v in x:
        t = 1.0 + xi * (v - mu) / sigma
        if t <= 0.0:
            return -math.inf
        lt = math.log(t)
        acc_log += lt
        acc_pow += math.exp(-lt / xi)
    return -n * math.log(sigma) - (1.0 + 1.0 / xi) * acc_log - acc_pow


@dataclass(frozen=True, slots=True)
class GEVFit:
    """Fitted GEV for block maxima: location ``mu``, scale ``sigma``, shape ``xi``.

    ``cov`` is the inverse observed information in the order ``(mu, sigma, xi)`` (empty if
    it could not be computed); ``se`` are its square roots (NaN if unavailable).
    ``converged`` is False when the maximum sits at the ``xi = -1`` boundary (the likelihood
    is unbounded for ``xi <= -1``, so the estimate is then not a regular ML solution).
    """

    mu: float
    sigma: float
    xi: float
    se: tuple[float, float, float]
    cov: tuple[tuple[float, ...], ...]
    loglik: float
    n: int
    converged: bool = True


def block_maxima(x: Sequence[float], block_size: int) -> list[float]:
    """Maxima of consecutive non-overlapping blocks of ``block_size`` observations.

    A trailing incomplete block is dropped.  Use ``-returns`` for loss maxima.
    """
    xs = finite_series(x, "x")
    int_at_least(block_size, "block_size")
    nblocks = len(xs) // block_size
    if nblocks < 1:
        raise ValueError("block_size is larger than the sample")
    return [max(xs[i * block_size : (i + 1) * block_size]) for i in range(nblocks)]


def _gev_lmoment_start(x: list[float]) -> tuple[float, float, float]:
    xs = sorted(x)
    n = len(xs)
    b0 = sum(xs) / n
    b1 = sum(i / (n - 1) * v for i, v in enumerate(xs)) / n
    b2 = sum(i * (i - 1) / ((n - 1) * (n - 2)) * v for i, v in enumerate(xs)) / n
    l2 = 2.0 * b1 - b0
    l3 = 6.0 * b2 - 6.0 * b1 + b0
    if l2 <= 0.0:
        raise ValueError("data are degenerate (non-positive second L-moment)")
    t3 = l3 / l2
    c = 2.0 / (3.0 + t3) - math.log(2.0) / math.log(3.0)
    k = 7.8590 * c + 2.9554 * c * c
    if abs(k) < 1e-6:
        sigma = l2 / math.log(2.0)
        return b0 - _EULER_GAMMA * sigma, sigma, 0.0
    sigma = l2 * k / ((1.0 - 2.0 ** (-k)) * math.gamma(1.0 + k))
    mu = b0 - sigma * (1.0 - math.gamma(1.0 + k)) / k
    return mu, sigma, -k


def fit_gev(block_maxima_values: Sequence[float]) -> GEVFit:
    """Maximum-likelihood GEV fit to block maxima (at least 10 blocks).

    Nelder-Mead on ``(mu, log sigma, xi)`` of the standardised data from the Hosking-Wallis-Wood
    L-moment estimate, restarted twice.  ``xi > 0`` is the heavy (Frechet) tail.  Standard
    errors come from the numerical observed information (reliable for ``xi > -1/2``).
    """
    x = finite_series(block_maxima_values, "block_maxima_values", minimum=10)
    n = len(x)
    m = sum(x) / n
    s = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    if s <= 0.0 or is_flat(x):
        raise ValueError("block maxima are constant")
    z = [(v - m) / s for v in x]
    mu0, sg0, xi0 = _gev_lmoment_start(z)

    def nll(p: list[float]) -> float:
        # xi <= -1: the likelihood is unbounded (Smith 1985), so it is excluded
        if p[2] <= -1.0 or p[2] > 5.0 or abs(p[1]) > 30.0:
            return 1e300
        v = gev_loglik(z, p[0], math.exp(p[1]), p[2])
        return -v if math.isfinite(v) else 1e300

    start = [mu0, math.log(sg0), max(min(xi0, 1.0), -0.9)]
    first = nelder_mead(nll, start, step=0.1, tol=1e-14, max_iter=3000)
    best, fb = first.x, first.fun
    for _ in range(2):
        res = nelder_mead(nll, best, step=0.05, tol=1e-14, max_iter=3000)
        cand, fc = res.x, res.fun
        if fc < fb - 1e-12:
            best, fb = cand, fc
    mu = m + s * best[0]
    sigma = s * math.exp(best[1])
    xi = best[2]
    ll = gev_loglik(x, mu, sigma, xi)
    se = (math.nan, math.nan, math.nan)
    cov: tuple[tuple[float, ...], ...] = ()
    try:
        p0 = [mu, sigma, xi]
        h = [1e-3 * sigma, 1e-3 * sigma, 1e-3]

        def f(p: Sequence[float]) -> float:
            return gev_loglik(x, p[0], p[1], p[2]) if p[1] > 0 else -math.inf

        hess = [[0.0] * 3 for _ in range(3)]
        f0 = f(p0)
        for i in range(3):
            pp, pm = p0[:], p0[:]
            pp[i] += h[i]
            pm[i] -= h[i]
            hess[i][i] = (f(pp) - 2.0 * f0 + f(pm)) / h[i] ** 2
            for j in range(i):
                pts = []
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    q = p0[:]
                    q[i] += si * h[i]
                    q[j] += sj * h[j]
                    pts.append(f(q))
                hess[i][j] = hess[j][i] = (pts[0] - pts[1] - pts[2] + pts[3]) / (4.0 * h[i] * h[j])
        cmat = inv([[-v for v in row] for row in hess])
        if all(cmat[i][i] > 0.0 for i in range(3)):
            se = (math.sqrt(cmat[0][0]), math.sqrt(cmat[1][1]), math.sqrt(cmat[2][2]))
            cov = tuple(tuple(r) for r in cmat)
    except Exception:
        pass
    return GEVFit(mu, sigma, xi, se, cov, ll, n, converged=xi > -0.999)


def gev_return_level(fit: GEVFit, period: float) -> tuple[float, float]:
    """``period``-block return level ``z_p`` with ``p = 1 - 1/period`` and its delta-method SE.

    ``z_p = mu - sigma/xi (1 - y^(-xi))`` with ``y = -log(1 - 1/period)`` (Gumbel limit
    ``mu - sigma log y``).  ``period`` is measured in blocks (e.g. years for annual maxima) and
    must exceed 1.  The SE is NaN if the covariance is unavailable.
    """
    if not period > 1.0:
        raise ValueError(f"period must exceed 1, got {period!r}")

    def level(mu: float, sigma: float, xi: float) -> float:
        return gev_ppf(1.0 - 1.0 / period, mu, sigma, xi)

    z = level(fit.mu, fit.sigma, fit.xi)
    if not fit.cov:
        return z, math.nan
    p0 = [fit.mu, fit.sigma, fit.xi]
    grad = []
    for i in range(3):
        h = 1e-6 * max(abs(p0[i]), 1.0)
        pp, pm = p0[:], p0[:]
        pp[i] += h
        pm[i] -= h
        grad.append((level(*pp) - level(*pm)) / (2.0 * h))
    var = sum(grad[i] * fit.cov[i][j] * grad[j] for i in range(3) for j in range(3))
    return z, math.sqrt(var) if var > 0 else math.nan


# --------------------------------------------------------------------------------------
# Peaks over threshold
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class POTFit:
    """GPD fit to the excesses over ``threshold`` plus the counts needed for tail estimates."""

    threshold: float
    n: int
    n_exceed: int
    gpd: GPDFit

    @property
    def exceed_prob(self) -> float:
        """Empirical probability ``N_u / n`` of exceeding the threshold."""
        return self.n_exceed / self.n


def fit_pot(
    losses: Sequence[float],
    *,
    threshold: float | None = None,
    quantile: float | None = None,
    n_exceed: int | None = None,
    method: Literal["mle", "pwm", "mom"] = "mle",
) -> POTFit:
    """Peaks-over-threshold: fit a GPD to the losses exceeding a threshold.

    Give exactly one of ``threshold`` (in the units of ``losses``), ``quantile`` (empirical
    quantile level such as 0.9) or ``n_exceed`` (number of largest observations used).
    Exceedances are strictly greater than the threshold; at least 10 are needed.
    """
    x = finite_series(losses, "losses", minimum=20)
    if sum(v is not None for v in (threshold, quantile, n_exceed)) != 1:
        raise ValueError("give exactly one of threshold, quantile, n_exceed")
    desc = sorted(x, reverse=True)
    if threshold is None:
        if quantile is not None:
            open_unit(quantile, "quantile")
            k = max(int(math.floor(len(x) * (1.0 - quantile) + 1e-9)), 1)
        else:
            k = int_at_least(n_exceed, "n_exceed", 10)
        if k >= len(x):
            raise ValueError("n_exceed must be smaller than the sample size")
        threshold = desc[k]
    excesses = [v - threshold for v in x if v > threshold]
    if len(excesses) < 10:
        raise ValueError(f"only {len(excesses)} exceedances; need at least 10")
    return POTFit(float(threshold), len(x), len(excesses), fit_gpd(excesses, method=method))


def _check_tail_p(fit: POTFit, p: float) -> None:
    open_unit(p, "p")
    if 1.0 - p >= fit.exceed_prob:
        raise ValueError(
            f"p={p!r} is not in the modelled tail: need 1 - p < N_u / n = {fit.exceed_prob:.6g}"
        )


def _var(u: float, zeta: float, xi: float, beta: float, p: float) -> float:
    ratio = (1.0 - p) / zeta
    if abs(xi) < 1e-12:
        return u - beta * math.log(ratio)
    return u + beta / xi * (ratio ** (-xi) - 1.0)


def pot_var(fit: POTFit, p: float) -> float:
    """POT value-at-risk of the loss distribution at level ``p`` (same units as the losses).

    ``VaR_p = u + beta/xi ((n (1 - p) / N_u)^(-xi) - 1)`` (McNeil-Frey 2000, eq. 8);
    ``p`` must satisfy ``1 - p < N_u / n``.
    """
    _check_tail_p(fit, p)
    return _var(fit.threshold, fit.exceed_prob, fit.gpd.xi, fit.gpd.beta, p)


def pot_es(fit: POTFit, p: float) -> float:
    """POT expected shortfall at level ``p``: ``VaR_p / (1 - xi) + (beta - xi u) / (1 - xi)``.

    Requires ``xi < 1`` (finite mean) and ``1 - p < N_u / n``.
    """
    _check_tail_p(fit, p)
    xi, beta, u = fit.gpd.xi, fit.gpd.beta, fit.threshold
    if xi >= 1.0:
        raise ValueError(f"expected shortfall is infinite for xi >= 1 (xi = {xi:.4g})")
    var = _var(u, fit.exceed_prob, xi, beta, p)
    return var / (1.0 - xi) + (beta - xi * u) / (1.0 - xi)


def pot_var_ci(fit: POTFit, p: float, level: float = 0.95) -> tuple[float, float, float]:
    """Delta-method ``(VaR, lower, upper)`` confidence interval for the POT VaR.

    Combines the GPD covariance with the binomial variance ``zeta (1 - zeta) / n`` of the
    exceedance probability ``zeta = N_u / n`` (Coles 2001, sec. 4.3.3).  Symmetric Wald
    interval, so it can be poor for large ``p`` and heavy tails (prefer profile likelihood).
    """
    _check_tail_p(fit, p)
    open_unit(level, "level")
    g = fit.gpd
    if math.isnan(g.se_xi):
        raise ValueError("GPD standard errors are unavailable for this fit")
    zeta = fit.exceed_prob

    def f(z: float, xi: float, beta: float) -> float:
        return _var(fit.threshold, z, xi, beta, p)

    h = (1e-6 * zeta, 1e-6, 1e-6 * g.beta)
    point = (zeta, g.xi, g.beta)
    grads = []
    for i in range(3):
        a, b = list(point), list(point)
        a[i] += h[i]
        b[i] -= h[i]
        grads.append((f(*a) - f(*b)) / (2.0 * h[i]))
    var = (
        grads[0] ** 2 * zeta * (1.0 - zeta) / fit.n
        + grads[1] ** 2 * g.se_xi**2
        + grads[2] ** 2 * g.se_beta**2
        + 2.0 * grads[1] * grads[2] * g.cov_xi_beta
    )
    half = normal_ppf(0.5 + level / 2.0) * math.sqrt(max(var, 0.0))
    v = f(*point)
    return v, v - half, v + half


def pot_return_level(fit: POTFit, m: float) -> float:
    """Level exceeded on average once every ``m`` observations (POT return level).

    ``x_m = u + beta/xi ((m N_u / n)^xi - 1)`` (Coles 2001, eq. 4.12); ``m`` counts
    observations (for daily data, ``m = 250 * years``) and must exceed ``n / N_u``.
    """
    if not m * fit.exceed_prob > 1.0:
        raise ValueError(f"m must exceed n / N_u = {1.0 / fit.exceed_prob:.6g}, got {m!r}")
    xi, beta = fit.gpd.xi, fit.gpd.beta
    if abs(xi) < 1e-12:
        return fit.threshold + beta * math.log(m * fit.exceed_prob)
    return fit.threshold + beta / xi * ((m * fit.exceed_prob) ** xi - 1.0)


# --------------------------------------------------------------------------------------
# Threshold diagnostics
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class MeanExcessPoint:
    """Empirical mean excess ``e(u)`` at threshold ``u`` with its standard error."""

    threshold: float
    mean_excess: float
    n_exceed: int
    se: float


def mean_excess(
    x: Sequence[float],
    thresholds: Sequence[float] | None = None,
    *,
    n_points: int = 50,
    min_exceed: int = 10,
) -> list[MeanExcessPoint]:
    """Empirical mean-excess function ``e(u) = mean(x - u | x > u)``.

    For a GPD with ``xi < 1`` it is linear in ``u`` with slope ``xi / (1 - xi)``; pick the
    threshold above which the plot is roughly straight.  ``thresholds`` default to
    ``n_points`` order statistics from the median up to the point leaving ``min_exceed``
    exceedances.  ``se = sd(excess) / sqrt(N_u)``.
    """
    xs = finite_series(x, "x", minimum=max(2 * min_exceed, 20))
    int_at_least(min_exceed, "min_exceed", 2)
    desc = sorted(xs, reverse=True)
    if thresholds is None:
        int_at_least(n_points, "n_points", 2)
        lo = len(xs) // 2
        hi = min_exceed
        ks = sorted({int(round(lo + (hi - lo) * i / (n_points - 1))) for i in range(n_points)})
        grid = [desc[k] for k in reversed(ks)]
    else:
        grid = sorted(float(t) for t in thresholds)
        if not grid:
            raise ValueError("thresholds must not be empty")
    out: list[MeanExcessPoint] = []
    for u in grid:
        ex = [v - u for v in desc if v > u]
        if len(ex) < min_exceed:
            continue
        m = sum(ex) / len(ex)
        sd = math.sqrt(sum((e - m) ** 2 for e in ex) / (len(ex) - 1))
        out.append(MeanExcessPoint(u, m, len(ex), sd / math.sqrt(len(ex))))
    if not out:
        raise ValueError(f"no threshold leaves at least {min_exceed} exceedances")
    return out


@dataclass(frozen=True, slots=True)
class ThresholdStabilityPoint:
    """GPD fit at one threshold.

    ``beta_star = beta - xi u`` (the modified scale) is constant in ``u`` when the GPD holds
    above the lowest threshold; ``xi`` should be flat too (Coles 2001, sec. 4.3.4).
    """

    threshold: float
    n_exceed: int
    xi: float
    se_xi: float
    beta_star: float
    se_beta_star: float


def threshold_stability(
    x: Sequence[float],
    thresholds: Sequence[float] | None = None,
    *,
    n_points: int = 20,
    min_exceed: int = 20,
) -> list[ThresholdStabilityPoint]:
    """GPD ML fits over a range of thresholds: ``xi`` and ``beta - xi u`` with SEs.

    Default thresholds are ``n_points`` order statistics from the 50% quantile to the
    ``min_exceed``-th largest.  Standard errors use the expected information (NaN when
    ``xi <= -1/2``); ``se_beta_star`` is the delta-method value
    ``sqrt(Var(beta) + u^2 Var(xi) - 2 u Cov)``.
    """
    xs = finite_series(x, "x", minimum=max(2 * min_exceed, 40))
    desc = sorted(xs, reverse=True)
    if thresholds is None:
        int_at_least(n_points, "n_points", 2)
        lo, hi = len(xs) // 2, min_exceed
        ks = sorted({int(round(lo + (hi - lo) * i / (n_points - 1))) for i in range(n_points)})
        grid = [desc[k] for k in reversed(ks)]
    else:
        grid = sorted(float(t) for t in thresholds)
        if not grid:
            raise ValueError("thresholds must not be empty")
    out: list[ThresholdStabilityPoint] = []
    for u in grid:
        ex = [v - u for v in xs if v > u]
        if len(ex) < min_exceed:
            continue
        g = fit_gpd(ex)
        var = g.se_beta**2 + u * u * g.se_xi**2 - 2.0 * u * g.cov_xi_beta
        out.append(
            ThresholdStabilityPoint(
                u,
                len(ex),
                g.xi,
                g.se_xi,
                g.beta - g.xi * u,
                math.sqrt(var) if var > 0 else math.nan,
            )
        )
    if not out:
        raise ValueError(f"no threshold leaves at least {min_exceed} exceedances")
    return out


# --------------------------------------------------------------------------------------
# Conditional (GARCH-filtered) EVT, McNeil and Frey (2000)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ConditionalEVT:
    """Two-step conditional EVT model for a return series.

    ``var`` / ``es`` are the one-step-ahead loss VaR and expected shortfall (as positive
    fractions of position value) for the bar *after* the sample, using the full sample.
    ``var_path`` / ``es_path`` give, for every sample bar ``t``, the forecast made with
    returns ``0..t-1`` **but with parameters (GARCH, GPD) estimated on the whole sample** (so
    it is an in-sample diagnostic, look-ahead in the parameters, not a backtest).
    ``zvar`` / ``zes`` are the VaR / ES of the standardised innovations ``-z``.
    """

    garch: GarchModel
    pot: POTFit
    p: float
    side: str
    mu_next: float
    sigma_next: float
    zvar: float
    zes: float
    var: float
    es: float
    var_path: list[float]
    es_path: list[float]


def conditional_evt(
    returns: Sequence[float],
    p: float = 0.99,
    *,
    quantile: float = 0.9,
    n_exceed: int | None = None,
    side: Literal["long", "short"] = "long",
    dist: Literal["normal", "t"] = "normal",
) -> ConditionalEVT:
    """McNeil-Frey (2000) conditional EVT VaR and ES.

    1. Fit a GARCH(1,1) (``vietquant.stats.fit_garch``; Gaussian quasi-ML by default) and
       form the standardised residuals ``z_t = (r_t - mu) / sigma_t`` with ``sigma_t`` from
       the causal filter.
    2. Fit a GPD to the upper tail of the loss innovations ``-z_t`` (``side="long"``) or of
       ``z_t`` (``side="short"``) above the ``quantile`` level (or the ``n_exceed`` largest).
    3. ``VaR_p = -mu + sigma_{n+1} * VaR_p(Z)`` and ``ES_p = -mu + sigma_{n+1} * ES_p(Z)``
       (long position; ``+mu`` and ``z`` flipped for a short).

    ``returns`` are per-bar simple or log returns; the output is a loss as a positive
    fraction.  Whole-sample parameter estimation (see ``ConditionalEVT``).
    """
    if side not in ("long", "short"):
        raise ValueError("side must be 'long' or 'short'")
    open_unit(p, "p")
    r = finite_series(returns, "returns", minimum=250)
    garch = fit_garch(r, mean=True, dist=dist)
    sigma = garch.sigma_path(r)
    z = [(v - garch.mu) / s for v, s in zip(r, sigma[:-1], strict=True)]
    sign = -1.0 if side == "long" else 1.0
    losses = [sign * v for v in z]
    pot = fit_pot(losses, quantile=None if n_exceed else quantile, n_exceed=n_exceed)
    zvar, zes = pot_var(pot, p), pot_es(pot, p)
    shift = -garch.mu if side == "long" else garch.mu

    def combine(sig: float, zv: float) -> float:
        return shift + sig * zv

    return ConditionalEVT(
        garch=garch,
        pot=pot,
        p=p,
        side=side,
        mu_next=garch.mu,
        sigma_next=sigma[-1],
        zvar=zvar,
        zes=zes,
        var=combine(sigma[-1], zvar),
        es=combine(sigma[-1], zes),
        var_path=[combine(s, zvar) for s in sigma[:-1]],
        es_path=[combine(s, zes) for s in sigma[:-1]],
    )


__all__ = [
    "ConditionalEVT",
    "GEVFit",
    "GPDFit",
    "HillPoint",
    "MeanExcessPoint",
    "POTFit",
    "ThresholdStabilityPoint",
    "block_maxima",
    "conditional_evt",
    "fit_gev",
    "fit_gpd",
    "fit_pot",
    "gev_cdf",
    "gev_loglik",
    "gev_ppf",
    "gev_return_level",
    "gpd_cdf",
    "gpd_loglik",
    "gpd_mom",
    "gpd_pdf",
    "gpd_ppf",
    "gpd_pwm",
    "hill_estimator",
    "hill_plot",
    "mean_excess",
    "pot_es",
    "pot_return_level",
    "pot_var",
    "pot_var_ci",
    "threshold_stability",
]
