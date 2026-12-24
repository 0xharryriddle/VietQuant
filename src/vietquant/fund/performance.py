"""Return-quality analytics for hedge-fund track records (stdlib only).

Illiquidity smoothing, serial-correlation-adjusted Sharpe ratios, the named drawdown-ratio family,
rolling statistics and an HFRI-style monthly table.

Sources
-------
* Getmansky, Lo & Makarov (2004), "An econometric model of serial correlation and illiquidity in
  hedge fund returns", *J. Financial Economics* 74(3):529-609.  Observed return
  ``R_o[t] = th0*R[t] + th1*R[t-1] + ... + thk*R[t-k]`` with ``th_j >= 0`` and ``sum(th) = 1``;
  smoothing index ``xi = sum(th_j**2)``.
* Geltner (1991), *J. Real Estate Finance and Economics* 4(3):327-345 and (1993), *J. Real Estate
  Research* 8(3):325-345 first-order unsmoothing; Okunev & White (2003), SSRN 460641,
  higher-order extension (procedure as restated by Portfolio Optimizer's "Combating Volatility
  Laundering", 2024).
* Lo (2002), "The statistics of Sharpe ratios", *Financial Analysts Journal* 58(4):36-52.
* Young (1991) Calmar; Kestner/Deane Sterling; Burke (1994); Martin & McCann (1989) Ulcer index and
  Martin ratio; Chekhlov, Uryasev & Zabarankin (2005) Conditional Drawdown at Risk,
  *Int. J. Theoretical and Applied Finance* 8(1):13-58; Keating & Shadwick (2002) Omega.

Conventions
-----------
A return series is ``list[float]`` of simple periodic returns, oldest first.  ``periods_per_year``
is 12 for monthly track records.  Drawdowns are measured on the compounded wealth path that starts
at 1.0 (never on summed returns) and are reported as non-negative magnitudes here unless a name
says otherwise.  Statistics that need more data than supplied return ``None`` (as
:mod:`vietquant.analytics` does); malformed input raises ``ValueError``.  Everything is causal
(trailing windows only) except where a docstring says "whole sample".  Reused from
:mod:`vietquant.analytics` rather than re-implemented: ``ulcer_index`` and
``ulcer_performance_index`` (Martin ratio), ``omega_ratio``, ``calmar_ratio``,
``drawdown_records``, ``annualized_return``, ``rolling``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from vietquant import analytics
from vietquant.core.domain import from_ns
from vietquant.numerics.optimize import nelder_mead
from vietquant.stats.acf import acf

__all__ = [
    "DrawdownReport",
    "GLOFit",
    "LoSharpe",
    "MonthlyRow",
    "burke_from_drawdowns",
    "burke_ratio",
    "calmar_36m",
    "cdar",
    "drawdown_depths",
    "drawdown_report",
    "fit_glo",
    "geltner_unsmooth",
    "glo_unsmooth",
    "lo_eta",
    "lo_sharpe",
    "lo_sharpe_bootstrap_se",
    "monthly_return_table",
    "okunev_white_unsmooth",
    "omega_curve",
    "pain_index",
    "pain_ratio",
    "rolling_performance",
    "smoothing_adjusted_sharpe",
    "sterling_ratio",
]

_EPS = 1e-12


# --------------------------------------------------------------------------- validation


def _returns(values: Sequence[float], name: str = "returns", minimum: int = 1) -> list[float]:
    out = [float(v) for v in values]
    if len(out) < minimum:
        raise ValueError(f"{name} needs at least {minimum} observations, got {len(out)}")
    for v in out:
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite")
        if v <= -1.0:
            raise ValueError(f"{name} must be above -1 (simple returns)")
    return out


def _ppy(periods_per_year: int) -> int:
    if not isinstance(periods_per_year, int) or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")
    return periods_per_year


# --------------------------------------------------------------------------- GLO smoothing MLE


@dataclass(frozen=True)
class GLOFit:
    """Getmansky-Lo-Makarov MA(k) smoothing fit.

    ``thetas`` are ``(th0..thk)``, non-negative and summing to 1.  ``ma_coefficients`` are the
    invertible MA coefficients ``(a1..ak)`` of the demeaned observed series
    ``y[t] = e[t] + a1*e[t-1] + ...`` with ``thetas[j] = a_j / (1 + sum(a))`` (``a_0 = 1``).
    ``sigma_eta`` is the innovation standard deviation, ``true_sigma = sigma_eta / th0`` the
    implied standard deviation of the unsmoothed returns.  ``at_bound[j]`` is True when
    ``a_{j+1}`` was driven to the ``>= 0`` boundary.  Whole-sample estimate (look-ahead if used
    to unsmooth earlier dates).
    """

    thetas: tuple[float, ...]
    ma_coefficients: tuple[float, ...]
    mean: float
    sigma_eta: float
    log_likelihood: float
    n_obs: int
    converged: bool
    at_bound: tuple[bool, ...]

    @property
    def smoothing_index(self) -> float:
        """``xi = sum(theta_j**2)`` in ``(0, 1]``; 1 means no smoothing."""
        return math.fsum(t * t for t in self.thetas)

    @property
    def true_sigma(self) -> float:
        """Per-period volatility of the unsmoothed return implied by the fit."""
        return self.sigma_eta / self.thetas[0]


def _schur_cohn_ok(poly: Sequence[float]) -> bool:
    """True if all roots of ``poly[0] + poly[1] z + ...`` lie on or outside the unit circle."""
    a = list(poly)
    a0 = a[0]
    a = [c / a0 for c in a]
    while len(a) > 1:
        k = a[-1]
        if abs(k) > 1.0 + 1e-9:
            return False
        if abs(abs(k) - 1.0) <= 1e-9:
            return True
        a = [(a[j] - k * a[len(a) - 1 - j]) / (1.0 - k * k) for j in range(len(a) - 1)]
    return True


def _ma_profile_nll(
    x: Sequence[float], a: Sequence[float], estimate_mean: bool
) -> tuple[float, float, float]:
    """Exact Gaussian profile negative log-likelihood of an MA(q) with unit-scale innovations.

    Returns ``(nll, mean, sigma2)``; ``sigma2`` and (optionally) the mean are profiled out.
    Banded LDL' factorisation of the Toeplitz autocovariance, O(n q^2).
    """
    n, q = len(x), len(a)
    psi = (1.0, *a)
    gamma = [math.fsum(psi[i] * psi[i + k] for i in range(q + 1 - k)) for k in range(q + 1)]
    d = [0.0] * n
    low: list[list[float]] = [[0.0] * (q + 1) for _ in range(n)]  # low[i][k] = L[i, i-k]
    for i in range(n):
        for k in range(min(i, q), 0, -1):
            j = i - k
            s = gamma[k]
            for m in range(max(0, i - q), j):
                s -= low[i][i - m] * low[j][j - m] * d[m]
            low[i][k] = s / d[j]
        di = gamma[0]
        for m in range(max(0, i - q), i):
            di -= low[i][i - m] ** 2 * d[m]
        if di <= 1e-10:
            return 1e300, 0.0, 1.0
        d[i] = di
    e = [0.0] * n
    z = [0.0] * n
    for i in range(n):
        ei, zi = x[i], 1.0
        for k in range(1, min(i, q) + 1):
            ei -= low[i][k] * e[i - k]
            zi -= low[i][k] * z[i - k]
        e[i], z[i] = ei, zi
    mean = 0.0
    if estimate_mean:
        num = math.fsum(z[i] * e[i] / d[i] for i in range(n))
        den = math.fsum(z[i] * z[i] / d[i] for i in range(n))
        mean = num / den
        e = [e[i] - mean * z[i] for i in range(n)]
    sigma2 = math.fsum(e[i] * e[i] / d[i] for i in range(n)) / n
    if sigma2 <= 0.0:
        return 1e300, mean, sigma2
    nll = 0.5 * (n * math.log(2.0 * math.pi) + n + n * math.log(sigma2))
    nll += 0.5 * math.fsum(math.log(v) for v in d)
    return nll, mean, sigma2


def fit_glo(returns: Sequence[float], order: int = 2, *, estimate_mean: bool = True) -> GLOFit:
    """Fit the Getmansky-Lo-Makarov smoothing profile by exact Gaussian maximum likelihood.

    The demeaned observed series is modelled as an invertible MA(``order``) with non-negative
    coefficients, ``y[t] = e[t] + a1 e[t-1] + ... + ak e[t-k]``; the smoothing weights are the
    normalised ``theta = (1, a1, .., ak) / (1 + sum(a))`` so ``theta >= 0`` and ``sum(theta) = 1``
    (the paper's identification).  Among the MA representations with the same autocovariances the
    invertible one (roots of ``1 + a1 z + ..`` on or outside the unit circle, checked by a
    Schur-Cohn recursion, boundary allowed so equal weights ``theta = 1/(k+1)`` are reachable) is
    the one fitted.  ``estimate_mean=False`` demeans by the sample mean first, which reproduces
    R PerformanceAnalytics ``SmoothingIndex`` (which does not clip refits).

    Optimiser: Nelder-Mead on ``a_i = u_i**2`` from several starts, so the ``>= 0`` constraint is
    exact and a coefficient may reach 0.  Cost is O(n) per likelihood evaluation.  Use at least
    ~60 observations; the estimate is a whole-sample statistic (look-ahead).
    """
    if not isinstance(order, int) or not 1 <= order <= 4:
        raise ValueError("order must be an integer between 1 and 4")
    x = _returns(returns, "returns", minimum=max(12, 3 * order + 3))
    n = len(x)
    sample_mean = math.fsum(x) / n
    series = x if estimate_mean else [v - sample_mean for v in x]
    est = estimate_mean

    def objective(u: list[float]) -> float:
        a = [v * v for v in u]
        if not _schur_cohn_ok([1.0, *a]):
            return 1e300
        return _ma_profile_nll(series, a, est)[0]

    best_u: list[float] | None = None
    best_f = math.inf
    converged = False
    for scale in (0.05, 0.3, 0.7):
        start = [math.sqrt(scale * 0.6**i) for i in range(order)]
        first = nelder_mead(objective, start, step=0.2, tol=1e-12, max_iter=1500)
        second = nelder_mead(objective, first.x, step=0.05, tol=1e-14, max_iter=1500)
        run = second if second.fun < first.fun else first
        if run.fun < best_f - 1e-10:
            best_u, best_f, converged = run.x, run.fun, run.converged
    assert best_u is not None
    # the simplex of the retained start closed within its budget, at a feasible point
    converged = converged and best_f < 1e299
    a = [v * v for v in best_u]
    nll, mean, sigma2 = _ma_profile_nll(series, a, est)
    if not estimate_mean:
        mean = sample_mean
    total = 1.0 + math.fsum(a)
    thetas = tuple(c / total for c in (1.0, *a))
    return GLOFit(
        thetas=thetas,
        ma_coefficients=tuple(a),
        mean=mean,
        sigma_eta=math.sqrt(sigma2),
        log_likelihood=-nll,
        n_obs=n,
        converged=converged,
        at_bound=tuple(c < 1e-6 for c in a),
    )


def glo_unsmooth(returns: Sequence[float], fit: GLOFit) -> list[float]:
    """Invert the GLO smoothing filter: ``R[t] = (R_o[t] - sum_{j>=1} th_j R[t-j]) / th0``.

    Works on the demeaned series with pre-sample true returns equal to the fitted mean, so the
    sample mean is (approximately) preserved and volatility rises by about ``1/sqrt(xi)``.  The
    recursion is stable because the fit is invertible.  Raw returns are never rescaled silently:
    keep both series.  Causal given ``fit`` (``fit`` itself is whole-sample).
    """
    x = _returns(returns, "returns")
    th = fit.thetas
    out: list[float] = []
    y_true: list[float] = []
    for t, v in enumerate(x):
        acc = v - fit.mean
        for j in range(1, len(th)):
            if t - j >= 0:
                acc -= th[j] * y_true[t - j]
        y_true.append(acc / th[0])
        out.append(y_true[-1] + fit.mean)
    return out


def smoothing_adjusted_sharpe(observed_sharpe: float, smoothing_index: float) -> float:
    """GLO correction ``SR_true = SR_obs * sqrt(xi)``; observed Sharpe overstates by ``1/sqrt(xi)``.

    Holds when the mean is unaffected by smoothing and ``sigma_obs = sqrt(xi) * sigma_true``.
    """
    if not 0.0 < smoothing_index <= 1.0:
        raise ValueError("smoothing_index must be in (0, 1]")
    return observed_sharpe * math.sqrt(smoothing_index)


def geltner_unsmooth(returns: Sequence[float], rho: float | None = None) -> list[float]:
    """Geltner (1991) first-order unsmoothing ``r*[t] = (r[t] - c r[t-1]) / (1 - c)``.

    ``c`` defaults to the lag-1 sample autocorrelation (biased estimator, as R ``acf``).  The first
    element is kept as is (R PerformanceAnalytics ``Return.Geltner`` returns NA there).  Mean is
    preserved only approximately; apply preferably to log returns when ``c`` is large because
    simple returns can fall below -100%.  Whole-sample ``c`` unless ``rho`` is supplied.
    """
    x = _returns(returns, "returns", minimum=3)
    c = acf(x, 1)[1] if rho is None else float(rho)
    if not -1.0 < c < 1.0:
        raise ValueError("rho must be in (-1, 1)")
    return [x[0]] + [(x[t] - c * x[t - 1]) / (1.0 - c) for t in range(1, len(x))]


def okunev_white_unsmooth(
    returns: Sequence[float], order: int = 2, iterations: int = 1
) -> list[float]:
    """Okunev-White (2003) higher-order unsmoothing, as restated by Portfolio Optimizer (2024).

    Stage ``i`` (``i = 1..order``) computes the lag-``i`` autocorrelation ``a_i`` and the
    lag-``2i`` autocorrelation ``a_2i`` of the current series and sets
    ``c_i = ((1 + a_2i) +- sqrt((1 + a_2i)^2 - 4 a_i^2)) / (2 a_i)`` (the root with ``|c_i| <= 1``),
    then ``r[t] <- (r[t] - c_i r[t-i]) / (1 - c_i)`` for ``t >= i`` (the lag-``i`` filter removes
    the lag-``i`` autocorrelation; the first ``i`` values pass through).  For AR(1) stage 1
    reduces to Geltner's ``c = rho_1``.  The procedure is approximate; ``iterations > 1`` repeats
    the cascade.
    Requires ``n > 2*order`` and a real discriminant.  Whole-sample.
    """
    if not isinstance(order, int) or order < 1:
        raise ValueError("order must be a positive integer")
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    x = _returns(returns, "returns", minimum=2 * order + 3)
    for _ in range(iterations):
        for i in range(1, order + 1):
            r = acf(x, 2 * i)
            a_i, a_2i = r[i], r[2 * i]
            if abs(a_i) < 1e-12:
                continue
            disc = (1.0 + a_2i) ** 2 - 4.0 * a_i * a_i
            if disc < 0.0:
                raise ValueError("Okunev-White coefficient is complex for these autocorrelations")
            roots = [((1.0 + a_2i) + s * math.sqrt(disc)) / (2.0 * a_i) for s in (-1.0, 1.0)]
            ok = [c for c in roots if abs(c) <= 1.0]
            if not ok:
                raise ValueError("Okunev-White coefficient has no root with |c| <= 1")
            c = min(ok, key=abs)
            x = x[:i] + [(x[t] - c * x[t - i]) / (1.0 - c) for t in range(i, len(x))]
    return x


# --------------------------------------------------------------------------- Lo (2002) Sharpe


def lo_eta(autocorrelations: Sequence[float], q: int) -> float:
    """Lo (2002) aggregation factor ``eta(q) = q / sqrt(q + 2 sum_{k=1}^{q-1} (q-k) rho_k)``.

    ``autocorrelations`` holds ``rho_1 .. rho_{q-1}`` (extra entries are ignored).  For i.i.d.
    returns ``eta(q) = sqrt(q)``.
    """
    if not isinstance(q, int) or q < 2:
        raise ValueError("q must be an integer >= 2")
    if len(autocorrelations) < q - 1:
        raise ValueError(f"autocorrelations needs rho_1..rho_{q - 1}")
    s = math.fsum((q - k) * float(autocorrelations[k - 1]) for k in range(1, q))
    den = q + 2.0 * s
    if den <= 0.0:
        raise ValueError("q + 2*sum((q-k) rho_k) is not positive; the autocorrelations are invalid")
    return q / math.sqrt(den)


@dataclass(frozen=True)
class LoSharpe:
    """Autocorrelation-adjusted annualised Sharpe ratio (Lo 2002).

    ``sharpe_period`` is mean/std of excess returns per period (sample std, ``n-1``); ``naive``
    is ``sqrt(q) * sharpe_period``; ``annualised = eta(q) * sharpe_period``.  ``se`` is the
    asymptotic i.i.d. standard error ``eta(q) * sqrt((1 + SR^2/2)/n)`` treating the
    autocorrelations as known; use :func:`lo_sharpe_bootstrap_se` when that matters.
    """

    sharpe_period: float
    q: int
    eta: float
    annualised: float
    naive: float
    se: float
    autocorrelations: tuple[float, ...]
    n_obs: int


def _excess(returns: list[float], risk_free: float | Sequence[float]) -> list[float]:
    if isinstance(risk_free, int | float):
        return [r - float(risk_free) for r in returns]
    if len(risk_free) != len(returns):
        raise ValueError("risk_free must be a scalar or have the same length as returns")
    return [r - float(f) for r, f in zip(returns, risk_free, strict=True)]


def lo_sharpe(
    returns: Sequence[float], q: int = 12, risk_free: float | Sequence[float] = 0.0
) -> LoSharpe:
    """Lo (2002) annualised Sharpe: ``SR(q) = eta(q) * SR`` with sample autocorrelations.

    ``q`` is the number of periods per year (12 monthly).  ``risk_free`` is a per-period rate or a
    matching sequence.  Autocorrelations are the biased ACF (denominator ``sum (x-mean)^2``) of
    the excess returns up to lag ``q-1``; needs ``n > q``.  Whole-sample estimator.
    """
    x = _returns(returns, "returns", minimum=max(3, q + 1))
    ex = _excess(x, risk_free)
    n = len(ex)
    mean = math.fsum(ex) / n
    var = math.fsum((v - mean) ** 2 for v in ex) / (n - 1)
    if var <= 0.0:
        raise ValueError("returns have zero variance")
    sr = mean / math.sqrt(var)
    rho = acf(ex, q - 1)[1:]
    eta = lo_eta(rho, q)
    se = eta * math.sqrt((1.0 + 0.5 * sr * sr) / n)
    return LoSharpe(sr, q, eta, eta * sr, math.sqrt(q) * sr, se, tuple(rho), n)


def lo_sharpe_bootstrap_se(
    returns: Sequence[float],
    q: int = 12,
    risk_free: float | Sequence[float] = 0.0,
    *,
    n_boot: int = 300,
    block_length: int = 6,
    seed: int = 0,
) -> float:
    """Moving-block bootstrap standard error of the Lo-adjusted Sharpe ratio (seeded)."""
    x = _returns(returns, "returns", minimum=max(3, q + 1))
    ex = _excess(x, risk_free)
    n = len(ex)
    if not 1 <= block_length <= n:
        raise ValueError("block_length must be in [1, len(returns)]")
    if n_boot < 2:
        raise ValueError("n_boot must be at least 2")
    rng = random.Random(seed)
    vals: list[float] = []
    n_blocks = -(-n // block_length)
    for _ in range(n_boot):
        sample: list[float] = []
        for _b in range(n_blocks):
            s = rng.randrange(0, n - block_length + 1)
            sample.extend(ex[s : s + block_length])
        sample = sample[:n]
        try:
            vals.append(lo_sharpe([v for v in sample], q).annualised)
        except ValueError:
            continue
    if len(vals) < 2:
        raise ValueError("bootstrap produced fewer than two valid replications")
    m = math.fsum(vals) / len(vals)
    return math.sqrt(math.fsum((v - m) ** 2 for v in vals) / (len(vals) - 1))


# --------------------------------------------------------------------------- drawdown family


def drawdown_depths(returns: Sequence[float], include_start: bool = False) -> list[float]:
    """Drawdown magnitudes ``>= 0`` of the compounded wealth path after each return.

    ``include_start=True`` prepends the implicit starting point (drawdown 0), which gives the
    price-path convention (``n+1`` points for ``n`` returns).
    """
    x = _returns(returns)
    dd = [-d for d in analytics.drawdown_series(analytics.equity_from_returns(x))]
    return dd if include_start else dd[1:]


def pain_index(returns: Sequence[float], include_start: bool = False) -> float:
    """Pain index: mean drawdown magnitude, as a fraction (R ``PainIndex``)."""
    dd = drawdown_depths(returns, include_start)
    return math.fsum(dd) / len(dd)


def _cagr(returns: list[float], periods_per_year: int) -> float:
    value = analytics.annualized_return(returns, periods_per_year)
    assert value is not None
    return value


def pain_ratio(
    returns: Sequence[float], periods_per_year: int = 12, risk_free: float = 0.0
) -> float | None:
    """``(CAGR - risk_free) / pain index`` (``risk_free`` annual); ``None`` without drawdown."""
    x = _returns(returns)
    pain = pain_index(x)
    if pain <= _EPS:
        return None
    return (_cagr(x, _ppy(periods_per_year)) - risk_free) / pain


def cdar(returns: Sequence[float], alpha: float = 0.95, include_start: bool = False) -> float:
    """Conditional Drawdown at Risk (Chekhlov-Uryasev-Zabarankin), a magnitude ``>= 0``.

    Average of the worst ``(1 - alpha)`` share of the per-period drawdowns, with a fractional
    weight on the boundary observation so that ``n*(1-alpha)`` need not be an integer (the exact
    Rockafellar-Uryasev tail mean).  ``alpha=0`` is the average drawdown over all periods; ``alpha``
    near 1 tends to the maximum drawdown.
    """
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    dd = sorted(drawdown_depths(returns, include_start), reverse=True)
    n = len(dd)
    k = n * (1.0 - alpha)
    if abs(k - round(k)) < 1e-9:
        k = float(round(k))
    whole = int(math.floor(k))
    total = math.fsum(dd[:whole])
    if whole < n:
        total += (k - whole) * dd[whole]
    return total / k


def omega_curve(returns: Sequence[float], thresholds: Sequence[float]) -> list[float | None]:
    """Omega ratio ``E[(R-L)+]/E[(L-R)+]`` at each per-period threshold ``L``.

    Uses :func:`vietquant.analytics.omega_ratio` (``None`` when no return is below ``L``).
    """
    x = _returns(returns)
    return [analytics.omega_ratio(x, float(t)) for t in thresholds]


def calmar_36m(
    returns: Sequence[float], periods_per_year: int = 12, window: int | None = None
) -> float | None:
    """Calmar ratio (Young 1991) over the trailing ``window`` periods: by default the last
    3 years, ``3 * periods_per_year`` periods (36 months of monthly returns).

    CAGR of the window divided by its maximum drawdown magnitude, via
    :func:`vietquant.analytics.calmar_ratio`.  ``None`` if fewer than ``window`` returns or no
    drawdown in the window.
    """
    x = _returns(returns)
    if window is None:
        window = 3 * _ppy(periods_per_year)
    if window < 2:
        raise ValueError("window must be at least 2")
    if len(x) < window:
        return None
    return analytics.calmar_ratio(x[-window:], _ppy(periods_per_year))


SterlingVariant = Literal["max_drawdown", "average_annual"]


def sterling_ratio(
    returns: Sequence[float],
    periods_per_year: int = 12,
    *,
    variant: SterlingVariant = "max_drawdown",
    constant: float = 0.10,
    years: int | None = 3,
    risk_free: float = 0.0,
) -> float | None:
    """Sterling ratio, ``(CAGR - risk_free) / (D + constant)`` with the 10% constant by default.

    ``variant="max_drawdown"`` uses the whole-sample CAGR and maximum drawdown for ``D`` (R
    PerformanceAnalytics ``SterlingRatio``).  ``variant="average_annual"`` is the original
    Deane Sterling: ``D`` is the mean of the maximum drawdowns of the last ``years`` blocks of
    ``periods_per_year`` consecutive returns (blocks counted back from the end, each measured from
    its own starting wealth; ``years=None`` uses every complete block), and the CAGR is taken over
    the same blocks.  ``constant`` is a fraction.
    """
    x = _returns(returns)
    ppy = _ppy(periods_per_year)
    if constant < 0.0:
        raise ValueError("constant must be non-negative")
    if variant == "max_drawdown":
        depth = max(drawdown_depths(x))
        cagr = _cagr(x, ppy)
    elif variant == "average_annual":
        n_blocks = len(x) // ppy
        if n_blocks < 1:
            return None
        if years is not None:
            if years < 1:
                raise ValueError("years must be positive")
            n_blocks = min(n_blocks, years)
        blocks = [x[len(x) - (b + 1) * ppy : len(x) - b * ppy] for b in range(n_blocks)]
        depth = math.fsum(max(drawdown_depths(b)) for b in blocks) / n_blocks
        cagr = _cagr(x[len(x) - n_blocks * ppy :], ppy)
    else:
        raise ValueError("variant must be 'max_drawdown' or 'average_annual'")
    denom = depth + constant
    if denom <= _EPS:
        return None
    return (cagr - risk_free) / denom


BurkeVariant = Literal["classic", "rms", "modified"]


def burke_ratio(
    returns: Sequence[float],
    periods_per_year: int = 12,
    *,
    variant: BurkeVariant = "classic",
    risk_free: float = 0.0,
    n_drawdowns: int | None = None,
) -> float | None:
    """Burke ratio on peak-to-recovery drawdown episodes (``analytics.drawdown_records``).

    With drawdown depths ``D_j`` (fractions) of the ``n_drawdowns`` deepest episodes (default all)
    and numerator ``CAGR - risk_free``:

    * ``classic``  - ``num / sqrt(sum D_j^2)``;
    * ``rms``      - ``num / sqrt(sum D_j^2 / n_d)`` (root-mean-square variant);
    * ``modified`` - ``classic * sqrt(n_obs)`` (as R ``BurkeRatio(modified=TRUE)``).

    ``None`` if there is no drawdown.  R ``BurkeRatio`` defines a drawdown as a run of consecutive
    negative returns (closed by the next positive return, recovered or not) and takes its
    compounded loss; it coincides with ``classic`` when every loss is recovered by the next gain.
    """
    x = _returns(returns)
    equity = analytics.equity_from_returns(x)
    depths = sorted((-d.depth for d in analytics.drawdown_records(equity)), reverse=True)
    if n_drawdowns is not None:
        if n_drawdowns < 1:
            raise ValueError("n_drawdowns must be positive")
        depths = depths[:n_drawdowns]
    num = _cagr(x, _ppy(periods_per_year)) - risk_free
    return burke_from_drawdowns(num, depths, variant, len(x))


def burke_from_drawdowns(
    excess_return: float, depths: Sequence[float], variant: BurkeVariant = "classic", n_obs: int = 1
) -> float | None:
    """Burke ratio from explicit drawdown depths (fractions, ``>= 0``); see :func:`burke_ratio`.

    ``excess_return`` is the annual return less the risk-free rate; ``n_obs`` only enters the
    ``modified`` variant (``* sqrt(n_obs)``).
    """
    if not depths:
        return None
    ss = math.fsum(d * d for d in depths)
    if ss <= 0.0:
        return None
    if variant == "classic":
        return excess_return / math.sqrt(ss)
    if variant == "rms":
        return excess_return / math.sqrt(ss / len(depths))
    if variant == "modified":
        return excess_return / math.sqrt(ss) * math.sqrt(n_obs)
    raise ValueError("variant must be 'classic', 'rms' or 'modified'")


@dataclass(frozen=True)
class DrawdownReport:
    """Named drawdown-family statistics of one track record (annual rates, fractions)."""

    cagr: float
    max_drawdown: float
    calmar: float | None
    calmar_36m: float | None
    sterling_max_drawdown: float | None
    sterling_average_annual: float | None
    burke_classic: float | None
    burke_rms: float | None
    ulcer_index: float
    martin_ratio: float | None
    pain_index: float
    pain_ratio: float | None
    cdar: float
    cdar_alpha: float
    omega: float | None


def drawdown_report(
    returns: Sequence[float],
    periods_per_year: int = 12,
    *,
    risk_free: float = 0.0,
    cdar_alpha: float = 0.95,
    omega_threshold: float = 0.0,
) -> DrawdownReport:
    """Compute every named drawdown variant once (see the individual functions).

    ``risk_free`` is an annual rate used by Sterling, Burke, Martin and Pain; Calmar follows
    ``analytics.calmar_ratio`` (no risk-free); ``omega_threshold`` is per period.
    """
    x = _returns(returns, minimum=2)
    ppy = _ppy(periods_per_year)
    ulcer = analytics.ulcer_index(x)
    assert ulcer is not None
    return DrawdownReport(
        cagr=_cagr(x, ppy),
        max_drawdown=max(drawdown_depths(x)),
        calmar=analytics.calmar_ratio(x, ppy),
        calmar_36m=calmar_36m(x, ppy),
        sterling_max_drawdown=sterling_ratio(x, ppy, risk_free=risk_free),
        sterling_average_annual=sterling_ratio(
            x, ppy, variant="average_annual", risk_free=risk_free
        ),
        burke_classic=burke_ratio(x, ppy, risk_free=risk_free),
        burke_rms=burke_ratio(x, ppy, variant="rms", risk_free=risk_free),
        ulcer_index=ulcer,
        martin_ratio=analytics.ulcer_performance_index(x, ppy, risk_free),
        pain_index=pain_index(x),
        pain_ratio=pain_ratio(x, ppy, risk_free),
        cdar=cdar(x, cdar_alpha),
        cdar_alpha=cdar_alpha,
        omega=analytics.omega_ratio(x, omega_threshold),
    )


# --------------------------------------------------------------------------- rolling statistics


def rolling_performance(
    returns: Sequence[float],
    window: int,
    periods_per_year: int = 12,
    risk_free: float = 0.0,
    extra: Mapping[str, Callable[[Sequence[float]], float | None]] | None = None,
) -> dict[str, list[float | None]]:
    """Trailing-window statistics aligned with ``returns`` (``None`` for the first ``window-1``).

    Keys: ``annual_return`` (geometric), ``volatility``, ``sharpe`` (``risk_free`` annual, split
    evenly across periods), ``max_drawdown`` (magnitude), plus any ``extra`` name -> function of a
    window.  The value at ``t`` uses ``returns[t-window+1 .. t]`` only (causal).
    """
    x = _returns(returns)
    ppy = _ppy(periods_per_year)
    if window < 2:
        raise ValueError("window must be at least 2")
    out: dict[str, list[float | None]] = {
        "annual_return": analytics.rolling(
            x, window, lambda w: analytics.annualized_return(w, ppy)
        ),
        "volatility": analytics.rolling(
            x, window, lambda w: analytics.annualized_volatility(w, ppy)
        ),
        "sharpe": analytics.rolling_sharpe(x, window, ppy, risk_free),
        "max_drawdown": analytics.rolling(x, window, lambda w: max(drawdown_depths(w))),
    }
    for name, fn in (extra or {}).items():
        if name in out:
            raise ValueError(f"extra name {name!r} collides with a built-in statistic")
        out[name] = analytics.rolling(x, window, fn)
    return out


# --------------------------------------------------------------------------- monthly table


@dataclass(frozen=True)
class MonthlyRow:
    """One calendar year of an HFRI-style monthly table.

    ``months[0]`` is January; ``None`` marks a month without observations.  ``year_total`` is the
    compounded return of the observed months (YTD for the last year).
    """

    year: int
    months: tuple[float | None, ...]
    year_total: float


def _year_month(stamp: int | date | datetime) -> tuple[int, int]:
    if isinstance(stamp, datetime):
        return stamp.year, stamp.month
    if isinstance(stamp, date):
        return stamp.year, stamp.month
    if isinstance(stamp, int) and not isinstance(stamp, bool):
        moment = from_ns(stamp)
        return moment.year, moment.month
    raise ValueError("timestamps must be UTC nanosecond ints, dates or datetimes")


def monthly_return_table(
    timestamps: Sequence[int | date | datetime], returns: Sequence[float]
) -> list[MonthlyRow]:
    """Year x month table of compounded returns from a return series (Jan..Dec plus year total).

    Observations are grouped by calendar month (UTC for nanosecond timestamps); several returns
    in one month (daily data) compound.  Timestamps must be non-decreasing.  Complements
    :func:`vietquant.analytics.monthly_returns`, which works from an equity curve and returns a
    flat list.
    """
    x = _returns(returns)
    if len(timestamps) != len(x):
        raise ValueError("timestamps and returns must have equal length")
    cells: dict[tuple[int, int], float] = {}
    last: tuple[int, int] | None = None
    for stamp, r in zip(timestamps, x, strict=True):
        key = _year_month(stamp)
        if last is not None and key < last:
            raise ValueError("timestamps must be non-decreasing")
        last = key
        cells[key] = (1.0 + cells[key]) * (1.0 + r) - 1.0 if key in cells else r
    rows: list[MonthlyRow] = []
    for year in sorted({k[0] for k in cells}):
        months = tuple(cells.get((year, m)) for m in range(1, 13))
        total = 1.0
        for v in months:
            if v is not None:
                total *= 1.0 + v
        rows.append(MonthlyRow(year, months, total - 1.0))
    return rows
