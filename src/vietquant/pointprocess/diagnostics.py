"""Goodness of fit for point-process models: time rescaling, KS against Exp(1), Ljung-Box.

Time-rescaling theorem (Meyer 1971; Papangelou 1972; Brown, Barbieri, Ventura, Kass and Frank
2002): if event times ``t_i`` follow a point process with compensator ``Lambda``, the rescaled
waiting times ``tau_i = Lambda(t_i) - Lambda(t_{i-1})`` are i.i.d. Exp(1).  Departures show up in
the Kolmogorov-Smirnov distance to Exp(1), in a Q-Q plot and in the autocorrelation of ``tau``
(Ljung-Box).

KS p-value.  For ``n <= 140`` the exact finite-sample Kolmogorov distribution of Marsaglia, Tsang
and Wang (2003) (matrix power, exact for any ``n``) is used when ``n D^2 <= 3``; deeper in the
tail the exact one-sided Birnbaum-Tingey (1951) formula is doubled.  For ``n > 140`` the
asymptotic Kolmogorov series with Stephens' (1970) correction ``sqrt(n) + 0.12 + 0.11/sqrt(n)``
is used.  When the model parameters were estimated from the same data the plain KS p-value is
conservative (too large); :func:`bootstrap_ks_pvalue` refits the model on parametric bootstrap
samples (Lilliefors-type correction) and is the honest test.

Everything here uses the whole sample (diagnostics, not signals); times in the model's unit.

References:
    Meyer (1971), Demonstration simplifiee d'un theoreme de Knight (Seminaire de Probabilites V,
    191-195).
    Ogata (1988), JASA 83, 9-27, doi:10.1080/01621459.1988.10478560.
    Brown et al. (2002), Neural Computation 14, 325-346, doi:10.1162/08997660252741149.
    Marsaglia, Tsang and Wang (2003), J. Stat. Software 8(18), doi:10.18637/jss.v008.i18.
    Birnbaum and Tingey (1951), Ann. Math. Statist. 22, 592-596, doi:10.1214/aoms/1177729550.
    Stephens (1970), J. R. Stat. Soc. B 32, 115-122.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.pointprocess.hawkes import (
    ExpHawkes,
    HawkesFit,
    Model,
    _check_times,
    compensator_increments,
    fit_exp_mle,
    simulate_exact,
)
from vietquant.pointprocess.multivariate import MultiHawkes, MultiHawkesFit, rescaled_waiting_times
from vietquant.stats import ljung_box
from vietquant.tables import Table

_EXACT_MAX_N = 140


# ------------------------------------------------------------------------ KS distribution
def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    bt = list(zip(*b, strict=True))
    return [[sum(x * y for x, y in zip(row, col, strict=True)) for col in bt] for row in a]


def _mat_power(a: list[list[float]], n: int, centre: int) -> tuple[list[list[float]], int]:
    if n == 1:
        return a, 0
    half, e_half = _mat_power(a, n // 2, centre)
    b = _matmul(half, half)
    e_b = 2 * e_half
    if n % 2 == 1:
        b = _matmul(a, b)
    if b[centre][centre] > 1e140:
        b = [[v * 1e-140 for v in row] for row in b]
        e_b += 140
    return b, e_b


def kolmogorov_cdf_exact(n: int, d: float) -> float:
    """Exact ``P(D_n < d)`` for the two-sided KS statistic (Marsaglia-Tsang-Wang 2003).

    Intended for moderate ``n D`` (matrix size ``2 floor(n d) + 1``); ``0 < d < 1``.
    """
    if n < 1:
        raise ValueError("n must be positive")
    if not 0.0 < d < 1.0:
        raise ValueError("d must be in (0, 1)")
    nd = n * d
    k = int(nd) + 1
    m = 2 * k - 1
    h = k - nd
    mat = [[1.0 if i - j + 1 >= 0 else 0.0 for j in range(m)] for i in range(m)]
    for i in range(m):
        mat[i][0] -= h ** (i + 1)
        mat[m - 1][i] -= h ** (m - i)
    if 2.0 * h - 1.0 > 0.0:
        mat[m - 1][0] += (2.0 * h - 1.0) ** m
    for i in range(m):
        for j in range(m):
            if i - j + 1 > 0:
                for g in range(1, i - j + 2):
                    mat[i][j] /= g
    q, e_q = _mat_power(mat, n, k - 1)
    s = q[k - 1][k - 1]
    for i in range(1, n + 1):
        s = s * i / n
        if s < 1e-140:
            s *= 1e140
            e_q -= 140
    return s * 10.0**e_q


def _birnbaum_tingey_upper(n: int, d: float) -> float:
    """Exact one-sided ``P(D_n^+ >= d)``."""
    total = 0.0
    for j in range(int(math.floor(n * (1.0 - d))) + 1):
        log_c = math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
        a = 1.0 - d - j / n
        b = d + j / n
        if a <= 0.0:
            continue
        total += math.exp(log_c + (n - j) * math.log(a) + (j - 1) * math.log(b))
    return d * total


def _kolmogorov_sf_asymptotic(x: float) -> float:
    if x < 0.27:
        return 1.0
    s = 0.0
    for k in range(1, 200):
        term = math.exp(-2.0 * k * k * x * x)
        s += term if k % 2 == 1 else -term
        if term < 1e-18:
            break
    return min(1.0, max(0.0, 2.0 * s))


def ks_pvalue(n: int, statistic: float) -> tuple[float, str]:
    """Two-sided KS p-value ``P(D_n >= statistic)`` and the method used.

    Method ``"exact"`` (MTW 2003), ``"exact-tail"`` (doubled exact one-sided, ``n <= 140``,
    ``n D^2 > 3``) or ``"asymptotic"`` (Kolmogorov series with Stephens' correction).
    """
    if n < 1:
        raise ValueError("n must be positive")
    d = statistic
    if not 0.0 <= d <= 1.0:
        raise ValueError("statistic must be in [0, 1]")
    if d == 0.0:
        return 1.0, "exact"
    if d >= 1.0:
        return 0.0, "exact"
    if n <= _EXACT_MAX_N:
        if n * d * d <= 3.0:
            return max(0.0, min(1.0, 1.0 - kolmogorov_cdf_exact(n, d))), "exact"
        return min(1.0, 2.0 * _birnbaum_tingey_upper(n, d)), "exact-tail"
    root = math.sqrt(n)
    return _kolmogorov_sf_asymptotic((root + 0.12 + 0.11 / root) * d), "asymptotic"


@dataclass(frozen=True, slots=True)
class KSResult:
    """KS distance of residuals to Exp(1): ``statistic``, ``p_value``, sample size, method."""

    statistic: float
    p_value: float
    n: int
    method: str


def ks_exp1(residuals: Sequence[float]) -> KSResult:
    """KS test of ``residuals`` against the unit exponential distribution.

    ``D = max_i max(i/n - F(x_(i)), F(x_(i)) - (i-1)/n)`` with ``F(x) = 1 - e^{-x}``.
    """
    x = sorted(float(v) for v in residuals)
    n = len(x)
    if n < 2:
        raise ValueError("need at least 2 residuals")
    if x[0] < 0.0 or any(not math.isfinite(v) for v in x):
        raise ValueError("residuals must be finite and non-negative")
    d = 0.0
    for i, v in enumerate(x, start=1):
        f = -math.expm1(-v)
        d = max(d, i / n - f, f - (i - 1) / n)
    p, method = ks_pvalue(n, d)
    return KSResult(d, p, n, method)


def qq_exp1(residuals: Sequence[float]) -> Table:
    """Q-Q data ``Table(theoretical, empirical)``.

    Theoretical Exp(1) quantiles ``-ln(1 - (i - 0.5)/n)`` against the sorted residuals.
    """
    x = sorted(float(v) for v in residuals)
    n = len(x)
    if n < 1:
        raise ValueError("need at least 1 residual")
    theo = [-math.log(1.0 - (i - 0.5) / n) for i in range(1, n + 1)]
    return Table({"theoretical": theo, "empirical": x}, name="qq_exp1")


# ------------------------------------------------------------------------- residuals
def time_rescaling_residuals(model: Model | HawkesFit, times: Sequence[float]) -> list[float]:
    """Rescaled waiting times ``Lambda(t_i) - Lambda(t_{i-1})`` of a univariate Hawkes model.

    Accepts an :class:`ExpHawkes` / :class:`SumExpHawkes` or a :class:`HawkesFit`.  Exp(1)
    i.i.d. under the true model.  Uses only past events at each time (no look-ahead).
    """
    m = model.model if isinstance(model, HawkesFit) else model
    return compensator_increments(m, times)


def poisson_residuals(times: Sequence[float], horizon: float) -> list[float]:
    """Residuals ``rate * (t_i - t_{i-1})`` of the best Poisson fit (rate ``N / T``)."""
    ts = _check_times(times, horizon, minimum=2)
    rate = len(ts) / horizon
    return compensator_increments(ExpHawkes(rate, 0.0, 1.0), ts)


def multivariate_residuals(
    model: MultiHawkes | MultiHawkesFit, times_by_dim: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Per-type rescaled waiting times of a multivariate Hawkes model (each Exp(1) if true)."""
    m = model.model if isinstance(model, MultiHawkesFit) else model
    return rescaled_waiting_times(m, times_by_dim)


def residual_ljung_box(
    residuals: Sequence[float], lags: int | Sequence[int] = 10, *, model_df: int = 0
) -> Table:
    """Ljung-Box ``Table(lag, q_stat, p_value)`` on rescaled residuals.

    Wraps ``vietquant.stats.ljung_box``.

    Residuals that are i.i.d. give no autocorrelation; rejection means unmodelled clustering.
    ``model_df`` subtracts fitted parameters from the chi-square degrees of freedom.
    """
    return ljung_box(list(residuals), lags, model_df=model_df)


# ------------------------------------------------------------------------- bootstrap
@dataclass(frozen=True, slots=True)
class BootstrapKS:
    """Parametric-bootstrap KS test: ``p_value = (1 + #{D* >= D}) / (1 + B)``."""

    statistic: float
    p_value: float
    n_boot: int
    n_failed: int


def bootstrap_ks_pvalue(
    fit: HawkesFit, times: Sequence[float], *, n_boot: int = 100, seed: int = 0
) -> BootstrapKS:
    """Parametric bootstrap p-value of the KS statistic, refitting on every simulated sample.

    Simulates the fitted exponential model exactly (Dassios-Zhao, empty history, like the
    estimation sample), refits ``(mu, n, beta)`` by MLE started at the fitted values and
    compares KS distances; this accounts for the parameters being estimated from the same data.
    Replicates whose refit fails (fewer than 3 events or no optimum) are counted in
    ``n_failed`` and excluded.  Deterministic given ``seed``.  Cost: ``n_boot`` MLE fits.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    observed = ks_exp1(time_rescaling_residuals(fit, times)).statistic
    rng = random.Random(seed)
    exceed = 0
    ok = 0
    failed = 0
    for _ in range(n_boot):
        sim = simulate_exact(fit.model, fit.horizon, seed=rng.randrange(2**31))
        try:
            refit = fit_exp_mle(sim, fit.horizon, start=(fit.mu, fit.branching, fit.beta))
            stat = ks_exp1(time_rescaling_residuals(refit, sim)).statistic
        except ValueError:
            failed += 1
            continue
        ok += 1
        if stat >= observed:
            exceed += 1
    if ok == 0:
        raise ValueError("every bootstrap replicate failed")
    return BootstrapKS(observed, (1.0 + exceed) / (1.0 + ok), ok, failed)


# ---------------------------------------------------------------------------- reports
@dataclass(frozen=True, slots=True)
class GoodnessOfFit:
    """Time-rescaling goodness of fit: KS, residual moments, Ljung-Box and optional bootstrap."""

    ks: KSResult
    residual_mean: float
    residual_variance: float
    ljung_box: Table
    bootstrap: BootstrapKS | None


def goodness_of_fit(
    model: Model | HawkesFit,
    times: Sequence[float],
    *,
    lags: int = 10,
    model_df: int = 0,
    bootstrap: int = 0,
    seed: int = 0,
) -> GoodnessOfFit:
    """KS + Ljung-Box (+ parametric bootstrap if ``bootstrap > 0``, needs a :class:`HawkesFit`).

    Under a correct model the residual mean and variance are both ~1.  ``lags`` is clamped to
    ``n - 1`` for short samples; fewer than 2 events raise ``ValueError``.
    """
    res = time_rescaling_residuals(model, times)
    n = len(res)
    if n < 2:
        raise ValueError("goodness_of_fit needs at least 2 events")
    if lags < 1:
        raise ValueError("lags must be positive")
    lags = min(lags, n - 1)
    if lags <= model_df:
        raise ValueError("too few events: lags (limited to n - 1) must exceed model_df")
    mean = sum(res) / n
    var = sum((r - mean) ** 2 for r in res) / (n - 1)
    lb = residual_ljung_box(res, lags, model_df=model_df)
    boot = None
    if bootstrap > 0:
        if not isinstance(model, HawkesFit):
            raise ValueError("bootstrap needs a HawkesFit (exponential kernel)")
        boot = bootstrap_ks_pvalue(model, times, n_boot=bootstrap, seed=seed)
    return GoodnessOfFit(ks_exp1(res), mean, var, lb, boot)


@dataclass(frozen=True, slots=True)
class BranchingReport:
    """Criticality summary.

    ``branching`` is ``n`` (univariate) or the spectral radius ``rho(Phi)`` (multivariate);
    ``ci`` is the normal 95% interval (``nan`` without standard errors); ``half_life`` is
    ``ln 2 / beta`` per kernel decay rate; ``endogeneity`` is the share of events that are
    offspring, ``n`` for one type or ``1 - mu_i / lambda_i`` per type; ``status`` is
    ``"subcritical"`` (``< 0.8``), ``"near-critical"`` (``0.8 .. 1``) or ``"non-stationary"``
    (``>= 1`` or the CI upper bound reaches 1 is flagged in ``message``).
    """

    branching: float
    se: float
    ci: tuple[float, float]
    half_life: tuple[float, ...]
    stationary_rate: tuple[float, ...]
    endogeneity: tuple[float, ...]
    status: str
    message: str


def _status(value: float, upper: float) -> tuple[str, str]:
    if value >= 1.0:
        return "non-stationary", "branching >= 1: no stationary regime; E[N(T)] grows exponentially"
    if value >= 0.8:
        return "near-critical", "branching >= 0.8: long clusters, slow EM, fragile estimates"
    if math.isfinite(upper) and upper >= 1.0:
        return "subcritical", "point estimate below 0.8 but the 95% interval reaches 1"
    return "subcritical", "stationary with moderate clustering"


def branching_report(fit: HawkesFit | MultiHawkesFit | Model | MultiHawkes) -> BranchingReport:
    """Branching-ratio / criticality report for a fitted or specified Hawkes model."""
    se = math.nan
    if isinstance(fit, HawkesFit):
        se = fit.se_branching
        model: Model | MultiHawkes = fit.model
    elif isinstance(fit, MultiHawkesFit):
        model = fit.model
    else:
        model = fit
    if isinstance(model, MultiHawkes):
        value = model.spectral_radius
        half = tuple(math.log(2.0) / b for r in model.beta for b in r)
        if value < 1.0:
            lam = model.stationary_intensity
            rate = tuple(lam)
            endo = tuple(1.0 - m / li for m, li in zip(model.mu, lam, strict=True))
        else:
            rate = (math.inf,) * model.dim
            endo = (math.nan,) * model.dim
    else:
        sm = model.as_sumexp()
        value = sm.branching
        half = tuple(math.log(2.0) / b for b in sm.betas)
        rate = (sm.stationary_rate,)
        endo = (value if value < 1.0 else math.nan,)
    ci = (value - 1.96 * se, value + 1.96 * se) if math.isfinite(se) else (math.nan, math.nan)
    status, msg = _status(value, ci[1])
    return BranchingReport(value, se, ci, half, rate, endo, status, msg)


__all__ = [
    "BootstrapKS",
    "BranchingReport",
    "GoodnessOfFit",
    "KSResult",
    "bootstrap_ks_pvalue",
    "branching_report",
    "goodness_of_fit",
    "kolmogorov_cdf_exact",
    "ks_exp1",
    "ks_pvalue",
    "multivariate_residuals",
    "poisson_residuals",
    "qq_exp1",
    "residual_ljung_box",
    "time_rescaling_residuals",
]
