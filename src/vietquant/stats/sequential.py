"""Always-valid sequential inference for live A/B tests, plus fixed-horizon planning.

A fixed-horizon *p*-value is valid only if the sample size was chosen before the data came in.
An operator who watches a live test and stops when it "looks significant" inflates the false
positive rate far above the nominal level.  This module gives inference that stays valid under
continuous monitoring:

* :func:`msprt_t` -- the **mixture sequential probability ratio test** (mSPRT) of a zero mean
  when the variance is *unknown*.  The mixing prior is a normal on the standardised effect and
  the scale is integrated out with the right Haar prior, so the likelihood ratio has a closed
  form and is a test martingale under the null for every variance (Grünwald, de Heide & Koolen,
  "Safe testing", Sec. 4.3, after Lai 1976).  Ville's inequality then gives
  ``P(sup_n Lambda_n >= 1/alpha) <= alpha`` for Gaussian data.  This is what the bot's A/B test
  uses on the paired block differences.
* :func:`msprt_gaussian` -- the mSPRT of Johari, Pekelis & Walsh when the variance is *known*,
  with the normal-mixture confidence sequence of Howard, Ramdas, McAuliffe & Sekhon (their
  Eq. 14), which is the same boundary.
* :func:`msprt_sign` -- a distribution-free variant: a Beta-mixture sign test of a zero
  *median*, with the matching confidence sequence for the median.  It needs no Gaussian shape.

Each returns a :class:`SequentialPath`: at every observation the likelihood ratio, the
**always-valid p-value** ``p_n = min(1, min_{m<=n} 1/Lambda_m)`` (Johari et al., Theorem 1) and
the **confidence sequence**, the running intersection of the sets of means whose test has not
rejected (Johari et al., Proposition 1).  The sequence excludes zero exactly when ``p_n <= alpha``.
Stopping the first time that happens is the mSPRT: a level-``alpha`` test of power one.

Fixed-horizon planning, for the classic one-sample / paired *t*-test:
:func:`power_paired`, :func:`sample_size_paired` and :func:`mde_paired` (exact noncentral *t*,
or the textbook normal approximation ``(z_{1-a/2} + z_{1-b}) * sd / sqrt(n)``), and
:func:`sequential_horizon`, how many observations the mSPRT needs if the effect and the
standard deviation are what they now look like.

Variance reduction and design helpers: :func:`paired_differences` (adjacent randomised blocks,
one of each arm), and CUPED (Deng, Xu, Kohavi & Walker, WSDM 2013) as :func:`cuped_adjust` and the
sequential-safe :func:`cuped_predictable`.

Assumptions, stated plainly.  ``msprt_t`` and ``msprt_gaussian`` assume independent, Gaussian
observations (the block differences of an A/B test are only approximately so; heavy tails
and autocorrelation make the guarantee approximate -- ``msprt_sign`` has no shape assumption
but is less powerful).  Validity is for the stopping rules and the p-value as defined above; it is
not a statement about a model of market impact or about the economics of the effect.  Pure
standard library, deterministic.
"""

from __future__ import annotations

import bisect
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from vietquant.stats._validate import finite_series, open_unit
from vietquant.stats.distributions import t_sf

__all__ = [
    "CupedResult",
    "SequentialPath",
    "cuped_adjust",
    "cuped_predictable",
    "mde_paired",
    "msprt_gaussian",
    "msprt_sign",
    "msprt_t",
    "paired_differences",
    "power_paired",
    "sample_size_paired",
    "sequential_horizon",
    "t_quantile",
    "trimmed_mean",
    "z_quantile",
]

_NORMAL = NormalDist()
_INF = math.inf
_MAX_N = 1_000_000


# -- results ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class SequentialPath:
    """Sequential inference after each of ``len(n)`` observations.

    ``n[i]`` observations were used at step ``i`` (the sign test drops exact ties, so it can be
    smaller than ``i + 1``).  ``estimate`` is the running mean (median for the sign test).
    ``log_lr`` is the log mixture likelihood ratio, ``p_value`` the always-valid p-value (running
    minimum of ``1/Lambda``, capped at 1) and ``lower`` / ``upper`` the confidence sequence at
    level ``1 - alpha`` (``-inf`` / ``inf`` while it is still uninformative).  ``rejected_at`` is
    the first 1-based step with ``p_value <= alpha`` (``None`` if never): where the mSPRT stops.
    """

    method: str
    alpha: float
    n: tuple[int, ...]
    estimate: tuple[float, ...]
    log_lr: tuple[float, ...]
    p_value: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    rejected_at: int | None

    def __len__(self) -> int:
        return len(self.n)

    @property
    def significant(self) -> bool:
        """Whether the sequence has excluded the null by now."""
        return bool(self.p_value) and self.p_value[-1] <= self.alpha

    @property
    def last(self) -> dict[str, float]:
        """The current estimate, p-value and confidence sequence."""
        if not self.n:
            nan = math.nan
            return {"n": 0, "estimate": nan, "p": 1.0, "lower": -_INF, "upper": _INF}
        return {
            "n": self.n[-1],
            "estimate": self.estimate[-1],
            "p": self.p_value[-1],
            "lower": self.lower[-1],
            "upper": self.upper[-1],
        }


def _path(
    method: str,
    alpha: float,
    ns: list[int],
    est: list[float],
    log_lr: list[float],
    lo: list[float],
    hi: list[float],
) -> SequentialPath:
    threshold = math.log(1.0 / alpha)
    p: list[float] = []
    best = 1.0
    rejected: int | None = None
    run_lo, run_hi = -_INF, _INF
    clo: list[float] = []
    chi: list[float] = []
    for i, ll in enumerate(log_lr):
        best = min(best, math.exp(-ll) if ll > 0 else 1.0)
        p.append(best)
        if rejected is None and ll >= threshold:
            rejected = i + 1
        run_lo, run_hi = max(run_lo, lo[i]), min(run_hi, hi[i])
        clo.append(run_lo)
        chi.append(run_hi)
    return SequentialPath(
        method=method,
        alpha=alpha,
        n=tuple(ns),
        estimate=tuple(est),
        log_lr=tuple(log_lr),
        p_value=tuple(p),
        lower=tuple(clo),
        upper=tuple(chi),
        rejected_at=rejected,
    )


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


# -- the mixture SPRT, known variance (Johari et al.; Howard et al. Eq. 14) --------------------


def msprt_gaussian(
    x: Sequence[float],
    *,
    sigma: float,
    tau: float,
    theta0: float = 0.0,
    alpha: float = 0.05,
) -> SequentialPath:
    """mSPRT of ``H0: mean = theta0`` for Gaussian observations with **known** sd ``sigma``.

    The mixing distribution on the mean is ``N(theta0, tau^2)``.  With ``xbar`` the running mean::

        Lambda_n = sqrt(s2 / (s2 + n t2)) * exp(n^2 t2 (xbar - theta0)^2 / (2 s2 (s2 + n t2)))

    (``s2 = sigma^2``, ``t2 = tau^2``; Johari, Pekelis & Walsh, Eq. 7 with a normal mixture).
    The confidence sequence at step ``n`` is ``xbar +- r_n`` with

        r_n = sqrt( (n + s2/t2) / n^2 * s2 * ln((1 + n t2 / s2) / alpha^2) )

    which is Howard et al.'s two-sided normal-mixture boundary (their Eq. 14 with variance
    process ``n s2`` and ``rho = s2/t2``).  Johari et al. show the mixing variance is best matched
    to the prior variance of the effects you expect.
    """
    sigma = _positive(sigma, "sigma")
    tau = _positive(tau, "tau")
    alpha = open_unit(alpha, "alpha")
    data = finite_series(x, "x", minimum=0)
    s2, t2 = sigma * sigma, tau * tau
    ns: list[int] = []
    est: list[float] = []
    log_lr: list[float] = []
    lo: list[float] = []
    hi: list[float] = []
    total = 0.0
    for n, value in enumerate(data, start=1):
        total += value
        mean = total / n
        dev = mean - theta0
        v = s2 + n * t2
        ll = 0.5 * math.log(s2 / v) + n * n * t2 * dev * dev / (2.0 * s2 * v)
        radius = math.sqrt((n + s2 / t2) / (n * n) * s2 * math.log((1.0 + n * t2 / s2) / alpha**2))
        ns.append(n)
        est.append(mean)
        log_lr.append(ll)
        lo.append(mean - radius)
        hi.append(mean + radius)
    return _path("msprt_gaussian", alpha, ns, est, log_lr, lo, hi)


# -- the mixture SPRT, unknown variance (right Haar prior on the scale) ----------------------


def _t_log_lr(n: int, dev2: float, v: float, tau2: float) -> float:
    """``ln Lambda_n`` of the unknown-variance mSPRT from ``n``, ``(xbar - theta0)^2``, and the
    biased sample variance ``v`` (divisor ``n``).  Zero for ``n < 2``: one observation says
    nothing about an effect measured in units of an unknown sd."""
    if n < 2:
        return 0.0
    c = 1.0 + n * tau2
    scale = v + dev2
    r = tau2 * n * dev2 / (c * scale) if scale > 0 else 0.0
    return -0.5 * math.log(c) - 0.5 * n * math.log1p(-r)


def _t_radius(n: int, v: float, tau2: float, alpha: float) -> float:
    """Half-width of the set of means ``theta0`` the mSPRT has not rejected at step ``n``
    (``inf`` while the sequence is uninformative)."""
    if n < 2:
        return _INF
    c = 1.0 + n * tau2
    k = math.exp((math.log(c) - 2.0 * math.log(alpha)) / n)
    if k >= c:
        return _INF
    return math.sqrt(v * (k - 1.0) / (1.0 - k / c))


def msprt_t(
    x: Sequence[float],
    *,
    tau: float = 0.5,
    theta0: float = 0.0,
    alpha: float = 0.05,
) -> SequentialPath:
    """mSPRT of ``H0: mean = theta0`` for Gaussian observations with **unknown** variance.

    The effect ``delta = (mean - theta0) / sd`` is given the mixing prior ``N(0, tau^2)`` and the
    scale the right Haar prior ``1/sigma`` in both hypotheses.  Integrating both out::

        Lambda_n = (1 + n t2)^(-1/2) * [ Q / (Q - t2 S^2 / (1 + n t2)) ]^(n/2)

    with ``Q = sum (x_i - theta0)^2``, ``S = sum (x_i - theta0)`` and ``t2 = tau^2``.  It is the
    likelihood ratio of the data with the scale divided out, so it is a nonnegative martingale
    under ``H0`` for *every* sd (Grünwald, de Heide & Koolen, "Safe testing", Sec. 4.3, where Lai
    1976 is credited with the construction for other priors on the effect),
    and ``P(sup_n Lambda_n >= 1/alpha) <= alpha`` for Gaussian data (Ville).  The confidence
    sequence inverts the test: the set of ``theta0`` with ``Lambda_n(theta0) < 1/alpha`` is
    ``xbar +- r_n`` with ``r_n^2 = v (K - 1) / (1 - K / c)`` where ``v`` is the divisor-``n``
    variance, ``c = 1 + n t2`` and ``K = (sqrt(c)/alpha)^(2/n)`` (the whole line while ``K >= c``).

    ``tau`` is the prior sd of the effect in units of the block-difference sd; the default 0.5
    puts most of the prior weight on effects between 0.1 and 1 sd.  Johari et al. find a mixing
    variance within an order of magnitude of the true one costs little.  The first observation
    carries no information (``Lambda_1 = 1``).
    """
    tau = _positive(tau, "tau")
    alpha = open_unit(alpha, "alpha")
    data = finite_series(x, "x", minimum=0)
    t2 = tau * tau
    ns: list[int] = []
    est: list[float] = []
    log_lr: list[float] = []
    lo: list[float] = []
    hi: list[float] = []
    mean = 0.0
    m2 = 0.0
    for n, value in enumerate(data, start=1):
        delta = value - mean
        mean += delta / n
        m2 += delta * (value - mean)
        v = m2 / n
        dev = mean - theta0
        ns.append(n)
        est.append(mean)
        log_lr.append(_t_log_lr(n, dev * dev, v, t2))
        radius = _t_radius(n, v, t2, alpha)
        lo.append(mean - radius)
        hi.append(mean + radius)
    return _path("msprt_t", alpha, ns, est, log_lr, lo, hi)


def sequential_horizon(
    effect: float,
    sd: float,
    *,
    tau: float = 0.5,
    alpha: float = 0.05,
    start: int = 2,
    max_n: int = 100_000,
) -> int | None:
    """Smallest ``n >= start`` at which :func:`msprt_t` would reject if the running mean were
    ``effect`` and the sample sd ``sd`` (a plug-in forecast of the stopping time, not a power
    statement).  ``None`` if it does not within ``max_n``."""
    if not math.isfinite(effect) or effect == 0.0:
        return None
    sd = _positive(sd, "sd")
    tau = _positive(tau, "tau")
    alpha = open_unit(alpha, "alpha")
    threshold = math.log(1.0 / alpha)
    t2 = tau * tau
    dev2 = effect * effect
    for n in range(max(2, start), max_n + 1):
        v = sd * sd * (n - 1) / n
        if _t_log_lr(n, dev2, v, t2) >= threshold:
            return n
    return None


# -- a distribution-free variant: sign test with a Beta mixture ------------------------------


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _sign_log_lr(m: int, k: int, prior: float) -> float:
    """``ln`` of the Beta(prior, prior)-mixture likelihood ratio of ``k`` positives out of ``m``
    against probability 1/2."""
    return _log_beta(prior + k, prior + m - k) - _log_beta(prior, prior) + m * math.log(2.0)


def msprt_sign(
    x: Sequence[float],
    *,
    theta0: float = 0.0,
    alpha: float = 0.05,
    prior: float = 1.0,
) -> SequentialPath:
    """Distribution-free always-valid test of ``H0: median = theta0``.

    Each observation above ``theta0`` is a success of a Bernoulli(``p``) and ``H0`` says
    ``p = 1/2``.  The mixture over ``p ~ Beta(prior, prior)`` gives the likelihood ratio
    ``B(prior + k, prior + m - k) / B(prior, prior) * 2^m`` of ``k`` successes in ``m`` trials, a
    test martingale under ``H0`` whatever the shape of the data (observations equal to ``theta0``
    are dropped).  The confidence sequence for the median is the running intersection, over
    steps, of the order-statistic intervals whose sign count has not been rejected; it is a closed
    interval and can be conservative when values tie.  ``estimate`` is the running median.
    """
    alpha = open_unit(alpha, "alpha")
    prior = _positive(prior, "prior")
    data = finite_series(x, "x", minimum=0)
    threshold = math.log(1.0 / alpha)
    ns: list[int] = []
    est: list[float] = []
    log_lr: list[float] = []
    lo: list[float] = []
    hi: list[float] = []
    seen: list[float] = []  # sorted prefix, for the median and the confidence sequence
    positives = 0
    informative = 0
    allowed: dict[int, tuple[int, int]] = {}
    for value in data:
        bisect.insort(seen, value)
        m = len(seen)
        if value > theta0:
            positives += 1
            informative += 1
        elif value < theta0:
            informative += 1
        ns.append(informative)
        est.append(statistics.median(seen))
        log_lr.append(_sign_log_lr(informative, positives, prior) if informative else 0.0)
        # allowed sign counts k (values above the candidate mean) at this prefix size m
        if m not in allowed:
            centre = m // 2
            k1 = k2 = centre
            while k1 > 0 and _sign_log_lr(m, k1 - 1, prior) < threshold:
                k1 -= 1
            while k2 < m and _sign_log_lr(m, k2 + 1, prior) < threshold:
                k2 += 1
            allowed[m] = (k1, k2)
        k1, k2 = allowed[m]
        lo.append(seen[m - k2 - 1] if m - k2 >= 1 else -_INF)
        hi.append(seen[m - k1] if k1 >= 1 else _INF)
    return _path("msprt_sign", alpha, ns, est, log_lr, lo, hi)


# -- fixed-horizon planning ------------------------------------------------------------------


def z_quantile(p: float) -> float:
    """Standard normal quantile."""
    return _NORMAL.inv_cdf(open_unit(p, "p"))


def t_quantile(p: float, df: float) -> float:
    """Student-t quantile by bisection on :func:`vietquant.stats.distributions.t_sf`."""
    p = open_unit(p, "p")
    if not df > 0:
        raise ValueError(f"df must be positive, got {df!r}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_quantile(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_sf(hi, df) > 1.0 - p:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_sf(mid, df) > 1.0 - p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def _noncentral_t_sf(crit: float, df: int, ncp: float) -> float:
    """``P(T > crit)`` for a noncentral t with ``df`` degrees of freedom and noncentrality
    ``ncp``: ``E_V[1 - Phi(crit * sqrt(V / df) - ncp)]`` with ``V ~ chi2(df)``, integrated by
    Simpson's rule in ``w = sqrt(V)`` (which removes the density's singularity at 0)."""
    log_norm = -(df / 2.0 - 1.0) * math.log(2.0) - math.lgamma(df / 2.0)
    w_max = math.sqrt(df + 14.0 * math.sqrt(2.0 * df) + 40.0)
    steps = 800
    h = w_max / steps
    total = 0.0
    for i in range(steps + 1):
        w = i * h
        if w == 0.0:
            density = 0.0 if df > 1 else math.exp(log_norm)
        else:
            density = math.exp(log_norm + (df - 1.0) * math.log(w) - 0.5 * w * w)
        weight = 1 if i in (0, steps) else (4 if i % 2 else 2)
        total += weight * density * (1.0 - _NORMAL.cdf(crit * w / math.sqrt(df) - ncp))
    return total * h / 3.0


def power_paired(
    n: int, delta: float, sd: float, *, alpha: float = 0.05, two_sided: bool = True
) -> float:
    """Power of the fixed-horizon one-sample (paired) *t*-test with ``n`` pairs, true mean
    difference ``delta`` and difference sd ``sd``, by the exact noncentral *t*."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    sd = _positive(sd, "sd")
    alpha = open_unit(alpha, "alpha")
    df = n - 1
    ncp = delta * math.sqrt(n) / sd
    if two_sided:
        crit = t_quantile(1.0 - alpha / 2.0, df)
        return min(1.0, _noncentral_t_sf(crit, df, ncp) + _noncentral_t_sf(crit, df, -ncp))
    crit = t_quantile(1.0 - alpha, df)
    return min(1.0, _noncentral_t_sf(crit, df, ncp))


def sample_size_paired(
    delta: float,
    sd: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    exact: bool = True,
) -> int:
    """Smallest number of pairs whose two-sided *t*-test detects a mean difference ``delta``
    with probability ``power``.  ``exact=False`` is the textbook normal approximation
    ``ceil(((z_{1-a/2} + z_{1-b}) * sd / delta)^2)``."""
    delta = _positive(abs(delta), "delta")
    sd = _positive(sd, "sd")
    alpha = open_unit(alpha, "alpha")
    power = open_unit(power, "power")
    z = z_quantile(1.0 - alpha / 2.0) + z_quantile(power)
    n = max(2, math.ceil((z * sd / delta) ** 2))
    if not exact:
        return n
    # the t-test needs a little more than the normal formula: step up (or down) to the exact
    # smallest n; the normal value is within a few units, so the search is short
    while n > 2 and power_paired(n - 1, delta, sd, alpha=alpha) >= power:
        n -= 1
    while power_paired(n, delta, sd, alpha=alpha) < power:
        n += 1
        if n > _MAX_N:
            raise ValueError("the effect is too small to detect with a realistic sample")
    return n


def mde_paired(
    n: int,
    sd: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    exact: bool = False,
) -> float:
    """Minimum detectable effect of ``n`` pairs: the mean difference a two-sided level-``alpha``
    *t*-test detects with probability ``power``.  The default is the textbook
    ``(z_{1-a/2} + z_{1-b}) * sd / sqrt(n)``; ``exact=True`` solves the noncentral-*t* power
    equation, which is larger for few pairs."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    sd = _positive(sd, "sd")
    alpha = open_unit(alpha, "alpha")
    power = open_unit(power, "power")
    normal = (z_quantile(1.0 - alpha / 2.0) + z_quantile(power)) * sd / math.sqrt(n)
    if not exact:
        return normal
    # power is increasing in delta: regula falsi (Illinois) from a bracket around the normal value
    lo, hi = 0.0, normal * 2.0 + sd
    while power_paired(n, hi, sd, alpha=alpha) < power:
        hi *= 2.0
    f_lo, f_hi = alpha - power, power_paired(n, hi, sd, alpha=alpha) - power
    side = 0
    mid = hi
    for _ in range(60):
        mid = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
        f_mid = power_paired(n, mid, sd, alpha=alpha) - power
        if abs(f_mid) < 1e-7:
            break
        if f_mid > 0:
            hi, f_hi = mid, f_mid
            if side == 1:
                f_lo /= 2.0
            side = 1
        else:
            lo, f_lo = mid, f_mid
            if side == -1:
                f_hi /= 2.0
            side = -1
    return mid


# -- paired blocks, robust location, CUPED ---------------------------------------------------


def paired_differences(values: Sequence[float], arms: Sequence[int]) -> list[float]:
    """Per-pair difference ``value(arm 0) - value(arm 1)`` over adjacent blocks.

    Block ``2k`` and ``2k + 1`` form pair ``k`` and must run one of each arm in either order;
    an unpaired trailing block is ignored.  When the order within a pair is randomised, slow
    drift (a trend in volatility, inventory carried from the previous block) enters the two
    possible differences with opposite signs, so the mean difference is unbiased for the effect.
    ``nan`` values propagate.
    """
    if len(values) != len(arms):
        raise ValueError(f"values and arms differ in length ({len(values)} != {len(arms)})")
    out: list[float] = []
    for k in range(len(values) // 2):
        a, b = arms[2 * k], arms[2 * k + 1]
        if {a, b} != {0, 1}:
            raise ValueError(f"pair {k} must run one block of each arm, got arms {a} and {b}")
        first, second = float(values[2 * k]), float(values[2 * k + 1])
        out.append(first - second if a == 0 else second - first)
    return out


def trimmed_mean(x: Sequence[float], trim: float = 0.1) -> float:
    """Mean after dropping the lowest and highest ``trim`` share (``floor(trim * n)`` each).
    A descriptive robust location: the sequential tests in this module are not about it."""
    if isinstance(trim, bool) or not 0.0 <= trim < 0.5:
        raise ValueError(f"trim must be in [0, 0.5), got {trim!r}")
    data = sorted(finite_series(x, "x", minimum=1))
    cut = int(trim * len(data))
    kept = data[cut : len(data) - cut]
    return sum(kept) / len(kept)


@dataclass(frozen=True)
class CupedResult:
    """The adjusted series, the coefficient and the variance it removed.

    ``variance_ratio`` is ``var(adjusted) / var(y)`` over the data given (``1 - rho^2`` when
    ``theta`` is the fitted coefficient)."""

    adjusted: tuple[float, ...]
    theta: float
    variance_ratio: float


def _sample_var(values: Sequence[float]) -> float:
    return statistics.variance(values) if len(values) > 1 else math.nan


def cuped_adjust(
    y: Sequence[float],
    x: Sequence[float],
    *,
    theta: float | None = None,
    mean_x: float | None = None,
) -> CupedResult:
    """CUPED: ``y_i - theta * (x_i - E[x])``, with the variance-minimising
    ``theta = cov(x, y) / var(x)`` when not given (Deng, Xu, Kohavi & Walker 2013, Eq. 3-5).

    ``x`` must be unaffected by the treatment (a pre-period covariate).  ``mean_x`` is the known
    expectation of ``x``; the default is the sample mean, which leaves the mean of ``y`` unchanged
    and shrinks the spread of each observation (use it to measure the variance reduction).  To
    reduce the variance of an *estimate*, give the true ``mean_x``, for example 0 for a covariate
    that is a randomised difference of two blocks.
    """
    ys = finite_series(y, "y", minimum=2)
    xs = finite_series(x, "x", minimum=2)
    if len(ys) != len(xs):
        raise ValueError(f"y and x differ in length ({len(ys)} != {len(xs)})")
    centre = sum(xs) / len(xs) if mean_x is None else float(mean_x)
    if theta is None:
        ybar = sum(ys) / len(ys)
        sxx = sum((xi - centre) ** 2 for xi in xs)
        sxy = sum((xi - centre) * (yi - ybar) for xi, yi in zip(xs, ys, strict=True))
        theta = sxy / sxx if sxx > 0 else 0.0
    adjusted = tuple(yi - theta * (xi - centre) for xi, yi in zip(xs, ys, strict=True))
    vy = _sample_var(ys)
    ratio = _sample_var(adjusted) / vy if vy > 0 else math.nan
    return CupedResult(adjusted, float(theta), ratio)


def cuped_predictable(y: Sequence[float], x: Sequence[float], *, min_obs: int = 5) -> CupedResult:
    """CUPED for sequential inference: observation ``i`` is adjusted with a coefficient fitted
    only on observations ``0..i-1``, so the adjusted series is still a martingale difference when
    ``E[x_i | past] = 0`` (a randomised difference of covariates).  The coefficient is ``0``
    until ``min_obs`` earlier observations exist.  ``theta`` of the result is the last one used
    and ``variance_ratio`` compares the adjusted with the raw series."""
    ys = finite_series(y, "y", minimum=0)
    xs = finite_series(x, "x", minimum=0)
    if len(ys) != len(xs):
        raise ValueError(f"y and x differ in length ({len(ys)} != {len(xs)})")
    if min_obs < 2:
        raise ValueError("min_obs must be at least 2")
    adjusted: list[float] = []
    sxx = sxy = 0.0
    theta = 0.0
    for i, (yi, xi) in enumerate(zip(ys, xs, strict=True)):
        # E[x] = 0, so cov(x, y) = E[x y]: regress through the origin on the past only
        theta = sxy / sxx if i >= min_obs and sxx > 0 else 0.0
        adjusted.append(yi - theta * xi)
        sxx += xi * xi
        sxy += xi * yi
    vy = _sample_var(ys)
    ratio = _sample_var(adjusted) / vy if len(ys) > 1 and vy > 0 else math.nan
    return CupedResult(tuple(adjusted), theta, ratio)
