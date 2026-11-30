"""Univariate Hawkes processes: exponential and sum-of-exponentials kernels.

Model.  The conditional intensity is ``lambda(t) = mu + sum_{t_i < t} phi(t - t_i)`` with kernel
``phi(s) = sum_k alpha_k exp(-beta_k s)``.  The exponential kernel is the case ``K = 1`` with
branching ratio ``n = alpha / beta`` (the mean number of direct offspring of one event); the
process is stationary iff ``n < 1`` and then ``E[N(T)] ~ mu T / (1 - n)``.  A power-law kernel
``phi(s) = n (eps / tau0) (1 + s / tau0)^(-1-eps)`` is approximated by a geometric grid of
exponentials from the Gamma-mixture identity ``(1+x)^(-1-eps) = 1/Gamma(1+eps) *
int s^eps e^{-s} e^{-s x} ds`` (the construction of Bochud and Challet and of Hardiman, Bercot
and Bouchaud).

Likelihood.  ``log L = sum_i log lambda(t_i) - integral_0^T lambda``; with exponential states
``A_k(t_i) = e^{-beta_k (t_i - t_{i-1})} (1 + A_k(t_{i-1}))`` it is exact and O(n K) (Ozaki 1979)
together with its analytic gradient (the state derivative in ``beta`` follows the same
recursion).  Estimation maximises it with a hand-written BFGS on log / logit transformed
parameters (positivity of ``mu, beta`` and ``0 < n < 1``); standard errors invert the observed
information, a central finite difference of the analytic gradient.  The EM estimator is the
branching-structure EM of Veen and Schoenberg (2008) for the exponential kernel (Lewis and
Mohler 2011 give the same updates).

Simulation.  Ogata (1981) thinning is exact for any kernel here because the intensity only
decays between events; Dassios and Zhao (2013) sample the exponential kernel without
thinning: the next event is the earlier of an immigrant arrival and an offspring arrival
inverted from the closed-form compensator.  Both start from an empty history at time zero;
``burn_in`` simulates ``[-burn_in, T]`` and drops the first part to approximate stationarity.

All times are in the units of the input (seconds if timestamps are seconds); intensities are
per that unit.  Nothing here looks ahead except estimation, which uses the whole sample.

References:
    Hawkes (1971), Biometrika 58, 83-90, doi:10.1093/biomet/58.1.83.
    Ozaki (1979), Ann. Inst. Statist. Math. 31, 145-155, doi:10.1007/BF02480272.
    Ogata (1981), IEEE Trans. Inf. Theory 27, 23-31, doi:10.1109/TIT.1981.1056305.
    Veen and Schoenberg (2008), JASA 103, 614-624, doi:10.1198/016214508000000148.
    Lewis and Mohler (2011), A nonparametric EM algorithm for multiscale Hawkes processes.
    Dassios and Zhao (2013), Electron. Commun. Probab. 18, no. 62, 1-13, doi:10.1214/ECP.v18-2717.
    Bochud and Challet (2007), Quant. Finance 7(6), 585-589, doi:10.1080/14697680701278291.
    Hardiman, Bercot and Bouchaud (2013), Eur. Phys. J. B 86, 442,
    doi:10.1140/epjb/e2013-40107-3.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from vietquant.numerics import LinAlgError, inv

_MAX_EVENTS = 5_000_000


# ---------------------------------------------------------------------------------- models
@dataclass(frozen=True, slots=True)
class ExpHawkes:
    """Exponential-kernel Hawkes process ``lambda = mu + sum alpha e^{-beta (t - t_i)}``.

    ``mu`` baseline rate (events per time unit), ``alpha >= 0`` jump of the intensity per
    event, ``beta > 0`` decay rate (per time unit).  ``alpha = 0`` is a Poisson process.
    """

    mu: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mu) and self.mu > 0.0):
            raise ValueError("mu must be positive and finite")
        if not (math.isfinite(self.alpha) and self.alpha >= 0.0):
            raise ValueError("alpha must be non-negative and finite")
        if not (math.isfinite(self.beta) and self.beta > 0.0):
            raise ValueError("beta must be positive and finite")

    @classmethod
    def from_branching(cls, mu: float, branching: float, beta: float) -> ExpHawkes:
        """Build from ``mu``, branching ratio ``n = alpha / beta`` and ``beta``."""
        return cls(mu, branching * beta, beta)

    @property
    def branching(self) -> float:
        """Branching ratio ``alpha / beta``."""
        return self.alpha / self.beta

    @property
    def stationary_rate(self) -> float:
        """``mu / (1 - n)``, or ``inf`` when ``n >= 1``."""
        n = self.branching
        return self.mu / (1.0 - n) if n < 1.0 else math.inf

    def as_sumexp(self) -> SumExpHawkes:
        return SumExpHawkes(self.mu, (self.alpha,), (self.beta,))


@dataclass(frozen=True, slots=True)
class SumExpHawkes:
    """Hawkes process, kernel ``sum_k alpha_k exp(-beta_k s)`` (``alphas >= 0``, ``betas > 0``)."""

    mu: float
    alphas: tuple[float, ...]
    betas: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "alphas", tuple(float(a) for a in self.alphas))
        object.__setattr__(self, "betas", tuple(float(b) for b in self.betas))
        if not (math.isfinite(self.mu) and self.mu > 0.0):
            raise ValueError("mu must be positive and finite")
        if not self.alphas or len(self.alphas) != len(self.betas):
            raise ValueError("alphas and betas must be non-empty and of equal length")
        if any(not (math.isfinite(a) and a >= 0.0) for a in self.alphas):
            raise ValueError("alphas must be non-negative and finite")
        if any(not (math.isfinite(b) and b > 0.0) for b in self.betas):
            raise ValueError("betas must be positive and finite")

    @property
    def branching(self) -> float:
        """Kernel mass ``sum_k alpha_k / beta_k``."""
        return sum(a / b for a, b in zip(self.alphas, self.betas, strict=True))

    @property
    def stationary_rate(self) -> float:
        n = self.branching
        return self.mu / (1.0 - n) if n < 1.0 else math.inf

    def kernel(self, s: float) -> float:
        """Kernel value ``phi(s)`` for ``s >= 0`` (0 for ``s < 0``)."""
        if s < 0.0:
            return 0.0
        return sum(a * math.exp(-b * s) for a, b in zip(self.alphas, self.betas, strict=True))

    def as_sumexp(self) -> SumExpHawkes:
        return self


Model = ExpHawkes | SumExpHawkes


def powerlaw_hawkes(
    mu: float,
    branching: float,
    tau0: float,
    eps: float,
    *,
    t_min: float | None = None,
    t_max: float | None = None,
    ratio: float = 3.0,
) -> SumExpHawkes:
    """Sum-of-exponentials approximation of ``phi(s) = n (eps/tau0) (1 + s/tau0)^(-1-eps)``.

    Decay rates form a geometric grid ``beta_k = beta_min ratio^k`` covering time scales
    ``[t_min, t_max]`` (defaults ``tau0/50`` and ``1e4 tau0``, time units of ``tau0``); the
    weights are the Gamma-mixture identity discretised on that grid and renormalised so the
    kernel mass is exactly ``branching`` (mass beyond ``t_max`` is therefore redistributed).
    The approximation is good for ``t_min << s << t_max``; see :func:`powerlaw_kernel`.
    """
    if not (0.0 < branching and math.isfinite(branching)):
        raise ValueError("branching must be positive and finite")
    if not (tau0 > 0.0 and eps > 0.0 and ratio > 1.0):
        raise ValueError("tau0 and eps must be positive and ratio > 1")
    lo = tau0 / 50.0 if t_min is None else t_min
    hi = 1e4 * tau0 if t_max is None else t_max
    if not (0.0 < lo < hi):
        raise ValueError("need 0 < t_min < t_max")
    betas, alphas = _powerlaw_terms(branching, tau0, eps, lo, hi, ratio)
    return SumExpHawkes(mu, tuple(alphas), tuple(betas))


def _powerlaw_terms(
    n: float, tau0: float, eps: float, t_min: float, t_max: float, ratio: float
) -> tuple[list[float], list[float]]:
    beta_lo, beta_hi = 1.0 / t_max, 1.0 / t_min
    count = max(2, math.ceil(math.log(beta_hi / beta_lo) / math.log(ratio)) + 1)
    betas = [beta_lo * ratio**k for k in range(count)]
    log_gamma = math.lgamma(1.0 + eps)
    weights = []
    for b in betas:
        s = b * tau0
        w = math.exp(eps * math.log(s) - s - log_gamma) * s * math.log(ratio) * eps / tau0
        weights.append(w)
    mass = sum(w / b for w, b in zip(weights, betas, strict=True))
    if mass <= 0.0:
        raise ValueError("time-scale grid does not cover the kernel; widen t_min/t_max")
    scale = n / mass
    return betas, [w * scale for w in weights]


def powerlaw_kernel(s: float, branching: float, tau0: float, eps: float) -> float:
    """Exact target kernel ``n (eps/tau0) (1 + s/tau0)^(-1-eps)`` (``s >= 0``)."""
    if s < 0.0:
        return 0.0
    return branching * (eps / tau0) * (1.0 + s / tau0) ** (-1.0 - eps)


# ------------------------------------------------------------------------------ validation
def _check_times(times: Sequence[float], horizon: float, *, minimum: int = 1) -> list[float]:
    t = [float(x) for x in times]
    if len(t) < minimum:
        raise ValueError(f"need at least {minimum} event times")
    if not (math.isfinite(horizon) and horizon > 0.0):
        raise ValueError("horizon T must be positive and finite")
    prev = 0.0
    for x in t:
        if not math.isfinite(x) or x < prev:
            raise ValueError("times must be finite, non-negative and non-decreasing")
        prev = x
    if t and t[-1] > horizon:
        raise ValueError("horizon T must be at least the last event time")
    return t


# ----------------------------------------------------------------------- intensity paths
def _states_at(
    times: list[float], betas: Sequence[float], queries: Sequence[float]
) -> list[tuple[int, list[float]]]:
    """``(count, [B_k])`` per query over events strictly before ``t``, ``B = sum e^{-b (t-ti)}``."""
    order = sorted(range(len(queries)), key=queries.__getitem__)
    out: list[tuple[int, list[float]]] = [(0, [])] * len(queries)
    state = [0.0] * len(betas)
    last = 0.0
    idx = 0
    n = len(times)
    for qi in order:
        t = queries[qi]
        while idx < n and times[idx] < t:
            dt = times[idx] - last
            state = [s * math.exp(-b * dt) + 1.0 for s, b in zip(state, betas, strict=True)]
            last = times[idx]
            idx += 1
        out[qi] = (idx, [s * math.exp(-b * (t - last)) for s, b in zip(state, betas, strict=True)])
    return out


def intensity(model: Model, times: Sequence[float], query: Sequence[float]) -> list[float]:
    """Conditional intensity ``lambda(t)`` (per time unit) at each query time.

    Uses only events strictly before ``t`` (left limit, no look-ahead).
    """
    m = model.as_sumexp()
    ts = _check_times(times, max([*times, 0.0]) or 1.0, minimum=0)
    q = [float(x) for x in query]
    if any(not math.isfinite(x) or x < 0.0 for x in q):
        raise ValueError("query times must be finite and non-negative")
    states = _states_at(ts, m.betas, q)
    return [m.mu + sum(a * s for a, s in zip(m.alphas, st, strict=True)) for _, st in states]


def compensator(model: Model, times: Sequence[float], query: Sequence[float]) -> list[float]:
    """Integrated intensity ``Lambda(t) = int_0^t lambda`` at each query time.

    ``Lambda(t) = mu t + sum_k alpha_k/beta_k * sum_{t_i < t} (1 - e^{-beta_k (t - t_i)})``.
    """
    m = model.as_sumexp()
    ts = _check_times(times, max([*times, 0.0]) or 1.0, minimum=0)
    q = [float(x) for x in query]
    if any(not math.isfinite(x) or x < 0.0 for x in q):
        raise ValueError("query times must be finite and non-negative")
    states = _states_at(ts, m.betas, q)
    out = []
    for t, (count, st) in zip(q, states, strict=True):
        out.append(
            m.mu * t
            + sum(a / b * (count - s) for a, b, s in zip(m.alphas, m.betas, st, strict=True))
        )
    return out


def compensator_increments(model: Model, times: Sequence[float]) -> list[float]:
    """``Lambda(t_i) - Lambda(t_{i-1})`` for every event (``t_0 = 0``): the rescaled waiting times.

    O(n K).  Under the true model these are i.i.d. Exp(1) (time-rescaling theorem).
    """
    m = model.as_sumexp()
    ts = _check_times(times, max([*times, 0.0]) or 1.0, minimum=0)
    state = [0.0] * len(m.betas)
    last = 0.0
    out = []
    for t in ts:
        dt = t - last
        inc = m.mu * dt
        for k, (a, b) in enumerate(zip(m.alphas, m.betas, strict=True)):
            e = math.exp(-b * dt)
            inc += a / b * state[k] * (1.0 - e)
            state[k] = state[k] * e + 1.0
        out.append(inc)
        last = t
    return out


# --------------------------------------------------------------------------- likelihood
def _loglik_grad(
    times: list[float],
    horizon: float,
    mu: float,
    alphas: Sequence[float],
    betas: Sequence[float],
    want_grad: bool,
) -> tuple[float, list[float]]:
    """Log-likelihood and gradient ``[d/dmu, d/dalpha_1.., d/dbeta_1..]`` (Ozaki recursion)."""
    k_n = len(alphas)
    a_state = [0.0] * k_n  # A_k(t): kernel states from events strictly before the current time
    dstate = [0.0] * k_n  # d A_k / d beta_k
    pend = 0  # events already seen at the current time (they do not excite each other)
    exp = math.exp
    log = math.log
    ll = -mu * horizon
    g_mu = -horizon
    g_a = [0.0] * k_n
    g_b = [0.0] * k_n
    last = 0.0
    for t in times:
        dt = t - last
        if dt > 0.0:
            for k in range(k_n):
                e = exp(-betas[k] * dt)
                full = a_state[k] + pend
                dstate[k] = e * (dstate[k] - dt * full)
                a_state[k] = e * full
            pend = 0
        lam = mu
        for k in range(k_n):
            lam += alphas[k] * a_state[k]
        if lam <= 0.0:
            return -math.inf, [0.0] * (1 + 2 * k_n)
        ll += log(lam)
        if want_grad:
            inv_lam = 1.0 / lam
            g_mu += inv_lam
            for k in range(k_n):
                g_a[k] += a_state[k] * inv_lam
                g_b[k] += alphas[k] * dstate[k] * inv_lam
        pend += 1
        last = t
    for k in range(k_n):
        a, b = alphas[k], betas[k]
        gsum = 0.0
        hsum = 0.0
        for t in times:
            tau = horizon - t
            e = exp(-b * tau)
            gsum += 1.0 - e
            hsum += tau * e
        ll -= a / b * gsum
        if want_grad:
            g_a[k] -= gsum / b
            g_b[k] += a / (b * b) * gsum - a / b * hsum
    return ll, [g_mu, *g_a, *g_b] if want_grad else []


def loglikelihood(model: Model, times: Sequence[float], horizon: float) -> float:
    """Exact O(nK) log-likelihood of events ``times`` observed on ``[0, horizon]``.

    ``log L = sum_i log lambda(t_i) - Lambda(horizon)``; history before 0 is empty.
    """
    m = model.as_sumexp()
    ts = _check_times(times, horizon, minimum=0)
    return _loglik_grad(ts, horizon, m.mu, m.alphas, m.betas, False)[0]


def loglikelihood_gradient(
    model: Model, times: Sequence[float], horizon: float
) -> tuple[float, list[float]]:
    """``(log L, gradient)`` with gradient ``[d/dmu, d/dalpha_k..., d/dbeta_k...]`` (analytic)."""
    m = model.as_sumexp()
    ts = _check_times(times, horizon, minimum=0)
    return _loglik_grad(ts, horizon, m.mu, m.alphas, m.betas, True)


# ------------------------------------------------------------------------------ optimiser
@dataclass(frozen=True, slots=True)
class MinimizeResult:
    x: list[float]
    fun: float
    grad: list[float]
    iterations: int
    converged: bool


def bfgs_minimize(
    fg: Callable[[list[float]], tuple[float, list[float]]],
    x0: Sequence[float],
    *,
    gtol: float = 1e-7,
    max_iter: int = 300,
    max_step: float = 2.0,
) -> MinimizeResult:
    """BFGS with Armijo backtracking on ``fg(x) -> (f, grad)`` (unconstrained, hand-written)."""
    n = len(x0)
    x = list(x0)
    f, g = fg(x)
    if not math.isfinite(f):
        raise ValueError("objective is not finite at the starting point")
    hinv = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        if max(abs(v) for v in g) < gtol:
            converged = True
            it -= 1
            break
        p = [-sum(hinv[i][j] * g[j] for j in range(n)) for i in range(n)]
        slope = sum(a * b for a, b in zip(g, p, strict=True))
        if slope >= 0.0:
            hinv = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
            p = [-v for v in g]
            slope = -sum(v * v for v in g)
        biggest = max(abs(v) for v in p)
        if biggest > max_step:
            p = [v * max_step / biggest for v in p]
            slope *= max_step / biggest
        step = 1.0
        accepted = False
        for _ in range(50):
            xn = [a + step * b for a, b in zip(x, p, strict=True)]
            fn, gn = fg(xn)
            if math.isfinite(fn) and fn <= f + 1e-4 * step * slope:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            converged = max(abs(v) for v in g) < 1e-4
            break
        s = [a - b for a, b in zip(xn, x, strict=True)]
        y = [a - b for a, b in zip(gn, g, strict=True)]
        sy = sum(a * b for a, b in zip(s, y, strict=True))
        if sy > 1e-12 * math.sqrt(sum(a * a for a in s) * sum(b * b for b in y)):
            hy = [sum(hinv[i][j] * y[j] for j in range(n)) for i in range(n)]
            yhy = sum(a * b for a, b in zip(y, hy, strict=True))
            for i in range(n):
                for j in range(n):
                    hinv[i][j] += (sy + yhy) * s[i] * s[j] / (sy * sy) - (
                        hy[i] * s[j] + s[i] * hy[j]
                    ) / sy
        small = abs(f - fn) <= 1e-13 * (1.0 + abs(f))
        x, f, g = xn, fn, gn
        if small and max(abs(v) for v in g) < 1e-3:
            converged = True
            break
    else:
        converged = max(abs(v) for v in g) < gtol
    return MinimizeResult(x, f, g, it, converged)


def observed_cov(
    grad: Callable[[list[float]], list[float]], theta: Sequence[float]
) -> list[list[float]] | None:
    """Inverse observed information ``(-H)^-1`` from central differences of an analytic gradient.

    ``grad`` returns the gradient of the log-likelihood.  Returns ``None`` if ``-H`` is not
    positive definite (flat or boundary solution).
    """
    n = len(theta)
    hess = [[0.0] * n for _ in range(n)]
    for j in range(n):
        h = 1e-5 * max(abs(theta[j]), 1e-3)
        up = list(theta)
        dn = list(theta)
        up[j] += h
        dn[j] -= h
        gu, gd = grad(up), grad(dn)
        for i in range(n):
            hess[i][j] = (gu[i] - gd[i]) / (2.0 * h)
    info = [[-(hess[i][j] + hess[j][i]) / 2.0 for j in range(n)] for i in range(n)]
    try:
        cov = inv(info)
    except (LinAlgError, ValueError, ZeroDivisionError):
        return None
    if any(not (cov[i][i] > 0.0 and math.isfinite(cov[i][i])) for i in range(n)):
        return None
    return cov


# ------------------------------------------------------------------------------ results
@dataclass(frozen=True, slots=True)
class HawkesFit:
    """Fitted exponential Hawkes model in ``(mu, branching n, beta)``.

    ``se_*`` come from the observed information (``nan`` if it is singular); ``cov`` is the
    3x3 covariance in ``(mu, n, beta)`` order.  ``loglik`` is on ``[0, horizon]``.
    """

    mu: float
    branching: float
    beta: float
    loglik: float
    se_mu: float
    se_branching: float
    se_beta: float
    cov: tuple[tuple[float, ...], ...] | None
    n_events: int
    horizon: float
    iterations: int
    converged: bool
    method: str
    message: str = ""

    @property
    def alpha(self) -> float:
        return self.branching * self.beta

    @property
    def model(self) -> ExpHawkes:
        return ExpHawkes(self.mu, self.alpha, self.beta)

    @property
    def aic(self) -> float:
        return 6.0 - 2.0 * self.loglik

    @property
    def bic(self) -> float:
        return 3.0 * math.log(self.n_events) - 2.0 * self.loglik


def _exp_natural_grad(times: list[float], horizon: float) -> Callable[[list[float]], list[float]]:
    def grad(theta: list[float]) -> list[float]:
        mu, n, beta = theta
        _, g = _loglik_grad(times, horizon, mu, [n * beta], [beta], True)
        return [g[0], beta * g[1], g[2] + n * g[1]]

    return grad


def _finish_exp(
    times: list[float],
    horizon: float,
    mu: float,
    n: float,
    beta: float,
    iterations: int,
    converged: bool,
    method: str,
    message: str = "",
) -> HawkesFit:
    ll = _loglik_grad(times, horizon, mu, [n * beta], [beta], False)[0]
    cov = observed_cov(_exp_natural_grad(times, horizon), [mu, n, beta])
    if cov is None:
        se = (math.nan,) * 3
        frozen = None
    else:
        se = tuple(math.sqrt(cov[i][i]) for i in range(3))
        frozen = tuple(tuple(r) for r in cov)
    return HawkesFit(
        mu, n, beta, ll, se[0], se[1], se[2], frozen, len(times), horizon, iterations,
        converged, method, message,
    )  # fmt: skip


def _default_starts(times: list[float], horizon: float) -> list[tuple[float, float, float]]:
    n_ev = len(times)
    rate = n_ev / horizon
    gaps = sorted(b - a for a, b in zip([0.0, *times[:-1]], times, strict=True))
    med = max(gaps[len(gaps) // 2], 1e-12 * horizon)
    mean_gap = horizon / n_ev
    base = 1.0 / max(med, 0.05 * mean_gap)
    return [
        (0.5 * rate, 0.4, base),
        (0.5 * rate, 0.6, 0.15 * base),
        (0.7 * rate, 0.25, 3.0 * base),
    ]


def _resolution_check(times: list[float], beta: float, converged: bool) -> tuple[bool, str]:
    """Flag fits whose decay rate is unresolvable at the data's time resolution.

    The smallest positive gap between events approximates the timestamp resolution.  If
    ``beta`` times it exceeds 50 (or the optimiser failed) the likelihood is running off to
    ever larger ``beta`` (tied or rounded timestamps) and the estimate is not trustworthy.
    """
    gaps = [b - a for a, b in zip(times[:-1], times[1:], strict=True) if b > a]
    if gaps and beta * min(gaps) > 50.0:
        return False, (
            f"beta={beta:.4g} is far above 1/(smallest positive gap)={1.0 / min(gaps):.4g}: "
            "the likelihood is driven by timestamp resolution (ties/rounding); jitter the "
            "timestamps within their resolution before fitting"
        )
    if not converged:
        return False, "optimiser did not converge; check timestamp resolution and starting values"
    return True, ""


def fit_exp_mle(
    times: Sequence[float],
    horizon: float,
    *,
    start: tuple[float, float, float] | None = None,
    gtol: float = 1e-7,
    max_iter: int = 300,
) -> HawkesFit:
    """Maximum likelihood for ``(mu, n, beta)`` of the exponential-kernel Hawkes process.

    ``times`` are event times in ``[0, horizon]`` (history before 0 is empty); ``start`` is an
    optional ``(mu, n, beta)``.  BFGS runs on ``(log mu, logit n, log beta)`` with the analytic
    gradient; without ``start`` three starting points are tried and the best likelihood kept.
    Uses the whole sample (not a forecast).  Weakly identified when ``beta`` is large relative to
    the event rate or ``n`` near 0: the standard errors then become large or ``nan``.
    """
    ts = _check_times(times, horizon, minimum=3)
    starts = [start] if start is not None else _default_starts(ts, horizon)
    for s in starts:
        if not (s[0] > 0.0 and 0.0 < s[1] < 1.0 and s[2] > 0.0):
            raise ValueError("start must satisfy mu > 0, 0 < n < 1, beta > 0")

    def fg(z: list[float]) -> tuple[float, list[float]]:
        if any(abs(v) > 50.0 for v in z):
            return math.inf, [0.0] * 3
        mu = math.exp(z[0])
        n = 1.0 / (1.0 + math.exp(-z[1]))
        beta = math.exp(z[2])
        ll, g = _loglik_grad(ts, horizon, mu, [n * beta], [beta], True)
        if not math.isfinite(ll):
            return math.inf, [0.0] * 3
        return -ll, [
            -g[0] * mu,
            -beta * g[1] * n * (1.0 - n),
            -(g[2] + n * g[1]) * beta,
        ]

    best: MinimizeResult | None = None
    for mu0, n0, b0 in starts:
        z0 = [math.log(mu0), math.log(n0 / (1.0 - n0)), math.log(b0)]
        res = bfgs_minimize(fg, z0, gtol=gtol, max_iter=max_iter)
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    mu = math.exp(best.x[0])
    n = 1.0 / (1.0 + math.exp(-best.x[1]))
    beta = math.exp(best.x[2])
    converged, message = _resolution_check(ts, beta, best.converged)
    return _finish_exp(ts, horizon, mu, n, beta, best.iterations, converged, "mle", message)


def fit_exp_em(
    times: Sequence[float],
    horizon: float,
    *,
    start: tuple[float, float, float] | None = None,
    tol: float = 1e-10,
    max_iter: int = 2000,
) -> HawkesFit:
    """Branching-structure EM for ``(mu, n, beta)`` (Veen-Schoenberg 2008; Lewis-Mohler 2011).

    E-step: each event ``i`` is an immigrant with probability ``mu / lambda(t_i)`` or the child
    of ``j < i`` with probability ``alpha e^{-beta (t_i - t_j)} / lambda(t_i)``, evaluated in
    O(n) by the exponential-state recursion.  M-step: ``mu = (expected immigrants) / T``,
    ``beta = (expected children) / (expected child lags)`` and ``alpha`` from the censored
    kernel mass ``sum_j (1 - e^{-beta (T - t_j)}) / beta`` (edge correction).  The
    ``beta`` update ignores the censoring of the last events, so the fixed point differs from the
    MLE by an ``O(1/(beta T))`` edge effect.  Stops when the log-likelihood gain is below
    ``tol`` (relative).  Monotone but slow near criticality (``n -> 1``).
    """
    ts = _check_times(times, horizon, minimum=3)
    mu, n, beta = start if start is not None else _default_starts(ts, horizon)[0]
    if not (mu > 0.0 and 0.0 < n < 1.0 and beta > 0.0):
        raise ValueError("start must satisfy mu > 0, 0 < n < 1, beta > 0")
    alpha = n * beta
    prev_ll = -math.inf
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        b_state = 0.0
        d_state = 0.0
        pend = 0
        last = 0.0
        p_bg = 0.0
        p_child = 0.0
        d_sum = 0.0
        ll = -mu * horizon
        for t in ts:
            dt = t - last
            if dt > 0.0:
                e = math.exp(-beta * dt)
                full = b_state + pend
                d_state = e * (d_state + dt * full)
                b_state = e * full
                pend = 0
            a_i = b_state
            pend += 1
            lam = mu + alpha * a_i
            ll += math.log(lam)
            p_bg += mu / lam
            p_child += alpha * a_i / lam
            d_sum += alpha * d_state / lam
            last = t
        ll -= alpha / beta * sum(1.0 - math.exp(-beta * (horizon - t)) for t in ts)
        if abs(ll - prev_ll) <= tol * (1.0 + abs(ll)) and it > 1:
            converged = True
            break
        prev_ll = ll
        if p_child <= 0.0 or d_sum <= 0.0:
            raise ValueError("EM degenerated: no excitation detected in the sample")
        mu = p_bg / horizon
        beta = p_child / d_sum
        g_sum = sum(1.0 - math.exp(-beta * (horizon - t)) for t in ts)
        alpha = p_child * beta / g_sum
    n = alpha / beta
    if not 0.0 < n < 1.0:
        raise ValueError(f"EM converged to a non-stationary branching ratio {n:.4g}")
    converged, message = _resolution_check(ts, beta, converged)
    return _finish_exp(ts, horizon, mu, n, beta, it, converged, "em", message)


# ------------------------------------------------------------ sum-of-exponentials fits
@dataclass(frozen=True, slots=True)
class SumExpFit:
    """Fitted sum-of-exponentials Hawkes model (``betas`` sorted ascending)."""

    model: SumExpHawkes
    loglik: float
    se: tuple[float, ...]
    n_events: int
    horizon: float
    iterations: int
    converged: bool

    @property
    def branching(self) -> float:
        return self.model.branching

    @property
    def aic(self) -> float:
        return 2.0 * (1 + 2 * len(self.model.alphas)) - 2.0 * self.loglik


def fit_sumexp_mle(
    times: Sequence[float],
    horizon: float,
    n_terms: int = 2,
    *,
    start: SumExpHawkes | None = None,
    gtol: float = 1e-6,
    max_iter: int = 400,
) -> SumExpFit:
    """MLE of ``mu`` and ``(alpha_k, beta_k)``, ``K = n_terms``, BFGS on log parameters.

    ``se`` are standard errors of ``(mu, alpha_1..alpha_K, beta_1..beta_K)`` from the observed
    information (``nan`` when singular).  Components are returned sorted by ``beta``.  Several
    exponentials are only weakly identified from a few thousand events; a default start spreads
    ``beta_k`` over two decades around the inverse median gap.
    """
    ts = _check_times(times, horizon, minimum=3)
    if start is None:
        mu0, _, b0 = _default_starts(ts, horizon)[0]
        betas0 = [b0 * 10.0 ** (1.0 - 2.0 * k / max(1, n_terms - 1)) for k in range(n_terms)]
        if n_terms == 1:
            betas0 = [b0]
        start = SumExpHawkes(mu0, tuple(0.5 * b / n_terms for b in betas0), tuple(betas0))
    elif len(start.alphas) != n_terms:
        raise ValueError("start has a different number of terms")
    k_n = n_terms

    def unpack(z: Sequence[float]) -> tuple[float, list[float], list[float]]:
        return (
            math.exp(z[0]),
            [math.exp(v) for v in z[1 : 1 + k_n]],
            [math.exp(v) for v in z[1 + k_n :]],
        )

    def fg(z: list[float]) -> tuple[float, list[float]]:
        mu, al, be = unpack(z)
        ll, g = _loglik_grad(ts, horizon, mu, al, be, True)
        if not math.isfinite(ll):
            return math.inf, [0.0] * len(z)
        theta = [mu, *al, *be]
        return -ll, [-gi * ti for gi, ti in zip(g, theta, strict=True)]

    z0 = [math.log(start.mu), *(math.log(a) for a in start.alphas),
          *(math.log(b) for b in start.betas)]  # fmt: skip
    for a in start.alphas:
        if a <= 0.0:
            raise ValueError("start alphas must be positive")
    res = bfgs_minimize(fg, z0, gtol=gtol, max_iter=max_iter)
    mu, al, be = unpack(res.x)
    order = sorted(range(k_n), key=lambda k: be[k])
    al = [al[k] for k in order]
    be = [be[k] for k in order]
    model = SumExpHawkes(mu, tuple(al), tuple(be))
    ll = _loglik_grad(ts, horizon, mu, al, be, False)[0]

    def nat_grad(th: list[float]) -> list[float]:
        return _loglik_grad(ts, horizon, th[0], th[1 : 1 + k_n], th[1 + k_n :], True)[1]

    cov = observed_cov(nat_grad, [mu, *al, *be])
    se = (
        tuple(math.sqrt(cov[i][i]) for i in range(1 + 2 * k_n))
        if cov
        else (math.nan,) * (1 + 2 * k_n)
    )
    return SumExpFit(model, ll, se, len(ts), horizon, res.iterations, res.converged)


@dataclass(frozen=True, slots=True)
class PowerLawFit:
    """Fitted power-law Hawkes approximation (``mu, n, tau0, eps`` and the exponential grid)."""

    mu: float
    branching: float
    tau0: float
    eps: float
    model: SumExpHawkes
    loglik: float
    n_events: int
    horizon: float
    iterations: int
    converged: bool


def fit_powerlaw_mle(
    times: Sequence[float],
    horizon: float,
    *,
    t_min: float,
    t_max: float,
    ratio: float = 3.0,
    start: tuple[float, float, float, float] | None = None,
    max_iter: int = 200,
) -> PowerLawFit:
    """MLE of ``(mu, n, tau0, eps)`` for the power-law kernel via its exponential approximation.

    The decay-rate grid covers ``[t_min, t_max]`` and is fixed across the optimisation; the
    gradient is chained through the (finite-differenced) map ``(n, tau0, eps) -> (alpha, beta)``.
    ``start`` is ``(mu, n, tau0, eps)``; the default is ``(0.5 rate, 0.5, median gap, 0.5)``.
    ``tau0`` and ``eps`` are poorly identified together; expect wide intervals.
    """
    ts = _check_times(times, horizon, minimum=5)
    if not 0.0 < t_min < t_max:
        raise ValueError("need 0 < t_min < t_max")
    if start is None:
        gaps = sorted(b - a for a, b in zip([0.0, *ts[:-1]], ts, strict=True))
        start = (0.5 * len(ts) / horizon, 0.5, max(gaps[len(gaps) // 2], t_min), 0.5)
    mu0, n0, tau00, eps0 = start
    if not (mu0 > 0.0 and 0.0 < n0 < 1.0 and tau00 > 0.0 and eps0 > 0.0):
        raise ValueError("invalid start")

    def terms(n: float, tau: float, eps: float) -> tuple[list[float], list[float]]:
        return _powerlaw_terms(n, tau, eps, t_min, t_max, ratio)

    def fg(z: list[float]) -> tuple[float, list[float]]:
        mu = math.exp(z[0])
        n = 1.0 / (1.0 + math.exp(-z[1]))
        tau = math.exp(z[2])
        eps = math.exp(z[3])
        try:
            be, al = terms(n, tau, eps)
        except ValueError:
            return math.inf, [0.0] * 4
        ll, g = _loglik_grad(ts, horizon, mu, al, be, True)
        if not math.isfinite(ll):
            return math.inf, [0.0] * 4
        k_n = len(al)
        grad = [-g[0] * mu, 0.0, 0.0, 0.0]
        for slot, (x, scale) in enumerate(((n, n * (1.0 - n)), (tau, tau), (eps, eps)), start=1):
            h = 1e-6 * max(abs(x), 1e-3)
            args_u = [n, tau, eps]
            args_d = [n, tau, eps]
            args_u[slot - 1] += h
            args_d[slot - 1] -= h
            try:
                au = terms(*args_u)[1]
                ad = terms(*args_d)[1]
            except ValueError:
                return math.inf, [0.0] * 4
            d_ll = sum(g[1 + k] * (au[k] - ad[k]) / (2 * h) for k in range(k_n))
            grad[slot] = -d_ll * scale
        return -ll, grad

    z0 = [math.log(mu0), math.log(n0 / (1.0 - n0)), math.log(tau00), math.log(eps0)]
    res = bfgs_minimize(fg, z0, gtol=1e-5, max_iter=max_iter)
    mu = math.exp(res.x[0])
    n = 1.0 / (1.0 + math.exp(-res.x[1]))
    tau = math.exp(res.x[2])
    eps = math.exp(res.x[3])
    be, al = terms(n, tau, eps)
    model = SumExpHawkes(mu, tuple(al), tuple(be))
    return PowerLawFit(
        mu, n, tau, eps, model, -res.fun, len(ts), horizon, res.iterations, res.converged
    )


# ------------------------------------------------------------------------------ simulation
def _validate_sim(horizon: float, burn_in: float, max_events: int) -> None:
    if not (math.isfinite(horizon) and horizon > 0.0):
        raise ValueError("horizon must be positive and finite")
    if not (math.isfinite(burn_in) and burn_in >= 0.0):
        raise ValueError("burn_in must be non-negative and finite")
    if max_events < 1:
        raise ValueError("max_events must be positive")


def simulate_thinning(
    model: Model,
    horizon: float,
    *,
    seed: int = 0,
    burn_in: float = 0.0,
    max_events: int = _MAX_EVENTS,
) -> list[float]:
    """Ogata (1981) thinning simulation on ``[0, horizon]`` (event times, per time unit of ``mu``).

    The intensity just after the current time bounds it until the next event, so candidate
    arrivals are ``Exp(lambda_bar)`` and are accepted with probability ``lambda(t)/lambda_bar``.
    Deterministic given ``seed``.  ``burn_in`` runs the process from ``-burn_in`` and shifts.
    Raises ``RuntimeError`` if more than ``max_events`` events occur (explosive kernels).
    """
    _validate_sim(horizon, burn_in, max_events)
    m = model.as_sumexp()
    rng = random.Random(seed)
    end = burn_in + horizon
    k_n = len(m.alphas)
    state = [0.0] * k_n  # sum_i alpha_k e^{-beta_k (t - t_i)}
    t = 0.0
    out: list[float] = []
    count = 0
    while True:
        lam_bar = m.mu + sum(state)
        t_new = t - math.log(1.0 - rng.random()) / lam_bar
        if t_new > end:
            break
        decay = [math.exp(-b * (t_new - t)) for b in m.betas]
        state = [s * d for s, d in zip(state, decay, strict=True)]
        t = t_new
        lam = m.mu + sum(state)
        if rng.random() * lam_bar <= lam:
            count += 1
            if count > max_events:
                raise RuntimeError("simulation exceeded max_events (explosive process?)")
            if t >= burn_in:
                out.append(t - burn_in)
            for k in range(k_n):
                state[k] += m.alphas[k]
    return out


def simulate_exact(
    model: ExpHawkes,
    horizon: float,
    *,
    seed: int = 0,
    burn_in: float = 0.0,
    max_events: int = _MAX_EVENTS,
) -> list[float]:
    """Dassios-Zhao (2013) exact simulation of the exponential Hawkes process, no thinning.

    With ``e = lambda(t+) - mu`` the next event is ``min(S0, S1)`` where ``S0 ~ Exp(mu)`` is the
    immigrant arrival and ``S1 = -ln(1 + beta ln(U) / e) / beta`` the offspring arrival (absent
    when the argument of the logarithm is non-positive).  One or two uniforms per event.
    """
    _validate_sim(horizon, burn_in, max_events)
    rng = random.Random(seed)
    end = burn_in + horizon
    mu, alpha, beta = model.mu, model.alpha, model.beta
    excess = 0.0
    t = 0.0
    out: list[float] = []
    count = 0
    while True:
        s0 = -math.log(1.0 - rng.random()) / mu
        s = s0
        if excess > 0.0:
            d = 1.0 + beta * math.log(1.0 - rng.random()) / excess
            if d > 0.0:
                s = min(s0, -math.log(d) / beta)
        t += s
        if t > end:
            break
        excess = excess * math.exp(-beta * s) + alpha
        count += 1
        if count > max_events:
            raise RuntimeError("simulation exceeded max_events (explosive process?)")
        if t >= burn_in:
            out.append(t - burn_in)
    return out


def expected_count(model: Model, horizon: float) -> float:
    """``E[N(T)]`` started from an empty history: ``mu`` times the resolvent integral.

    For the exponential kernel ``E[N(T)] = m T - m (1 - e^{-(beta - alpha) T}) n / (beta - alpha)``
    with ``m = mu / (1 - n)``; for a sum of exponentials the mean intensity ``E lambda(t)`` solves
    a constant-coefficient linear ODE system, solved exactly with a matrix exponential
    (scaling and squaring), so stiff kernels (decay rates of 1e4 or more) are handled.
    """
    m = model.as_sumexp()
    if m.branching >= 1.0:
        raise ValueError("expected_count needs a stationary model (branching < 1)")
    if len(m.alphas) == 1:
        a, b = m.alphas[0], m.betas[0]
        n = a / b
        rate = m.mu / (1.0 - n)
        return rate * horizon - rate * n * (1.0 - math.exp(-(b - a) * horizon)) / (b - a)
    # E lambda(t) = mu + sum_k alpha_k x_k, x_k' = -beta_k x_k + E lambda(t); N = int E lambda.
    # Linear with constant coefficients: z = (x_1..x_K, N, 1), z' = A z, z(0) = (0, .., 0, 1).
    k_n = len(m.alphas)
    size = k_n + 2
    a_mat = [[0.0] * size for _ in range(size)]
    for k in range(k_n):
        for j in range(k_n):
            a_mat[k][j] = m.alphas[j]
        a_mat[k][k] -= m.betas[k]
        a_mat[k][size - 1] = m.mu
        a_mat[k_n][k] = m.alphas[k]
    a_mat[k_n][size - 1] = m.mu
    e = _expm([[v * horizon for v in row] for row in a_mat])
    return e[k_n][size - 1]


def _expm(a: list[list[float]]) -> list[list[float]]:
    """Matrix exponential by scaling and squaring with a 24-term Taylor series."""
    n = len(a)
    norm = max(sum(abs(v) for v in row) for row in a)
    squarings = max(0, math.ceil(math.log2(norm / 0.25))) if norm > 0.25 else 0
    scale = 0.5**squarings
    x = [[v * scale for v in row] for row in a]
    result = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    term = [row[:] for row in result]
    for k in range(1, 25):
        term = [
            [sum(term[i][m] * x[m][j] for m in range(n)) / k for j in range(n)] for i in range(n)
        ]
        result = [
            [r + t for r, t in zip(rr, tr, strict=True)]
            for rr, tr in zip(result, term, strict=True)
        ]
    for _ in range(squarings):
        result = [
            [sum(result[i][m] * result[m][j] for m in range(n)) for j in range(n)] for i in range(n)
        ]
    return result


def count_in(times: Sequence[float], a: float, b: float) -> int:
    """Number of events in ``[a, b)`` of sorted ``times``."""
    return bisect_left(times, b) - bisect_left(times, a)
