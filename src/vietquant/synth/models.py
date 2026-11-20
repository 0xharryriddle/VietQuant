"""Stochastic market-model path generators (stdlib only, seeded ``random.Random``).

Every generator returns plain lists of floats in path-major layout ``paths[i][t]`` with
``t = 0`` the initial value (length ``n_steps + 1``); return generators return
``n_steps`` observations.  All draws come from the caller's ``rng`` so results are
reproducible and the generators are safe to interleave with other seeded code.

References
----------
* Lord, Koekkoek, van Dijk (2010), "A comparison of biased simulation schemes for
  stochastic volatility models", Quant. Finance 10(2): full-truncation Euler.
* Merton (1976), "Option pricing when underlying stock returns are discontinuous".
* Bollerslev (1986), "Generalized autoregressive conditional heteroskedasticity".
* Hamilton (1989), "A new approach to the economic analysis of nonstationary time
  series and the business cycle", Econometrica (Markov regime switching).
* Uhlenbeck & Ornstein (1930); Gillespie (1996) exact OU update.
* Engle & Granger (1987), "Co-integration and error correction".
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

Paths = list[list[float]]


def _check_grid(n_steps: int, n_paths: int) -> None:
    if not isinstance(n_steps, int) or isinstance(n_steps, bool) or n_steps < 1:
        raise ValueError("n_steps must be an integer >= 1")
    if not isinstance(n_paths, int) or isinstance(n_paths, bool) or n_paths < 1:
        raise ValueError("n_paths must be an integer >= 1")


def _check_dt(dt: float) -> None:
    if not dt > 0 or not math.isfinite(dt):
        raise ValueError("dt must be positive and finite")


def _check_positive(name: str, value: float) -> None:
    if not value > 0 or not math.isfinite(value):
        raise ValueError(f"{name} must be positive and finite")


def _check_nonneg(name: str, value: float) -> None:
    if not value >= 0 or not math.isfinite(value):
        raise ValueError(f"{name} must be nonnegative and finite")


def _check_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _poisson(rng: random.Random, mean: float) -> int:
    """Poisson draw (Knuth product method; large means are split to avoid underflow)."""
    if mean <= 0.0:
        return 0
    if mean > 30.0:
        return _poisson(rng, mean / 2) + _poisson(rng, mean / 2)
    limit, k, p = math.exp(-mean), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _student_unit(rng: random.Random, nu: float) -> float:
    """Student-t(nu) draw scaled to unit variance (requires nu > 2)."""
    chi2 = rng.gammavariate(nu / 2.0, 2.0)
    return rng.gauss(0.0, 1.0) * math.sqrt((nu - 2.0) / chi2)


def gbm_paths(
    s0: float, mu: float, sigma: float, dt: float, n_steps: int, n_paths: int, rng: random.Random
) -> Paths:
    """GBM, exact log-Euler: ``S' = S exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)``."""
    _check_grid(n_steps, n_paths)
    _check_dt(dt)
    _check_positive("s0", s0)
    _check_nonneg("sigma", sigma)
    _check_finite("mu", mu)
    drift, vol = (mu - 0.5 * sigma * sigma) * dt, sigma * math.sqrt(dt)
    out: Paths = []
    for _ in range(n_paths):
        s, path = s0, [s0]
        for _ in range(n_steps):
            s *= math.exp(drift + vol * rng.gauss(0.0, 1.0))
            path.append(s)
        out.append(path)
    return out


def heston_paths(
    s0: float,
    v0: float,
    kappa: float,
    theta: float,
    xi: float,
    rho: float,
    r: float,
    dt: float,
    n_steps: int,
    n_paths: int,
    rng: random.Random,
) -> tuple[Paths, Paths]:
    """Heston (1993) stochastic volatility, full-truncation Euler (Lord et al. 2010).

    ``dS = r S dt + sqrt(v) S dW1``, ``dv = kappa (theta - v) dt + xi sqrt(v) dW2``,
    ``corr(dW1, dW2) = rho``.  With ``v+ = max(v, 0)`` the variance uses ``v+`` in drift
    and diffusion and the log-price step uses ``v+`` known at the start of the step, so
    ``exp(-r t) S_t`` is an exact discrete martingale.  Returns ``(prices, variances)``.
    """
    _check_grid(n_steps, n_paths)
    _check_dt(dt)
    _check_positive("s0", s0)
    _check_nonneg("v0", v0)
    _check_positive("kappa", kappa)
    _check_positive("theta", theta)
    _check_nonneg("xi", xi)
    _check_finite("r", r)
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    sq, orth = math.sqrt(dt), math.sqrt(1.0 - rho * rho)
    prices: Paths = []
    variances: Paths = []
    for _ in range(n_paths):
        s, v = s0, v0
        ps, pv = [s], [v]
        for _ in range(n_steps):
            z1 = rng.gauss(0.0, 1.0)
            z2 = rho * z1 + orth * rng.gauss(0.0, 1.0)
            vp = max(v, 0.0)
            s *= math.exp((r - 0.5 * vp) * dt + math.sqrt(vp) * sq * z1)
            v = v + kappa * (theta - vp) * dt + xi * math.sqrt(vp) * sq * z2
            ps.append(s)
            pv.append(v)
        prices.append(ps)
        variances.append(pv)
    return prices, variances


def merton_paths(
    s0: float,
    mu: float,
    sigma: float,
    jump_intensity: float,
    jump_mean: float,
    jump_std: float,
    dt: float,
    n_steps: int,
    n_paths: int,
    rng: random.Random,
) -> Paths:
    """Merton (1976) jump diffusion with compensated drift.

    ``dS/S = (mu - lam k) dt + sigma dW + (J - 1) dN`` with ``log J ~ N(jump_mean,
    jump_std^2)``, ``k = E[J - 1] = exp(jump_mean + jump_std^2/2) - 1`` and ``lam`` the
    annualised ``jump_intensity``, so ``E[S_t] = s0 exp(mu t)`` regardless of the jumps.
    Per step the Poisson count is drawn exactly and the summed log-jump is
    ``N(n jump_mean, n jump_std^2)``.
    """
    _check_grid(n_steps, n_paths)
    _check_dt(dt)
    _check_positive("s0", s0)
    _check_nonneg("sigma", sigma)
    _check_nonneg("jump_intensity", jump_intensity)
    _check_nonneg("jump_std", jump_std)
    _check_finite("mu", mu)
    _check_finite("jump_mean", jump_mean)
    k = math.exp(jump_mean + 0.5 * jump_std**2) - 1.0
    drift = (mu - 0.5 * sigma * sigma - jump_intensity * k) * dt
    vol, lam_dt = sigma * math.sqrt(dt), jump_intensity * dt
    out: Paths = []
    for _ in range(n_paths):
        s, path = s0, [s0]
        for _ in range(n_steps):
            x = drift + vol * rng.gauss(0.0, 1.0)
            n = _poisson(rng, lam_dt)
            if n:
                x += n * jump_mean + math.sqrt(n) * jump_std * rng.gauss(0.0, 1.0)
            s *= math.exp(x)
            path.append(s)
        out.append(path)
    return out


def ou_paths(
    x0: float,
    kappa: float,
    theta: float,
    sigma: float,
    dt: float,
    n_steps: int,
    n_paths: int,
    rng: random.Random,
) -> Paths:
    """Ornstein–Uhlenbeck ``dX = kappa (theta - X) dt + sigma dW`` via the exact transition.

    ``X' = theta + (X - theta) e^{-kappa dt} + sigma sqrt((1 - e^{-2 kappa dt})/(2 kappa)) Z``
    (no discretisation bias for any ``dt``); stationary variance ``sigma^2 / (2 kappa)``.
    """
    _check_grid(n_steps, n_paths)
    _check_dt(dt)
    _check_positive("kappa", kappa)
    _check_nonneg("sigma", sigma)
    _check_finite("x0", x0)
    _check_finite("theta", theta)
    decay = math.exp(-kappa * dt)
    sd = sigma * math.sqrt((1.0 - decay * decay) / (2.0 * kappa))
    out: Paths = []
    for _ in range(n_paths):
        x, path = x0, [x0]
        for _ in range(n_steps):
            x = theta + (x - theta) * decay + sd * rng.gauss(0.0, 1.0)
            path.append(x)
        out.append(path)
    return out


def garch_returns(
    omega: float,
    alpha: float,
    beta: float,
    n_steps: int,
    n_paths: int,
    rng: random.Random,
    dist: str = "normal",
    nu: float = 5.0,
) -> tuple[Paths, Paths]:
    """GARCH(1,1) (Bollerslev 1986): ``r_t = sqrt(h_t) e_t``.

    ``h_t = omega + alpha r_{t-1}^2 + beta h_{t-1}``.

    ``e_t`` is standard normal or Student-t(``nu``) rescaled to unit variance
    (``nu > 2``).  Started at the unconditional variance ``omega / (1 - alpha - beta)``
    (requires ``alpha + beta < 1``).  Returns ``(returns, variances)``, each of length
    ``n_steps`` with ``variances[i][t]`` the conditional variance of ``returns[i][t]``.
    """
    _check_grid(n_steps, n_paths)
    _check_positive("omega", omega)
    _check_nonneg("alpha", alpha)
    _check_nonneg("beta", beta)
    if alpha + beta >= 1.0:
        raise ValueError("alpha + beta must be < 1 (covariance stationarity)")
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    if dist == "t" and not nu > 2.0:
        raise ValueError("nu must be > 2 for unit-variance Student-t innovations")
    h0 = omega / (1.0 - alpha - beta)
    rets: Paths = []
    varis: Paths = []
    for _ in range(n_paths):
        h, rs, hs = h0, [], []
        for _ in range(n_steps):
            e = rng.gauss(0.0, 1.0) if dist == "normal" else _student_unit(rng, nu)
            r = math.sqrt(h) * e
            rs.append(r)
            hs.append(h)
            h = omega + alpha * r * r + beta * h
        rets.append(rs)
        varis.append(hs)
    return rets, varis


def stationary_distribution(transition: Sequence[Sequence[float]]) -> list[float]:
    """Stationary distribution of an ergodic row-stochastic matrix (power iteration)."""
    k = len(transition)
    pi = [1.0 / k] * k
    for _ in range(10_000):
        new = [sum(pi[i] * transition[i][j] for i in range(k)) for j in range(k)]
        if max(abs(a - b) for a, b in zip(new, pi, strict=True)) < 1e-14:
            return new
        pi = new
    return pi


def regime_switching_returns(
    mus: Sequence[float],
    sigmas: Sequence[float],
    transition: Sequence[Sequence[float]],
    n_steps: int,
    n_paths: int,
    rng: random.Random,
) -> tuple[Paths, list[list[int]]]:
    """Markov regime-switching Gaussian returns (Hamilton 1989).

    State ``s_t`` follows a Markov chain with row-stochastic ``transition`` started from
    its stationary distribution; ``r_t = mus[s_t] + sigmas[s_t] Z``.  The state
    occupied at step ``t`` generates ``returns[i][t]``.  Expected regime duration is
    ``1 / (1 - transition[k][k])``.  Returns ``(returns, states)``.
    """
    _check_grid(n_steps, n_paths)
    k = len(mus)
    if k < 1 or len(sigmas) != k or len(transition) != k:
        raise ValueError("mus, sigmas and transition must all have one entry per regime")
    for m, s in zip(mus, sigmas, strict=True):
        _check_finite("mus entry", m)
        _check_nonneg("sigmas entry", s)
    for row in transition:
        if len(row) != k or any(p < 0 for p in row) or abs(sum(row) - 1.0) > 1e-9:
            raise ValueError("transition rows must be nonnegative probabilities summing to 1")
    pi = stationary_distribution(transition)
    rets: Paths = []
    states: list[list[int]] = []
    for _ in range(n_paths):
        s = _draw(rng, pi)
        rs, ss = [], []
        for _ in range(n_steps):
            rs.append(mus[s] + sigmas[s] * rng.gauss(0.0, 1.0))
            ss.append(s)
            s = _draw(rng, transition[s])
        rets.append(rs)
        states.append(ss)
    return rets, states


def _draw(rng: random.Random, probs: Sequence[float]) -> int:
    u, acc = rng.random(), 0.0
    for i, p in enumerate(probs):
        acc += p
        if u < acc:
            return i
    return len(probs) - 1


def cointegrated_pair(
    n_steps: int,
    rng: random.Random,
    beta: float = 1.0,
    kappa: float = 0.05,
    sigma_spread: float = 0.01,
    sigma_common: float = 0.01,
    p0: float = 100.0,
) -> tuple[list[float], list[float]]:
    """Cointegrated price pair (Engle & Granger 1987): one common stochastic trend + OU spread.

    With ``X`` a Gaussian random walk (step sd ``sigma_common``) and ``s`` a per-step
    AR(1)/OU spread (rate ``kappa``, stationary sd ``sigma_spread / sqrt(2 kappa)``-style
    exact discretisation, dt = 1): ``log B = log p0 + X``, ``log A = log p0 + beta X + s``.
    Hence ``log A - beta log B = (1 - beta) log p0 + s`` is stationary while both prices
    are I(1).  Returns ``(prices_a, prices_b)`` of length ``n_steps + 1``.
    """
    _check_grid(n_steps, 1)
    _check_positive("kappa", kappa)
    _check_nonneg("sigma_spread", sigma_spread)
    _check_nonneg("sigma_common", sigma_common)
    _check_positive("p0", p0)
    _check_finite("beta", beta)
    decay = math.exp(-kappa)
    step_sd = sigma_spread * math.sqrt((1.0 - decay * decay) / (2.0 * kappa))
    stat_sd = sigma_spread / math.sqrt(2.0 * kappa)
    x, s = 0.0, rng.gauss(0.0, stat_sd)
    log_p0 = math.log(p0)
    a, b = [p0 * math.exp(s)], [p0]
    for _ in range(n_steps):
        x += sigma_common * rng.gauss(0.0, 1.0)
        s = s * decay + step_sd * rng.gauss(0.0, 1.0)
        a.append(math.exp(log_p0 + beta * x + s))
        b.append(math.exp(log_p0 + x))
    return a, b


def factor_residual_returns(
    n_assets: int,
    n_steps: int,
    rng: random.Random,
    *,
    n_factors: int = 2,
    factor_vol: float = 0.01,
    beta_mean: float = 1.0,
    beta_sd: float = 0.5,
    kappa: float = 0.1,
    sigma_resid: float = 0.01,
    drift: float = 0.0,
) -> list[list[float]]:
    """Asset returns from a factor model whose residuals mean-revert (statistical arbitrage).

    ``r_{t,i} = drift + Σ_k β_{ik} f_{t,k} + (X_{t,i} − X_{t−1,i})`` with Gaussian factors of
    sd ``factor_vol`` and, per asset, a cumulative residual ``X`` following the exact OU
    update of rate ``kappa`` and instantaneous vol ``sigma_resid`` (dt = 1).  Loadings are drawn
    once, ``β ~ N(beta_mean, beta_sd)`` for the first factor and ``N(0, beta_sd)`` for the
    others.  Returns ``n_steps`` rows of ``n_assets`` returns (``returns[t][i]``).
    """
    _check_grid(n_steps, n_assets)
    if not isinstance(n_factors, int) or isinstance(n_factors, bool) or n_factors < 0:
        raise ValueError("n_factors must be an integer >= 0")
    _check_nonneg("factor_vol", factor_vol)
    _check_nonneg("beta_sd", beta_sd)
    _check_finite("beta_mean", beta_mean)
    _check_positive("kappa", kappa)
    _check_nonneg("sigma_resid", sigma_resid)
    _check_finite("drift", drift)
    betas = [
        [rng.gauss(beta_mean if k == 0 else 0.0, beta_sd) for k in range(n_factors)]
        for _ in range(n_assets)
    ]
    decay = math.exp(-kappa)
    step_sd = sigma_resid * math.sqrt((1.0 - decay * decay) / (2.0 * kappa))
    stat_sd = sigma_resid / math.sqrt(2.0 * kappa)
    x = [rng.gauss(0.0, stat_sd) for _ in range(n_assets)]
    out: list[list[float]] = []
    for _ in range(n_steps):
        f = [rng.gauss(0.0, factor_vol) for _ in range(n_factors)]
        row = []
        for i in range(n_assets):
            new = x[i] * decay + step_sd * rng.gauss(0.0, 1.0)
            common = math.fsum(b * v for b, v in zip(betas[i], f, strict=True))
            row.append(drift + common + new - x[i])
            x[i] = new
        out.append(row)
    return out
