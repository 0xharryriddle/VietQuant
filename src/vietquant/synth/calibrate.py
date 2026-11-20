"""Calibrate simple generative models to a return/price series (stdlib only).

Each ``fit_*`` accepts a sequence of floats or a :class:`~vietquant.data.bars.MarketData`
(then pass ``symbol=`` and optionally ``field=``, default ``"close"``) and returns a
frozen parameter dataclass whose ``simulate`` method draws new paths from the fitted model.

* GBM: closed-form MLE on log returns.
* OU: exact-discretisation regression ``x_{t+1} = a + b x_t + e`` (Gaussian MLE of the
  AR(1) transition; ``kappa = -ln(b)/dt``).
* GARCH(1,1): Gaussian quasi-MLE (Bollerslev & Wooldridge 1992) maximised with a
  Nelder–Mead simplex on an unconstrained reparametrisation that enforces
  ``omega > 0, alpha, beta >= 0, alpha + beta < 1``.
* Merton jump diffusion: EM/ECM on the Poisson-mixture likelihood of log returns
  (per-step jump count truncated at ``MAX_JUMPS``), initialised from robust outlier
  moments.  Jump parameters are only weakly identified when jumps are small relative
  to diffusion noise or very rare; expect wide error bars in that regime.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from vietquant.synth import models

MAX_JUMPS = 6


def _series(data: Any, symbol: str | None, field: str) -> list[float]:
    if hasattr(data, "series") and hasattr(data, "symbols"):
        if symbol is None:
            raise ValueError("symbol is required when calibrating from MarketData")
        _, values = data.series(symbol, field)
        return [float(v) for v in values]
    return [float(x) for x in data]


def _log_returns(
    data: Any, kind: str, symbol: str | None, field: str, minimum: int = 10
) -> list[float]:
    if kind not in ("prices", "returns"):
        raise ValueError("kind must be 'prices' or 'returns'")
    values = _series(data, symbol, field)
    if kind == "prices":
        if any(not v > 0 for v in values):
            raise ValueError("prices must be positive")
        values = [math.log(b / a) for a, b in zip(values, values[1:], strict=False)]
    if len(values) < minimum:
        raise ValueError(f"need at least {minimum} return observations")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("series must be finite")
    return values


def _mean_var(x: Sequence[float]) -> tuple[float, float]:
    m = sum(x) / len(x)
    return m, sum((v - m) ** 2 for v in x) / len(x)


@dataclass(frozen=True, slots=True)
class GBMParams:
    """GBM ``dS = mu S dt + sigma S dW`` (annualised by ``dt``)."""

    mu: float
    sigma: float
    dt: float

    def simulate(
        self, s0: float, n_steps: int, n_paths: int, rng: random.Random
    ) -> list[list[float]]:
        return models.gbm_paths(s0, self.mu, self.sigma, self.dt, n_steps, n_paths, rng)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_gbm(
    data: Any,
    dt: float = 1.0 / 252.0,
    *,
    kind: str = "prices",
    symbol: str | None = None,
    field: str = "close",
) -> GBMParams:
    """MLE: ``sigma^2 = Var_mle(r)/dt``, ``mu = mean(r)/dt + sigma^2/2`` for log returns ``r``."""
    if not dt > 0:
        raise ValueError("dt must be positive")
    r = _log_returns(data, kind, symbol, field, minimum=3)
    m, v = _mean_var(r)
    sigma = math.sqrt(v / dt)
    return GBMParams(mu=m / dt + 0.5 * sigma * sigma, sigma=sigma, dt=dt)


@dataclass(frozen=True, slots=True)
class OUParams:
    """OU ``dX = kappa (theta - X) dt + sigma dW``."""

    kappa: float
    theta: float
    sigma: float
    dt: float

    @property
    def half_life(self) -> float:
        return math.log(2.0) / self.kappa

    def simulate(
        self, x0: float, n_steps: int, n_paths: int, rng: random.Random
    ) -> list[list[float]]:
        return models.ou_paths(
            x0, self.kappa, self.theta, self.sigma, self.dt, n_steps, n_paths, rng
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_ou(
    data: Any, dt: float = 1.0, *, symbol: str | None = None, field: str = "close"
) -> OUParams:
    """Fit an OU process to a *level* series (e.g. a spread or log price) by AR(1) regression.

    ``b = Cov(x_{t+1}, x_t)/Var(x_t)``, ``a = mean(x') - b mean(x)``; then
    ``kappa = -ln b / dt``, ``theta = a/(1-b)``, ``sigma^2 = s_e^2 * 2 kappa/(1 - b^2)``.
    Raises ``ValueError`` if ``b`` is not in ``(0, 1)`` (no mean reversion detected).
    """
    if not dt > 0:
        raise ValueError("dt must be positive")
    x = _series(data, symbol, field)
    if len(x) < 10 or any(not math.isfinite(v) for v in x):
        raise ValueError("need at least 10 finite observations")
    lag, lead = x[:-1], x[1:]
    ml, mf = sum(lag) / len(lag), sum(lead) / len(lead)
    sxx = sum((v - ml) ** 2 for v in lag)
    if sxx <= 0:
        raise ValueError("series is constant")
    b = sum((u - ml) * (w - mf) for u, w in zip(lag, lead, strict=True)) / sxx
    if not 0.0 < b < 1.0:
        raise ValueError(f"no mean reversion detected (AR(1) coefficient {b:.4f} not in (0, 1))")
    a = mf - b * ml
    s2 = sum((w - a - b * u) ** 2 for u, w in zip(lag, lead, strict=True)) / len(lag)
    kappa = -math.log(b) / dt
    return OUParams(kappa, a / (1.0 - b), math.sqrt(s2 * 2.0 * kappa / (1.0 - b * b)), dt)


@dataclass(frozen=True, slots=True)
class GARCHParams:
    """GARCH(1,1) ``h_t = omega + alpha r_{t-1}^2 + beta h_{t-1}`` plus a constant mean."""

    omega: float
    alpha: float
    beta: float
    mu: float = 0.0
    loglik: float = float("nan")

    @property
    def unconditional_variance(self) -> float:
        return self.omega / (1.0 - self.alpha - self.beta)

    def simulate(
        self, n_steps: int, n_paths: int, rng: random.Random, dist: str = "normal", nu: float = 5.0
    ) -> list[list[float]]:
        rets, _ = models.garch_returns(
            self.omega, self.alpha, self.beta, n_steps, n_paths, rng, dist, nu
        )
        return [[self.mu + r for r in path] for path in rets]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def nelder_mead(
    f: Callable[[list[float]], float],
    x0: Sequence[float],
    step: float = 0.3,
    tol: float = 1e-10,
    max_iter: int = 2000,
) -> tuple[list[float], float]:
    """Minimise ``f`` with the Nelder–Mead simplex (standard coefficients 1, 2, 0.5, 0.5)."""
    n = len(x0)
    pts = [list(x0)]
    for i in range(n):
        p = list(x0)
        p[i] += step
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=vals.__getitem__)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (1.0 + abs(vals[0])):
            break
        cen = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]

        def at(c: float, cen: list[float] = cen, worst: list[float] = pts[-1]) -> list[float]:
            return [cen[j] + c * (worst[j] - cen[j]) for j in range(n)]

        xr = at(-1.0)
        fr = f(xr)
        if fr < vals[0]:
            xe = at(-2.0)
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = at(-0.5) if fr < vals[-1] else at(0.5)
            fc = f(xc)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:
                best = pts[0]
                pts = [best] + [
                    [best[j] + 0.5 * (p[j] - best[j]) for j in range(n)] for p in pts[1:]
                ]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = min(range(n + 1), key=vals.__getitem__)
    return pts[i], vals[i]


def _sigmoid(u: float) -> float:
    return 1.0 / (1.0 + math.exp(-u)) if u >= 0 else math.exp(u) / (1.0 + math.exp(u))


def _garch_theta(u: Sequence[float]) -> tuple[float, float, float]:
    persistence, share = _sigmoid(u[1]) * 0.9999, _sigmoid(u[2])
    return math.exp(u[0]), persistence * share, persistence * (1.0 - share)


def _garch_nll(u: list[float], z: Sequence[float]) -> float:
    if max(abs(v) for v in u) > 30:
        return 1e18
    omega, alpha, beta = _garch_theta(u)
    h, nll = 1.0, 0.0
    for v in z:
        nll += math.log(h) + v * v / h
        h = omega + alpha * v * v + beta * h
    return 0.5 * nll


def fit_garch(
    data: Any,
    *,
    kind: str = "returns",
    symbol: str | None = None,
    field: str = "close",
    demean: bool = True,
) -> GARCHParams:
    """Gaussian quasi-MLE for GARCH(1,1) (consistent under non-normal innovations).

    Returns are standardised by their sample sd for conditioning, the recursion starts
    at the sample variance, and the optimiser is run from several starting points
    keeping the best likelihood.  ``loglik`` is the Gaussian log-likelihood in original units.
    """
    r = _log_returns(data, kind, symbol, field, minimum=50)
    mu = sum(r) / len(r) if demean else 0.0
    x = [v - mu for v in r]
    var = sum(v * v for v in x) / len(x)
    if var <= 0:
        raise ValueError("series has zero variance")
    sd = math.sqrt(var)
    z = [v / sd for v in x]
    best_u, best_f = None, float("inf")
    for persistence, share, omega in ((0.95, 0.1, 0.05), (0.8, 0.3, 0.2), (0.98, 0.05, 0.02)):
        u0 = [
            math.log(omega),
            math.log(persistence / (1 - persistence)),
            math.log(share / (1 - share)),
        ]
        u, fv = nelder_mead(lambda p: _garch_nll(p, z), u0)
        if fv < best_f:
            best_u, best_f = u, fv
    assert best_u is not None
    omega, alpha, beta = _garch_theta(best_u)
    loglik = -best_f - 0.5 * len(z) * math.log(2 * math.pi) - len(z) * math.log(sd)
    return GARCHParams(omega * var, alpha, beta, mu, loglik)


@dataclass(frozen=True, slots=True)
class MertonParams:
    """Merton jump diffusion parameters (``mu`` total expected drift, annualised)."""

    mu: float
    sigma: float
    jump_intensity: float
    jump_mean: float
    jump_std: float
    dt: float
    loglik: float = float("nan")

    def simulate(
        self, s0: float, n_steps: int, n_paths: int, rng: random.Random
    ) -> list[list[float]]:
        return models.merton_paths(
            s0,
            self.mu,
            self.sigma,
            self.jump_intensity,
            self.jump_mean,
            self.jump_std,
            self.dt,
            n_steps,
            n_paths,
            rng,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merton_posteriors(
    x: Sequence[float], a: float, s2: float, lam: float, jm: float, js2: float
) -> tuple[list[list[float]], float]:
    """E-step: posteriors ``w[i][n]`` of ``n`` jumps in step ``i`` and the log-likelihood."""
    log_pois = [-lam + n * math.log(lam) - math.lgamma(n + 1) for n in range(MAX_JUMPS + 1)]
    weights: list[list[float]] = []
    total = 0.0
    for v in x:
        logs = []
        for n in range(MAX_JUMPS + 1):
            var = s2 + n * js2
            logs.append(
                log_pois[n] - 0.5 * (math.log(2 * math.pi * var) + (v - a - n * jm) ** 2 / var)
            )
        top = max(logs)
        ex = [math.exp(c - top) for c in logs]
        norm = sum(ex)
        total += top + math.log(norm)
        weights.append([e / norm for e in ex])
    return weights, total


def _solve2(a11: float, a12: float, a22: float, b1: float, b2: float) -> tuple[float, float]:
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-300:
        return b1 / a11 if a11 else 0.0, 0.0
    return (a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det


def fit_merton(
    data: Any,
    dt: float = 1.0 / 252.0,
    *,
    kind: str = "prices",
    symbol: str | None = None,
    field: str = "close",
    max_iter: int = 300,
) -> MertonParams:
    """EM fit of the Merton model to log returns (Poisson-mixture of Gaussians).

    Per step, ``x ~ sum_n Pois(n; lam dt) N(a + n jm, s^2 + n js^2)`` with
    ``a = (mu - sigma^2/2 - lam k) dt``.  E-step: posterior jump counts.  M-step:
    ``Lam = mean(E[n])``; ``(a, jm)`` by weighted least squares with weights ``w/(s^2 + n js^2)``;
    ``(s^2, js^2)`` by a scoring-style weighted regression of squared residuals on
    ``(1, n)`` with weights ``w / var_n^2``.  Starts from robust (MAD) outlier moments.
    """
    if not dt > 0:
        raise ValueError("dt must be positive")
    x = _log_returns(data, kind, symbol, field, minimum=100)
    t = len(x)
    srt = sorted(x)
    med = srt[t // 2]
    mad = sorted(abs(v - med) for v in x)[t // 2]
    rsd = max(1.4826 * mad, 1e-12)
    out = [v for v in x if abs(v - med) > 3.0 * rsd]
    core = [v for v in x if abs(v - med) <= 3.0 * rsd]
    cm, cv = _mean_var(core)
    s2 = max(cv, 1e-14)
    a = cm
    if len(out) >= 3:
        lam = max(len(out) / t, 1e-4)
        om, ov = _mean_var([v - a for v in out])
        jm, js2 = om, max(ov, 1e-8)
    else:
        lam, jm, js2 = 1e-3, 0.0, s2
    prev = -math.inf
    ll = prev
    for _ in range(max_iter):
        w, ll = _merton_posteriors(x, a, s2, lam, jm, js2)
        if ll - prev < 1e-9 * (1.0 + abs(ll)):
            break
        prev = ll
        lam = max(sum(wi[n] * n for wi in w for n in range(MAX_JUMPS + 1)) / t, 1e-8)
        s11 = s12 = s22 = b1 = b2 = 0.0
        for v, wi in zip(x, w, strict=True):
            for n in range(MAX_JUMPS + 1):
                k = wi[n] / (s2 + n * js2)
                s11 += k
                s12 += k * n
                s22 += k * n * n
                b1 += k * v
                b2 += k * n * v
        a, jm = _solve2(s11, s12, s22, b1, b2)
        t11 = t12 = t22 = c1 = c2 = 0.0
        for v, wi in zip(x, w, strict=True):
            for n in range(MAX_JUMPS + 1):
                k = wi[n] / (s2 + n * js2) ** 2
                e2 = (v - a - n * jm) ** 2
                t11 += k
                t12 += k * n
                t22 += k * n * n
                c1 += k * e2
                c2 += k * n * e2
        s2n, js2n = _solve2(t11, t12, t22, c1, c2)
        s2, js2 = max(s2n, 1e-14), max(js2n, 1e-10)
    sigma = math.sqrt(s2 / dt)
    intensity = lam / dt
    k_bar = math.exp(jm + 0.5 * js2) - 1.0
    mu = a / dt + 0.5 * sigma * sigma + intensity * k_bar
    return MertonParams(mu, sigma, intensity, jm, math.sqrt(js2), dt, ll)
