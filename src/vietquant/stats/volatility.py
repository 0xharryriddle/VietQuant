"""GARCH(1,1) by maximum likelihood (standard library only).

``sigma2[t] = omega + alpha * eps[t-1]**2 + beta * sigma2[t-1]`` with ``eps = r - mu``.
Constraints ``omega > 0``, ``alpha, beta >= 0``, ``alpha + beta < 1`` are enforced by a smooth
re-parameterization and the likelihood is maximised with Nelder-Mead from several starts.

Causality: a *fitted* model uses the whole sample it was fit on (parameters are look-ahead
for in-sample dates).  For decisions fit on past data only (see ``features`` ``garch_vol``,
which refits on an expanding window) and use :meth:`GarchModel.filter`, whose ``sigma[t]``
uses returns up to ``t - 1``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from vietquant.stats._validate import finite_series

_LOG_2PI = math.log(2.0 * math.pi)


def _sigmoid(v: float) -> float:
    v = max(-35.0, min(35.0, v))
    return 1.0 / (1.0 + math.exp(-v))


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _nelder_mead(
    f: Callable[[Sequence[float]], float],
    x0: Sequence[float],
    *,
    step: float = 0.4,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> tuple[list[float], float]:
    n = len(x0)
    simplex = [list(x0)]
    for i in range(n):
        p = list(x0)
        p[i] += step
        simplex.append(p)
    values = [f(p) for p in simplex]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=values.__getitem__)
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        best0 = simplex[0]
        spread = max(abs(q[j] - best0[j]) for q in simplex[1:] for j in range(n))
        if abs(values[-1] - values[0]) < tol and spread < 1e-6:
            break
        centroid = [sum(p[j] for p in simplex[:-1]) / n for j in range(n)]

        worst = simplex[-1]

        def point(
            t: float, centroid: list[float] = centroid, worst: list[float] = worst
        ) -> list[float]:
            return [c + t * (w - c) for c, w in zip(centroid, worst, strict=True)]

        xr = point(-1.0)
        fr = f(xr)
        if fr < values[0]:
            xe = point(-2.0)
            fe = f(xe)
            simplex[-1], values[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = xr, fr
        else:
            xc = point(-0.5) if fr < values[-1] else point(0.5)
            fc = f(xc)
            if fc < min(fr, values[-1]):
                simplex[-1], values[-1] = xc, fc
            else:
                best = simplex[0]
                simplex = [best] + [
                    [b + 0.5 * (p - b) for b, p in zip(best, q, strict=True)] for q in simplex[1:]
                ]
                values = [values[0]] + [f(p) for p in simplex[1:]]
    best_i = min(range(n + 1), key=values.__getitem__)
    return simplex[best_i], values[best_i]


@dataclass(frozen=True, slots=True)
class GarchModel:
    """A fitted GARCH(1,1) (``dist`` ``"normal"`` or Student-t with ``nu`` degrees of freedom)."""

    mu: float
    omega: float
    alpha: float
    beta: float
    loglik: float
    n_obs: int
    dist: str = "normal"
    nu: float | None = None

    @property
    def persistence(self) -> float:
        """``alpha + beta``."""
        return self.alpha + self.beta

    @property
    def half_life(self) -> float:
        """Bars for a variance shock to decay by half: ``ln 0.5 / ln(alpha + beta)``."""
        p = self.persistence
        return math.log(0.5) / math.log(p) if 0.0 < p < 1.0 else 0.0

    @property
    def unconditional_vol(self) -> float:
        """Long-run per-bar volatility ``sqrt(omega / (1 - alpha - beta))``."""
        return math.sqrt(self.omega / (1.0 - self.persistence))

    def sigma_path(self, returns: Sequence[float]) -> list[float]:
        """One-step-ahead sigma for each of ``len(returns) + 1`` bars.

        Entry ``t`` uses ``returns[0..t-1]``; the last entry is the forecast for the bar after
        the sample.  Starts from the unconditional variance, so it uses no data of its own
        from the future.  Causal.
        """
        r = finite_series(returns, "returns", minimum=0)
        omega, alpha, beta, mu = self.omega, self.alpha, self.beta, self.mu
        s2 = omega / (1.0 - alpha - beta)
        out = [math.sqrt(s2)]
        for v in r:
            e = v - mu
            s2 = omega + alpha * e * e + beta * s2
            out.append(math.sqrt(s2))
        return out

    def filter(self, returns: Sequence[float]) -> list[float]:
        """Conditional sigma per bar, ``sigma[t]`` using returns up to ``t - 1`` (causal)."""
        return self.sigma_path(returns)[:-1]

    def forecast(self, h: int, *, last_returns: Sequence[float]) -> list[float]:
        """Per-bar volatility forecasts for the next ``h`` bars given the observed history."""
        if isinstance(h, bool) or not isinstance(h, int) or h < 1:
            raise ValueError(f"h must be a positive integer, got {h!r}")
        s2 = self.sigma_path(last_returns)[-1] ** 2
        long_run = self.unconditional_vol**2
        p = self.persistence
        return [math.sqrt(long_run + p**k * (s2 - long_run)) for k in range(h)]


def _neg_loglik(
    y: Sequence[float], mu: float, omega: float, p: float, share: float, nu: float | None
) -> float:
    alpha, beta = p * share, p * (1.0 - share)
    s2 = omega / (1.0 - p)
    acc = 0.0
    log = math.log
    if nu is None:
        for v in y:
            e = v - mu
            e2 = e * e
            acc += log(s2) + e2 / s2
            s2 = omega + alpha * e2 + beta * s2
        return 0.5 * (acc + len(y) * _LOG_2PI)
    k = (nu + 1.0) / 2.0
    scale = nu - 2.0
    const = math.lgamma(k) - math.lgamma(nu / 2.0) - 0.5 * math.log(math.pi * scale)
    for v in y:
        e = v - mu
        e2 = e * e
        acc += 0.5 * log(s2) + k * math.log1p(e2 / (scale * s2))
        s2 = omega + alpha * e2 + beta * s2
    return acc - len(y) * const


def fit_garch(
    returns: Sequence[float],
    *,
    mean: bool = True,
    dist: str = "normal",
    start: GarchModel | None = None,
) -> GarchModel:
    """Fit GARCH(1,1) by maximum likelihood.

    ``mean=True`` estimates a constant mean ``mu`` (else 0).  ``dist`` is ``"normal"`` or
    ``"t"`` (standardised Student-t, ``nu > 2`` estimated).  ``start`` warm-starts from a
    previous fit (used by expanding-window refits).  Needs at least 50 observations.
    Parameters are estimated on the entire given sample.
    """
    if dist not in ("normal", "t"):
        raise ValueError(f"dist must be 'normal' or 't', got {dist!r}")
    r = finite_series(returns, "returns", minimum=50)
    n = len(r)
    m0 = sum(r) / n
    scale = math.sqrt(sum((v - m0) ** 2 for v in r) / n)
    if scale <= 0.0 or scale * scale <= 1e-24 * m0 * m0:
        raise ValueError("returns are constant; GARCH is not identified")
    y = [v / scale for v in r]
    use_t = dist == "t"

    def unpack(theta: Sequence[float]) -> tuple[float, float, float, float, float | None]:
        mu = theta[0] if mean else 0.0
        omega = math.exp(max(-30.0, min(10.0, theta[1])))
        p = _sigmoid(theta[2]) * 0.9999
        share = _sigmoid(theta[3])
        nu = 2.05 + math.exp(max(-10.0, min(6.0, theta[4]))) if use_t else None
        return mu, omega, p, share, nu

    def objective(theta: Sequence[float]) -> float:
        mu, omega, p, share, nu = unpack(theta)
        value = _neg_loglik(y, mu, omega, p, share, nu)
        return value if math.isfinite(value) else 1e300

    starts: list[list[float]] = []
    if start is not None:
        p0 = min(max(start.persistence, 0.01), 0.999)
        share0 = min(max(start.alpha / max(start.persistence, 1e-12), 0.02), 0.98)
        starts.append(
            [
                start.mu / scale if mean else 0.0,
                math.log(max(start.omega / scale**2, 1e-10)),
                _logit(p0 / 0.9999),
                _logit(share0),
                math.log(max((start.nu or 8.0) - 2.05, 1e-3)),
            ]
        )
    else:
        for alpha0, beta0 in ((0.05, 0.90), (0.12, 0.75)):
            p0 = alpha0 + beta0
            starts.append(
                [
                    m0 / scale,
                    math.log(1.0 - p0),
                    _logit(p0 / 0.9999),
                    _logit(alpha0 / p0),
                    math.log(6.0),
                ]
            )
    best: tuple[list[float], float] | None = None
    for x0 in starts:
        theta, val = _nelder_mead(objective, x0, max_iter=400)
        if best is None or val < best[1]:
            best = (theta, val)
    assert best is not None
    theta, val = _nelder_mead(objective, best[0], step=0.05, max_iter=300)
    if val > best[1]:
        theta, val = best
    mu, omega, p, share, nu = unpack(theta)
    return GarchModel(
        mu=mu * scale,
        omega=omega * scale**2,
        alpha=p * share,
        beta=p * (1.0 - share),
        loglik=-val - n * math.log(scale),
        n_obs=n,
        dist=dist,
        nu=nu,
    )
