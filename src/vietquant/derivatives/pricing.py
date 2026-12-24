"""Reference option pricing: Black-Scholes, Merton jumps, CRR trees and Longstaff-Schwartz.

Pure Python (stdlib only).  These are the *known answers* the derivative RL environments
(``vietquant/Hedging-v0``, ``vietquant/AmericanOption-v0``) are judged against:

* :func:`bs_price`, :func:`bs_delta`, :func:`bs_gamma`, :func:`bs_vega`, :func:`implied_vol` --
  Black & Scholes (1973) / Merton (1973) with a continuous dividend yield ``q``.
* :func:`merton_price`, :func:`merton_delta`, :func:`merton_gamma` -- Merton (1976) jump
  diffusion as a Poisson-weighted series of Black-Scholes prices.
* :func:`crr_tree` / :func:`crr_price` -- Cox, Ross & Rubinstein (1979) binomial tree for
  European, American and Bermudan exercise, with the optimal exercise boundary.
* :func:`lsm_fit` / :func:`lsm_price` -- Longstaff & Schwartz (2001) least-squares Monte Carlo
  with polynomial regression solved in pure Python.  ``lsm_fit`` returns an exercise rule
  that can be evaluated on *independent* paths (a lower-biased, honest estimate of the policy
  value, Longstaff & Schwartz section 3).

Conventions: ``kind`` is ``"call"`` or ``"put"``, rates and yields are continuously
compounded annual numbers, ``t`` is years to maturity.  Price paths are path-major lists
``paths[i][j]`` with ``j = 0`` the initial value, as produced by ``vietquant.synth``.
"""

from __future__ import annotations

import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Kind = Literal["call", "put"]

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x / _SQRT2)


def norm_pdf(x: float) -> float:
    """Standard normal density."""
    return math.exp(-0.5 * x * x) / _SQRT2PI


def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")


def _check_bs(s: float, k: float, t: float, sigma: float) -> None:
    if not (math.isfinite(s) and s > 0):
        raise ValueError("s must be positive and finite")
    if not (math.isfinite(k) and k > 0):
        raise ValueError("k must be positive and finite")
    if not (math.isfinite(t) and t >= 0):
        raise ValueError("t must be nonnegative and finite")
    if not (math.isfinite(sigma) and sigma >= 0):
        raise ValueError("sigma must be nonnegative and finite")


def payoff(kind: Kind, s: float, k: float) -> float:
    """Intrinsic value ``max(s - k, 0)`` (call) or ``max(k - s, 0)`` (put)."""
    return max(s - k, 0.0) if kind == "call" else max(k - s, 0.0)


def _d1d2(s: float, k: float, t: float, r: float, sigma: float, q: float) -> tuple[float, float]:
    vol = sigma * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / vol
    return d1, d1 - vol


# ------------------------------------------------------------------------------ Black-Scholes
def bs_price(
    s: float, k: float, t: float, r: float, sigma: float, q: float = 0.0, kind: Kind = "call"
) -> float:
    """Black-Scholes-Merton price of a European option.

    At ``t = 0`` or ``sigma = 0`` the price is the discounted intrinsic value of the forward.
    """
    _check_kind(kind)
    _check_bs(s, k, t, sigma)
    if t == 0.0 or sigma == 0.0:
        fwd = s * math.exp(-q * t)
        disc = k * math.exp(-r * t)
        return max(fwd - disc, 0.0) if kind == "call" else max(disc - fwd, 0.0)
    d1, d2 = _d1d2(s, k, t, r, sigma, q)
    fwd, disc = s * math.exp(-q * t), k * math.exp(-r * t)
    if kind == "call":
        return fwd * norm_cdf(d1) - disc * norm_cdf(d2)
    return disc * norm_cdf(-d2) - fwd * norm_cdf(-d1)


def bs_delta(
    s: float, k: float, t: float, r: float, sigma: float, q: float = 0.0, kind: Kind = "call"
) -> float:
    """``dV/dS``.  At expiry (or zero vol) the step function of the forward moneyness."""
    _check_kind(kind)
    _check_bs(s, k, t, sigma)
    if t == 0.0 or sigma == 0.0:
        itm = s * math.exp(-q * t) > k * math.exp(-r * t)
        if kind == "call":
            return math.exp(-q * t) if itm else 0.0
        return 0.0 if itm else -math.exp(-q * t)
    d1, _ = _d1d2(s, k, t, r, sigma, q)
    if kind == "call":
        return math.exp(-q * t) * norm_cdf(d1)
    return -math.exp(-q * t) * norm_cdf(-d1)


def bs_gamma(
    s: float, k: float, t: float, r: float, sigma: float, q: float = 0.0, kind: Kind = "call"
) -> float:
    """``d2V/dS2`` (identical for calls and puts); 0 at expiry or zero vol."""
    _check_kind(kind)
    _check_bs(s, k, t, sigma)
    if t == 0.0 or sigma == 0.0:
        return 0.0
    d1, _ = _d1d2(s, k, t, r, sigma, q)
    return math.exp(-q * t) * norm_pdf(d1) / (s * sigma * math.sqrt(t))


def bs_vega(
    s: float, k: float, t: float, r: float, sigma: float, q: float = 0.0, kind: Kind = "call"
) -> float:
    """``dV/dsigma`` per unit of volatility (identical for calls and puts)."""
    _check_kind(kind)
    _check_bs(s, k, t, sigma)
    if t == 0.0 or sigma == 0.0:
        return 0.0
    d1, _ = _d1d2(s, k, t, r, sigma, q)
    return s * math.exp(-q * t) * norm_pdf(d1) * math.sqrt(t)


def implied_vol(
    price: float,
    s: float,
    k: float,
    t: float,
    r: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    """Black-Scholes implied volatility by bracketed Newton-Raphson.

    Newton steps on the (monotone in sigma) price are accepted only inside a shrinking
    bracket ``[lo, hi]``; otherwise bisection takes over, so convergence is guaranteed.
    Raises ``ValueError`` when ``t = 0`` or ``price`` violates the no-arbitrage bounds: at or
    above the underlying/strike bound, or below the discounted forward intrinsic value by more
    than ``1e-14`` of the larger of ``s e^(-qt)`` and ``k e^(-rt)``.  A price at the lower bound
    (to a few ulp of that larger value) or within the rounding margin below it returns ``0.0``.
    ``tol`` is relative to the time value ``price - lower bound``, so the result does not
    depend on the units of the price.
    """
    _check_kind(kind)
    _check_bs(s, k, t, 0.0)
    if t <= 0.0:
        raise ValueError("implied volatility needs t > 0")
    fwd, disc = s * math.exp(-q * t), k * math.exp(-r * t)
    lower = max(fwd - disc, 0.0) if kind == "call" else max(disc - fwd, 0.0)
    upper = fwd if kind == "call" else disc
    # an in-the-money bound fwd - disc carries the rounding of the larger term; 0 is exact
    slack = 4.0 * sys.float_info.epsilon * max(fwd, disc) if lower > 0.0 else 0.0
    # rounding in a model price (a COS price of -3e-14 for a deep out-of-the-money option)
    # must not abort; anything further below the bound is an arbitrage violation
    floor = lower - 1e-14 * max(fwd, disc)
    if not math.isfinite(price) or price < floor or price >= upper:
        raise ValueError(f"price {price} violates the no-arbitrage bounds [{lower}, {upper})")
    if price <= lower + slack:
        return 0.0
    time_value = price - lower
    lo, hi = 1e-9, 1.0
    while bs_price(s, k, t, r, hi, q, kind) < price:
        hi *= 2.0
        if hi > 1e4:
            raise ValueError("implied volatility above 10000 (price too close to the upper bound)")
    sigma = min(max(math.sqrt(2.0 * abs(math.log(fwd / disc)) / t), 0.2), hi)
    for _ in range(max_iter):
        diff = bs_price(s, k, t, r, sigma, q, kind) - price
        if abs(diff) <= tol * time_value:
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = bs_vega(s, k, t, r, sigma, q, kind)
        nxt = sigma - diff / vega if vega > 0.0 else lo - 1.0
        sigma = nxt if lo < nxt < hi else 0.5 * (lo + hi)
        if hi - lo < 1e-15:
            break
    return sigma


# ------------------------------------------------------------------------------ Merton jumps
def _merton_sum(
    fn: str,
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    jump_intensity: float,
    jump_mean: float,
    jump_std: float,
    q: float,
    kind: Kind,
) -> float:
    """Merton (1976) as a Poisson-weighted series of Black-Scholes values.

    With ``kappa = E[J] - 1``, ``sigma_n^2 = sigma^2 + n jump_std^2 / t`` and ``lam`` the jump
    intensity, call prices, deltas and gammas sum ``Poisson(n; lam (1 + kappa) t)`` times the
    Black-Scholes value at spot ``s`` and rate ``r - lam kappa + n log(1 + kappa) / t``; those
    terms are bounded by ``s e^(-qt)``, ``e^(-qt)`` and ``e^(-qt) / (s sigma_n sqrt(2 pi t))``.
    A put price sums ``Poisson(n; lam t)`` times the Black-Scholes put at spot
    ``s (1 + kappa)^n e^(-lam kappa t)`` and rate ``r``, the same series rearranged so that every
    term is bounded by ``k e^(-rt)`` (in the first form the put terms grow like
    ``(1 + kappa)^(-n)``, which moves the mass of the sum from ``lam (1 + kappa) t`` to
    ``lam t``).  Each sum stops once the Poisson weight is below ``1e-16`` past its mean, so the
    truncation error does not depend on that mean.  The weights are formed in logs because
    ``exp(-mean)`` underflows for a mean above 745.
    """
    _check_kind(kind)
    _check_bs(s, k, t, sigma)
    if jump_intensity < 0 or jump_std < 0:
        raise ValueError("jump_intensity and jump_std must be nonnegative")
    func = {"price": bs_price, "delta": bs_delta, "gamma": bs_gamma}[fn]
    if t == 0.0 or jump_intensity == 0.0:
        return func(s, k, t, r, sigma, q, kind)
    log_jump = jump_mean + 0.5 * jump_std**2  # log(1 + kappa), finite when kappa rounds to -1
    kappa = math.expm1(log_jump)
    put_price = fn == "price" and kind == "put"
    log_mean = math.log(jump_intensity * t) + (0.0 if put_price else log_jump)
    mean = math.exp(log_mean)
    log_moneyness = math.log(s) - math.log(k) - jump_intensity * kappa * t
    disc = math.exp(-r * t)
    total = 0.0
    n = 0
    while True:
        weight = math.exp(n * log_mean - mean - math.lgamma(n + 1.0))
        sigma_n = math.sqrt(sigma**2 + n * jump_std**2 / t)
        if put_price:
            # The put is homogeneous in (spot, strike); x is log(spot after n jumps / strike).
            # Below -700, -d2 > sqrt(1400) for every sigma_n: the put is k e^(-rt) to double
            # precision.  Above 700 the term equals the first-form term, which is below
            # k e^(-r_n t) < s e^(-rt) e^-700, and is dropped.
            x = log_moneyness + n * log_jump
            if x < -700.0:
                total += weight * k * disc
            elif x <= 700.0:
                total += weight * k * bs_price(math.exp(x), 1.0, t, r, sigma_n, q, "put")
        else:
            r_n = r - jump_intensity * kappa + n * log_jump / t
            total += weight * func(s, k, t, r_n, sigma_n, q, kind)
        if n > mean and weight < 1e-16:
            return total
        n += 1


def merton_price(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    jump_intensity: float,
    jump_mean: float,
    jump_std: float,
    q: float = 0.0,
    kind: Kind = "call",
) -> float:
    """European option price under Merton (1976) jump diffusion with compensated drift.

    The dynamics are those of ``vietquant.synth.merton_paths`` with ``mu = r - q``.  The
    Poisson-weighted series of Black-Scholes prices runs until the Poisson weight past the
    series' mean is below ``1e-16``, for any ``jump_intensity * t``; a call sums at Poisson mean
    ``jump_intensity (1 + kappa) t`` and a put at ``jump_intensity t``, so that every term stays
    below ``s e^(-qt)`` or ``k e^(-rt)``.
    """
    return _merton_sum("price", s, k, t, r, sigma, jump_intensity, jump_mean, jump_std, q, kind)


def merton_delta(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    jump_intensity: float,
    jump_mean: float,
    jump_std: float,
    q: float = 0.0,
    kind: Kind = "call",
) -> float:
    """``dV/dS`` of :func:`merton_price` (the weighted Black-Scholes deltas)."""
    return _merton_sum("delta", s, k, t, r, sigma, jump_intensity, jump_mean, jump_std, q, kind)


def merton_gamma(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    jump_intensity: float,
    jump_mean: float,
    jump_std: float,
    q: float = 0.0,
    kind: Kind = "call",
) -> float:
    """``d2V/dS2`` of :func:`merton_price`."""
    return _merton_sum("gamma", s, k, t, r, sigma, jump_intensity, jump_mean, jump_std, q, kind)


# ------------------------------------------------------------------------------ CRR tree
@dataclass(frozen=True, slots=True)
class CRRResult:
    """Output of :func:`crr_tree`.

    ``boundary[i]`` is the critical underlying price at tree step ``i`` (time ``i t / steps``):
    exercise is optimal for ``s <= boundary[i]`` (put) or ``s >= boundary[i]`` (call).  It is
    ``None`` at steps without exercise right or where exercise is never optimal.  The
    boundary is the linear interpolation of ``intrinsic - continuation`` between the two
    adjacent nodes where it changes sign.
    """

    price: float
    delta: float
    boundary: tuple[float | None, ...]
    steps: int
    exercise_steps: tuple[int, ...]


def crr_tree(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "put",
    *,
    steps: int = 200,
    style: Literal["european", "american", "bermudan"] = "american",
    exercise_steps: Sequence[int] | None = None,
) -> CRRResult:
    """Cox-Ross-Rubinstein binomial tree: ``u = exp(sigma sqrt(dt))``, ``d = 1/u``.

    ``style="american"`` allows exercise at every step, ``"european"`` only at maturity and
    ``"bermudan"`` at the given tree step indices ``exercise_steps`` (maturity is always
    included).  ``delta`` is the tree delta at the root from the two step-1 nodes (``steps``
    must be at least 1).
    """
    _check_kind(kind)
    _check_bs(s, k, t, sigma)
    if t <= 0 or sigma <= 0:
        raise ValueError("crr_tree needs t > 0 and sigma > 0")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive int")
    if style == "american":
        allowed = set(range(steps + 1))
    elif style == "european":
        allowed = {steps}
    elif style == "bermudan":
        if exercise_steps is None:
            raise ValueError("bermudan style needs exercise_steps")
        allowed = {int(i) for i in exercise_steps} | {steps}
        if min(allowed) < 0 or max(allowed) > steps:
            raise ValueError("exercise_steps must lie in [0, steps]")
    else:
        raise ValueError("style must be 'european', 'american' or 'bermudan'")
    dt = t / steps
    up = math.exp(sigma * math.sqrt(dt))
    down = 1.0 / up
    growth = math.exp((r - q) * dt)
    p = (growth - down) / (up - down)
    if not 0.0 < p < 1.0:
        raise ValueError("risk-neutral probability outside (0, 1); increase steps")
    disc = math.exp(-r * dt)
    boundary: list[float | None] = [None] * (steps + 1)
    boundary[steps] = k  # at maturity exercise is optimal exactly when intrinsic > 0
    # node j of layer i has j ups: S = s * up^(2j - i)
    values = [payoff(kind, s * up ** (2 * j - steps), k) for j in range(steps + 1)]
    delta = (values[1] - values[0]) / (s * up - s * down) if steps == 1 else 0.0
    for i in range(steps - 1, -1, -1):
        prices = [s * up ** (2 * j - i) for j in range(i + 1)]
        cont = [disc * (p * values[j + 1] + (1.0 - p) * values[j]) for j in range(i + 1)]
        if i in allowed:
            intrinsic = [payoff(kind, x, k) for x in prices]
            flags = [e > 0.0 and c <= e for e, c in zip(intrinsic, cont, strict=True)]
            boundary[i] = _boundary(kind, prices, cont, k, flags)
            values = [e if f else c for e, c, f in zip(intrinsic, cont, flags, strict=True)]
        else:
            values = cont
        if i == 1:
            delta = (values[1] - values[0]) / (s * up - s * down)
    return CRRResult(values[0], delta, tuple(boundary), steps, tuple(sorted(allowed)))


def _boundary(
    kind: Kind,
    prices: Sequence[float],
    cont: Sequence[float],
    k: float,
    exercise: Sequence[bool],
) -> float | None:
    """Critical price at one layer: sign change of ``intrinsic - continuation`` between nodes."""
    if not any(exercise):
        return None
    n = len(prices)
    if kind == "put":
        a = max(j for j in range(n) if exercise[j])
        if a == n - 1:
            return prices[a]
        b = a + 1
    else:
        a = min(j for j in range(n) if exercise[j])
        if a == 0:
            return prices[a]
        b = a - 1
    ga = payoff(kind, prices[a], k) - cont[a]
    gb = payoff(kind, prices[b], k) - cont[b]
    if ga == gb:
        return prices[a]
    frac = ga / (ga - gb)
    level = prices[a] + frac * (prices[b] - prices[a])
    return min(level, k) if kind == "put" else max(level, k)


def crr_price(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "put",
    *,
    steps: int = 200,
    style: Literal["european", "american", "bermudan"] = "american",
    exercise_steps: Sequence[int] | None = None,
) -> float:
    """Price from :func:`crr_tree` (see there for the arguments)."""
    return crr_tree(
        s, k, t, r, sigma, q, kind, steps=steps, style=style, exercise_steps=exercise_steps
    ).price


# ------------------------------------------------------------------------------ LSM
def _monomials(n_vars: int, degree: int) -> list[tuple[int, ...]]:
    """Exponent tuples of all monomials of total degree <= ``degree``."""
    out: list[tuple[int, ...]] = [()]
    for _ in range(n_vars):
        out = [(*e, d) for e in out for d in range(degree + 1 - sum(e))]
    return out


def _solve_spd(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``a x = b`` for a symmetric positive definite ``a`` by Cholesky (ridge-guarded)."""
    n = len(b)
    ridge = 1e-10 * max(1.0, sum(a[i][i] for i in range(n)) / n)
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            acc = a[i][j] - sum(chol[i][m] * chol[j][m] for m in range(j))
            if i == j:
                chol[i][i] = math.sqrt(max(acc + ridge, 1e-300))
            else:
                chol[i][j] = acc / chol[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(chol[i][m] * y[m] for m in range(i))) / chol[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(chol[m][i] * x[m] for m in range(i + 1, n))) / chol[i][i]
    return x


@dataclass(frozen=True, slots=True)
class LSMModel:
    """Fitted Longstaff-Schwartz exercise rule.

    ``coefficients[step]`` are the regression weights of the continuation value (in time-
    ``step`` money) on the monomial basis of ``(s / strike[, v / v_scale])``; ``None`` for steps
    without exercise right.  Step 0 uses the constant (mean continuation) because all paths
    share the same state there.
    """

    strike: float
    rate: float
    dt: float
    kind: str
    degree: int
    n_steps: int
    exercise_steps: tuple[int, ...]
    coefficients: dict[int, list[float] | None]
    v_scale: float | None

    def _features(self, s: float, v: float | None, step: int) -> list[float]:
        if step == 0:
            return [1.0]
        x = s / self.strike
        if self.v_scale is None:
            return [x**e for (e,) in _monomials(1, self.degree)]
        if v is None:
            raise ValueError("this model was fitted with variances; pass v")
        y = v / self.v_scale
        return [x**a * y**b for a, b in _monomials(2, self.degree)]

    def continuation(self, step: int, s: float, v: float | None = None) -> float:
        """Regression estimate of the continuation value at ``step`` (time-``step`` money)."""
        coef = self.coefficients.get(step)
        if coef is None:
            raise ValueError(f"step {step} has no exercise right")
        return sum(c * f for c, f in zip(coef, self._features(s, v, step), strict=True))

    def should_exercise(self, step: int, s: float, v: float | None = None) -> bool:
        """Exercise iff the intrinsic value is positive and beats the continuation estimate."""
        if step == self.n_steps:
            return True
        if step not in self.coefficients:
            return False
        value = payoff(self.kind, s, self.strike)  # type: ignore[arg-type]
        return value > 0.0 and value >= self.continuation(step, s, v)

    def price(
        self,
        paths: Sequence[Sequence[float]],
        variances: Sequence[Sequence[float]] | None = None,
    ) -> tuple[float, float]:
        """Mean and standard error of the discounted payoff of this rule on ``paths``."""
        if not paths:
            raise ValueError("paths must be non-empty")
        values = []
        for i, path in enumerate(paths):
            if len(path) != self.n_steps + 1:
                raise ValueError(f"every path needs {self.n_steps + 1} points")
            for step in self.exercise_steps:
                v = None if variances is None else variances[i][step]
                if self.should_exercise(step, path[step], v):
                    values.append(
                        math.exp(-self.rate * self.dt * step)
                        * payoff(self.kind, path[step], self.strike)  # type: ignore[arg-type]
                    )
                    break
        n = len(values)
        mean = sum(values) / n
        var = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 0.0
        return mean, math.sqrt(var / n)


def lsm_fit(
    paths: Sequence[Sequence[float]],
    strike: float,
    rate: float,
    dt: float,
    kind: Kind = "put",
    *,
    degree: int = 3,
    exercise_steps: Sequence[int] | None = None,
    variances: Sequence[Sequence[float]] | None = None,
) -> LSMModel:
    """Fit the Longstaff & Schwartz (2001) exercise rule on training ``paths``.

    Going backwards over the exercise steps, the discounted future cash flow of the
    in-the-money paths is regressed on the monomials of ``s / strike`` (and of the variance for
    stochastic-volatility paths when ``variances`` is given: all terms of total degree <=
    ``degree``); a path exercises where the intrinsic value exceeds the fitted continuation.
    The last step (maturity) is always an exercise step.  Use ``LSMModel.price`` on fresh paths
    for an unbiased-in-sample-selection estimate.
    """
    _check_kind(kind)
    if not paths or len(paths[0]) < 2:
        raise ValueError("paths must be a non-empty list of paths with at least 2 points")
    n_steps = len(paths[0]) - 1
    if any(len(p) != n_steps + 1 for p in paths):
        raise ValueError("all paths must have the same length")
    if not (math.isfinite(strike) and strike > 0 and math.isfinite(dt) and dt > 0):
        raise ValueError("strike and dt must be positive and finite")
    if isinstance(degree, bool) or not isinstance(degree, int) or not 1 <= degree <= 8:
        raise ValueError("degree must be an int in [1, 8]")
    if variances is not None and (
        len(variances) != len(paths) or any(len(v) != n_steps + 1 for v in variances)
    ):
        raise ValueError("variances must match paths")
    steps = set(range(n_steps + 1)) if exercise_steps is None else {int(i) for i in exercise_steps}
    steps.add(n_steps)
    if min(steps) < 0 or max(steps) > n_steps:
        raise ValueError("exercise_steps must lie in [0, n_steps]")
    n = len(paths)
    v_scale: float | None = None
    if variances is not None:
        v_scale = sum(sum(v) for v in variances) / (n * (n_steps + 1))
        if not v_scale > 0:
            raise ValueError("variances must be positive on average")
    model = LSMModel(strike, rate, dt, kind, degree, n_steps, tuple(sorted(steps)), {}, v_scale)
    disc = math.exp(-rate * dt)
    cash = [payoff(kind, p[n_steps], strike) for p in paths]  # value at the current step's time
    model.coefficients[n_steps] = None
    for step in range(n_steps - 1, -1, -1):
        cash = [c * disc for c in cash]
        if step not in steps:
            continue
        if step == 0:
            model.coefficients[0] = [sum(cash) / n]
            continue
        itm = [i for i in range(n) if payoff(kind, paths[i][step], strike) > 0.0]
        rows = [
            model._features(paths[i][step], None if variances is None else variances[i][step], step)
            for i in itm
        ]
        m = len(_monomials(1 if v_scale is None else 2, degree))
        if len(itm) < 2 * m:
            # too few in-the-money paths to regress: fall back to their mean continuation
            mean = sum(cash[i] for i in itm) / len(itm) if itm else 0.0
            coef = [mean] + [0.0] * (m - 1)
        else:
            xtx = [[0.0] * m for _ in range(m)]
            xty = [0.0] * m
            for row, i in zip(rows, itm, strict=True):
                y = cash[i]
                for a in range(m):
                    xty[a] += row[a] * y
                    ra = row[a]
                    xa = xtx[a]
                    for b in range(a + 1):
                        xa[b] += ra * row[b]
            for a in range(m):
                for b in range(a):
                    xtx[b][a] = xtx[a][b]
            coef = _solve_spd(xtx, xty)
        model.coefficients[step] = coef
        for row, i in zip(rows, itm, strict=True):
            ex = payoff(kind, paths[i][step], strike)
            if ex >= sum(c * f for c, f in zip(coef, row, strict=True)):
                cash[i] = ex
    return model


@dataclass(frozen=True, slots=True)
class LSMResult:
    """:func:`lsm_price` output: out-of-sample price with standard error, plus the model."""

    price: float
    stderr: float
    in_sample: float
    model: LSMModel


def lsm_price(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "put",
    *,
    n_steps: int = 50,
    n_train: int = 5000,
    n_test: int = 20000,
    degree: int = 3,
    exercise_steps: Sequence[int] | None = None,
    seed: int = 0,
) -> LSMResult:
    """American/Bermudan option price under GBM by LSM with independent train and test paths.

    Paths come from ``vietquant.synth.gbm_paths`` with drift ``r - q``.  ``price`` is the mean
    discounted payoff of the fitted rule on ``n_test`` fresh paths (lower-biased up to
    discretisation of the exercise dates); ``in_sample`` is the training-path estimate
    ``max(intrinsic, mean continuation)``.
    """
    from vietquant.synth import gbm_paths

    dt = t / n_steps
    rng = random.Random(seed)
    train = gbm_paths(s, r - q, sigma, dt, n_steps, n_train, rng)
    model = lsm_fit(train, k, r, dt, kind, degree=degree, exercise_steps=exercise_steps)
    in_sample, _ = model.price(train)
    test = gbm_paths(s, r - q, sigma, dt, n_steps, n_test, rng)
    price, stderr = model.price(test)
    return LSMResult(price, stderr, in_sample, model)
