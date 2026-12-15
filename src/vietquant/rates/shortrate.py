"""One-factor short-rate models: Vasicek, Cox-Ingersoll-Ross and Hull-White.

All formulas are under the risk-neutral measure, with ``tau = T - t`` and bond price
``P(t, T) = A(tau) exp(-B(tau) r(t))``.

Vasicek, ``dr = kappa (theta - r) dt + sigma dW``:

    B = (1 - e^(-kappa tau)) / kappa
    ln A = (theta - sigma^2 / (2 kappa^2)) (B - tau) - sigma^2 B^2 / (4 kappa)
    r(t+h) | r(t) ~ Normal(theta + (r - theta) e^(-kappa h),
                           sigma^2 (1 - e^(-2 kappa h)) / (2 kappa))

Cox-Ingersoll-Ross, ``dr = kappa (theta - r) dt + sigma sqrt(r) dW``, ``h = sqrt(kappa^2 + 2
sigma^2)``:

    B = 2 (e^(h tau) - 1) / (2 h + (kappa + h)(e^(h tau) - 1))
    A = [2 h e^((kappa + h) tau / 2) / (2 h + (kappa + h)(e^(h tau) - 1))]^(2 kappa theta / sigma^2)
    r(t+s) | r(t) = c X,  X ~ noncentral chi-square(df = 4 kappa theta / sigma^2,
                                                    nc = r e^(-kappa s) / c),
    c = sigma^2 (1 - e^(-kappa s)) / (4 kappa)

Hull-White (extended Vasicek), ``dr = (theta(t) - a r) dt + sigma dW`` with ``theta(t)`` chosen
so that the model reprices an initial curve ``P(0, T)`` with instantaneous forwards ``f(0, t)``:

    B(t, T) = (1 - e^(-a (T - t))) / a
    P(t, T) = P(0, T) / P(0, t) exp(B f(0, t) - sigma^2 (1 - e^(-2 a t)) B^2 / (4 a) - B r(t))
    r(t) | r(s) ~ Normal(r(s) e^(-a (t - s)) + alpha(t) - alpha(s) e^(-a (t - s)),
                         sigma^2 (1 - e^(-2 a (t - s))) / (2 a))
    alpha(t) = f(0, t) + sigma^2 (1 - e^(-a t))^2 / (2 a^2)

A European call with expiry ``T`` and strike ``K`` on a zero-coupon bond maturing at ``S`` is,
for Vasicek and Hull-White, ``P(S) N(d) - K P(T) N(d - s_p)`` with
``d = ln(P(S) / (K P(T))) / s_p + s_p / 2`` and
``s_p = sigma B(T, S) sqrt((1 - e^(-2 kappa T)) / (2 kappa))`` (Jamshidian 1989).  The CIR
price uses two noncentral chi-square probabilities (Cox, Ingersoll and Ross 1985).  A
swaption on a coupon bond is a sum of zero-coupon bond options with strikes set at the
short rate where the coupon bond is worth par (Jamshidian decomposition).

* :func:`vasicek_bond_price`, :func:`vasicek_yield_curve`, :func:`vasicek_transition`,
  :func:`vasicek_simulate`, :func:`vasicek_calibrate`, :func:`vasicek_bond_option`.
* :func:`cir_bond_price`, :func:`cir_yield_curve`, :func:`cir_transition`,
  :func:`cir_simulate`, :func:`cir_calibrate`, :func:`cir_bond_option`,
  :func:`feller_condition`.
* :func:`noncentral_chi2_cdf` -- CDF used by the CIR option formula.
* :class:`HullWhite` -- ``bond_price``, ``transition``, ``bond_option``, ``caplet``,
  ``floorlet``, ``swaption`` and ``simulate`` for a model fitted to a
  :class:`~vietquant.rates.curves.ZeroCurve`.
* :class:`TransitionMoments`, :class:`ShortRateFit` -- result records.

Units and conventions: rates as decimals per year, continuously compounded; times in years;
``sigma`` is the annualised volatility of the short rate (absolute for Vasicek and Hull-White,
per square root of the rate for CIR).  Bond prices are per unit face.  Simulations take
``seed`` and use ``random.Random(seed)``; equal inputs give equal paths.  Calibration works on
an observed series, so it estimates the real-world dynamics; using those parameters for
pricing assumes a zero market price of risk.

References:
    Vasicek, O. (1977), "An equilibrium characterization of the term structure", Journal of
    Financial Economics 5(2), 177-188, doi:10.1016/0304-405X(77)90016-2.
    Cox, J. C., Ingersoll, J. E. and Ross, S. A. (1985), "A theory of the term structure of
    interest rates", Econometrica 53(2), 385, doi:10.2307/1911242.
    Hull, J. and White, A. (1990), "Pricing interest-rate-derivative securities", Review of
    Financial Studies 3(4), 573-592, doi:10.1093/rfs/3.4.573.
    Jamshidian, F. (1989), "An exact bond option formula", Journal of Finance 44(1), 205-209,
    doi:10.1111/j.1540-6261.1989.tb02413.x.
    Brigo, D. and Mercurio, F. (2006), Interest Rate Models: Theory and Practice, Springer,
    doi:10.1007/978-3-540-34604-3.
    Glasserman, P. (2003), Monte Carlo Methods in Financial Engineering, Springer (exact CIR
    sampling), doi:10.1007/978-0-387-21617-1.
    Hormann, W. (1993), "The transformed rejection method for generating Poisson random
    variables", Insurance: Mathematics and Economics 12(1), 39-45,
    doi:10.1016/0167-6687(93)90997-4.

Not covered: time-dependent Hull-White parameters and calibration of ``a`` and ``sigma`` to
market volatilities, two-factor models (G2++), trees and Bermudan exercise, the market price
of risk, and negative-strike swaptions in the Jamshidian decomposition.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics.optimize import nelder_mead
from vietquant.numerics.roots import RootError, bracket_root, brentq
from vietquant.numerics.special import normal_cdf
from vietquant.rates.bonds import _check_finite, _check_positive
from vietquant.rates.curves import ZeroCurve
from vietquant.rates.swaps import payment_times
from vietquant.stats._validate import finite_series, int_at_least

__all__ = [
    "HullWhite",
    "ShortRateFit",
    "TransitionMoments",
    "cir_bond_option",
    "cir_bond_price",
    "cir_calibrate",
    "cir_simulate",
    "cir_transition",
    "cir_yield_curve",
    "feller_condition",
    "noncentral_chi2_cdf",
    "vasicek_bond_option",
    "vasicek_bond_price",
    "vasicek_calibrate",
    "vasicek_simulate",
    "vasicek_transition",
    "vasicek_yield_curve",
]

Kind = Literal["call", "put"]


@dataclass(frozen=True, slots=True)
class TransitionMoments:
    """Conditional mean and variance of the short rate after a time step.

    Attributes:
        mean: ``E[r(t + dt) | r(t)]``.
        variance: ``Var[r(t + dt) | r(t)]``.
    """

    mean: float
    variance: float


@dataclass(frozen=True, slots=True)
class ShortRateFit:
    """Maximum-likelihood estimate of a mean-reverting short-rate model.

    Attributes:
        kappa: speed of mean reversion per year.
        theta: long-run mean of the short rate.
        sigma: volatility parameter.
        loglik: maximised log-likelihood of the transitions (quasi-likelihood for
            ``method="quasi"``).
        converged: whether the optimiser settled (always ``True`` for the closed-form Vasicek
            estimate).
        method: ``"exact"`` or ``"quasi"``.
    """

    kappa: float
    theta: float
    sigma: float
    loglik: float
    converged: bool
    method: Literal["exact", "quasi"]


# --------------------------------------------------------------------------------- validation
def _check_model(kappa: float, theta: float, sigma: float, *, cir: bool) -> None:
    _check_finite(kappa, "kappa")
    _check_finite(theta, "theta")
    _check_finite(sigma, "sigma")
    if kappa <= 0.0:
        raise ValueError("kappa must be positive")
    if cir:
        if theta <= 0.0:
            raise ValueError("theta must be positive")
        if sigma <= 0.0:
            raise ValueError("sigma must be positive")
    elif sigma < 0.0:
        raise ValueError("sigma must be non-negative")


def _check_rate(r: float, *, cir: bool) -> float:
    v = _check_finite(r, "r")
    if cir and v < 0.0:
        raise ValueError("r must be non-negative")
    return v


def _check_time(value: float, name: str) -> float:
    v = _check_finite(value, name)
    if v < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return v


def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")


def _check_option(expiry: float, bond_maturity: float, strike: float, kind: str) -> None:
    _check_time(expiry, "expiry")
    _check_finite(bond_maturity, "bond_maturity")
    _check_positive(strike, "strike")
    _check_kind(kind)
    if bond_maturity <= expiry:
        raise ValueError("bond_maturity must be greater than expiry")


def _check_sim(dt: float, steps: int, paths: int) -> None:
    _check_positive(dt, "dt")
    int_at_least(steps, "steps")
    int_at_least(paths, "paths")


def _check_maturities(maturities: Sequence[float]) -> list[float]:
    out = finite_series(maturities, "maturities")
    if any(m <= 0.0 for m in out):
        raise ValueError("maturities must be positive")
    return out


# -------------------------------------------------------------------------------------- Vasicek
def _b(kappa: float, tau: float) -> float:
    return -math.expm1(-kappa * tau) / kappa


def _integrated_variance(kappa: float, sigma: float, tau: float) -> float:
    """Variance of the integral of the Vasicek rate over ``tau``.

    ``sigma^2 / kappa^2 * (tau - 2 B(tau) + B_2(tau))`` with ``B_2 = (1 - e^(-2 kappa tau)) /
    (2 kappa)``.  For ``kappa tau < 0.5`` the bracket is summed as the series
    ``tau * sum_{n>=2} (-x)^n (2^n - 2) / (n + 1)!``, ``x = kappa tau``, which avoids the
    cancellation of the closed form; the leading term is ``sigma^2 tau^3 / 3``.
    """
    x = kappa * tau
    s2 = sigma * sigma
    if x >= 0.5:
        bracket = tau - 2.0 * _b(kappa, tau) - math.expm1(-2.0 * x) / (2.0 * kappa)
        return s2 / (kappa * kappa) * bracket
    total = 0.0
    power, factorial, two_n = 1.0, 6.0, 4.0  # x^(n-2), (n+1)!, 2^n at n = 2
    for n in range(2, 40):
        term = power * (two_n - 2.0) / factorial
        total += term if n % 2 == 0 else -term
        if term < 1e-18 * abs(total):
            break
        power *= x
        factorial *= n + 2.0
        two_n *= 2.0
    return s2 * tau * tau * tau * total


def _vasicek_log_a(kappa: float, theta: float, sigma: float, tau: float) -> float:
    # ln A = theta (B - tau) + V / 2, the same as the module docstring's expression
    return theta * (_b(kappa, tau) - tau) + 0.5 * _integrated_variance(kappa, sigma, tau)


def vasicek_bond_price(
    r: float, kappa: float, theta: float, sigma: float, maturity: float
) -> float:
    """Vasicek zero-coupon bond price ``A exp(-B r)`` for time to maturity ``maturity``.

    ``maturity = 0`` returns 1.  ``sigma = 0`` gives the deterministic-rate price.
    """
    _check_model(kappa, theta, sigma, cir=False)
    rr = _check_rate(r, cir=False)
    tau = _check_time(maturity, "maturity")
    return math.exp(_vasicek_log_a(kappa, theta, sigma, tau) - _b(kappa, tau) * rr)


def vasicek_yield_curve(
    r: float, kappa: float, theta: float, sigma: float, maturities: Sequence[float]
) -> list[float]:
    """Continuously compounded zero yields ``-ln P / tau`` for positive ``maturities``.

    The long end tends to ``theta - sigma^2 / (2 kappa^2)``.
    """
    _check_model(kappa, theta, sigma, cir=False)
    rr = _check_rate(r, cir=False)
    taus = _check_maturities(maturities)
    # -ln P / tau from ln A and B directly: no exp/log round trip
    return [(_b(kappa, tau) * rr - _vasicek_log_a(kappa, theta, sigma, tau)) / tau for tau in taus]


def vasicek_transition(
    r: float, kappa: float, theta: float, sigma: float, dt: float
) -> TransitionMoments:
    """Exact conditional mean and variance of ``r(t + dt)`` given ``r(t) = r`` (Gaussian)."""
    _check_model(kappa, theta, sigma, cir=False)
    rr = _check_rate(r, cir=False)
    h = _check_time(dt, "dt")
    decay = math.exp(-kappa * h)
    return TransitionMoments(
        theta + (rr - theta) * decay, -sigma * sigma * math.expm1(-2.0 * kappa * h) / (2.0 * kappa)
    )


def vasicek_simulate(
    r0: float,
    kappa: float,
    theta: float,
    sigma: float,
    *,
    dt: float,
    steps: int,
    paths: int = 1,
    seed: int = 0,
) -> list[list[float]]:
    """Exact simulation of the Vasicek short rate on a grid of step ``dt``.

    Returns ``paths`` lists of ``steps + 1`` values starting at ``r0``.  Each step draws from
    the Gaussian transition, so there is no discretisation error at the grid times.
    """
    _check_model(kappa, theta, sigma, cir=False)
    start = _check_rate(r0, cir=False)
    _check_sim(dt, steps, paths)
    decay = math.exp(-kappa * dt)
    sd = sigma * math.sqrt(-math.expm1(-2.0 * kappa * dt) / (2.0 * kappa))
    rng = random.Random(seed)
    out = []
    for _ in range(paths):
        path = [start]
        r = start
        for _ in range(steps):
            r = theta + (r - theta) * decay + sd * rng.gauss(0.0, 1.0)
            path.append(r)
        out.append(path)
    return out


def _ar1(rates: list[float]) -> tuple[float, float, float]:
    """OLS of ``r[i+1]`` on ``r[i]``: slope, intercept and mean squared residual."""
    if min(rates) == max(rates):
        raise ValueError("rates must not be constant")
    x, y = rates[:-1], rates[1:]
    n = len(x)
    mx, my = math.fsum(x) / n, math.fsum(y) / n
    sxx = math.fsum((a - mx) ** 2 for a in x)
    if sxx == 0.0:
        raise ValueError("rates must not be constant before the last observation")
    slope = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sxx
    intercept = my - slope * mx
    mse = math.fsum((b - intercept - slope * a) ** 2 for a, b in zip(x, y, strict=True)) / n
    return slope, intercept, mse


def vasicek_calibrate(rates: Sequence[float], dt: float) -> ShortRateFit:
    """Exact maximum-likelihood estimate of Vasicek parameters from an equally spaced series.

    The transition is a Gaussian AR(1), so the estimate is closed form: with the OLS slope
    ``phi``, intercept ``c`` and mean squared residual ``s2`` of ``r[i+1]`` on ``r[i]``,
    ``kappa = -ln(phi) / dt``, ``theta = c / (1 - phi)`` and
    ``sigma^2 = 2 kappa s2 / (1 - phi^2)``.  The likelihood is conditional on the first
    observation.  Raises ``ValueError`` when ``phi`` is not in ``(0, 1)``: the series shows no
    mean reversion at this sampling step.  ``kappa`` is biased upwards in short samples.
    """
    data = finite_series(rates, "rates", minimum=3)
    h = _check_positive(dt, "dt")
    phi, c, s2 = _ar1(data)
    if not 0.0 < phi < 1.0:
        raise ValueError(
            f"rates show no mean reversion (AR(1) slope {phi:.6g} is outside (0, 1)); "
            "kappa is not identified"
        )
    if s2 <= 0.0:
        raise ValueError("rates follow the AR(1) line exactly; sigma is not identified")
    kappa = -math.log(phi) / h
    theta = c / (1.0 - phi)
    sigma = math.sqrt(2.0 * kappa * s2 / (1.0 - phi * phi))
    n = len(data) - 1
    loglik = -0.5 * n * (math.log(2.0 * math.pi * s2) + 1.0)
    return ShortRateFit(kappa, theta, sigma, loglik, True, "exact")


def _gaussian_bond_option(
    p_expiry: float, p_maturity: float, strike: float, sigma_p: float, kind: str
) -> float:
    if sigma_p <= 0.0:
        fwd = p_maturity - strike * p_expiry
        return max(fwd, 0.0) if kind == "call" else max(-fwd, 0.0)
    d = math.log(p_maturity / (strike * p_expiry)) / sigma_p + 0.5 * sigma_p
    if kind == "call":
        return p_maturity * normal_cdf(d) - strike * p_expiry * normal_cdf(d - sigma_p)
    return strike * p_expiry * normal_cdf(sigma_p - d) - p_maturity * normal_cdf(-d)


def _sigma_p(kappa: float, sigma: float, expiry: float, bond_maturity: float) -> float:
    return (
        sigma
        * _b(kappa, bond_maturity - expiry)
        * math.sqrt(-math.expm1(-2.0 * kappa * expiry) / (2.0 * kappa))
    )


def vasicek_bond_option(
    r: float,
    kappa: float,
    theta: float,
    sigma: float,
    expiry: float,
    bond_maturity: float,
    strike: float,
    *,
    kind: Kind = "call",
) -> float:
    """European option with expiry ``expiry`` on a unit zero-coupon bond (Jamshidian 1989).

    ``strike`` is a bond price per unit face.  With ``expiry = 0`` or ``sigma = 0`` the result
    is ``max(P(S) - strike * P(T), 0)`` for a call, the value under a deterministic rate.
    """
    _check_model(kappa, theta, sigma, cir=False)
    _check_option(expiry, bond_maturity, strike, kind)
    p_t = vasicek_bond_price(r, kappa, theta, sigma, expiry)
    p_s = vasicek_bond_price(r, kappa, theta, sigma, bond_maturity)
    return _gaussian_bond_option(
        p_t, p_s, strike, _sigma_p(kappa, sigma, expiry, bond_maturity), kind
    )


# ------------------------------------------------------------------------------------------ CIR
def feller_condition(kappa: float, theta: float, sigma: float) -> bool:
    """Whether ``2 kappa theta >= sigma^2``, so that the CIR rate never reaches zero."""
    _check_model(kappa, theta, sigma, cir=True)
    return 2.0 * kappa * theta >= sigma * sigma


def _cir_ab(kappa: float, theta: float, sigma: float, tau: float) -> tuple[float, float]:
    """``(ln A, B)`` of the CIR bond price, written with ``e^(-h tau)`` so that a long
    maturity cannot overflow and a small ``sigma`` does not cancel."""
    s2 = sigma * sigma
    h = math.sqrt(kappa * kappa + 2.0 * s2)
    decay = -math.expm1(-h * tau)  # 1 - e^(-h tau)
    km = -2.0 * s2 / (kappa + h)  # kappa - h
    # B = 2 (e^(h tau) - 1) / (2 h + (kappa + h)(e^(h tau) - 1)) = 2 d / (2 h + (kappa - h) d)
    b = 2.0 * decay / (2.0 * h + km * decay)
    # ln(2 h e^((kappa + h) tau / 2) / (2 h + (kappa + h)(e^(h tau) - 1)))
    log_ratio = 0.5 * km * tau - math.log1p(km * decay / (2.0 * h))
    return 2.0 * kappa * theta / s2 * log_ratio, b


def cir_bond_price(r: float, kappa: float, theta: float, sigma: float, maturity: float) -> float:
    """CIR zero-coupon bond price ``A exp(-B r)`` for time to maturity ``maturity``.

    ``maturity = 0`` returns 1.  ``sigma`` must be positive; as it tends to 0 the price tends
    to the deterministic-rate price.
    """
    _check_model(kappa, theta, sigma, cir=True)
    rr = _check_rate(r, cir=True)
    tau = _check_time(maturity, "maturity")
    log_a, b = _cir_ab(kappa, theta, sigma, tau)
    return math.exp(log_a - b * rr)


def cir_yield_curve(
    r: float, kappa: float, theta: float, sigma: float, maturities: Sequence[float]
) -> list[float]:
    """Continuously compounded zero yields ``-ln P / tau`` for positive ``maturities``.

    The long end tends to ``2 kappa theta / (kappa + sqrt(kappa^2 + 2 sigma^2))``.
    """
    _check_model(kappa, theta, sigma, cir=True)
    rr = _check_rate(r, cir=True)
    taus = _check_maturities(maturities)
    out = []
    for tau in taus:
        log_a, b = _cir_ab(kappa, theta, sigma, tau)
        out.append((b * rr - log_a) / tau)
    return out


def cir_transition(
    r: float, kappa: float, theta: float, sigma: float, dt: float
) -> TransitionMoments:
    """Exact conditional mean and variance of ``r(t + dt)`` given ``r(t) = r``.

    ``mean = theta + (r - theta) e^(-kappa dt)`` and
    ``variance = r sigma^2 (e^(-kappa dt) - e^(-2 kappa dt)) / kappa
    + theta sigma^2 (1 - e^(-kappa dt))^2 / (2 kappa)``.
    """
    _check_model(kappa, theta, sigma, cir=True)
    rr = _check_rate(r, cir=True)
    h = _check_time(dt, "dt")
    return TransitionMoments(*_cir_moments(rr, kappa, theta, sigma, h))


def _cir_moments(
    r: float, kappa: float, theta: float, sigma: float, h: float
) -> tuple[float, float]:
    decay = math.exp(-kappa * h)
    one_minus = -math.expm1(-kappa * h)
    s2 = sigma * sigma
    mean = theta + (r - theta) * decay
    var = r * s2 * decay * one_minus / kappa + theta * s2 * one_minus * one_minus / (2.0 * kappa)
    return mean, var


def _poisson(rng: random.Random, mu: float) -> int:
    """Poisson draw: multiplication method below 10, Hormann's PTRS rejection above."""
    if mu <= 0.0:
        return 0
    if mu < 10.0:
        limit = math.exp(-mu)
        k, prod = 0, rng.random()
        while prod > limit:
            k += 1
            prod *= rng.random()
        return k
    root = math.sqrt(mu)
    log_mu = math.log(mu)
    b = 0.931 + 2.53 * root
    a = -0.059 + 0.02483 * b
    inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    while True:
        u = rng.random() - 0.5
        v = rng.random()
        us = 0.5 - abs(u)
        k = math.floor((2.0 * a / us + b) * u + mu + 0.43)
        if us >= 0.07 and v <= vr:
            return k
        if k < 0 or (us < 0.013 and v > us):
            continue
        if math.log(v) + math.log(inv_alpha) - math.log(a / (us * us) + b) <= (
            -mu + k * log_mu - math.lgamma(k + 1.0)
        ):
            return k


def cir_simulate(
    r0: float,
    kappa: float,
    theta: float,
    sigma: float,
    *,
    dt: float,
    steps: int,
    paths: int = 1,
    seed: int = 0,
) -> list[list[float]]:
    """Exact simulation of the CIR short rate on a grid of step ``dt``.

    Each step draws the noncentral chi-square transition as a Poisson mixture of gammas:
    ``N ~ Poisson(nc / 2)``, then ``r = c * Gamma(shape = df / 2 + N, scale = 2)`` with ``c``,
    ``df`` and ``nc`` as in the module docstring.  The draw is exact for every ``dt`` and for
    parameters that violate the Feller condition; rates stay non-negative.  Returns ``paths``
    lists of ``steps + 1`` values starting at ``r0``.
    """
    _check_model(kappa, theta, sigma, cir=True)
    start = _check_rate(r0, cir=True)
    _check_sim(dt, steps, paths)
    decay = math.exp(-kappa * dt)
    c = -sigma * sigma * math.expm1(-kappa * dt) / (4.0 * kappa)
    half_df = 2.0 * kappa * theta / (sigma * sigma)
    half_nc_per_r = 0.5 * decay / c
    rng = random.Random(seed)
    out = []
    for _ in range(paths):
        path = [start]
        r = start
        for _ in range(steps):
            n = _poisson(rng, r * half_nc_per_r)
            r = c * rng.gammavariate(half_df + n, 2.0)
            path.append(r)
        out.append(path)
    return out


def _log_bessel_i(nu: float, z: float) -> float:
    """``ln I_nu(z)`` for ``nu > -1`` and ``z > 0``.

    Hankel's large-argument expansion when ``z`` dominates ``nu^2``; otherwise the ascending
    series summed outwards from its largest term (all terms positive, no cancellation).
    """
    mu = 4.0 * nu * nu
    if z >= 30.0 and mu <= 2.0 * z:
        total = term = 1.0
        for k in range(1, 60):
            ratio = -(mu - (2.0 * k - 1.0) ** 2) / (8.0 * k * z)
            if abs(ratio) >= 1.0:
                break
            term *= ratio
            total += term
            if abs(term) < 1e-17 * abs(total):
                break
        return z - 0.5 * math.log(2.0 * math.pi * z) + math.log(total)
    half = 0.5 * z
    q = half * half
    peak = max(0, math.floor(0.5 * (-nu + math.sqrt(nu * nu + z * z))))
    log_peak = (
        (2.0 * peak + nu) * math.log(half) - math.lgamma(peak + 1.0) - math.lgamma(peak + nu + 1.0)
    )
    total = term = 1.0
    k = peak
    while True:
        term *= q / ((k + 1.0) * (k + nu + 1.0))
        k += 1
        total += term
        if term < 1e-17 * total:
            break
    term = 1.0
    k = peak
    while k > 0:
        term *= k * (k + nu) / q
        k -= 1
        total += term
        if term < 1e-17 * total:
            break
    return log_peak + math.log(total)


def _cir_exact_nll(data: list[float], h: float, kappa: float, theta: float, sigma: float) -> float:
    s2 = sigma * sigma
    decay = math.exp(-kappa * h)
    c = 2.0 * kappa / (s2 * -math.expm1(-kappa * h))
    q = 2.0 * kappa * theta / s2 - 1.0
    log_c = math.log(c)
    total = []
    for r_now, r_next in zip(data, data[1:], strict=False):
        u = c * r_now * decay
        v = c * r_next
        root = math.sqrt(u * v)
        # ln p = ln c - u - v + (q / 2) ln(v / u) + ln I_q(2 sqrt(u v))
        total.append(log_c - u - v + 0.5 * q * math.log(v / u) + _log_bessel_i(q, 2.0 * root))
    return -math.fsum(total)


def _cir_quasi_nll(data: list[float], h: float, kappa: float, theta: float, sigma: float) -> float:
    total = []
    for r_now, r_next in zip(data, data[1:], strict=False):
        mean, var = _cir_moments(r_now, kappa, theta, sigma, h)
        total.append(-0.5 * (math.log(2.0 * math.pi * var) + (r_next - mean) ** 2 / var))
    return -math.fsum(total)


def cir_calibrate(
    rates: Sequence[float], dt: float, *, method: Literal["exact", "quasi"] = "exact"
) -> ShortRateFit:
    """Maximum-likelihood estimate of CIR parameters from an equally spaced positive series.

    ``"exact"`` maximises the product of the noncentral chi-square transition densities
    (Cox, Ingersoll and Ross 1985; the Bessel function is evaluated in logarithms).
    ``"quasi"`` replaces each density by a Gaussian with the exact conditional mean and
    variance of :func:`cir_transition`; it is faster and consistent, but not efficient, and
    its ``loglik`` is not comparable with the exact one.  Both condition on the first
    observation and search ``(ln kappa, ln theta, ln sigma)`` with Nelder-Mead from a
    regression start, restarted until the objective stops improving.  ``converged`` is
    ``False`` when it was still improving after five restarts.  Every rate must be positive.
    ``kappa`` is biased upwards in short samples.
    """
    data = finite_series(rates, "rates", minimum=4)
    h = _check_positive(dt, "dt")
    if method not in ("exact", "quasi"):
        raise ValueError("method must be 'exact' or 'quasi'")
    if any(v <= 0.0 for v in data):
        raise ValueError("rates must be positive for CIR calibration")
    phi, c, _ = _ar1(data)
    mean_rate = math.fsum(data) / len(data)
    if 0.0 < phi < 1.0:
        kappa0, theta0 = -math.log(phi) / h, max(c / (1.0 - phi), 1e-6)
    else:
        kappa0, theta0 = 1.0, mean_rate
    scaled = [
        (b - (theta0 + (a - theta0) * math.exp(-kappa0 * h))) ** 2 / a
        for a, b in zip(data, data[1:], strict=False)
    ]
    sigma0 = math.sqrt(max(math.fsum(scaled) / len(scaled) / h, 1e-12))
    nll = _cir_exact_nll if method == "exact" else _cir_quasi_nll

    def objective(x: list[float]) -> float:
        if any(abs(v) > 30.0 for v in x):
            return math.inf
        try:
            value = nll(data, h, math.exp(x[0]), math.exp(x[1]), math.exp(x[2]))
        except (OverflowError, ValueError, ZeroDivisionError):
            return math.inf
        return value if math.isfinite(value) else math.inf

    best = [math.log(kappa0), math.log(theta0), math.log(sigma0)]
    value = objective(best)
    if not math.isfinite(value):
        raise ValueError("rates give a non-finite likelihood at the starting parameters")
    converged = False
    for step in (0.2, 0.1, 0.05, 0.05, 0.05):
        res = nelder_mead(objective, best, step=step, tol=1e-13, max_iter=600)
        cand, cand_value = res.x, res.fun
        improved = value - cand_value
        if cand_value < value:
            best, value = cand, cand_value
        if improved <= 1e-9 * (1.0 + abs(value)):
            converged = True
            break
    return ShortRateFit(
        math.exp(best[0]), math.exp(best[1]), math.exp(best[2]), -value, converged, method
    )


_NC_MAX = 1e8


def _log1p_minus(u: float) -> float:
    """``log1p(u) - u`` for ``u > -1``, by its series near 0 where the difference cancels."""
    if abs(u) >= 0.02:
        return math.log1p(u) - u
    total = 0.0
    power = -u * u
    for n in range(2, 14):
        total += power / n
        power *= -u
    return total


def _gamma_term(a: float, x: float) -> float:
    """``x^a e^-x / Gamma(a + 1)`` for ``a > 0``, ``x > 0``.

    For ``a >= 30`` Stirling's series replaces ``lgamma``, whose large terms would cancel:
    ``exp(a (ln(x / a) - x / a + 1) - s(a)) / sqrt(2 pi a)`` with
    ``s(a) = 1 / (12 a) - 1 / (360 a^3) + 1 / (1260 a^5) - 1 / (1680 a^7)``.
    """
    if a < 30.0:
        return math.exp(a * math.log(x) - x - math.lgamma(a + 1.0))
    inv2 = 1.0 / (a * a)
    stirling = (1 / 12 - inv2 * (1 / 360 - inv2 * (1 / 1260 - inv2 / 1680))) / a
    u = (x - a) / a
    if u < -0.5:
        exponent = a * (math.log(x) - math.log(a)) - (x - a)
    else:
        exponent = a * _log1p_minus(u)
    return math.exp(exponent - stirling) / math.sqrt(2.0 * math.pi * a)


def _gamma_p(a: float, x: float, term: float) -> float:
    """Regularized lower incomplete gamma ``P(a, x)`` given ``term = _gamma_term(a, x)``.

    Series ``term * sum_n x^n / ((a + 1) ... (a + n))`` for ``x < a + 1``, otherwise one minus
    the Lentz continued fraction for ``Q(a, x)``.  Both need about ``9 sqrt(a)`` steps near
    ``x = a``.
    """
    if term == 0.0:
        return 0.0 if x < a else 1.0
    if x < a + 1.0:
        parts = [1.0]
        t, ap = 1.0, a
        for _ in range(2_000_000):
            ap += 1.0
            t *= x / ap
            parts.append(t)
            if t < 1e-17:
                break
        return min(1.0, term * math.fsum(parts))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 2_000_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return max(0.0, 1.0 - term * a * h)


def noncentral_chi2_cdf(x: float, df: float, nc: float) -> float:
    """CDF of the noncentral chi-square distribution with ``df`` degrees and noncentrality ``nc``.

    Poisson mixture ``sum_j w_j P(df / 2 + j, x / 2)`` with ``w_j`` the Poisson(``nc / 2``)
    weights.  The weights are built by ratios outwards from the mode and normalised by their
    own sum, and the central CDFs follow from one value at the mode by the recurrence
    ``P(a + 1, y) = P(a, y) - y^a e^-y / Gamma(a + 1)``, so no large logarithms cancel.
    Measured absolute error against 60-digit mpmath values: below 5e-15 for ``nc`` up to
    1e8.  Small tail probabilities have no relative accuracy.  The work grows like
    ``sqrt(nc)``; ``nc`` above 1e8 raises ``ValueError``.
    """
    xx = _check_finite(x, "x")
    k = _check_positive(df, "df")
    lam = _check_finite(nc, "nc")
    if lam < 0.0:
        raise ValueError("nc must be non-negative")
    if lam > _NC_MAX:
        raise ValueError(f"nc must not exceed {_NC_MAX:g}")
    if xx <= 0.0:
        return 0.0
    half = 0.5 * lam
    y = 0.5 * xx
    a0 = 0.5 * k
    mode = math.floor(half)
    t0 = _gamma_term(a0 + mode, y)
    p0 = _gamma_p(a0 + mode, y, t0)
    if lam == 0.0:
        return p0
    num, den = [p0], [1.0]
    w, p, t, j = 1.0, p0, t0, mode
    while w >= 1e-18:
        p = max(0.0, p - t)
        j += 1
        t *= y / (a0 + j)
        w *= half / j
        num.append(w * p)
        den.append(w)
    w, p, t, j = 1.0, p0, t0, mode
    while j > 0 and w >= 1e-18:
        t *= (a0 + j) / y
        p = min(1.0, p + t)
        w *= j / half
        j -= 1
        num.append(w * p)
        den.append(w)
    return min(1.0, max(0.0, math.fsum(num) / math.fsum(den)))


def cir_bond_option(
    r: float,
    kappa: float,
    theta: float,
    sigma: float,
    expiry: float,
    bond_maturity: float,
    strike: float,
    *,
    kind: Kind = "call",
) -> float:
    """European option with expiry ``expiry`` on a unit zero-coupon bond under CIR.

    Formula of Cox, Ingersoll and Ross (1985) in the notation of Brigo and Mercurio (2006);
    the implementation is checked against QuantLib 1.44.  With
    ``h = sqrt(kappa^2 + 2 sigma^2)``, ``rho = 2 h / (sigma^2 (e^(h T) - 1))``,
    ``psi = (kappa + h) / sigma^2`` and ``r* = ln(A(S - T) / strike) / B(S - T)``,

        call = P(S) F(2 r* (rho + psi + B); df, 2 rho^2 r e^(h T) / (rho + psi + B))
               - strike P(T) F(2 r* (rho + psi); df, 2 rho^2 r e^(h T) / (rho + psi))

    where ``F`` is :func:`noncentral_chi2_cdf` and ``df = 4 kappa theta / sigma^2``.  The put
    follows from parity ``call - put = P(S) - strike * P(T)``.  A strike at or above
    ``A(S - T)``, the highest bond price reachable at expiry, gives a call worth 0.  With
    ``expiry = 0`` the result is the intrinsic value.  Both prices are floored at 0.  The
    noncentrality grows like ``4 r / (sigma^2 expiry)``; when it exceeds 1e8 (an expiry of
    seconds to hours, depending on ``sigma``) the function raises ``ValueError`` instead of
    spending unbounded time.
    """
    _check_model(kappa, theta, sigma, cir=True)
    rr = _check_rate(r, cir=True)
    _check_option(expiry, bond_maturity, strike, kind)
    p_t = cir_bond_price(rr, kappa, theta, sigma, expiry)
    p_s = cir_bond_price(rr, kappa, theta, sigma, bond_maturity)
    log_a, b = _cir_ab(kappa, theta, sigma, bond_maturity - expiry)
    r_star = (log_a - math.log(strike)) / b
    if expiry == 0.0:
        call = max(p_s - strike, 0.0)
    elif r_star <= 0.0:
        call = 0.0
    else:
        s2 = sigma * sigma
        h = math.sqrt(kappa * kappa + 2.0 * s2)
        rho = 2.0 * h / (s2 * math.expm1(h * expiry))
        psi = (kappa + h) / s2
        df = 4.0 * kappa * theta / s2
        scale = 2.0 * rho * rho * rr * math.exp(h * expiry)
        if scale / (rho + psi) > _NC_MAX:
            raise ValueError(
                "expiry is too short for the CIR option formula with these parameters "
                f"(noncentrality {scale / (rho + psi):.3g} exceeds {_NC_MAX:g}); "
                "expiry = 0 gives the intrinsic value"
            )
        first = noncentral_chi2_cdf(2.0 * r_star * (rho + psi + b), df, scale / (rho + psi + b))
        second = noncentral_chi2_cdf(2.0 * r_star * (rho + psi), df, scale / (rho + psi))
        call = max(p_s * first - strike * p_t * second, 0.0)
    return call if kind == "call" else max(call - p_s + strike * p_t, 0.0)


# ----------------------------------------------------------------------------------- Hull-White
@dataclass(frozen=True, slots=True)
class HullWhite:
    """Hull-White one-factor model fitted to an initial zero curve.

    Attributes:
        curve: the initial :class:`~vietquant.rates.curves.ZeroCurve`.  The model reads
            ``discount`` and ``instantaneous_forward`` from it; the curve's extrapolation rule
            applies, so it must cover time 0 for :meth:`simulate` and every time queried.
        a: mean-reversion speed per year, positive.
        sigma: absolute volatility of the short rate per square-root year, non-negative.

    The instantaneous forward of a piecewise-linear zero curve jumps at the pillars, and so
    does the model's mean short rate; bond and option prices at time 0 do not depend on it.
    """

    curve: ZeroCurve
    a: float
    sigma: float

    def __post_init__(self) -> None:
        if not isinstance(self.curve, ZeroCurve):
            raise ValueError("curve must be a ZeroCurve")
        _check_positive(self.a, "a")
        if _check_finite(self.sigma, "sigma") < 0.0:
            raise ValueError("sigma must be non-negative")

    def _alpha(self, t: float) -> float:
        g = -math.expm1(-self.a * t) / self.a
        return self.curve.instantaneous_forward(t) + 0.5 * self.sigma * self.sigma * g * g

    def bond_price(self, t: float, maturity: float, r: float) -> float:
        """``P(t, maturity)`` given the short rate ``r`` at time ``t``.

        ``maturity`` is a calendar time (not a time to maturity) with ``maturity >= t``.  At
        ``t = 0`` with ``r = f(0, 0)`` the result is the curve's ``P(0, maturity)`` exactly.
        """
        tt = _check_time(t, "t")
        mat = _check_finite(maturity, "maturity")
        rr = _check_finite(r, "r")
        if mat < tt:
            raise ValueError("maturity must not be less than t")
        b = _b(self.a, mat - tt)
        var = -self.sigma * self.sigma * math.expm1(-2.0 * self.a * tt) / (4.0 * self.a)
        fwd = self.curve.instantaneous_forward(tt)
        ratio = self.curve.discount(mat) / self.curve.discount(tt)
        return ratio * math.exp(b * (fwd - rr) - var * b * b)

    def transition(self, s: float, t: float, r: float) -> TransitionMoments:
        """Exact mean and variance of ``r(t)`` given ``r(s) = r`` for ``t >= s`` (Gaussian)."""
        ss = _check_time(s, "s")
        tt = _check_finite(t, "t")
        rr = _check_finite(r, "r")
        if tt < ss:
            raise ValueError("t must not be less than s")
        decay = math.exp(-self.a * (tt - ss))
        mean = rr * decay + self._alpha(tt) - self._alpha(ss) * decay
        var = -self.sigma * self.sigma * math.expm1(-2.0 * self.a * (tt - ss)) / (2.0 * self.a)
        return TransitionMoments(mean, var)

    def bond_option(
        self, expiry: float, bond_maturity: float, strike: float, *, kind: Kind = "call"
    ) -> float:
        """Time-0 price of a European option on a unit zero-coupon bond maturing at
        ``bond_maturity``.

        ``P(0, S) N(d) - strike P(0, T) N(d - s_p)`` for a call, with the curve's discount
        factors.  With ``expiry = 0`` or ``sigma = 0`` the result is
        ``max(P(0, S) - strike * P(0, T), 0)``.
        """
        _check_option(expiry, bond_maturity, strike, kind)
        return _gaussian_bond_option(
            self.curve.discount(expiry),
            self.curve.discount(bond_maturity),
            strike,
            _sigma_p(self.a, self.sigma, expiry, bond_maturity),
            kind,
        )

    def _caplet(
        self, start: float, end: float, strike: float, notional: float, kind: Kind
    ) -> float:
        _check_time(start, "start")
        _check_finite(end, "end")
        k = _check_finite(strike, "strike")
        n = _check_finite(notional, "notional")
        if end <= start:
            raise ValueError("end must be greater than start")
        gross = 1.0 + k * (end - start)
        if gross <= 0.0:
            raise ValueError("strike must satisfy 1 + strike * (end - start) > 0")
        # tau (L - K)+ paid at end  =  gross * (1 / gross - P(start, end))+ paid at start
        return n * gross * self.bond_option(start, end, 1.0 / gross, kind=kind)

    def caplet(self, start: float, end: float, strike: float, *, notional: float = 1.0) -> float:
        """Caplet on the simple rate of ``[start, end]``, paid at ``end``.

        Priced as ``(1 + strike * tau)`` puts on the zero-coupon bond maturing at ``end`` with
        strike ``1 / (1 + strike * tau)`` and expiry ``start``.
        """
        return self._caplet(start, end, strike, notional, "put")

    def floorlet(self, start: float, end: float, strike: float, *, notional: float = 1.0) -> float:
        """Floorlet on the simple rate of ``[start, end]``: the matching bond calls."""
        return self._caplet(start, end, strike, notional, "call")

    def swaption(
        self,
        expiry: float,
        tenor: float,
        strike: float,
        *,
        frequency: int = 1,
        kind: Literal["payer", "receiver"] = "payer",
        notional: float = 1.0,
    ) -> float:
        """European swaption by Jamshidian decomposition.

        The underlying swap starts at ``expiry``, runs ``tenor`` years and pays ``strike``
        ``frequency`` times a year; its floating leg is worth par at ``expiry``.  A payer
        swaption is a put on the coupon bond with coupons ``strike * tau_i`` struck at par:
        the short rate ``r*`` at which that bond is worth 1 at ``expiry`` is found with
        Brent's method, and the price is ``sum_i c_i * put_i`` with bond strikes
        ``P(expiry, t_i; r*)``.  ``strike`` must be positive so that the bond price is
        monotone in the short rate.  ``expiry`` must be positive.
        """
        exp = _check_positive(expiry, "expiry")
        ten = _check_positive(tenor, "tenor")
        k = _check_positive(strike, "strike")
        n = _check_finite(notional, "notional")
        if kind not in ("payer", "receiver"):
            raise ValueError("kind must be 'payer' or 'receiver'")
        times = payment_times(exp + ten, frequency, start=exp)
        coupons = [k * (b - a) for a, b in zip([exp, *times[:-1]], times, strict=True)]
        coupons[-1] += 1.0

        def bond_minus_par(r: float) -> float:
            return (
                math.fsum(
                    c * self.bond_price(exp, t, r) for t, c in zip(times, coupons, strict=True)
                )
                - 1.0
            )

        guess = self.curve.instantaneous_forward(exp)
        try:
            lo, hi = bracket_root(bond_minus_par, guess - 0.05, guess + 0.05)
            r_star = brentq(bond_minus_par, lo, hi, xtol=1e-15)
        except (RootError, OverflowError) as exc:
            raise ValueError(f"swaption: no critical short rate found: {exc}") from exc
        option: Kind = "put" if kind == "payer" else "call"
        return n * math.fsum(
            c * self.bond_option(exp, t, self.bond_price(exp, t, r_star), kind=option)
            for t, c in zip(times, coupons, strict=True)
        )

    def simulate(
        self, *, dt: float, steps: int, paths: int = 1, seed: int = 0
    ) -> list[list[float]]:
        """Exact simulation of the short rate under the risk-neutral measure.

        Starts at ``r(0) = f(0, 0)`` and draws each step from the Gaussian transition.
        Returns ``paths`` lists of ``steps + 1`` values at times ``0, dt, 2 dt, ...``.  The
        rates are exact at the grid times; an integral of the rate built from them (for
        example by the trapezoid rule) carries a discretisation error.
        """
        _check_sim(dt, steps, paths)
        decay = math.exp(-self.a * dt)
        sd = self.sigma * math.sqrt(-math.expm1(-2.0 * self.a * dt) / (2.0 * self.a))
        alphas = [self._alpha(i * dt) for i in range(steps + 1)]
        drift = [alphas[i + 1] - alphas[i] * decay for i in range(steps)]
        rng = random.Random(seed)
        start = self.curve.instantaneous_forward(0.0)
        out = []
        for _ in range(paths):
            path = [start]
            r = start
            for shift in drift:
                r = r * decay + shift + sd * rng.gauss(0.0, 1.0)
                path.append(r)
            out.append(path)
        return out
