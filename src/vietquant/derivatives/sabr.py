"""SABR stochastic-volatility smile: Hagan expansions, Obloj correction, calibration.

Model: ``dF = alpha F^beta dW``, ``d alpha = nu alpha dZ``, ``d<W, Z> = rho dt`` with forward
``F`` (a martingale under the forward measure) and initial volatility ``alpha``.

* :func:`sabr_lognormal_vol` -- Hagan et al. (2002) Black implied volatility, eq. (2.17), in
  the form used by QuantLib's ``sabrVolatility`` (small ``z`` expansion for ``z/x(z)``).
* :func:`sabr_normal_vol` -- Hagan et al. (2002) Bachelier (normal) implied volatility,
  eq. (A.69).
* :func:`sabr_lognormal_vol_obloj` -- Obloj (2008) correction: the leading term uses the exact
  integral ``(F^(1-beta) - K^(1-beta)) / (1 - beta)`` instead of Hagan's expansion in
  ``ln(F/K)`` (fixes the ``beta -> 1`` and far-wing behaviour of the leading term).
* Shifted SABR (displaced diffusion): every function takes ``shift``; ``F + shift`` and
  ``K + shift`` must be positive, which admits negative forwards and strikes.
* :func:`sabr_alpha_from_atm_vol` and :func:`sabr_calibrate` (Levenberg-Marquardt for
  ``(alpha, rho, nu)`` at fixed ``beta``, optionally with ``alpha`` implied from the ATM quote).

References:
    Hagan, P., Kumar, D., Lesniewski, A. and Woodward, D. (2002), "Managing smile risk",
    Wilmott Magazine, 2002, 84-108.
    Obloj, J. (2008), "Fine-tune your smile: correction to Hagan et al.", arXiv:0708.0998
    (v3, March 2008; published in Wilmott Magazine, May 2010).
    Hagan, P., Kumar, D., Lesniewski, A. and Woodward, D. (2014), "Arbitrage-free SABR",
    Wilmott Magazine 2014(69), 60-75, doi:10.1002/wilm.10290 (the expansion can give negative
    densities for low strikes and long maturities).

Volatilities are annualised per sqrt-year decimals; ``expiry`` is in years.  Pure functions
of their arguments; nothing looks ahead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics.optimize import levenberg_marquardt
from vietquant.numerics.roots import brentq

__all__ = [
    "SABRFit",
    "sabr_alpha_from_atm_vol",
    "sabr_calibrate",
    "sabr_lognormal_vol",
    "sabr_lognormal_vol_obloj",
    "sabr_normal_vol",
]

_SMALL_Z = 1e-6


def _check(
    forward: float,
    strike: float,
    expiry: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float,
) -> tuple[float, float]:
    if not all(math.isfinite(v) for v in (forward, strike, expiry, alpha, beta, rho, nu, shift)):
        raise ValueError("SABR inputs must be finite")
    f = forward + shift
    k = strike + shift
    if f <= 0.0 or k <= 0.0:
        raise ValueError("forward + shift and strike + shift must be positive")
    if expiry <= 0.0:
        raise ValueError("expiry must be positive")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1]")
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must lie in (-1, 1)")
    if nu < 0.0:
        raise ValueError("nu must be non-negative")
    return f, k


def _z_over_x(z: float, rho: float) -> float:
    """``z / x(z)`` with ``x(z) = ln((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho))``."""
    if abs(z) < _SMALL_Z:
        return 1.0 - 0.5 * rho * z - (3.0 * rho * rho - 2.0) * z * z / 12.0
    root = math.sqrt(1.0 - 2.0 * rho * z + z * z)
    # w = (root + z - rho)/(1 - rho) - 1 = z (root + 1 + z - 2 rho) / ((root + 1)(1 - rho)).  For
    # z >= rho every term of root + (z - rho) + (1 - rho) is non-negative; for z < rho,
    # root + z - rho = (1 - rho^2) / (root - z + rho), so neither form cancels.
    if z >= rho:
        w = z * (1.0 + (z - 2.0 * rho) / (root + 1.0)) / (1.0 - rho)
    else:
        w = z * ((1.0 + rho) / (root - z + rho) + 1.0) / (root + 1.0)
    return z / math.log1p(w)


def _time_term(
    f: float, k: float, expiry: float, alpha: float, beta: float, rho: float, nu: float
) -> float:
    omb = 1.0 - beta
    fk = (f * k) ** omb
    return 1.0 + expiry * (
        omb * omb * alpha * alpha / (24.0 * fk)
        + 0.25 * rho * beta * nu * alpha / math.sqrt(fk)
        + (2.0 - 3.0 * rho * rho) * nu * nu / 24.0
    )


def _hagan_lognormal(
    f: float, k: float, expiry: float, alpha: float, beta: float, rho: float, nu: float
) -> float:
    """Hagan's Black vol at the shifted ``f`` and ``k``; non-positive outside its range."""
    omb = 1.0 - beta
    log_m = math.log(f / k)
    sqrt_a = (f * k) ** (0.5 * omb)
    z = nu / alpha * sqrt_a * log_m
    c = omb * omb * log_m * log_m
    d = sqrt_a * (1.0 + c / 24.0 + c * c / 1920.0)
    return alpha / d * _z_over_x(z, rho) * _time_term(f, k, expiry, alpha, beta, rho, nu)


def _obloj_lognormal(
    f: float, k: float, expiry: float, alpha: float, beta: float, rho: float, nu: float
) -> float:
    """Obloj's Black vol at the shifted ``f`` and ``k``; non-positive outside its range."""
    omb = 1.0 - beta
    log_m = math.log(f / k)
    if log_m == 0.0:
        ratio_inv = f ** (-omb)  # L / q with q = (F^(1-b) - K^(1-b)) / (1-b) -> F^(-(1-b))
        q_over_l = f**omb
    else:
        # q = F^(1-b) * (1 - e^(-(1-b) L)) / (1-b)
        e = log_m if omb == 0.0 else -math.expm1(-omb * log_m) / omb
        q_over_l = f**omb * e / log_m
        ratio_inv = 1.0 / q_over_l
    zeta = nu / alpha * q_over_l * log_m
    return alpha * ratio_inv * _z_over_x(zeta, rho) * _time_term(f, k, expiry, alpha, beta, rho, nu)


def _hagan_normal(
    f: float, k: float, expiry: float, alpha: float, beta: float, rho: float, nu: float
) -> float:
    """Hagan's normal vol at the shifted ``f`` and ``k``; non-positive outside its range."""
    omb = 1.0 - beta
    log_m = math.log(f / k)
    sqrt_a = (f * k) ** (0.5 * omb)
    zeta = nu / alpha * sqrt_a * log_m
    l2 = log_m * log_m
    num = 1.0 + l2 / 24.0 + l2 * l2 / 1920.0
    den = 1.0 + omb * omb * l2 / 24.0 + omb**4 * l2 * l2 / 1920.0
    fk = (f * k) ** omb
    corr = 1.0 + expiry * (
        -beta * (2.0 - beta) * alpha * alpha / (24.0 * fk)
        + 0.25 * rho * alpha * nu * beta / sqrt_a
        + (2.0 - 3.0 * rho * rho) * nu * nu / 24.0
    )
    return alpha * (f * k) ** (0.5 * beta) * num / den * _z_over_x(zeta, rho) * corr


_FORMULAS = {"hagan": _hagan_lognormal, "obloj": _obloj_lognormal, "normal": _hagan_normal}


def _positive(vol: float) -> float:
    if not vol > 0.0:
        raise ValueError(
            f"Hagan's expansion gives the volatility {vol}: the inputs are outside its range "
            "(nu^2 T or |rho| nu alpha T too large)"
        )
    return vol


def sabr_lognormal_vol(
    forward: float,
    strike: float,
    expiry: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float = 0.0,
) -> float:
    """Hagan (2002) Black implied volatility (eq. 2.17) of the SABR model.

    ``sigma_B = alpha / ((FK)^((1-beta)/2) (1 + (1-beta)^2/24 L^2 + (1-beta)^4/1920 L^4))
    * z/x(z) * (1 + T (...))`` with ``L = ln(F/K)``, ``z = nu/alpha (FK)^((1-beta)/2) L``.
    Raises ``ValueError`` where the ``1 + T (...)`` factor makes the result non-positive
    (long expiries with large ``nu`` or strongly negative ``rho``).
    """
    f, k = _check(forward, strike, expiry, alpha, beta, rho, nu, shift)
    return _positive(_hagan_lognormal(f, k, expiry, alpha, beta, rho, nu))


def sabr_lognormal_vol_obloj(
    forward: float,
    strike: float,
    expiry: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float = 0.0,
) -> float:
    """Hagan's formula with Obloj's (2008) correction of the leading term.

    ``sigma_B = nu L / x(zeta) * (1 + T (...))`` with
    ``zeta = nu (F^(1-beta) - K^(1-beta)) / (alpha (1 - beta))``; the ``O(T)`` bracket is
    Hagan's.  Identical to :func:`sabr_lognormal_vol` for ``beta = 1`` and at the money, and
    raises ``ValueError`` where it is not positive in the same way.
    """
    f, k = _check(forward, strike, expiry, alpha, beta, rho, nu, shift)
    return _positive(_obloj_lognormal(f, k, expiry, alpha, beta, rho, nu))


def sabr_normal_vol(
    forward: float,
    strike: float,
    expiry: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float = 0.0,
) -> float:
    """Hagan (2002) Bachelier (normal) implied volatility of the SABR model, eq. (A.69).

    Returned in price units per sqrt-year (e.g. index points).  With ``shift`` the model is
    shifted SABR and the result is the normal vol of the shifted forward (equal to the
    normal vol of ``F`` itself since both move in parallel).  Raises ``ValueError`` where the
    expansion is not positive.
    """
    f, k = _check(forward, strike, expiry, alpha, beta, rho, nu, shift)
    return _positive(_hagan_normal(f, k, expiry, alpha, beta, rho, nu))


def _atm_alpha(
    f: float, expiry: float, atm_vol: float, beta: float, rho: float, nu: float
) -> float | None:
    """Smallest positive root of Hagan's ATM Black vol ``= atm_vol``, ``None`` if there is none."""

    def gap(alpha: float) -> float:
        return _hagan_lognormal(f, f, expiry, alpha, beta, rho, nu) - atm_vol

    base = atm_vol * f ** (1.0 - beta)
    lo = base * 1e-4
    prev, a_prev = gap(lo), lo
    a = lo
    for _ in range(600):
        a *= 1.03
        g = gap(a)
        if prev <= 0.0 <= g:
            return brentq(gap, a_prev, a, xtol=1e-15)
        prev, a_prev = g, a
    return None


def sabr_alpha_from_atm_vol(
    forward: float,
    expiry: float,
    atm_vol: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float = 0.0,
) -> float:
    """``alpha`` such that Hagan's ATM Black vol equals ``atm_vol`` (smallest positive root).

    Solves the cubic ``atm_vol = alpha F^(beta-1) (1 + T (...))`` (Hagan et al. 2002, eq. 3.3)
    by scanning for the first sign change and refining with Brent's method.
    """
    f = forward + shift
    if not all(math.isfinite(v) for v in (forward, expiry, atm_vol, beta, rho, nu, shift)):
        raise ValueError("inputs must be finite")
    if f <= 0.0 or expiry <= 0.0 or atm_vol <= 0.0:
        raise ValueError("forward + shift, expiry and atm_vol must be positive")
    if not 0.0 <= beta <= 1.0 or not -1.0 < rho < 1.0 or nu < 0.0:
        raise ValueError("need 0 <= beta <= 1, |rho| < 1 and nu >= 0")
    alpha = _atm_alpha(f, expiry, atm_vol, beta, rho, nu)
    if alpha is None:
        raise ValueError("no positive alpha reproduces the ATM volatility")
    return alpha


@dataclass(frozen=True, slots=True)
class SABRFit:
    """Calibrated SABR parameters at fixed ``beta`` with fit quality."""

    alpha: float
    beta: float
    rho: float
    nu: float
    shift: float
    rmse: float
    converged: bool


def sabr_calibrate(
    forward: float,
    expiry: float,
    strikes: Sequence[float],
    vols: Sequence[float],
    *,
    beta: float,
    shift: float = 0.0,
    weights: Sequence[float] | None = None,
    atm_vol: float | None = None,
    formula: Literal["hagan", "obloj", "normal"] = "hagan",
) -> SABRFit:
    """Fit ``(alpha, rho, nu)`` for a fixed ``beta`` to one smile by Levenberg-Marquardt.

    Residuals are ``model_vol - vol`` (optionally weighted); ``formula`` selects the
    expansion ("normal" fits Bachelier vols).  With ``atm_vol`` given, ``alpha`` is implied
    from it by :func:`sabr_alpha_from_atm_vol` (Hagan formula) and only ``(rho, nu)`` are
    free.  Starts from several ``(rho, nu)`` guesses and keeps the best, deterministically.
    Needs at least 3 strikes (2 with ``atm_vol``).

    A trial point at which the expansion gives a non-positive volatility at some quote, or
    (with ``atm_vol``) no ``alpha`` reproduces the ATM volatility, has non-finite residuals,
    so Levenberg-Marquardt rejects the step to it; a starting guess outside the range is
    skipped, and ``ValueError`` is raised if every one is.
    """
    ks = [float(k) for k in strikes]
    vs = [float(v) for v in vols]
    n = len(ks)
    if n != len(vs) or n < (2 if atm_vol is not None else 3):
        raise ValueError("need matching strikes and vols (at least 3, or 2 with atm_vol)")
    if min(vs) <= 0.0:
        raise ValueError("vols must be positive")
    om = [1.0] * n if weights is None else [float(w) for w in weights]
    if len(om) != n or min(om) < 0.0 or sum(om) <= 0.0:
        raise ValueError("weights must be non-negative, match the quotes and not all be zero")
    if formula not in _FORMULAS:
        raise ValueError("formula must be 'hagan', 'obloj' or 'normal'")
    raw = _FORMULAS[formula]
    shifted = [_check(forward, k, expiry, 1.0, beta, 0.0, 0.0, shift)[1] for k in ks]
    f = forward + shift
    sq = [math.sqrt(w) for w in om]
    rejected = [math.nan] * n

    def residuals(a: float, rho: float, nu: float) -> list[float]:
        model = [raw(f, k, expiry, a, beta, rho, nu) for k in shifted]
        if min(model) <= 0.0:
            return rejected  # outside the range of the expansion
        return [s * (m - v) for s, m, v in zip(sq, model, vs, strict=True)]

    eps = 1e-8
    if atm_vol is not None:
        if formula == "normal":
            raise ValueError("atm_vol is a Black volatility; use formula 'hagan' or 'obloj'")
        if not (math.isfinite(atm_vol) and atm_vol > 0.0):
            raise ValueError("atm_vol must be positive and finite")
        atm = atm_vol

        def fun(x: list[float]) -> list[float]:
            a = _atm_alpha(f, expiry, atm, beta, x[0], x[1])
            return rejected if a is None else residuals(a, x[0], x[1])

        starts = [[-0.3, 0.4], [0.3, 1.0], [0.0, 0.2]]
        lower, upper = [-0.9999, eps], [0.9999, 20.0]
    else:
        j = min(range(n), key=lambda i: abs(ks[i] - forward))
        base = vs[j] / f**beta if formula == "normal" else vs[j] * f ** (1.0 - beta)

        def fun(x: list[float]) -> list[float]:
            return residuals(x[0], x[1], x[2])

        starts = [[base, -0.3, 0.4], [base, 0.3, 1.0], [base, 0.0, 0.2]]
        lower, upper = [eps, -0.9999, eps], [math.inf, 0.9999, 20.0]
    best = None
    for x0 in starts:
        if not all(math.isfinite(v) for v in fun(x0)):
            continue  # a starting guess outside the range of the expansion
        res = levenberg_marquardt(fun, x0, lower=lower, upper=upper)
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        raise ValueError(
            "no starting guess gives positive model volatilities at every quote: the smile is "
            "outside the range of Hagan's expansion"
        )
    if atm_vol is not None:
        rho, nu = best.x
        alpha = _atm_alpha(f, expiry, atm_vol, beta, rho, nu)
        assert alpha is not None  # every accepted point has finite residuals
    else:
        alpha, rho, nu = best.x
    rmse = math.sqrt(2.0 * best.cost / sum(om))
    return SABRFit(alpha, beta, rho, nu, shift, rmse, best.converged)
