"""Closed-form and approximate prices of exotic options in the Black-Scholes model.

Model: ``dS = (r - q) S dt + sigma S dW`` under the pricing measure, constant ``r``, ``q`` and
``sigma``.  ``b = r - q`` is the cost of carry, ``mu = (b - sigma^2/2) / sigma^2``
and ``lam = sqrt(mu^2 + 2 r / sigma^2)``.

* :func:`barrier_price` -- single-barrier option, all 16 Reiner-Rubinstein cases (up/down,
  in/out, call/put) with rebate, continuous monitoring, or discrete monitoring through the
  Broadie-Glasserman-Kou barrier shift ``H exp(+-0.5826 sigma sqrt(dt))``.
* :func:`cash_or_nothing`, :func:`asset_or_nothing`, :func:`gap_option` -- European digitals.
* :func:`one_touch`, :func:`no_touch` -- cash paid if a barrier is hit (at the hit or at
  expiry) or if it is never hit (at expiry).
* :func:`lookback_floating` -- floating-strike lookback (Goldman, Sosin and Gatto 1979).
* :func:`lookback_fixed` -- fixed-strike lookback (Conze and Viswanathan 1991).
* :func:`asian_turnbull_wakeman`, :func:`asian_levy` -- continuous arithmetic-average-price
  option by two-moment lognormal matching, with an already-accrued average.
* :func:`chooser_simple` -- simple chooser (Rubinstein 1991).
* :func:`forward_start` -- option whose strike is set later as a multiple of the spot.
* :func:`margrabe_exchange` -- option to exchange one asset for another (Margrabe 1978).
* :func:`kirk_spread` -- spread option, Kirk's (1995) approximation.
* :func:`power_option` -- option on ``S_T ** power``.
* :func:`greeks` -- bump-and-revalue delta, gamma, vega, theta and rho of any pricer above,
  returned as :class:`BumpGreeks`.

Units and conventions: ``s``, ``k``, barriers, rebates and prices are in the currency of the
underlying; ``t`` is the time to expiry in years; ``r`` (risk-free rate), ``q`` (dividend yield)
and ``sigma`` (volatility) are annual decimals, ``r`` and ``q`` continuously compounded.
``kind`` is ``"call"`` or ``"put"``.  Every pricer needs ``t > 0`` and ``sigma > 0`` and raises
``ValueError`` otherwise; none returns a limit value at expiry.  All functions are pure
functions of their arguments.

References:
    Reiner, E. and Rubinstein, M. (1991), "Breaking down the barriers", Risk.
    Reiner, E. and Rubinstein, M. (1991), "Unscrambling the binary code", Risk.
    Broadie, M., Glasserman, P. and Kou, S. (1997), "A continuity correction for discrete
    barrier options", Mathematical Finance 7(4), 325-349, doi:10.1111/1467-9965.00035.
    Goldman, M. B., Sosin, H. B. and Gatto, M. A. (1979), "Path dependent options: buy at the
    low, sell at the high", Journal of Finance 34(5), 1111-1127,
    doi:10.1111/j.1540-6261.1979.tb00059.x.
    Conze, A. and Viswanathan (1991), "Path dependent options: the case of lookback options",
    Journal of Finance 46(5), 1893-1907, doi:10.1111/j.1540-6261.1991.tb04648.x.
    Turnbull, S. M. and Wakeman, L. M. (1991), "A quick algorithm for pricing European average
    options", Journal of Financial and Quantitative Analysis 26(3), doi:10.2307/2331213.
    Levy, E. (1992), "Pricing European average rate currency options", Journal of International
    Money and Finance 11(5), 474-491, doi:10.1016/0261-5606(92)90013-N.
    Rubinstein, M. (1991), "Options for the undecided", Risk.
    Rubinstein, M. (1991), "Pay now, choose later", Risk.
    Margrabe, W. (1978), "The value of an option to exchange one asset for another", Journal of
    Finance 33(1), 177-186, doi:10.1111/j.1540-6261.1978.tb03397.x.
    Kirk, E. (1995), "Correlation in the energy markets", in Managing Energy Price Risk, Risk
    Publications.
    Haug, E. G. (2007), The Complete Guide to Option Pricing Formulas, McGraw-Hill (the
    ``A..F`` notation for barriers and the cost-of-carry parametrisation follow this book).
    (The Risk magazine and Risk Publications entries are given by author, year and title only;
    their volume and page numbers were not checked.)

Checked against: QuantLib 1.44 analytic engines (barrier, digital American, European digital
and gap payoffs, continuous lookbacks, Levy Asian, simple chooser, forward start, Margrabe,
Kirk), the in-repo PDE solver and Monte Carlo.  See ``tests/test_derivatives_exotics.py``.

What this module does not do: American or Bermudan exercise, double barriers, partial-time
barriers, discretely monitored lookbacks, discretely fixed Asians, stochastic or local
volatility, smile-consistent pricing of digitals or barriers, complex choosers, and options on
more than two assets.  The Asian and Kirk formulas are approximations, not exact prices.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from vietquant.derivatives.montecarlo import BGK_BETA
from vietquant.derivatives.pricing import bs_price
from vietquant.numerics.quadrature import gauss_legendre
from vietquant.numerics.special import normal_cdf, normal_pdf

__all__ = [
    "BumpGreeks",
    "asian_levy",
    "asian_turnbull_wakeman",
    "asset_or_nothing",
    "barrier_price",
    "cash_or_nothing",
    "chooser_simple",
    "forward_start",
    "gap_option",
    "greeks",
    "kirk_spread",
    "lookback_fixed",
    "lookback_floating",
    "margrabe_exchange",
    "no_touch",
    "one_touch",
    "power_option",
]

Kind = Literal["call", "put"]

#: Exponents beyond this size are combined with the log of the normal factor before ``exp``.
_BIG_EXPONENT = 600.0
#: Below this ``|2 b sqrt(t) / sigma|`` the lookback bracket uses its series form.
_SMALL_SHIFT = 1e-3


# ------------------------------------------------------------------------------- validation
def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")


def _check_positive(**values: float) -> None:
    _check_finite(**values)
    for name, value in values.items():
        if value <= 0.0:
            raise ValueError(f"{name} must be positive")


def _check_kind(kind: str) -> float:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return 1.0 if kind == "call" else -1.0


def _check_rho(rho: float) -> None:
    _check_finite(rho=rho)
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")


def _forward_option(fwd: float, k: float, var: float, phi: float) -> float:
    """Undiscounted ``E[max(phi (X - k), 0)]``; ``X`` lognormal, mean ``fwd``, log-var ``var``."""
    if var <= 0.0:
        return max(phi * (fwd - k), 0.0)
    sd = math.sqrt(var)
    d1 = (math.log(fwd / k) + 0.5 * var) / sd
    return phi * (fwd * normal_cdf(phi * d1) - k * normal_cdf(phi * (d1 - sd)))


def _log_ncdf(x: float) -> float:
    """``ln N(x)``; below -35, where ``N`` underflows, the asymptotic series of the Mills ratio."""
    if x > -35.0:
        return math.log(normal_cdf(x))
    u = 1.0 / (x * x)
    series = 1.0 - u * (1.0 - 3.0 * u * (1.0 - 5.0 * u * (1.0 - 7.0 * u)))
    return -0.5 * x * x - math.log(-x) - 0.5 * math.log(2.0 * math.pi) + math.log(series)


def _exp_cdf(a: float, x: float) -> float:
    """``exp(a) N(x)`` for the reflected terms ``(H/S)^power N(.)``.

    At small volatility the power is huge while the normal factor is tiny; the product is a
    bounded quantity, so it is formed in logs when ``exp(a)`` alone would overflow.
    """
    if a < _BIG_EXPONENT:
        return math.exp(a) * normal_cdf(x)
    total = a + _log_ncdf(x)
    return math.exp(total) if total > -745.0 else 0.0


# ---------------------------------------------------------------------------------- barriers
def _hit_value_quadrature(log_hs: float, st: float, mu: float, lam2: float) -> float:
    """PV of 1 paid at the first hit, ``E[e^(-r tau) 1{tau <= t}]``, by quadrature.

    With ``a = ln(H/S)`` and ``z = |a| / (sigma sqrt(u))`` for the hitting time ``u``, the
    first-passage density of ``ln S`` turns the value into ``2 int_{z_t}^inf exp(mu a - z^2/2 -
    lam2 a^2 / (2 z^2)) / sqrt(2 pi) dz`` with ``z_t = |a| / (sigma sqrt(t))`` and
    ``lam2 = mu^2 + 2 r / sigma^2``.  For ``lam2 <= 0``, where it is used, the integrand is
    smooth and decreasing: it varies on the scale of ``z_t`` itself for a barrier close to the
    spot and of ``1 / z_t`` for a far one, and has fallen by ``e^(-40)`` 9 units past ``z_t``.
    Panels that double in width from ``0.05 min(z_t, 1 / (1 + z_t))`` past ``z_t``, with 16
    Gauss-Legendre nodes each, resolve both scales.
    """
    zt = abs(log_hs) / st
    c = 0.5 * lam2 * log_hs * log_hs
    edges = [0.0, 0.05 * min(zt, 1.0 / (1.0 + zt))]
    while edges[-1] < 9.0:
        edges.append(2.0 * edges[-1])
    total = 0.0
    for lo, hi in zip(edges, edges[1:], strict=False):
        nodes, weights = gauss_legendre(16, zt + lo, zt + hi)
        total += math.fsum(
            w * math.exp(mu * log_hs - 0.5 * z * z - c / (z * z))
            for z, w in zip(nodes, weights, strict=True)
        )
    return 2.0 * total / math.sqrt(2.0 * math.pi)


def _hit_values(
    s: float, h: float, t: float, r: float, sigma: float, q: float, *, at_hit: bool
) -> tuple[float, float]:
    """``(PV of 1 paid at the first hit of h before t, PV of 1 paid at t if h is never hit)``.

    The first entry is 0 when ``at_hit`` is false.  It is the closed form with
    ``lam = sqrt(mu^2 + 2 r / sigma^2)`` when that is real, and the quadrature of
    :func:`_hit_value_quadrature` when a negative ``r`` makes ``mu^2 + 2 r / sigma^2 < 0``.
    """
    eta = 1.0 if h < s else -1.0
    st = sigma * math.sqrt(t)
    mu = (r - q - 0.5 * sigma * sigma) / (sigma * sigma)
    log_hs = math.log(h / s)
    x2 = -log_hs / st + mu * st
    y2 = log_hs / st + mu * st
    no_hit = math.exp(-r * t) * (normal_cdf(eta * x2) - _exp_cdf(2.0 * mu * log_hs, eta * y2))
    hit = 0.0
    if at_hit:
        lam2 = mu * mu + 2.0 * r / (sigma * sigma)
        if lam2 < 0.0:
            hit = _hit_value_quadrature(log_hs, st, mu, lam2)
        else:
            lam = math.sqrt(lam2)
            z = log_hs / st + lam * st
            hit = _exp_cdf((mu + lam) * log_hs, eta * z) + _exp_cdf(
                (mu - lam) * log_hs, eta * (z - 2.0 * lam * st)
            )
    return hit, max(no_hit, 0.0)


def barrier_price(
    s: float,
    k: float,
    h: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    direction: Literal["up", "down"],
    knock: Literal["in", "out"],
    rebate: float = 0.0,
    monitoring_dt: float | None = None,
) -> float:
    """Single-barrier option (Reiner and Rubinstein 1991), written with six terms ``A..F``.

    With ``phi = +1`` (call) or ``-1`` (put), ``eta = +1`` (down) or ``-1`` (up),
    ``st = sigma sqrt(t)``::

        x1 = ln(S/K)/st + (1+mu) st        y1 = ln(H^2/(S K))/st + (1+mu) st
        x2 = ln(S/H)/st + (1+mu) st        y2 = ln(H/S)/st + (1+mu) st
        A = phi S e^(-qt) N(phi x1) - phi K e^(-rt) N(phi x1 - phi st)       B: x1 -> x2
        C = phi S e^(-qt) (H/S)^(2mu+2) N(eta y1) - phi K e^(-rt) (H/S)^(2mu) N(eta y1 - eta st)
        D: y1 -> y2
        E = R e^(-rt) [N(eta x2 - eta st) - (H/S)^(2mu) N(eta y2 - eta st)]
        F = R [(H/S)^(mu+lam) N(eta z) + (H/S)^(mu-lam) N(eta z - 2 eta lam st)]

    The knock-in price is, for ``K > H`` and ``K < H`` in that order: down call ``C + E`` and
    ``A - B + D + E``; up call ``A + E`` and ``B - C + D + E``; down put ``B - C + D + E`` and
    ``A + E``; up put ``A - B + D + E`` and ``C + E``.  The knock-out price is ``A`` minus the
    knock-in combination without ``E``, plus ``F``.
    A knock-out rebate is paid when the barrier is hit (``F``); a knock-in rebate is paid at
    expiry if the barrier was never hit (``E``).  So ``in + out = vanilla + R (no-touch +
    one-touch-at-hit)``, and ``in + out = vanilla`` for ``rebate = 0``.

    Args:
        s, k, h: spot, strike and barrier, price units.
        t: years to expiry.  r, q, sigma: annual decimals.
        direction: ``"up"`` (barrier above the spot) or ``"down"`` (below).
        knock: ``"out"`` (the option dies at the barrier) or ``"in"`` (it starts there).
        rebate: cash amount ``R >= 0``, price units.
        monitoring_dt: ``None`` for continuous monitoring.  Otherwise the time in years between
            monitoring dates; the continuous formula is used with the barrier moved away from
            the spot to ``H exp(0.5826 sigma sqrt(dt))`` (up) or ``H exp(-0.5826 sigma
            sqrt(dt))`` (down).  The error is ``o(sqrt(dt))``; it grows when the spot is within
            about one shift of the barrier.

    Returns:
        Present value.  If the spot is already at or beyond the barrier, a knock-out returns
        ``rebate`` and a knock-in returns the Black-Scholes price.
    """
    phi = _check_kind(kind)
    _check_positive(s=s, k=k, h=h, t=t, sigma=sigma)
    _check_finite(r=r, q=q, rebate=rebate)
    if direction not in ("up", "down"):
        raise ValueError("direction must be 'up' or 'down'")
    if knock not in ("in", "out"):
        raise ValueError("knock must be 'in' or 'out'")
    if rebate < 0.0:
        raise ValueError("rebate must be non-negative")
    up = direction == "up"
    if (up and s >= h) or (not up and s <= h):
        return rebate if knock == "out" else bs_price(s, k, t, r, sigma, q, kind)
    if monitoring_dt is not None:
        _check_positive(monitoring_dt=monitoring_dt)
        if monitoring_dt > t:
            raise ValueError("monitoring_dt must not exceed t")
        shift = BGK_BETA * sigma * math.sqrt(monitoring_dt)
        h *= math.exp(shift if up else -shift)
    eta = -1.0 if up else 1.0
    st = sigma * math.sqrt(t)
    mu = (r - q - 0.5 * sigma * sigma) / (sigma * sigma)
    shift1 = (1.0 + mu) * st
    log_hs = math.log(h / s)
    x1 = math.log(s / k) / st + shift1
    x2 = -log_hs / st + shift1
    y1 = math.log(h * h / (s * k)) / st + shift1
    y2 = log_hs / st + shift1
    fwd, disc = s * math.exp(-q * t), k * math.exp(-r * t)
    log_pow_s, log_pow_k = 2.0 * (mu + 1.0) * log_hs, 2.0 * mu * log_hs

    def term_ab(x: float) -> float:
        return phi * (fwd * normal_cdf(phi * x) - disc * normal_cdf(phi * (x - st)))

    def term_cd(y: float) -> float:
        return phi * (
            fwd * _exp_cdf(log_pow_s, eta * y) - disc * _exp_cdf(log_pow_k, eta * (y - st))
        )

    # Only the terms of the combination in use are evaluated: the reflected term C is bounded
    # when the strike is on the side where it is used, and can overflow at small volatility
    # when it is not.  A put with K below H uses the combination of a call with K above H.
    a = term_ab(x1)
    out = knock == "out"
    hit, no_hit = _hit_values(s, h, t, r, sigma, q, at_hit=out) if rebate > 0.0 else (0.0, 0.0)
    strike_above = k > h
    far = strike_above if phi > 0.0 else not strike_above
    if (phi > 0.0) == (not up):  # down call, up put
        knock_in = term_cd(y1) if far else a - term_ab(x2) + term_cd(y2)
    else:  # up call, down put
        knock_in = a if far else term_ab(x2) - term_cd(y1) + term_cd(y2)
    if out:
        return max(a - knock_in, 0.0) + rebate * hit
    return max(knock_in, 0.0) + rebate * no_hit


def one_touch(
    s: float,
    h: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    *,
    payout: float = 1.0,
    payment: Literal["hit", "expiry"] = "hit",
) -> float:
    """Cash ``payout`` if the spot touches ``h`` before ``t`` (continuous monitoring).

    The barrier is an upper barrier when ``h > s`` and a lower barrier when ``h < s``.
    ``payment="hit"`` pays at the first touch: ``payout [(H/S)^(mu+lam) N(eta z) +
    (H/S)^(mu-lam) N(eta z - 2 eta lam sigma sqrt(t))]`` with ``z = ln(H/S)/(sigma sqrt(t)) +
    lam sigma sqrt(t)``; where a negative ``r`` makes ``lam`` imaginary the same expectation is
    integrated over the first-passage density.  ``payment="expiry"`` pays at ``t``:
    ``payout e^(-rt)`` minus :func:`no_touch`.  If ``h == s`` the barrier is already touched
    and the value is ``payout`` (``"hit"``) or ``payout e^(-rt)`` (``"expiry"``).
    """
    _check_positive(s=s, h=h, t=t, sigma=sigma)
    _check_finite(r=r, q=q, payout=payout)
    if payment not in ("hit", "expiry"):
        raise ValueError("payment must be 'hit' or 'expiry'")
    at_hit = payment == "hit"
    if h == s:
        return payout if at_hit else payout * math.exp(-r * t)
    hit, no_hit = _hit_values(s, h, t, r, sigma, q, at_hit=at_hit)
    return payout * hit if at_hit else payout * (math.exp(-r * t) - no_hit)


def no_touch(
    s: float, h: float, t: float, r: float, sigma: float, q: float = 0.0, *, payout: float = 1.0
) -> float:
    """Cash ``payout`` at ``t`` if the spot never touches ``h`` before ``t``.

    ``payout e^(-rt) [N(eta x) - (H/S)^(2 mu) N(eta y)]`` with ``x = ln(S/H)/(sigma sqrt(t)) +
    mu sigma sqrt(t)`` and ``y = ln(H/S)/(sigma sqrt(t)) + mu sigma sqrt(t)``; ``eta = +1`` for
    a lower barrier (``h < s``) and ``-1`` for an upper one.  Returns 0 when ``h == s``.
    """
    _check_positive(s=s, h=h, t=t, sigma=sigma)
    _check_finite(r=r, q=q, payout=payout)
    if h == s:
        return 0.0
    return payout * _hit_values(s, h, t, r, sigma, q, at_hit=False)[1]


# ---------------------------------------------------------------------------------- digitals
def _d1(s: float, k: float, t: float, r: float, sigma: float, q: float) -> float:
    return (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))


def cash_or_nothing(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    cash: float = 1.0,
) -> float:
    """Digital that pays ``cash`` at ``t`` if ``S_t > k`` (call) or ``S_t < k`` (put).

    ``cash e^(-rt) N(phi d2)`` with ``d2 = (ln(S/K) + (r - q - sigma^2/2) t) / (sigma sqrt(t))``.
    """
    phi = _check_kind(kind)
    _check_positive(s=s, k=k, t=t, sigma=sigma)
    _check_finite(r=r, q=q, cash=cash)
    d2 = _d1(s, k, t, r, sigma, q) - sigma * math.sqrt(t)
    return cash * math.exp(-r * t) * normal_cdf(phi * d2)


def asset_or_nothing(
    s: float, k: float, t: float, r: float, sigma: float, q: float = 0.0, kind: Kind = "call"
) -> float:
    """Digital that pays one unit of the asset at ``t`` if ``S_t > k`` (call) or ``S_t < k`` (put).

    ``S e^(-qt) N(phi d1)``.  A Black-Scholes call is ``asset_or_nothing - k * cash_or_nothing``.
    """
    phi = _check_kind(kind)
    _check_positive(s=s, k=k, t=t, sigma=sigma)
    _check_finite(r=r, q=q)
    return s * math.exp(-q * t) * normal_cdf(phi * _d1(s, k, t, r, sigma, q))


def gap_option(
    s: float,
    trigger: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
) -> float:
    """Gap option: pays ``S_t - k`` (call) if ``S_t > trigger``, ``k - S_t`` (put) if below.

    ``phi (S e^(-qt) N(phi d1) - k e^(-rt) N(phi d2))`` with ``d1`` and ``d2`` computed from
    ``trigger``.  The payoff, and so the price, can be negative.  ``trigger == k`` gives the
    Black-Scholes price.
    """
    phi = _check_kind(kind)
    _check_positive(s=s, trigger=trigger, k=k, t=t, sigma=sigma)
    _check_finite(r=r, q=q)
    d1 = _d1(s, trigger, t, r, sigma, q)
    d2 = d1 - sigma * math.sqrt(t)
    return phi * (
        s * math.exp(-q * t) * normal_cdf(phi * d1) - k * math.exp(-r * t) * normal_cdf(phi * d2)
    )


# --------------------------------------------------------------------------------- lookbacks
def _pv_extreme(
    s: float, m: float, t: float, r: float, sigma: float, q: float, sign: float
) -> float:
    """``e^(-rt) E[max(m, max S)]`` (``sign = +1``) or ``e^(-rt) E[min(m, min S)]`` (``-1``).

    With ``w = 2b/sigma^2``, ``L = ln(S/m)``, ``x = sign d1`` and ``h = sign w sigma sqrt(t)`` the
    closed form contains ``[e^(bt) N(x) - e^(-wL) N(x - h)] / w``, which is ``0/0`` at ``b = 0``.
    For ``|h| < 1e-3`` the bracket is rewritten as ``e^(bt) [N(x) - N(x - h)] + N(x - h) e^(-wL)
    (e^(bt + wL) - 1)``: the first difference is a Taylor series in ``h`` (through ``h^4``) and
    the second uses ``expm1``, so the division by ``w`` is exact and ``b = 0`` is the limit
    ``sign sigma sqrt(t) n(x) + N(x) (L + sigma^2 t / 2)``.
    """
    b = r - q
    var = sigma * sigma
    st = sigma * math.sqrt(t)
    log_sm = math.log(s / m)
    d1 = (log_sm + (b + 0.5 * var) * t) / st
    w = 2.0 * b / var
    x, h = sign * d1, sign * w * st
    carry = math.exp(b * t)
    if abs(h) < _SMALL_SHIFT:
        # [N(x) - N(x - h)] / w = sign st n(x) [1 + x h/2 + (x^2 - 1) h^2/6 + (x^3 - 3x) h^3/24]
        series = 1.0 + h * (0.5 * x + h * ((x * x - 1.0) / 6.0 + h * x * (x * x - 3.0) / 24.0))
        grow = b * t + w * log_sm
        ratio = math.expm1(grow) / w if w != 0.0 else log_sm + 0.5 * var * t
        bracket_over_w = (
            carry * sign * st * normal_pdf(x) * series
            + normal_cdf(x - h) * math.exp(-w * log_sm) * ratio
        )
    else:
        bracket_over_w = (carry * normal_cdf(x) - _exp_cdf(-w * log_sm, x - h)) / w
    return math.exp(-r * t) * (
        m * normal_cdf(-sign * (d1 - st)) + s * carry * normal_cdf(x) + s * bracket_over_w
    )


def _running_extreme(s: float, extreme: float | None, sign: float, name: str) -> float:
    if extreme is None:
        return s
    _check_positive(extreme=extreme)
    if sign * (extreme - s) < 0.0:
        raise ValueError(f"extreme must be {name}")
    return extreme


def lookback_floating(
    s: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    extreme: float | None = None,
) -> float:
    """Floating-strike lookback (Goldman, Sosin and Gatto 1979), continuous monitoring.

    The call pays ``S_t - min S`` and the put pays ``max S - S_t`` at ``t``, where the minimum
    and maximum run over the whole life of the option, including the part already observed.
    With ``b = r - q``, ``m`` the running minimum and ``a1 = (ln(S/m) + (b + sigma^2/2) t) /
    (sigma sqrt(t))``, ``a2 = a1 - sigma sqrt(t)``::

        call = S e^(-qt) N(a1) - m e^(-rt) N(a2)
               + S e^(-rt) sigma^2/(2b) [(S/m)^(-2b/sigma^2) N(-a1 + 2b sqrt(t)/sigma)
                                         - e^(bt) N(-a1)]

    and the mirror image for the put.  The last term is ``0/0`` at ``b = 0``; for
    ``|2 b sqrt(t) / sigma| < 1e-3`` it is evaluated in a rearranged form whose ``b = 0`` value
    is the limit ``S e^(-rt) [sigma sqrt(t) n(a1) - N(-a1) (ln(S/m) + sigma^2 t / 2)]``.

    Args:
        extreme: running minimum (call, must be ``<= s``) or running maximum (put, must be
            ``>= s``) observed so far; ``None`` means the option starts now (``extreme = s``).
    """
    phi = _check_kind(kind)
    _check_positive(s=s, t=t, sigma=sigma)
    _check_finite(r=r, q=q)
    fwd = s * math.exp(-q * t)
    if phi > 0.0:
        m = _running_extreme(s, extreme, -1.0, "at or below s for a call (running minimum)")
        return fwd - _pv_extreme(s, m, t, r, sigma, q, -1.0)
    m = _running_extreme(s, extreme, 1.0, "at or above s for a put (running maximum)")
    return _pv_extreme(s, m, t, r, sigma, q, 1.0) - fwd


def lookback_fixed(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    extreme: float | None = None,
) -> float:
    """Fixed-strike lookback (Conze and Viswanathan 1991), continuous monitoring.

    The call pays ``max(max S - k, 0)`` and the put pays ``max(k - min S, 0)`` at ``t``.  With
    ``M`` the running maximum, the call is ``e^(-rt) E[max(max(k, M), max S)] - k e^(-rt)``,
    which is the floating-strike put with running maximum ``max(k, M)`` plus ``S e^(-qt) -
    k e^(-rt)``; the put mirrors it with the running minimum.  The small-``|b|`` treatment is
    that of :func:`lookback_floating`.

    Args:
        extreme: running maximum (call, must be ``>= s``) or running minimum (put, must be
            ``<= s``) observed so far; ``None`` means the option starts now (``extreme = s``).
    """
    phi = _check_kind(kind)
    _check_positive(s=s, k=k, t=t, sigma=sigma)
    _check_finite(r=r, q=q)
    disc = k * math.exp(-r * t)
    if phi > 0.0:
        m = _running_extreme(s, extreme, 1.0, "at or above s for a call (running maximum)")
        return _pv_extreme(s, max(k, m), t, r, sigma, q, 1.0) - disc
    m = _running_extreme(s, extreme, -1.0, "at or below s for a put (running minimum)")
    return disc - _pv_extreme(s, min(k, m), t, r, sigma, q, -1.0)


# ------------------------------------------------------------------------------------ Asians
def _phi(a: float, x: float) -> float:
    """``(e^(a x) - 1) / a``, equal to ``x`` at ``a = 0``."""
    return x if a == 0.0 else math.expm1(a * x) / a


def _average_moments(b: float, sigma: float, t0: float, t1: float) -> tuple[float, float]:
    """First two moments of ``(1/(t1-t0)) int_t0^t1 S_u du / S_0`` under GBM with carry ``b``."""
    span = t1 - t0
    var = sigma * sigma
    c = 2.0 * b + var
    m1 = math.exp(b * t0) * _phi(b, span) / span
    if abs(b * span) >= 1e-3:
        inner = (math.exp(b * span) * _phi(b + var, span) - _phi(c, span)) / b
    else:
        # E[A^2] = 2/span^2 int e^(c u) (e^(b (t1-u)) - 1)/b du; the closed form divides by b.
        nodes, weights = gauss_legendre(24, 0.0, span)
        inner = math.fsum(
            w * math.exp(c * u) * _phi(b, span - u) for u, w in zip(nodes, weights, strict=True)
        )
    return m1, 2.0 * math.exp(c * t0) * inner / (span * span)


def _check_asian(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float,
    elapsed: float,
    average: float | None,
) -> None:
    _check_positive(s=s, k=k, t=t, sigma=sigma)
    _check_finite(r=r, q=q, elapsed=elapsed)
    if elapsed < 0.0:
        raise ValueError("elapsed must be non-negative")
    if elapsed > 0.0:
        if average is None:
            raise ValueError("average is required when elapsed is positive")
        _check_positive(average=average)


def _asian_matched(
    s: float,
    k: float,
    t: float,
    r: float,
    phi: float,
    elapsed: float,
    average: float | None,
    m1: float,
    m2: float,
) -> float:
    """Lognormal-matched price given the moments ``m1``, ``m2`` of the remaining average / S."""
    total = elapsed + t
    weight = t / total
    k_adj = (total * k - elapsed * average) / t if average is not None and elapsed > 0.0 else k
    disc = math.exp(-r * t)
    fwd = s * m1
    if k_adj <= 0.0:
        # the accrued average already guarantees exercise of the call
        return disc * weight * (fwd - k_adj) if phi > 0.0 else 0.0
    return disc * weight * _forward_option(fwd, k_adj, math.log(m2 / (m1 * m1)), phi)


def asian_turnbull_wakeman(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    elapsed: float = 0.0,
    average: float | None = None,
    start: float = 0.0,
) -> float:
    """Arithmetic average-price option, Turnbull-Wakeman style two-moment lognormal match.

    The payoff is ``max(phi (A - k), 0)`` at ``t`` with ``A`` the continuous arithmetic average
    of the spot over the averaging window.  The average over the part of the window still to
    come is replaced by a lognormal variable with the same mean and second moment
    (``b = r - q``, window ``[t0, t]``)::

        M1 = (e^(b t) - e^(b t0)) / (b (t - t0))
        M2 = 2 e^((2b+sigma^2) t) / ((b+sigma^2)(2b+sigma^2)(t-t0)^2)
             + 2 e^((2b+sigma^2) t0) / (b (t-t0)^2) [1/(2b+sigma^2) - e^(b(t-t0))/(b+sigma^2)]
        price = e^(-rt) Black(F = S M1, K, total variance = ln(M2 / M1^2))

    If ``elapsed > 0`` the strike becomes ``K' = ((elapsed + t) k - elapsed average) / t`` and
    the price is scaled by ``t / (elapsed + t)``.  When ``K' <= 0`` the call is exercised for
    sure and equals ``e^(-rt) (t/(elapsed+t)) (S M1 - K')``; the put is 0.

    Args:
        t: years to expiry (the end of the averaging window).
        elapsed: years of averaging already done; ``average`` is the average over that time.
        start: years until averaging begins (``0 <= start < t``); only with ``elapsed == 0``.

    Returns:
        Approximate present value.  The lognormal match has no error bound; it is accurate to
        about 1% of the price for ``sigma sqrt(t) <= 0.3`` and degrades above that.
    """
    phi = _check_kind(kind)
    _check_asian(s, k, t, r, sigma, q, elapsed, average)
    _check_finite(start=start)
    if not 0.0 <= start < t:
        raise ValueError("start must lie in [0, t)")
    if start > 0.0 and elapsed > 0.0:
        raise ValueError("start must be 0 when elapsed is positive")
    m1, m2 = _average_moments(r - q, sigma, start, t)
    return _asian_matched(s, k, t, r, phi, elapsed, average, m1, m2)


def asian_levy(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    elapsed: float = 0.0,
    average: float | None = None,
) -> float:
    """Arithmetic average-price option by Levy's (1992) lognormal moment matching.

    With ``T = elapsed + t`` the full averaging window, ``b = r - q`` and ``S_A`` the average
    so far::

        S_E = S (e^((b-r) t) - e^(-r t)) / (T b)        K* = k - (elapsed / T) S_A
        M   = 2 S^2/(b+sigma^2) [(e^((2b+sigma^2) t) - 1)/(2b+sigma^2) - (e^(b t) - 1)/b]
        V   = ln(M / T^2) - 2 (r t + ln S_E)
        d1  = (ln(M / T^2)/2 - ln K*) / sqrt(V),   d2 = d1 - sqrt(V)
        call = S_E N(d1) - K* e^(-r t) N(d2),      put = call - S_E + K* e^(-r t)

    This is the same two-moment match as :func:`asian_turnbull_wakeman` written in Levy's
    variables, so the two functions agree to rounding error when averaging has started.  When
    ``K* <= 0`` the call is ``S_E - K* e^(-rt)`` and the put is 0.
    """
    phi = _check_kind(kind)
    _check_asian(s, k, t, r, sigma, q, elapsed, average)
    total = elapsed + t
    m1, m2 = _average_moments(r - q, sigma, 0.0, t)
    disc = math.exp(-r * t)
    s_e = s * m1 * (t / total) * disc
    k_star = k - (elapsed / total) * average if average is not None and elapsed > 0.0 else k
    if k_star <= 0.0:
        return s_e - k_star * disc if phi > 0.0 else 0.0
    log_d = math.log(m2 * (s * t / total) ** 2)
    v = log_d - 2.0 * (r * t + math.log(s_e))
    if v <= 0.0:
        return max(phi * (s_e - k_star * disc), 0.0)
    sd = math.sqrt(v)
    d1 = (0.5 * log_d - math.log(k_star)) / sd
    return phi * (s_e * normal_cdf(phi * d1) - k_star * disc * normal_cdf(phi * (d1 - sd)))


# ------------------------------------------------------------- chooser, forward start, power
def chooser_simple(
    s: float, k: float, t_choose: float, t: float, r: float, sigma: float, q: float = 0.0
) -> float:
    """Simple chooser (Rubinstein 1991): at ``t_choose`` the holder picks a call or a put.

    Both have strike ``k`` and expiry ``t``.  With ``d = (ln(S/K) + (b + sigma^2/2) t) /
    (sigma sqrt(t))`` and ``y = (ln(S/K) + b t + sigma^2 t_c / 2) / (sigma sqrt(t_c))``::

        price = S e^(-qt) N(d) - K e^(-rt) N(d - sigma sqrt(t))
                - S e^(-qt) N(-y) + K e^(-rt) N(-y + sigma sqrt(t_c))

    which is a call ``(k, t)`` plus ``e^(-q (t - t_c))`` puts with strike
    ``k e^(-(r-q)(t - t_c))`` and expiry ``t_c``.  ``t_choose == t`` gives a straddle.
    """
    _check_positive(s=s, k=k, t_choose=t_choose, t=t, sigma=sigma)
    _check_finite(r=r, q=q)
    if t_choose > t:
        raise ValueError("t_choose must not exceed t")
    b = r - q
    stc = sigma * math.sqrt(t_choose)
    d = _d1(s, k, t, r, sigma, q)
    y = (math.log(s / k) + b * t + 0.5 * sigma * sigma * t_choose) / stc
    fwd, disc = s * math.exp(-q * t), k * math.exp(-r * t)
    return (
        fwd * normal_cdf(d)
        - disc * normal_cdf(d - sigma * math.sqrt(t))
        - fwd * normal_cdf(-y)
        + disc * normal_cdf(-y + stc)
    )


def forward_start(
    s: float,
    alpha: float,
    t_start: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
) -> float:
    """Forward-start option: at ``t_start`` the strike is set to ``alpha * S(t_start)``.

    ``e^(-q t_start)`` times the Black-Scholes price of an option with spot ``s``, strike
    ``alpha s`` and time ``t - t_start`` (Rubinstein 1991).  ``alpha = 1`` starts at the money.
    ``t_start = 0`` is the plain option with strike ``alpha s``.
    """
    _check_kind(kind)
    _check_positive(s=s, alpha=alpha, t=t, sigma=sigma)
    _check_finite(t_start=t_start, r=r, q=q)
    if not 0.0 <= t_start < t:
        raise ValueError("t_start must lie in [0, t)")
    return math.exp(-q * t_start) * bs_price(s, alpha * s, t - t_start, r, sigma, q, kind)


def power_option(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    power: float = 2.0,
) -> float:
    """Option on a power of the spot: pays ``max(phi (S_t^power - k), 0)`` at ``t``.

    ``S_t^p`` is lognormal with mean ``S^p exp((p (r - q) + p (p - 1) sigma^2 / 2) t)`` and
    log-variance ``p^2 sigma^2 t``, so the price is the discounted Black formula on that
    forward.  ``power = 1`` is Black-Scholes.  ``k`` is in units of ``price^power``.
    """
    phi = _check_kind(kind)
    _check_positive(s=s, k=k, t=t, sigma=sigma)
    _check_finite(r=r, q=q, power=power)
    if power == 0.0:
        raise ValueError("power must be non-zero")
    drift = power * (r - q) + 0.5 * power * (power - 1.0) * sigma * sigma
    fwd = math.exp(power * math.log(s) + drift * t)
    return math.exp(-r * t) * _forward_option(fwd, k, power * power * sigma * sigma * t, phi)


# -------------------------------------------------------------------------------- two assets
def margrabe_exchange(
    s1: float,
    s2: float,
    t: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    q1: float = 0.0,
    q2: float = 0.0,
    *,
    quantity1: float = 1.0,
    quantity2: float = 1.0,
) -> float:
    """Option to receive ``quantity1`` of asset 1 against ``quantity2`` of asset 2 (Margrabe 1978).

    Payoff ``max(Q1 S1 - Q2 S2, 0)`` at ``t``.  With ``sigma^2 = sigma1^2 + sigma2^2 -
    2 rho sigma1 sigma2`` and ``d1 = (ln(Q1 S1 / (Q2 S2)) + (q2 - q1 + sigma^2/2) t) /
    (sigma sqrt(t))``::

        price = Q1 S1 e^(-q1 t) N(d1) - Q2 S2 e^(-q2 t) N(d1 - sigma sqrt(t))

    The risk-free rate does not enter.  The reverse exchange is ``margrabe_exchange(s2, s1,
    ...)`` with the labels swapped.  If ``sigma = 0`` the value is ``max(Q1 S1 e^(-q1 t) -
    Q2 S2 e^(-q2 t), 0)``.  Setting ``sigma2 = 0``, ``q2 = r`` and ``s2 = K`` gives the
    Black-Scholes call.
    """
    _check_positive(s1=s1, s2=s2, t=t, quantity1=quantity1, quantity2=quantity2)
    _check_finite(sigma1=sigma1, sigma2=sigma2, q1=q1, q2=q2)
    _check_rho(rho)
    if sigma1 < 0.0 or sigma2 < 0.0:
        raise ValueError("sigma1 and sigma2 must be non-negative")
    var = max(sigma1 * sigma1 + sigma2 * sigma2 - 2.0 * rho * sigma1 * sigma2, 0.0) * t
    return _forward_option(
        quantity1 * s1 * math.exp(-q1 * t), quantity2 * s2 * math.exp(-q2 * t), var, 1.0
    )


def kirk_spread(
    s1: float,
    s2: float,
    k: float,
    t: float,
    r: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    q1: float = 0.0,
    q2: float = 0.0,
    kind: Kind = "call",
) -> float:
    """Spread option ``max(phi (S1 - S2 - k), 0)`` at ``t``, Kirk's (1995) approximation.

    With the forwards ``F_i = S_i e^((r - q_i) t)`` and ``w = F2 / (F2 + k)``::

        sigma = sqrt(sigma1^2 + (w sigma2)^2 - 2 rho sigma1 sigma2 w)
        call  = e^(-rt) [F1 N(d1) - (F2 + k) N(d2)],   d1 = (ln(F1/(F2+k)) + sigma^2 t/2) / ...

    The put follows from parity ``call - put = e^(-rt) (F1 - F2 - k)``.  For options on futures
    pass the futures prices as ``s1``, ``s2`` with ``q1 = q2 = r``.  ``k = 0`` is exact
    (Margrabe).  The error grows with ``k / F2`` and with ``sigma2``; it is an approximation
    with no error bound.

    Args:
        k: strike of the spread, ``k >= 0``.
    """
    phi = _check_kind(kind)
    _check_positive(s1=s1, s2=s2, t=t, sigma1=sigma1, sigma2=sigma2)
    _check_finite(k=k, r=r, q1=q1, q2=q2)
    _check_rho(rho)
    if k < 0.0:
        raise ValueError("k must be non-negative")
    f1 = s1 * math.exp((r - q1) * t)
    f2 = s2 * math.exp((r - q2) * t)
    w = f2 / (f2 + k)
    var = sigma1 * sigma1 + w * w * sigma2 * sigma2 - 2.0 * rho * sigma1 * sigma2 * w
    return math.exp(-r * t) * _forward_option(f1, f2 + k, max(var, 0.0) * t, phi)


# ------------------------------------------------------------------------------------ Greeks
@dataclass(frozen=True, slots=True)
class BumpGreeks:
    """Finite-difference sensitivities of a pricer (see :func:`greeks`).

    Attributes:
        price: the pricer's value at the given parameters.
        delta: ``dV/ds``, per unit of spot.
        gamma: ``d2V/ds2``.
        vega: ``dV/dsigma``, per unit of volatility (divide by 100 for one vol point).
        theta: ``-dV/dt``, per year of calendar time passing (divide by 365 for one day).
        rho: ``dV/dr``, per unit of rate (divide by 10,000 for one basis point).
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def greeks(
    pricer: Callable[..., float],
    *,
    spot_bump: float = 1e-4,
    vol_bump: float = 1e-4,
    time_bump: float = 1e-4,
    rate_bump: float = 1e-4,
    **params: object,
) -> BumpGreeks:
    """Bump-and-revalue Greeks of ``pricer(**params)``.

    ``params`` must contain the keywords ``s``, ``sigma``, ``t`` and ``r``; every other keyword
    is passed through unchanged.  All differences are central:

    * delta and gamma: ``s -> s (1 +- spot_bump)`` (relative bump, default 0.01% of spot);
    * vega: ``sigma -> sigma +- vol_bump`` (absolute, default 0.0001);
    * theta: ``t -> t +- time_bump`` years (default 0.0001), reported as ``-dV/dt``;
    * rho: ``r -> r +- rate_bump`` (absolute, default 0.0001; ``q`` is held fixed).

    The truncation error is second order in each bump.  The bumps move only the named
    keyword: a running extreme, an accrued average, ``t_choose`` or ``t_start`` stay fixed, so a
    pricer whose other arguments are tied to ``s`` or ``t`` needs a wrapper.  Near a barrier, a
    strike at expiry or any other kink the differences are not reliable.

    Raises:
        ValueError: a required keyword is missing, a bump is not positive, or a bumped value
            leaves the pricer's domain (``sigma <= vol_bump`` or ``t <= time_bump``).
    """
    _check_positive(
        spot_bump=spot_bump, vol_bump=vol_bump, time_bump=time_bump, rate_bump=rate_bump
    )
    base: dict[str, float] = {}
    for name in ("s", "sigma", "t", "r"):
        if name not in params:
            raise ValueError(f"params must include {name}")
        value = params[name]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{name} must be a finite number")
        base[name] = float(value)
    _check_finite(**base)
    if base["sigma"] <= vol_bump:
        raise ValueError("sigma must exceed vol_bump")
    if base["t"] <= time_bump:
        raise ValueError("t must exceed time_bump")

    def value_at(name: str, x: float) -> float:
        return float(pricer(**{**params, name: x}))

    def central(name: str, h: float) -> float:
        return (value_at(name, base[name] + h) - value_at(name, base[name] - h)) / (2.0 * h)

    price = float(pricer(**params))
    ds = base["s"] * spot_bump
    up, down = value_at("s", base["s"] + ds), value_at("s", base["s"] - ds)
    return BumpGreeks(
        price=price,
        delta=(up - down) / (2.0 * ds),
        gamma=(up - 2.0 * price + down) / (ds * ds),
        vega=central("sigma", vol_bump),
        theta=-central("t", time_bump),
        rho=central("r", rate_bump),
    )
