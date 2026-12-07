"""Options on forward rates: Black-76 and Bachelier, caps, floors and swaptions.

For a forward ``F``, strike ``K``, expiry ``T`` (years), volatility ``s`` and a discount factor
``D`` to the payment date:

    Black-76     call = D (F N(d1) - K N(d2)),   d1 = (ln(F/K) + s^2 T / 2) / (s sqrt(T)),
                 put  = D (K N(-d2) - F N(-d1)), d2 = d1 - s sqrt(T)
    Bachelier    call = D ((F - K) N(d) + s sqrt(T) n(d)),   d = (F - K) / (s sqrt(T))
                 put  = D ((K - F) N(-d) + s sqrt(T) n(d))

``N`` is the standard normal CDF and ``n`` its density.  Both satisfy put-call parity
``call - put = D (F - K)``.  At the money the two models give the same price when

    s_normal sqrt(T / (2 pi)) = F (2 N(s_black sqrt(T) / 2) - 1)

and the expansion of that identity is ``s_normal = F s_black (1 - s_black^2 T / 24 + ...)``.

A caplet on the simple rate of ``[t1, t2]`` pays ``tau (L - K)+`` at ``t2`` and is worth
``notional * tau * P(t2) * call(F, K, t1)``.  A cap is a strip of caplets.  A payer swaption
with expiry ``T`` on a swap with annuity ``A`` and forward swap rate ``S`` is worth
``notional * A * call(S, K, T)``.

* :func:`black76_price`, :func:`black76_delta`, :func:`black76_vega`,
  :func:`black76_implied_vol` -- lognormal model.
* :func:`bachelier_price`, :func:`bachelier_delta`, :func:`bachelier_vega`,
  :func:`bachelier_implied_vol` -- normal model.
* :func:`normal_vol_from_lognormal`, :func:`lognormal_vol_from_normal` -- at-the-money
  conversion.
* :func:`caplet_price`, :func:`floorlet_price` -- one period.
* :func:`cap_price`, :func:`floor_price` -- strips of caplets or floorlets.
* :func:`swaption_price` -- payer or receiver European swaption.

Units and conventions: rates, strikes and forwards are decimals per year; ``expiry`` is in
years; Black volatility is a relative (lognormal) annualised decimal; Bachelier volatility is
an absolute annualised decimal (0.01 is 100 basis points per square-root year).  Delta is the
derivative of the price with respect to the forward and vega the derivative with respect to
the volatility (per unit of volatility, not per 1%).  ``discount`` multiplies the undiscounted
value; it defaults to 1.  The single curve passed to the cap and swaption functions both
projects forwards and discounts.

References:
    Black, F. (1976), "The pricing of commodity contracts", Journal of Financial Economics
    3(1-2), 167-179, doi:10.1016/0304-405X(76)90024-6.
    Bachelier, L. (1900), "Theorie de la speculation", Annales scientifiques de l'Ecole
    Normale Superieure 17, 21-86, doi:10.24033/asens.476.
    Schachermayer, W. and Teichmann, J. (2007), "How close are the option pricing formulas of
    Bachelier and Black-Merton-Scholes?", Mathematical Finance 18(1), 155-170,
    doi:10.1111/j.1467-9965.2007.00326.x.
    Hull, J. C., Options, Futures, and Other Derivatives, Pearson.

Not covered: smiles (see :mod:`vietquant.derivatives.sabr`), shifted lognormal volatility,
OIS discounting with a separate projection curve, cash-settled swaption annuities, Bermudan
exercise, and volatility conversion away from the money.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

from vietquant.numerics.roots import RootError, brentq
from vietquant.numerics.special import normal_cdf, normal_pdf, normal_ppf
from vietquant.rates.bonds import _check_finite, _check_positive
from vietquant.rates.curves import ZeroCurve
from vietquant.rates.swaps import annuity, payment_times, simple_forward_rate

__all__ = [
    "bachelier_delta",
    "bachelier_implied_vol",
    "bachelier_price",
    "bachelier_vega",
    "black76_delta",
    "black76_implied_vol",
    "black76_price",
    "black76_vega",
    "cap_price",
    "caplet_price",
    "floor_price",
    "floorlet_price",
    "lognormal_vol_from_normal",
    "normal_vol_from_lognormal",
    "swaption_price",
]

Kind = Literal["call", "put"]
Model = Literal["black", "bachelier"]

_SQRT_2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------------- validation
def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")


def _check_model(model: str) -> None:
    if model not in ("black", "bachelier"):
        raise ValueError("model must be 'black' or 'bachelier'")


def _check_common(expiry: float, vol: float, discount: float, kind: str) -> None:
    _check_finite(expiry, "expiry")
    _check_finite(vol, "vol")
    _check_positive(discount, "discount")
    _check_kind(kind)
    if expiry < 0.0:
        raise ValueError("expiry must be non-negative")
    if vol < 0.0:
        raise ValueError("vol must be non-negative")


def _check_black(forward: float, strike: float) -> None:
    _check_finite(forward, "forward")
    _check_finite(strike, "strike")
    if forward <= 0.0:
        raise ValueError("forward must be positive for Black-76")
    if strike <= 0.0:
        raise ValueError("strike must be positive for Black-76")


def _intrinsic(forward: float, strike: float, kind: str) -> float:
    return max(forward - strike, 0.0) if kind == "call" else max(strike - forward, 0.0)


# ----------------------------------------------------------------------------------- Black-76
def black76_price(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    *,
    discount: float = 1.0,
    kind: Kind = "call",
) -> float:
    """Black-76 price of a European option on a forward.

    With ``expiry = 0`` or ``vol = 0`` the result is the discounted intrinsic value.
    """
    _check_black(forward, strike)
    _check_common(expiry, vol, discount, kind)
    sd = vol * math.sqrt(expiry)
    if sd == 0.0:
        return discount * _intrinsic(forward, strike, kind)
    d1 = math.log(forward / strike) / sd + 0.5 * sd
    d2 = d1 - sd
    if kind == "call":
        return discount * (forward * normal_cdf(d1) - strike * normal_cdf(d2))
    return discount * (strike * normal_cdf(-d2) - forward * normal_cdf(-d1))


def black76_delta(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    *,
    discount: float = 1.0,
    kind: Kind = "call",
) -> float:
    """Derivative of the Black-76 price with respect to the forward.

    ``discount * N(d1)`` for a call and ``-discount * N(-d1)`` for a put.  With ``expiry = 0``
    or ``vol = 0`` it is the derivative of the intrinsic value (0.5 of it at the money).
    """
    _check_black(forward, strike)
    _check_common(expiry, vol, discount, kind)
    sd = vol * math.sqrt(expiry)
    if sd == 0.0:
        step = 1.0 if forward > strike else (0.5 if forward == strike else 0.0)
        return discount * (step if kind == "call" else step - 1.0)
    d1 = math.log(forward / strike) / sd + 0.5 * sd
    return discount * (normal_cdf(d1) if kind == "call" else -normal_cdf(-d1))


def black76_vega(
    forward: float, strike: float, expiry: float, vol: float, *, discount: float = 1.0
) -> float:
    """Derivative of the Black-76 price with respect to ``vol``; the same for calls and puts.

    ``discount * forward * n(d1) * sqrt(expiry)``.  Zero when ``expiry = 0``; with ``vol = 0``
    and ``expiry > 0`` it is zero away from the money and
    ``discount * forward * sqrt(expiry / (2 pi))`` at the money.
    """
    _check_black(forward, strike)
    _check_common(expiry, vol, discount, "call")
    root_t = math.sqrt(expiry)
    sd = vol * root_t
    if sd == 0.0:
        return discount * forward * root_t / _SQRT_2PI if forward == strike else 0.0
    d1 = math.log(forward / strike) / sd + 0.5 * sd
    return discount * forward * normal_pdf(d1) * root_t


def _implied(price_at: Callable[[float], float], target: float, start: float, name: str) -> float:
    """Volatility at which the increasing function ``price_at`` equals ``target``."""
    hi = start
    while price_at(hi) < target:
        hi *= 2.0
        if hi > start * 2.0**40:
            raise ValueError(f"{name}: no volatility below {hi:g} reaches the price")
    try:
        return brentq(lambda s: price_at(s) - target, 0.0, hi, xtol=1e-16)
    except RootError as exc:
        raise ValueError(f"{name}: root search failed: {exc}") from exc


def black76_implied_vol(
    price: float,
    forward: float,
    strike: float,
    expiry: float,
    *,
    discount: float = 1.0,
    kind: Kind = "call",
) -> float:
    """Black-76 volatility that reproduces ``price`` (Brent's method).

    Raises ``ValueError`` when ``expiry`` is not positive, when ``price`` is below the
    discounted intrinsic value by more than rounding (1e-14 of the upper bound), or when it
    is at or above the upper bound (``discount * forward`` for a call, ``discount * strike``
    for a put).  A price equal to the intrinsic value, or below it within that rounding,
    returns 0; every price above it is solved, however small its time value.  Far from the
    money the price is flat in the volatility and the result loses precision.
    """
    _check_black(forward, strike)
    _check_common(expiry, 0.0, discount, kind)
    p = _check_finite(price, "price")
    if expiry <= 0.0:
        raise ValueError("expiry must be positive for an implied volatility")
    lower = discount * _intrinsic(forward, strike, kind)
    upper = discount * (forward if kind == "call" else strike)
    tol = 1e-14 * max(upper, 1e-300)
    if p < lower - tol:
        raise ValueError(f"price {p!r} is below the discounted intrinsic value {lower!r}")
    if p >= upper:
        raise ValueError(f"price {p!r} is at or above the Black-76 upper bound {upper!r}")
    if p <= lower:
        return 0.0

    def price_at(s: float) -> float:
        return black76_price(forward, strike, expiry, s, discount=discount, kind=kind)

    return _implied(price_at, p, 1.0, "black76_implied_vol")


# ----------------------------------------------------------------------------------- Bachelier
def _check_bachelier(forward: float, strike: float) -> None:
    _check_finite(forward, "forward")
    _check_finite(strike, "strike")


def bachelier_price(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    *,
    discount: float = 1.0,
    kind: Kind = "call",
) -> float:
    """Bachelier (normal model) price of a European option on a forward.

    ``forward`` and ``strike`` may be zero or negative.  With ``expiry = 0`` or ``vol = 0``
    the result is the discounted intrinsic value.
    """
    _check_bachelier(forward, strike)
    _check_common(expiry, vol, discount, kind)
    sd = vol * math.sqrt(expiry)
    if sd == 0.0:
        return discount * _intrinsic(forward, strike, kind)
    sign = 1.0 if kind == "call" else -1.0
    d = sign * (forward - strike) / sd
    if abs(d) > 40.0:
        # the time value is below 1e-350 of the standard deviation: return the intrinsic
        # value (this also covers a subnormal ``sd``, where ``d`` overflows)
        return discount * _intrinsic(forward, strike, kind)
    return discount * sd * (d * normal_cdf(d) + normal_pdf(d))


def bachelier_delta(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    *,
    discount: float = 1.0,
    kind: Kind = "call",
) -> float:
    """Derivative of the Bachelier price with respect to the forward.

    ``discount * N(d)`` for a call and ``-discount * N(-d)`` for a put.  With ``expiry = 0`` or
    ``vol = 0`` it is the derivative of the intrinsic value (0.5 of it at the money).
    """
    _check_bachelier(forward, strike)
    _check_common(expiry, vol, discount, kind)
    sd = vol * math.sqrt(expiry)
    if sd == 0.0:
        step = 1.0 if forward > strike else (0.5 if forward == strike else 0.0)
        return discount * (step if kind == "call" else step - 1.0)
    d = (forward - strike) / sd
    return discount * (normal_cdf(d) if kind == "call" else -normal_cdf(-d))


def bachelier_vega(
    forward: float, strike: float, expiry: float, vol: float, *, discount: float = 1.0
) -> float:
    """Derivative of the Bachelier price with respect to ``vol``: ``discount sqrt(T) n(d)``.

    Zero when ``expiry = 0``; with ``vol = 0`` and ``expiry > 0`` it is zero away from the
    money and ``discount * sqrt(expiry / (2 pi))`` at the money.
    """
    _check_bachelier(forward, strike)
    _check_common(expiry, vol, discount, "call")
    root_t = math.sqrt(expiry)
    sd = vol * root_t
    if sd == 0.0:
        return discount * root_t / _SQRT_2PI if forward == strike else 0.0
    return discount * root_t * normal_pdf((forward - strike) / sd)


def bachelier_implied_vol(
    price: float,
    forward: float,
    strike: float,
    expiry: float,
    *,
    discount: float = 1.0,
    kind: Kind = "call",
) -> float:
    """Bachelier volatility that reproduces ``price`` (Brent's method).

    Raises ``ValueError`` when ``expiry`` is not positive or ``price`` is below the discounted
    intrinsic value by more than rounding (a relative 1e-14).  A price equal to the intrinsic
    value, or below it within that rounding, returns 0; every price above it is solved.
    There is no upper bound on a normal-model price.
    """
    _check_bachelier(forward, strike)
    _check_common(expiry, 0.0, discount, kind)
    p = _check_finite(price, "price")
    if expiry <= 0.0:
        raise ValueError("expiry must be positive for an implied volatility")
    lower = discount * _intrinsic(forward, strike, kind)
    tol = 1e-14 * max(abs(lower), abs(p), 1e-300)
    if p < lower - tol:
        raise ValueError(f"price {p!r} is below the discounted intrinsic value {lower!r}")
    if p <= lower:
        return 0.0

    def price_at(s: float) -> float:
        return bachelier_price(forward, strike, expiry, s, discount=discount, kind=kind)

    # at this volatility the option is within one standard deviation of the money
    start = ((p / discount) * _SQRT_2PI + abs(forward - strike)) / math.sqrt(expiry)
    return _implied(price_at, p, start, "bachelier_implied_vol")


# ------------------------------------------------------------------------------ vol conversion
def _check_conversion(forward: float, vol: float, expiry: float, method: str, name: str) -> None:
    _check_positive(forward, "forward")
    _check_finite(vol, name)
    _check_positive(expiry, "expiry")
    if vol < 0.0:
        raise ValueError(f"{name} must be non-negative")
    if method not in ("exact", "expansion"):
        raise ValueError("method must be 'exact' or 'expansion'")


def normal_vol_from_lognormal(
    forward: float,
    lognormal_vol: float,
    expiry: float,
    *,
    method: Literal["exact", "expansion"] = "exact",
) -> float:
    """Bachelier volatility equivalent to a Black-76 volatility for an at-the-money option.

    ``"exact"`` matches the two at-the-money prices:
    ``forward * (2 N(s sqrt(T) / 2) - 1) * sqrt(2 pi / T)``.  ``"expansion"`` is the
    approximation ``forward * s * (1 - s^2 T / 24)``, whose relative error is of order
    ``(s^2 T)^2 / 640``.  Neither is valid away from the money.
    """
    _check_conversion(forward, lognormal_vol, expiry, method, "lognormal_vol")
    if method == "expansion":
        return forward * lognormal_vol * (1.0 - lognormal_vol * lognormal_vol * expiry / 24.0)
    half = 0.5 * lognormal_vol * math.sqrt(expiry)
    # 2 N(h) - 1 = erf(h / sqrt(2)), without cancellation for a small h
    return forward * math.erf(half / math.sqrt(2.0)) * _SQRT_2PI / math.sqrt(expiry)


def lognormal_vol_from_normal(
    forward: float,
    normal_vol: float,
    expiry: float,
    *,
    method: Literal["exact", "expansion"] = "exact",
) -> float:
    """Black-76 volatility equivalent to a Bachelier volatility for an at-the-money option.

    ``"exact"`` inverts the price identity: ``(2 / sqrt(T)) * N^-1((1 + q) / 2)`` with
    ``q = normal_vol * sqrt(T / (2 pi)) / forward``; it raises ``ValueError`` when ``q >= 1``
    (the normal-model price is at or above the forward, which no lognormal volatility
    reaches).  For ``x sqrt(T) / 2 < 0.06`` with ``x = normal_vol / forward`` the inverse
    normal CDF is evaluated by its Taylor series around 1/2, which keeps full relative
    precision for small volatilities.  ``"expansion"`` is the approximation
    ``x * (1 + x^2 T / 24)``.
    """
    _check_conversion(forward, normal_vol, expiry, method, "normal_vol")
    x = normal_vol / forward
    if method == "expansion":
        return x * (1.0 + x * x * expiry / 24.0)
    if normal_vol == 0.0:
        return 0.0
    root_t = math.sqrt(expiry)
    w = 0.5 * x * root_t
    if w < 0.06:
        # N^-1(1/2 + w / sqrt(2 pi)) = w + w^3/6 + 7 w^5/120 + 127 w^7/5040 + 4369 w^9/362880
        # + 243649 w^11/39916800 + ...  (Taylor coefficients computed with mpmath 1.4.1).
        # The next term is below 1e-17 relative here, and the series avoids the cancellation
        # of N^-1 near 1/2.
        w2 = w * w
        series = 1.0 + w2 * (
            1 / 6
            + w2 * (7 / 120 + w2 * (127 / 5040 + w2 * (4369 / 362880 + w2 * 243649 / 39916800)))
        )
        return x * series
    q = x * root_t / _SQRT_2PI
    if q >= 1.0:
        raise ValueError("normal_vol is too large: no lognormal volatility matches the price")
    return 2.0 * normal_ppf(0.5 * (1.0 + q)) / root_t


# ----------------------------------------------------------------------------- caps and floors
def _forward_option(
    forward: float,
    strike: float,
    expiry: float,
    vol: float,
    discount: float,
    kind: Kind,
    model: Model,
) -> float:
    if model == "black":
        return black76_price(forward, strike, expiry, vol, discount=discount, kind=kind)
    return bachelier_price(forward, strike, expiry, vol, discount=discount, kind=kind)


def _caplet(
    curve: ZeroCurve,
    start: float,
    end: float,
    strike: float,
    vol: float,
    model: Model,
    notional: float,
    kind: Kind,
) -> float:
    _check_model(model)
    n = _check_finite(notional, "notional")
    forward = simple_forward_rate(curve, start, end)
    scale = (end - start) * curve.discount(end)
    return n * _forward_option(forward, strike, start, vol, scale, kind, model)


def caplet_price(
    curve: ZeroCurve,
    start: float,
    end: float,
    strike: float,
    vol: float,
    *,
    model: Model = "black",
    notional: float = 1.0,
) -> float:
    """Caplet on the simple rate of ``[start, end]``, fixed at ``start`` and paid at ``end``.

    ``notional * (end - start) * P(end) * call(F, strike, start, vol)`` under the chosen
    model.  With ``start = 0`` the rate is already known and the value is intrinsic.
    """
    return _caplet(curve, start, end, strike, vol, model, notional, "call")


def floorlet_price(
    curve: ZeroCurve,
    start: float,
    end: float,
    strike: float,
    vol: float,
    *,
    model: Model = "black",
    notional: float = 1.0,
) -> float:
    """Floorlet: as :func:`caplet_price` with the put payoff ``(strike - L)+``."""
    return _caplet(curve, start, end, strike, vol, model, notional, "put")


def _strip(
    curve: ZeroCurve,
    strike: float,
    vol: float,
    maturity: float,
    frequency: int,
    start: float,
    model: Model,
    notional: float,
    include_first: bool,
    kind: Kind,
) -> float:
    times = payment_times(maturity, frequency, start=start)
    periods = list(zip([start, *times[:-1]], times, strict=True))
    if start == 0.0 and not include_first:
        periods = periods[1:]
    if not periods:
        raise ValueError(
            "maturity leaves no period after the first; pass include_first=True to keep it"
        )
    return math.fsum(_caplet(curve, a, b, strike, vol, model, notional, kind) for a, b in periods)


def cap_price(
    curve: ZeroCurve,
    strike: float,
    vol: float,
    maturity: float,
    *,
    frequency: int = 4,
    start: float = 0.0,
    model: Model = "black",
    notional: float = 1.0,
    include_first: bool = False,
) -> float:
    """Cap: the sum of caplets on the periods from ``start`` to ``maturity``, one flat ``vol``.

    Periods come from :func:`vietquant.rates.swaps.payment_times`.  When ``start = 0`` the
    first period's rate is already fixed and, by market convention, that caplet is left out;
    ``include_first=True`` keeps it at its intrinsic value.
    """
    return _strip(
        curve, strike, vol, maturity, frequency, start, model, notional, include_first, "call"
    )


def floor_price(
    curve: ZeroCurve,
    strike: float,
    vol: float,
    maturity: float,
    *,
    frequency: int = 4,
    start: float = 0.0,
    model: Model = "black",
    notional: float = 1.0,
    include_first: bool = False,
) -> float:
    """Floor: the sum of floorlets; same schedule rules as :func:`cap_price`."""
    return _strip(
        curve, strike, vol, maturity, frequency, start, model, notional, include_first, "put"
    )


# ------------------------------------------------------------------------------------ swaptions
def swaption_price(
    curve: ZeroCurve,
    expiry: float,
    tenor: float,
    strike: float,
    vol: float,
    *,
    frequency: int = 1,
    model: Model = "black",
    kind: Literal["payer", "receiver"] = "payer",
    notional: float = 1.0,
) -> float:
    """European swaption on a swap that starts at ``expiry`` and runs for ``tenor`` years.

    ``notional * annuity * option(S, strike, expiry, vol)`` where ``S`` is the forward swap
    rate; a payer swaption (right to pay ``strike``) is a call on ``S`` and a receiver
    swaption a put.  Physical settlement; ``frequency`` is the fixed leg's.
    """
    _check_model(model)
    if kind not in ("payer", "receiver"):
        raise ValueError("kind must be 'payer' or 'receiver'")
    n = _check_finite(notional, "notional")
    exp = _check_finite(expiry, "expiry")
    end = exp + _check_positive(tenor, "tenor")
    level = annuity(curve, end, frequency=frequency, start=exp)
    rate = (curve.discount(exp) - curve.discount(end)) / level
    option: Kind = "call" if kind == "payer" else "put"
    return n * _forward_option(rate, strike, exp, vol, level, option, model)
