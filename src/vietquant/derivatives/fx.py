"""FX options: Garman-Kohlhagen prices, delta conventions, smile quotes and quantos.

Model: the spot rate ``S`` is the price of one unit of foreign currency in domestic currency
(for USD/VND: VND per USD, VND is domestic, USD is foreign) and follows ``dS = (rd - rf) S dt +
sigma S dW`` under the domestic pricing measure.  With ``F = S e^((rd - rf) t)``,
``d1 = (ln(F/K) + sigma^2 t / 2) / (sigma sqrt(t))``, ``d2 = d1 - sigma sqrt(t)`` and ``phi = +1``
(call on the foreign currency) or ``-1`` (put)::

    price            = phi e^(-rd t) [F N(phi d1) - K N(phi d2)]
    spot delta       = phi e^(-rf t) N(phi d1)
    forward delta    = phi N(phi d1)
    spot delta, premium-adjusted     = phi e^(-rf t) (K/F) N(phi d2)
    forward delta, premium-adjusted  = phi (K/F) N(phi d2)

* :func:`garman_kohlhagen` -- option price in domestic currency per unit of foreign notional.
* :func:`fx_delta` -- delta in one of the four conventions above.
* :func:`fx_strike_from_delta` -- the strike that has a given delta in a given convention.
* :func:`fx_atm_strike` -- at-the-money strike: forward, spot, or delta-neutral straddle with
  or without premium adjustment.
* :func:`fx_forward`, :func:`fx_forward_points` -- covered-interest-parity forward and its
  distance from spot in pips.
* :func:`fx_smile` -- strikes and volatilities of the three-point smile (:class:`FXSmile`)
  from the ATM volatility, the risk reversal and the butterfly.
* :func:`fx_smile_vol` -- volatility at a strike, quadratic in forward call delta through the
  three points.
* :func:`quanto_forward`, :func:`quanto_option` -- foreign asset paid in domestic currency at a
  fixed exchange rate.
* :func:`foreign_domestic_symmetry` -- both sides of the foreign-domestic symmetry
  (:class:`FDSymmetry`).

Units and conventions: rates are annual decimals, continuously compounded unless
``compounding="simple"`` is passed to the forward functions; ``t`` is in years; ``sigma`` is an
annual decimal.  Deltas are in units of foreign notional: call deltas are positive, put deltas
negative.  A premium-adjusted delta is the plain delta minus the premium expressed in foreign
currency, which is the hedge when the premium is paid in foreign currency.  The smile uses the
simple broker convention ``vol(call) = ATM + BF + RR/2``, ``vol(put) = ATM + BF - RR/2``: the
butterfly is treated as a smile strangle, not as the market strangle that needs a calibration.

References:
    Garman, M. B. and Kohlhagen, S. W. (1983), "Foreign currency option values", Journal of
    International Money and Finance 2(3), 231-237, doi:10.1016/S0261-5606(83)80001-1.
    Reiswich, D. and Wystup, U. (2010), "A guide to FX options quoting conventions", Journal of
    Derivatives 18(2), 58-68, doi:10.3905/jod.2010.18.2.058.
    Malz, A. M. (1997), "Estimating the probability distribution of the future exchange rate
    from option prices", Journal of Derivatives 5(2), 18-36, doi:10.3905/jod.1997.407988.
    Clark, I. J. (2011), Foreign Exchange Option Pricing: A Practitioner's Guide, Wiley.
    Reiner, E. (1992), "Quanto mechanics", Risk (volume and pages not checked).
    Haug, E. G. (2007), The Complete Guide to Option Pricing Formulas, McGraw-Hill.

Checked against: QuantLib 1.44 (AnalyticEuropeanEngine with a foreign curve, QuantoEuropeanEngine
for both signs of the correlation), identities and the in-repo Monte Carlo.  See
``tests/test_derivatives_fx.py``.

What this module does not do: day-count, holiday, spot-lag or settlement adjustments, the
market-strangle butterfly, smile construction by SVI, SABR or vanna-volga, barrier or touch
options on FX (use :mod:`vietquant.derivatives.exotics` with ``r = rd`` and ``q = rf``), and
stochastic interest rates.  It contains no market data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from vietquant.derivatives.pricing import bs_price
from vietquant.numerics.roots import brentq
from vietquant.numerics.special import normal_cdf, normal_pdf, normal_ppf

__all__ = [
    "FDSymmetry",
    "FXSmile",
    "foreign_domestic_symmetry",
    "fx_atm_strike",
    "fx_delta",
    "fx_forward",
    "fx_forward_points",
    "fx_smile",
    "fx_smile_vol",
    "fx_strike_from_delta",
    "garman_kohlhagen",
    "quanto_forward",
    "quanto_option",
]

Kind = Literal["call", "put"]
DeltaConvention = Literal["spot", "forward", "spot_pa", "forward_pa"]
AtmConvention = Literal["forward", "spot", "dns", "dns_pa"]
Compounding = Literal["continuous", "simple"]

_DELTA_CONVENTIONS = ("spot", "forward", "spot_pa", "forward_pa")
_ATM_CONVENTIONS = ("forward", "spot", "dns", "dns_pa")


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


def _check_delta_convention(convention: str) -> tuple[bool, bool]:
    """``(spot delta?, premium-adjusted?)``."""
    if convention not in _DELTA_CONVENTIONS:
        raise ValueError("convention must be 'spot', 'forward', 'spot_pa' or 'forward_pa'")
    return convention.startswith("spot"), convention.endswith("_pa")


def _forward(spot: float, t: float, rd: float, rf: float) -> float:
    return spot * math.exp((rd - rf) * t)


# ------------------------------------------------------------------------------------ prices
def garman_kohlhagen(
    spot: float, strike: float, t: float, rd: float, rf: float, sigma: float, kind: Kind = "call"
) -> float:
    """Garman-Kohlhagen price of a European option on one unit of foreign currency.

    Equal to ``bs_price(spot, strike, t, rd, sigma, q=rf, kind)``.  The result is in domestic
    currency per unit of foreign notional.  At ``t = 0`` or ``sigma = 0`` it is the discounted
    intrinsic value of the forward, as in ``bs_price``.

    Args:
        spot, strike: domestic units per foreign unit.  t: years.
        rd, rf: domestic and foreign continuously compounded rates.  sigma: annual volatility.
        kind: ``"call"`` (right to buy foreign currency) or ``"put"``.
    """
    _check_positive(spot=spot, strike=strike)
    _check_finite(t=t, rd=rd, rf=rf, sigma=sigma)
    if t < 0.0:
        raise ValueError("t must be non-negative")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    return bs_price(spot, strike, t, rd, sigma, rf, kind)


def fx_forward(
    spot: float, t: float, rd: float, rf: float, *, compounding: Compounding = "continuous"
) -> float:
    """Outright forward rate from covered interest parity.

    ``S e^((rd - rf) t)`` for continuous rates, ``S (1 + rd t) / (1 + rf t)`` for simple
    (money-market) rates.  ``t`` is the year fraction; with simple rates both legs use the same
    ``t``, so convert a rate quoted on another day-count basis first.  ``t = 0`` returns ``spot``.
    """
    _check_positive(spot=spot)
    _check_finite(t=t, rd=rd, rf=rf)
    if t < 0.0:
        raise ValueError("t must be non-negative")
    if compounding == "continuous":
        return _forward(spot, t, rd, rf)
    if compounding == "simple":
        if 1.0 + rd * t <= 0.0 or 1.0 + rf * t <= 0.0:
            raise ValueError("rd and rf must keep 1 + rate * t positive")
        return spot * (1.0 + rd * t) / (1.0 + rf * t)
    raise ValueError("compounding must be 'continuous' or 'simple'")


def fx_forward_points(
    spot: float,
    t: float,
    rd: float,
    rf: float,
    *,
    compounding: Compounding = "continuous",
    pip: float = 1e-4,
) -> float:
    """Forward points ``(F - S) / pip``; positive when the domestic rate is the higher one.

    ``pip`` is the size of one point in units of the quote (0.0001 for most pairs, 0.01 for JPY
    pairs, 1 for a pair quoted in whole units).
    """
    _check_positive(pip=pip)
    return (fx_forward(spot, t, rd, rf, compounding=compounding) - spot) / pip


# ------------------------------------------------------------------------------------ deltas
def _check_option(spot: float, strike: float, t: float, rd: float, rf: float, sigma: float) -> None:
    _check_positive(spot=spot, strike=strike, t=t, sigma=sigma)
    _check_finite(rd=rd, rf=rf)


def _delta(x: float, sd: float, phi: float, premium_adjusted: bool) -> float:
    """Forward delta at log-moneyness ``x = ln(K/F)`` with total volatility ``sd``."""
    d1 = -x / sd + 0.5 * sd
    if premium_adjusted:
        return phi * math.exp(x) * normal_cdf(phi * (d1 - sd))
    return phi * normal_cdf(phi * d1)


def fx_delta(
    spot: float,
    strike: float,
    t: float,
    rd: float,
    rf: float,
    sigma: float,
    kind: Kind = "call",
    *,
    convention: DeltaConvention = "spot",
) -> float:
    """Delta of a Garman-Kohlhagen option in units of foreign notional.

    Args:
        convention: ``"spot"`` (``phi e^(-rf t) N(phi d1)``), ``"forward"`` (``phi N(phi d1)``),
            ``"spot_pa"`` (``phi e^(-rf t) (K/F) N(phi d2)``) or ``"forward_pa"``
            (``phi (K/F) N(phi d2)``).  The ``_pa`` deltas are premium-adjusted: they equal the
            plain delta minus ``price / spot`` (spot) or minus the forward value of
            ``price / spot`` (forward).

    Returns:
        Positive for calls, negative for puts.  A premium-adjusted put delta can be below -1.
    """
    phi = _check_kind(kind)
    _check_option(spot, strike, t, rd, rf, sigma)
    is_spot, adjusted = _check_delta_convention(convention)
    x = math.log(strike / _forward(spot, t, rd, rf))
    delta = _delta(x, sigma * math.sqrt(t), phi, adjusted)
    return delta * math.exp(-rf * t) if is_spot else delta


def _peak_log_moneyness(sd: float) -> float:
    """``ln(K/F)`` at which the premium-adjusted call delta ``(K/F) N(d2)`` is largest."""

    # d/dx [e^x N(d2)] = 0  <=>  sd N(d2) = n(d2); n/N falls from +inf to 0, so one root
    def f(d2: float) -> float:
        return sd - normal_pdf(d2) / normal_cdf(d2)

    lo = -8.0
    while f(lo) > 0.0:
        lo *= 2.0
        if lo < -30.0:
            raise ValueError("sigma * sqrt(t) is too large for a premium-adjusted call delta")
    d2 = brentq(f, lo, 8.0, xtol=1e-15)
    return -d2 * sd - 0.5 * sd * sd


def fx_strike_from_delta(
    delta: float,
    spot: float,
    t: float,
    rd: float,
    rf: float,
    sigma: float,
    kind: Kind = "call",
    *,
    convention: DeltaConvention = "spot",
) -> float:
    """Strike whose delta, in the given convention, equals ``delta``.

    Without premium adjustment the strike is closed-form:
    ``K = F exp(-phi N^-1(phi delta_f) sigma sqrt(t) + sigma^2 t / 2)`` with ``delta_f`` the
    forward delta (``delta e^(rf t)`` for a spot delta).  With premium adjustment the equation
    is solved by Brent's method in ``ln(K/F)``.  A premium-adjusted call delta is not monotone
    in the strike: it rises to a maximum and then falls.  The root returned is the one above
    the maximum, that is the higher of the two strikes with that delta.

    Args:
        delta: target delta, positive for a call and negative for a put (0.25 and -0.25 for the
            usual 25-delta quotes).

    Raises:
        ValueError: the sign of ``delta`` does not match ``kind``, or no strike has that delta
            (a call or plain put delta of size 1 or more in forward terms, or a
            premium-adjusted call delta above its maximum).
    """
    phi = _check_kind(kind)
    _check_positive(spot=spot, t=t, sigma=sigma)
    _check_finite(delta=delta, rd=rd, rf=rf)
    is_spot, adjusted = _check_delta_convention(convention)
    if phi * delta <= 0.0:
        raise ValueError("delta must be positive for a call and negative for a put")
    fwd = _forward(spot, t, rd, rf)
    sd = sigma * math.sqrt(t)
    target = abs(delta) * (math.exp(rf * t) if is_spot else 1.0)  # size of the forward delta
    if not adjusted:
        if target >= 1.0:
            raise ValueError("delta is outside the range of this convention")
        return fwd * math.exp(-phi * normal_ppf(target) * sd + 0.5 * sd * sd)

    def gap(x: float) -> float:
        return abs(_delta(x, sd, phi, True)) - target

    if phi > 0.0:
        lo = _peak_log_moneyness(sd)
        if gap(lo) < 0.0:
            raise ValueError("delta is above the largest premium-adjusted call delta")
        # the plain-delta strike lies above the premium-adjusted one when it exists
        hi = lo + sd
        while gap(hi) > 0.0:
            hi += sd
    else:
        lo, hi = -sd, sd
        while gap(lo) > 0.0:
            lo -= sd
        while gap(hi) < 0.0:
            hi += sd
    return fwd * math.exp(brentq(gap, lo, hi, xtol=1e-15))


def fx_atm_strike(
    spot: float,
    t: float,
    rd: float,
    rf: float,
    sigma: float,
    *,
    convention: AtmConvention = "dns",
) -> float:
    """At-the-money strike in a given convention.

    Args:
        convention: ``"forward"`` (``K = F``); ``"spot"`` (``K = S``); ``"dns"``, the
            delta-neutral straddle without premium adjustment, ``K = F e^(sigma^2 t / 2)``,
            where the call and put deltas (spot or forward) add to zero; ``"dns_pa"``, the
            delta-neutral straddle with premium-adjusted deltas, ``K = F e^(-sigma^2 t / 2)``.
    """
    _check_positive(spot=spot, t=t, sigma=sigma)
    _check_finite(rd=rd, rf=rf)
    if convention not in _ATM_CONVENTIONS:
        raise ValueError("convention must be 'forward', 'spot', 'dns' or 'dns_pa'")
    if convention == "spot":
        return spot
    fwd = _forward(spot, t, rd, rf)
    if convention == "forward":
        return fwd
    half_var = 0.5 * sigma * sigma * t
    return fwd * math.exp(half_var if convention == "dns" else -half_var)


# ------------------------------------------------------------------------------------- smile
@dataclass(frozen=True, slots=True)
class FXSmile:
    """Three-point FX smile for one expiry.

    Attributes:
        forward: outright forward ``F`` used for the strikes (domestic per foreign).
        t: time to expiry in years.
        delta: size of the wing delta (0.25 for 25-delta quotes).
        k_put, k_atm, k_call: strikes of the ``delta`` put, the ATM point and the ``delta`` call,
            in increasing order.
        vol_put, vol_atm, vol_call: their volatilities (annual decimals).
    """

    forward: float
    t: float
    delta: float
    k_put: float
    k_atm: float
    k_call: float
    vol_put: float
    vol_atm: float
    vol_call: float


def fx_smile(
    spot: float,
    t: float,
    rd: float,
    rf: float,
    atm_vol: float,
    risk_reversal: float,
    butterfly: float,
    *,
    delta: float = 0.25,
    delta_convention: DeltaConvention = "spot",
    atm_convention: AtmConvention = "dns",
) -> FXSmile:
    """Strikes and volatilities of the three-point smile from ATM, risk reversal and butterfly.

    Simple broker convention (a smile strangle)::

        vol_call = atm_vol + butterfly + risk_reversal / 2
        vol_put  = atm_vol + butterfly - risk_reversal / 2

    so ``risk_reversal = vol_call - vol_put`` and ``butterfly = (vol_call + vol_put)/2 -
    atm_vol``.  Each wing strike is the strike whose delta is ``+delta`` (call) or ``-delta``
    (put) at its own volatility; the ATM strike is :func:`fx_atm_strike` at ``atm_vol``.

    This is not the market-strangle convention, in which the butterfly quote fixes the price of
    a strangle at one volatility and the wing vols come from a calibration.  The two agree when
    the risk reversal is zero and differ by more as it grows.

    Raises:
        ValueError: a wing volatility is not positive, or the strikes are not increasing.
    """
    _check_positive(spot=spot, t=t, atm_vol=atm_vol)
    _check_finite(rd=rd, rf=rf, risk_reversal=risk_reversal, butterfly=butterfly, delta=delta)
    if not 0.0 < delta < 0.5:
        raise ValueError("delta must lie in (0, 0.5)")
    vol_call = atm_vol + butterfly + 0.5 * risk_reversal
    vol_put = atm_vol + butterfly - 0.5 * risk_reversal
    if vol_call <= 0.0 or vol_put <= 0.0:
        raise ValueError("risk_reversal and butterfly must leave both wing volatilities positive")
    k_atm = fx_atm_strike(spot, t, rd, rf, atm_vol, convention=atm_convention)
    k_call = fx_strike_from_delta(
        delta, spot, t, rd, rf, vol_call, "call", convention=delta_convention
    )
    k_put = fx_strike_from_delta(
        -delta, spot, t, rd, rf, vol_put, "put", convention=delta_convention
    )
    if not k_put < k_atm < k_call:
        raise ValueError("risk_reversal and butterfly give strikes that are not increasing")
    return FXSmile(
        forward=_forward(spot, t, rd, rf),
        t=t,
        delta=delta,
        k_put=k_put,
        k_atm=k_atm,
        k_call=k_call,
        vol_put=vol_put,
        vol_atm=atm_vol,
        vol_call=vol_call,
    )


def fx_smile_vol(smile: FXSmile, strike: float, *, extrapolate: bool = False) -> float:
    """Volatility at ``strike`` from a three-point smile, quadratic in forward call delta.

    Each pillar ``(K_i, vol_i)`` is mapped to its forward call delta ``D_i = N(d1(K_i,
    vol_i))``.  ``Q`` is the parabola through the three ``(D_i, vol_i)``.  The volatility at
    ``strike`` is the solution of ``vol = Q(N(d1(strike, vol)))``, found by Brent's method, so
    the three pillars are reproduced exactly.  For a smile built with forward deltas and the
    ``"dns"`` ATM strike the pillars sit at deltas ``1 - delta``, 0.5 and ``delta``, and for
    ``delta = 0.25`` ``Q`` works out to ``atm - 2 rr (D - 0.5) + 16 bf (D - 0.5)^2`` (the parabola
    through ``(0.25, atm + bf + rr/2)``, ``(0.5, atm)`` and ``(0.75, atm + bf - rr/2)``), the
    quadratic-in-delta smile of the kind proposed by Malz (1997).

    Args:
        strike: domestic per foreign.  Must lie in ``[smile.k_put, smile.k_call]`` unless
            ``extrapolate`` is true.
        extrapolate: allow strikes outside the wing pillars.  The same parabola is used; the
            delta stays in (0, 1), so the volatility stays bounded, but nothing was quoted
            there.

    Raises:
        ValueError: ``strike`` is outside the pillars and ``extrapolate`` is false, or the
            parabola is not positive on the whole delta range.
    """
    _check_positive(strike=strike)
    if not extrapolate and not smile.k_put <= strike <= smile.k_call:
        raise ValueError("strike must lie between smile.k_put and smile.k_call")
    sqrt_t = math.sqrt(smile.t)

    def call_delta(k: float, vol: float) -> float:
        return _delta(math.log(k / smile.forward), vol * sqrt_t, 1.0, False)

    pillars = (
        (call_delta(smile.k_put, smile.vol_put), smile.vol_put),
        (call_delta(smile.k_atm, smile.vol_atm), smile.vol_atm),
        (call_delta(smile.k_call, smile.vol_call), smile.vol_call),
    )

    def parabola(d: float) -> float:
        total = 0.0
        for i, (di, vi) in enumerate(pillars):
            weight = 1.0
            for j, (dj, _) in enumerate(pillars):
                if j != i:
                    weight *= (d - dj) / (di - dj)
            total += vi * weight
        return total

    # range of the parabola over all deltas: the ends and the vertex if it lies inside
    candidates = [parabola(0.0), parabola(1.0)]
    curvature = parabola(0.0) - 2.0 * parabola(0.5) + parabola(1.0)
    if curvature != 0.0:
        vertex = 0.5 - (parabola(1.0) - parabola(0.0)) / (4.0 * curvature)
        if 0.0 < vertex < 1.0:
            candidates.append(parabola(vertex))
    lo, hi = min(candidates), max(candidates)
    if lo <= 0.0:
        raise ValueError("smile is not positive over the whole delta range")
    if hi - lo < 1e-15:
        return lo
    # The solution lies in [lo, hi], but lo and hi carry rounding error of the parabola (a few
    # ulp), which can put a solution at an end of the range, such as the ATM pillar of a
    # symmetric smile, just outside.  Widen the bracket by far more than that error.
    pad = 1e-9 * hi
    return brentq(
        lambda vol: vol - parabola(call_delta(strike, vol)),
        max(lo - pad, 0.5 * lo),
        hi + pad,
        xtol=1e-15,
    )


# ------------------------------------------------------------------------------------ quanto
def _check_quanto(s: float, t: float, sigma: float, sigma_fx: float, rho: float) -> None:
    _check_positive(s=s, t=t, sigma=sigma)
    _check_finite(sigma_fx=sigma_fx, rho=rho)
    if sigma_fx < 0.0:
        raise ValueError("sigma_fx must be non-negative")
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")


def quanto_forward(
    s: float,
    t: float,
    r_foreign: float,
    sigma: float,
    sigma_fx: float,
    rho: float,
    q: float = 0.0,
) -> float:
    """Quanto forward: the domestic-measure expectation of a foreign asset price.

    ``S exp((r_foreign - q - rho sigma sigma_fx) t)``.  ``rho`` is the correlation between the
    log-returns of the asset (in its own currency) and of the exchange rate quoted as domestic
    units per foreign unit.  With the opposite quotation the sign of ``rho`` flips.

    Args:
        s: asset price in foreign currency.  q: its dividend yield.
        sigma, sigma_fx: volatilities of the asset and of the exchange rate.
    """
    _check_quanto(s, t, sigma, sigma_fx, rho)
    _check_finite(r_foreign=r_foreign, q=q)
    return s * math.exp((r_foreign - q - rho * sigma * sigma_fx) * t)


def quanto_option(
    s: float,
    k: float,
    t: float,
    r_domestic: float,
    r_foreign: float,
    sigma: float,
    sigma_fx: float,
    rho: float,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    fixed_rate: float = 1.0,
) -> float:
    """Option on a foreign asset paid in domestic currency at a fixed exchange rate.

    Payoff ``fixed_rate * max(phi (S_t - k), 0)`` in domestic currency, with ``S`` and ``k`` in
    foreign currency.  Price ``fixed_rate e^(-r_domestic t) [phi F_q N(phi d1) - phi k N(phi
    d2)]`` with ``F_q`` from :func:`quanto_forward` and ``d1 = (ln(F_q / k) + sigma^2 t / 2) /
    (sigma sqrt(t))``.

    Args:
        rho: correlation of the asset with the exchange rate in domestic units per foreign unit.
        fixed_rate: domestic units paid per foreign unit of payoff.

    Returns:
        Present value in domestic currency.
    """
    phi = _check_kind(kind)
    _check_positive(k=k, fixed_rate=fixed_rate)
    _check_finite(r_domestic=r_domestic)
    fwd = quanto_forward(s, t, r_foreign, sigma, sigma_fx, rho, q)
    sd = sigma * math.sqrt(t)
    d1 = math.log(fwd / k) / sd + 0.5 * sd
    undiscounted = phi * (fwd * normal_cdf(phi * d1) - k * normal_cdf(phi * (d1 - sd)))
    return fixed_rate * math.exp(-r_domestic * t) * undiscounted


# ---------------------------------------------------------------------------------- symmetry
@dataclass(frozen=True, slots=True)
class FDSymmetry:
    """Both sides of the foreign-domestic symmetry, in domestic currency per foreign unit.

    Attributes:
        domestic_view: price of the option on the foreign currency (strike ``K``).
        foreign_view: ``S K`` times the price of the opposite option on the domestic currency,
            seen by a foreign investor (spot ``1/S``, strike ``1/K``, rates swapped).
        residual: ``domestic_view - foreign_view``; rounding error only.
    """

    domestic_view: float
    foreign_view: float
    residual: float


def foreign_domestic_symmetry(
    spot: float, strike: float, t: float, rd: float, rf: float, sigma: float, kind: Kind = "call"
) -> FDSymmetry:
    """Price an FX option from both currencies' points of view.

    A call on the foreign currency struck at ``K`` is ``K`` puts on the domestic currency struck
    at ``1/K``: ``V(S, K, rd, rf, phi) = S K V(1/S, 1/K, rf, rd, -phi)``.  Use it to check that a
    quote, a strike and a pair of rates were not inverted.
    """
    phi = _check_kind(kind)
    _check_option(spot, strike, t, rd, rf, sigma)
    domestic = garman_kohlhagen(spot, strike, t, rd, rf, sigma, kind)
    other: Kind = "put" if phi > 0.0 else "call"
    foreign = spot * strike * garman_kohlhagen(1.0 / spot, 1.0 / strike, t, rf, rd, sigma, other)
    return FDSymmetry(domestic_view=domestic, foreign_view=foreign, residual=domestic - foreign)
