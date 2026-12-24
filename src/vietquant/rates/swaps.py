"""Plain interest-rate swaps and forward rate agreements valued from one curve.

With discount factors ``P(t)`` from a single curve, payment times ``t_1 < ... < t_n`` after a
start time ``t_0`` and accruals ``tau_i = t_i - t_(i-1)``:

    simple forward     F(t_a, t_b) = (P(t_a) / P(t_b) - 1) / (t_b - t_a)
    annuity            A = sum_i tau_i P(t_i)
    fixed leg          N K A
    floating leg       N sum_i tau_i F(t_(i-1), t_i) P(t_i)  =  N (P(t_0) - P(t_n))
    par (forward) rate S = (P(t_0) - P(t_n)) / A
    payer swap value   N (S - K) A  =  floating leg - fixed leg
    FRA (pay fixed K)  N tau (F - K) P(t_b)

* :func:`payment_times` -- regular payment schedule in years, generated back from maturity.
* :func:`simple_forward_rate` -- simply compounded forward rate between two times.
* :func:`forward_rate_dates` -- the same between two dates, with a day count for the accrual.
* :func:`fra_value` -- value of a forward rate agreement settled at the end of the period.
* :func:`annuity` -- present value of one unit of fixed rate paid on the schedule.
* :func:`fixed_leg_pv`, :func:`floating_leg_pv` -- leg present values (no notional exchange).
* :func:`par_swap_rate`, :func:`forward_swap_rate` -- the fixed rate that makes a swap worth 0.
* :func:`swap_value` -- value of a payer or receiver swap.
* :func:`swap_dv01` -- value change of a swap for a one basis point parallel curve shift.

Units and conventions: times in years from the valuation date, rates as decimals per year,
accruals equal to differences of payment times (no day-count adjustment, except in
:func:`forward_rate_dates`).  ``frequency`` is payments per year.  When
``(maturity - start) * frequency`` is not a whole number the first period is a short stub.  A
payer swap pays the fixed rate and receives floating; a receiver swap is the opposite.  The
floating leg is projected and discounted on the same curve and its first fixing is taken
from the curve, so a swap that has already fixed its current coupon is not covered.

References:
    Hull, J. C., Options, Futures, and Other Derivatives, Pearson.
    Brigo, D. and Mercurio, F. (2006), Interest Rate Models: Theory and Practice, Springer,
    doi:10.1007/978-3-540-34604-3.

Not covered: OIS discounting with a separate projection curve, calendars and business-day
adjustment, payment lags, amortising or cross-currency swaps, and past fixings.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Literal

from vietquant.rates.bonds import (
    DayCount,
    _calendar_date,
    _check_finite,
    _check_frequency,
    _check_positive,
    year_fraction,
)
from vietquant.rates.curves import ZeroCurve

__all__ = [
    "annuity",
    "fixed_leg_pv",
    "floating_leg_pv",
    "forward_rate_dates",
    "forward_swap_rate",
    "fra_value",
    "par_swap_rate",
    "payment_times",
    "simple_forward_rate",
    "swap_dv01",
    "swap_value",
]

Position = Literal["payer", "receiver"]


def _check_curve(curve: object) -> None:
    if not hasattr(curve, "discount"):
        raise ValueError("curve must provide a discount(t) method")


def _check_position(position: str) -> float:
    if position not in ("payer", "receiver"):
        raise ValueError("position must be 'payer' or 'receiver'")
    return 1.0 if position == "payer" else -1.0


def payment_times(maturity: float, frequency: int = 1, *, start: float = 0.0) -> list[float]:
    """Payment times ``maturity, maturity - 1/frequency, ...`` after ``start``, in time order.

    A first period shorter than ``1 / frequency`` is kept as a stub unless it is shorter than
    1e-9 years.
    """
    mat = _check_finite(maturity, "maturity")
    st = _check_finite(start, "start")
    freq = _check_frequency(frequency)
    if st < 0.0:
        raise ValueError("start must be non-negative")
    if mat <= st:
        raise ValueError("maturity must be greater than start")
    n = max(1, math.ceil((mat - st) * freq - 1e-9))
    return [mat - (n - 1 - i) / freq for i in range(n)]


def simple_forward_rate(curve: ZeroCurve, t1: float, t2: float) -> float:
    """Simply compounded forward rate ``(P(t1) / P(t2) - 1) / (t2 - t1)``."""
    _check_curve(curve)
    a = _check_finite(t1, "t1")
    b = _check_finite(t2, "t2")
    if a < 0.0:
        raise ValueError("t1 must be non-negative")
    if b <= a:
        raise ValueError("t2 must be greater than t1")
    return (curve.discount(a) / curve.discount(b) - 1.0) / (b - a)


def forward_rate_dates(
    curve: ZeroCurve,
    valuation: date,
    start: date,
    end: date,
    *,
    convention: DayCount | str = "ACT/360",
    curve_convention: DayCount | str = "ACT/365F",
) -> float:
    """Simply compounded forward rate between two dates.

    Curve times are ``year_fraction(valuation, d, curve_convention)``; the accrual of the rate
    is ``year_fraction(start, end, convention)``.  Returns
    ``(P(start) / P(end) - 1) / accrual``.  No calendar or business-day rule is applied.  A
    ``datetime`` counts as its calendar date.
    """
    _check_curve(curve)
    valuation = _calendar_date(valuation, "valuation")
    start = _calendar_date(start, "start")
    end = _calendar_date(end, "end")
    if start < valuation:
        raise ValueError("start must not be before valuation")
    if end <= start:
        raise ValueError("end must be after start")
    t1 = year_fraction(valuation, start, curve_convention)
    t2 = year_fraction(valuation, end, curve_convention)
    accrual = year_fraction(start, end, convention)
    return (curve.discount(t1) / curve.discount(t2) - 1.0) / accrual


def fra_value(
    curve: ZeroCurve,
    t1: float,
    t2: float,
    strike: float,
    *,
    notional: float = 1.0,
    position: Position = "payer",
) -> float:
    """Value of a forward rate agreement on the period ``[t1, t2]``.

    The payer pays the fixed ``strike`` and receives the forward rate; the value is
    ``notional * (t2 - t1) * (F - strike) * P(t2)``.  This is the claim paid at ``t2``; a FRA
    settled at ``t1`` with the market discounting ``1 / (1 + F * tau)`` has the same value on
    a single curve.
    """
    k = _check_finite(strike, "strike")
    n = _check_finite(notional, "notional")
    sign = _check_position(position)
    fwd = simple_forward_rate(curve, t1, t2)
    return sign * n * (t2 - t1) * (fwd - k) * curve.discount(t2)


def _schedule(maturity: float, frequency: int, start: float) -> tuple[list[float], list[float]]:
    times = payment_times(maturity, frequency, start=start)
    accruals = [b - a for a, b in zip([start, *times[:-1]], times, strict=True)]
    return times, accruals


def annuity(curve: ZeroCurve, maturity: float, *, frequency: int = 1, start: float = 0.0) -> float:
    """``sum_i tau_i P(t_i)`` over the payment schedule from ``start`` to ``maturity``."""
    _check_curve(curve)
    times, accruals = _schedule(maturity, frequency, start)
    return math.fsum(tau * curve.discount(t) for t, tau in zip(times, accruals, strict=True))


def fixed_leg_pv(
    curve: ZeroCurve,
    rate: float,
    maturity: float,
    *,
    frequency: int = 1,
    start: float = 0.0,
    notional: float = 1.0,
) -> float:
    """Present value ``notional * rate * annuity`` of the fixed coupons (no notional paid)."""
    k = _check_finite(rate, "rate")
    n = _check_finite(notional, "notional")
    return n * k * annuity(curve, maturity, frequency=frequency, start=start)


def floating_leg_pv(
    curve: ZeroCurve,
    maturity: float,
    *,
    frequency: int = 1,
    start: float = 0.0,
    notional: float = 1.0,
) -> float:
    """Present value of the floating coupons, each the simple forward rate of its period.

    The sum is ``notional * sum_i tau_i F_i P(t_i)``, which on a single curve equals
    ``notional * (P(start) - P(maturity))`` whatever the frequency.  No notional is paid.
    """
    _check_curve(curve)
    n = _check_finite(notional, "notional")
    times, _ = _schedule(maturity, frequency, start)
    discounts = [curve.discount(start), *(curve.discount(t) for t in times)]
    # tau_i F_i P(t_i) = (P(t_(i-1)) / P(t_i) - 1) P(t_i)
    return n * math.fsum((a / b - 1.0) * b for a, b in zip(discounts, discounts[1:], strict=False))


def par_swap_rate(
    curve: ZeroCurve, maturity: float, *, frequency: int = 1, start: float = 0.0
) -> float:
    """Fixed rate ``(P(start) - P(maturity)) / annuity`` that gives the swap zero value."""
    a = annuity(curve, maturity, frequency=frequency, start=start)
    return (curve.discount(start) - curve.discount(maturity)) / a


def forward_swap_rate(curve: ZeroCurve, start: float, tenor: float, *, frequency: int = 1) -> float:
    """Par rate of the swap that starts at ``start`` and runs for ``tenor`` years."""
    st = _check_finite(start, "start")
    return par_swap_rate(curve, st + _check_positive(tenor, "tenor"), frequency=frequency, start=st)


def swap_value(
    curve: ZeroCurve,
    fixed_rate: float,
    maturity: float,
    *,
    frequency: int = 1,
    float_frequency: int | None = None,
    start: float = 0.0,
    notional: float = 1.0,
    position: Position = "payer",
) -> float:
    """Value of a swap: floating leg minus fixed leg for a payer, the opposite for a receiver.

    ``frequency`` is the fixed leg's; ``float_frequency`` defaults to it.
    """
    sign = _check_position(position)
    fixed = fixed_leg_pv(
        curve, fixed_rate, maturity, frequency=frequency, start=start, notional=notional
    )
    floating = floating_leg_pv(
        curve,
        maturity,
        frequency=frequency if float_frequency is None else float_frequency,
        start=start,
        notional=notional,
    )
    return sign * (floating - fixed)


def swap_dv01(
    curve: ZeroCurve,
    fixed_rate: float,
    maturity: float,
    *,
    frequency: int = 1,
    float_frequency: int | None = None,
    start: float = 0.0,
    notional: float = 1.0,
    position: Position = "payer",
    bump: float = 1e-4,
) -> float:
    """Value change of the swap per basis point of a parallel shift of the zero curve.

    Central difference: ``(V(z + bump) - V(z - bump)) / (2 * bump) * 1e-4`` with every pillar
    zero rate moved by ``bump``.  Positive for a payer swap (it gains when rates rise) and
    negative for a receiver swap.  Needs a :class:`~vietquant.rates.curves.ZeroCurve`.
    """
    if not isinstance(curve, ZeroCurve):
        raise ValueError("curve must be a ZeroCurve")
    h = _check_positive(bump, "bump")

    def value(c: ZeroCurve) -> float:
        return swap_value(
            c,
            fixed_rate,
            maturity,
            frequency=frequency,
            float_frequency=float_frequency,
            start=start,
            notional=notional,
            position=position,
        )

    return (value(curve.bumped(h)) - value(curve.bumped(-h))) / (2.0 * h) * 1e-4
