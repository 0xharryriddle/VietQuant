"""Counterparty credit risk: CVA and DVA from an exposure profile, EPE, analytic exposures.

Model: the counterparty defaults at a random time ``tau`` with survival curve ``S(t)``,
independent of the exposure (no wrong-way risk).  With expected exposure
``EE(t) = E[max(V_t, 0)]`` (undiscounted, in currency units at ``t``), discount factors
``D(t)`` and recovery ``R``, the unilateral credit valuation adjustment is

    CVA = (1 - R) integral_0^T D(t) EE(t) dPD(t).

On a grid ``0 = t_0 < t_1 < ... < t_n`` the discounted exposure is integrated by the trapezoid
rule and the default-probability increments are exact for the hazard curve:

    CVA = (1 - R) sum_i (D(t_(i-1)) EE(t_(i-1)) + D(t_i) EE(t_i)) / 2 * (S(t_(i-1)) - S(t_i)).

DVA is the same formula with the expected negative exposure ``ENE(t) = E[max(-V_t, 0)]`` and
the institution's own hazard curve.  Both are returned as positive numbers: CVA lowers the
value of the position to the institution, DVA raises it.

* :func:`unilateral_cva` -- unilateral credit valuation adjustment.
* :func:`unilateral_dva` -- unilateral debit valuation adjustment.
* :func:`expected_positive_exposure` -- time average of the expected exposure (EPE).
* :func:`effective_expected_exposure` -- running maximum of the expected exposure.
* :func:`effective_epe` -- Basel effective EPE over the first year.
* :func:`normal_expected_exposure` -- ``E[max(X, 0)]`` for a normal ``X``.
* :func:`forward_exposure_profile` -- exposure of a forward whose value is a Brownian motion
  with drift, as an :class:`ExposureProfile`.
* :func:`swap_exposure_profile` -- exposure of a swap-like position whose value is the
  remaining life times a normal rate move, as an :class:`ExposureProfile`.
* :func:`option_cva` -- closed-form CVA of a bought European option paid for upfront.

Units and conventions: ``times`` are year fractions from today and must start at 0;
exposures are in currency units and non-negative; ``discount`` is a flat continuously
compounded rate or a callable returning the discount factor for a time in years; ``recovery``
is a fraction of the exposure at default; volatilities in the exposure profiles are normal
(absolute) volatilities per square-root year.

References:
    Gregory, J. (2020), The xVA Challenge, Wiley, doi:10.1002/9781119508991.
    Pykhtin, M. and Zhu, S. (2007), "A guide to modelling counterparty credit risk", GARP Risk
    Review.
    Basel Committee on Banking Supervision, Basel Framework, CRE53 "Internal models method
    for counterparty credit risk", https://www.bis.org/basel_framework/chapter/CRE/53.htm
    (read: CRE53.12-53.13, effective EE and effective EPE).

Not covered: wrong-way risk, bilateral first-to-default weighting (CVA and DVA here are
unilateral: neither is weighted by the other party's survival), collateral and margin
periods of risk, netting-set aggregation, exposure simulation for general portfolios, and the
regulatory CVA capital charge.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.credit.hazard import Discount, HazardCurve, _discount_fn
from vietquant.numerics import normal_cdf, normal_pdf
from vietquant.stats._validate import finite_series, same_length

__all__ = [
    "ExposureProfile",
    "effective_epe",
    "effective_expected_exposure",
    "expected_positive_exposure",
    "forward_exposure_profile",
    "normal_expected_exposure",
    "option_cva",
    "swap_exposure_profile",
    "unilateral_cva",
    "unilateral_dva",
]


@dataclass(frozen=True, slots=True)
class ExposureProfile:
    """Expected exposure on a time grid.

    Attributes:
        times: Grid times in years.
        expected_exposure: ``E[max(V_t, 0)]`` at each time.
        expected_negative_exposure: ``E[max(-V_t, 0)]`` at each time (a positive number).
    """

    times: tuple[float, ...]
    expected_exposure: tuple[float, ...]
    expected_negative_exposure: tuple[float, ...]


def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")


def _check_recovery(recovery: float) -> None:
    _check_finite(recovery=recovery)
    if not 0.0 <= recovery <= 1.0:
        raise ValueError("recovery must lie in [0, 1]")


def _check_grid(times: Sequence[float], *, from_zero: bool, minimum: int = 2) -> list[float]:
    grid = finite_series(times, "times", minimum=minimum)
    if grid[0] < 0.0 or any(b <= a for a, b in zip(grid[:-1], grid[1:], strict=True)):
        raise ValueError("times must be non-negative and strictly increasing")
    if from_zero and grid[0] != 0.0:
        raise ValueError("times must start at 0")
    return grid


def _check_exposure(values: Sequence[float], name: str, grid: list[float]) -> list[float]:
    out = finite_series(values, name)
    same_length(times=grid, **{name: out})
    if min(out) < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return out


def _adjustment(
    times: Sequence[float],
    exposure: Sequence[float],
    name: str,
    discount: Discount,
    curve: HazardCurve,
    recovery: float,
) -> float:
    grid = _check_grid(times, from_zero=True)
    ee = _check_exposure(exposure, name, grid)
    if not isinstance(curve, HazardCurve):
        raise ValueError("curve must be a HazardCurve")
    _check_recovery(recovery)
    df = _discount_fn(discount)
    discounted = [df(t) * e for t, e in zip(grid, ee, strict=True)]
    survival = [curve.survival(t) for t in grid]
    return (1.0 - recovery) * math.fsum(
        0.5 * (discounted[i - 1] + discounted[i]) * (survival[i - 1] - survival[i])
        for i in range(1, len(grid))
    )


def unilateral_cva(
    times: Sequence[float],
    expected_exposure: Sequence[float],
    discount: Discount,
    curve: HazardCurve,
    *,
    recovery: float = 0.4,
) -> float:
    """Unilateral CVA of an expected-exposure profile.

    ``(1 - recovery) * sum_i mean(D EE over step i) * (S(t_(i-1)) - S(t_i))`` with ``curve``
    the counterparty's hazard curve.  ``times`` must start at 0 and cover the life of the
    position: nothing is added after ``times[-1]``.  Returns a positive number, the amount to
    subtract from the default-free value.
    """
    return _adjustment(times, expected_exposure, "expected_exposure", discount, curve, recovery)


def unilateral_dva(
    times: Sequence[float],
    expected_negative_exposure: Sequence[float],
    discount: Discount,
    own_curve: HazardCurve,
    *,
    recovery: float = 0.4,
) -> float:
    """Unilateral DVA: the CVA formula with the expected negative exposure and one's own curve.

    ``expected_negative_exposure`` holds positive numbers ``E[max(-V_t, 0)]``.  Returns a
    positive number, the amount to add to the default-free value.
    """
    return _adjustment(
        times,
        expected_negative_exposure,
        "expected_negative_exposure",
        discount,
        own_curve,
        recovery,
    )


def expected_positive_exposure(times: Sequence[float], expected_exposure: Sequence[float]) -> float:
    """EPE: trapezoid time average of the expected exposure over ``[times[0], times[-1]]``."""
    grid = _check_grid(times, from_zero=False)
    ee = _check_exposure(expected_exposure, "expected_exposure", grid)
    area = math.fsum(
        0.5 * (ee[i - 1] + ee[i]) * (grid[i] - grid[i - 1]) for i in range(1, len(grid))
    )
    return area / (grid[-1] - grid[0])


def effective_expected_exposure(expected_exposure: Sequence[float]) -> list[float]:
    """Effective EE: the running maximum of the expected exposure (it never decreases)."""
    ee = finite_series(expected_exposure, "expected_exposure")
    if min(ee) < 0.0:
        raise ValueError("expected_exposure must be non-negative")
    out: list[float] = []
    peak = 0.0
    for e in ee:
        peak = max(peak, e)
        out.append(peak)
    return out


def effective_epe(
    times: Sequence[float], expected_exposure: Sequence[float], *, horizon: float = 1.0
) -> float:
    """Basel effective EPE: time-weighted average of effective EE up to ``horizon``.

    ``sum_k EffEE(t_k) (t_k - t_(k-1)) / H`` over the grid points ``0 < t_k <= H`` with
    ``H = min(horizon, times[-1])``.  Basel Framework CRE53.13: effective EPE is the average
    effective EE during the first year, or until all contracts in the netting set mature if
    that is sooner, with weights ``t_k - t_(k-1)``.  If ``H`` falls inside a grid step the
    expected exposure there is interpolated linearly.  ``times`` must start at 0.
    """
    grid = _check_grid(times, from_zero=True)
    ee = _check_exposure(expected_exposure, "expected_exposure", grid)
    _check_finite(horizon=horizon)
    if horizon <= 0.0:
        raise ValueError("horizon must be positive")
    end = min(horizon, grid[-1])
    peak = ee[0]
    terms: list[float] = []
    for i in range(1, len(grid)):
        if grid[i] <= end:
            t, e = grid[i], ee[i]
        else:
            weight = (end - grid[i - 1]) / (grid[i] - grid[i - 1])
            t, e = end, ee[i - 1] + weight * (ee[i] - ee[i - 1])
        peak = max(peak, e)
        terms.append(peak * (t - grid[i - 1]))
        if t >= end:
            break
    return math.fsum(terms) / end


def normal_expected_exposure(mean: float, std: float) -> float:
    """``E[max(X, 0)]`` for ``X ~ N(mean, std^2)``: ``mean N(mean/std) + std n(mean/std)``.

    Returns ``max(mean, 0)`` when ``std == 0``.  The result is clamped at 0.0: far out of the
    money the two terms cancel and rounding could otherwise leave a tiny negative number.
    """
    _check_finite(mean=mean, std=std)
    if std < 0.0:
        raise ValueError("std must be non-negative")
    if std == 0.0:
        return max(mean, 0.0)
    d = mean / std
    return max(0.0, mean * normal_cdf(d) + std * normal_pdf(d))


def forward_exposure_profile(
    times: Sequence[float],
    volatility: float,
    *,
    drift: float = 0.0,
    initial_value: float = 0.0,
    notional: float = 1.0,
) -> ExposureProfile:
    """Exposure of a forward whose value is ``notional (initial_value + drift t + vol W_t)``.

    The value at ``t`` is normal with mean ``initial_value + drift t`` and standard deviation
    ``volatility sqrt(t)`` per unit notional, so with zero mean
    ``EE(t) = notional volatility sqrt(t / (2 pi))``.  The exposure grows like ``sqrt(t)``.
    """
    grid = _check_grid(times, from_zero=False, minimum=1)
    _check_finite(
        volatility=volatility, drift=drift, initial_value=initial_value, notional=notional
    )
    if volatility < 0.0:
        raise ValueError("volatility must be non-negative")
    if notional < 0.0:
        raise ValueError("notional must be non-negative")
    ee: list[float] = []
    ene: list[float] = []
    for t in grid:
        mean = initial_value + drift * t
        std = volatility * math.sqrt(t)
        ee.append(notional * normal_expected_exposure(mean, std))
        ene.append(notional * normal_expected_exposure(-mean, std))
    return ExposureProfile(tuple(grid), tuple(ee), tuple(ene))


def swap_exposure_profile(
    times: Sequence[float],
    maturity: float,
    rate_vol: float,
    *,
    moneyness: float = 0.0,
    notional: float = 1.0,
) -> ExposureProfile:
    """Exposure of a swap-like position: remaining life times a normal rate move.

    The value at ``t`` is ``notional (maturity - t) (moneyness + rate_vol W_t)``: the par
    rate minus the fixed rate starts at ``moneyness`` and moves as a driftless normal process,
    and the remaining annuity is approximated by the undiscounted remaining life.  For
    ``moneyness = 0``:

        EE(t) = notional (maturity - t) rate_vol sqrt(t / (2 pi)),

    which peaks at ``t = maturity / 3`` and is zero at ``maturity``.  Every time must be at
    most ``maturity``.
    """
    grid = _check_grid(times, from_zero=False, minimum=1)
    _check_finite(maturity=maturity, rate_vol=rate_vol, moneyness=moneyness, notional=notional)
    if maturity <= 0.0:
        raise ValueError("maturity must be positive")
    if rate_vol < 0.0:
        raise ValueError("rate_vol must be non-negative")
    if notional < 0.0:
        raise ValueError("notional must be non-negative")
    if grid[-1] > maturity:
        raise ValueError("times must not exceed maturity")
    ee: list[float] = []
    ene: list[float] = []
    for t in grid:
        scale = notional * (maturity - t)
        std = rate_vol * math.sqrt(t)
        ee.append(scale * normal_expected_exposure(moneyness, std))
        ene.append(scale * normal_expected_exposure(-moneyness, std))
    return ExposureProfile(tuple(grid), tuple(ee), tuple(ene))


def option_cva(
    option_value: float, maturity: float, curve: HazardCurve, *, recovery: float = 0.4
) -> float:
    """CVA of a bought European option whose premium was paid upfront.

    The exposure is the option value, which is never negative, and the discounted option
    value is a martingale under the pricing measure, so ``D(t) EE(t) = option_value`` for all
    ``t`` up to expiry.  The CVA integral collapses to

        CVA = (1 - recovery) * option_value * (1 - S(maturity)),

    whatever the discount curve and the option model.  ``option_value`` is today's
    default-free value of the position.
    """
    _check_finite(option_value=option_value, maturity=maturity)
    if option_value < 0.0:
        raise ValueError("option_value must be non-negative")
    if maturity <= 0.0:
        raise ValueError("maturity must be positive")
    if not isinstance(curve, HazardCurve):
        raise ValueError("curve must be a HazardCurve")
    _check_recovery(recovery)
    return (1.0 - recovery) * option_value * curve.default_probability(maturity)
