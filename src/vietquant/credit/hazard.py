"""Reduced-form credit: piecewise-constant hazard curve, CDS legs, bootstrap, risky bonds.

Model: default arrives at the first jump of a Poisson process with deterministic hazard rate
``h(t)``, independent of interest rates.  The survival probability is
``S(t) = exp(-integral_0^t h(u) du)`` and the default density is ``h(t) S(t)``.  For a
credit default swap (CDS) on unit notional with payment times ``t_1 < ... < t_n = T``,
accrual fractions ``a_i = t_i - t_(i-1)``, discount factors ``D(t)`` and recovery ``R``:

    risky annuity   A = sum_i a_i D(t_i) S(t_i)
                        + sum_i integral_(t_(i-1))^(t_i) (t - t_(i-1)) D(t) h(t) S(t) dt
    premium leg     = spread * A
    protection leg  = (1 - R) integral_0^T D(t) h(t) S(t) dt
    par spread      = protection leg / A
    upfront         = protection leg - coupon * A

The second term of ``A`` is the premium accrued up to the default time.  The integrals are
exact whenever the hazard rate and the instantaneous forward rate are constant between two
grid points (``h / (h + f) * (D S at the start - D S at the end)``): this is always the case
for a flat ``discount`` rate.  For a callable ``discount`` the grid is refined to
``steps_per_year`` points per year and the discount factor is interpolated log-linearly
inside each step.

* :class:`HazardCurve` -- immutable piecewise-constant hazard curve with survival
  probability, default probability, default density and conditional default probability.
* :func:`cds_risky_annuity` -- ``A`` (the RPV01 per unit of spread and notional).
* :func:`cds_premium_leg` -- ``spread * A``.
* :func:`cds_protection_leg` -- present value of the default payment.
* :func:`cds_par_spread` -- the spread that makes the two legs equal.
* :func:`cds_upfront` -- upfront paid by the protection buyer for a given running coupon.
* :func:`cds_mtm` -- mark-to-market of an existing contract for the buyer or the seller.
* :func:`bootstrap_hazard_curve` -- hazard curve that reprices par CDS spreads, built in
  maturity order.
* :func:`credit_triangle_spread`, :func:`credit_triangle_hazard` -- the approximation
  ``spread = hazard * (1 - recovery)`` and its inverse.
* :func:`risky_zero_price`, :func:`risky_bond_price` -- zero-coupon and fixed-coupon bond
  price with recovery of face value paid at default.
* :func:`bond_implied_hazard` -- flat hazard rate that reproduces a bond price.
* :func:`bond_z_spread` -- constant spread over the discount curve that reproduces a bond
  price.

Units and conventions: times are year fractions from today (no calendar, no day count);
spreads, coupons and hazard rates are annual decimals (``0.01`` is 100 basis points);
``discount`` is either a flat continuously compounded rate or a callable returning the
discount factor for a time in years; ``frequency`` is the number of premium or coupon payments
per year, counted back from maturity, and ``frequency=None`` means a continuously paid
premium.  A CDS premium accrues over a short first period; a bond pays its full coupon
``coupon / frequency`` on every payment date, so bond prices are dirty prices (clean = dirty -
accrued interest).  All values are per unit notional or per ``face`` and are seen
from the protection buyer unless stated.  Beyond its last node a :class:`HazardCurve` keeps
its last hazard rate (documented flat extrapolation).

References:
    O'Kane, D. and Turnbull, S. (2003), "Valuation of credit default swaps", Lehman Brothers
    Fixed Income Quantitative Credit Research.
    O'Kane, D. (2008), Modelling Single-name and Multi-name Credit Derivatives, Wiley.
    Jarrow, R. A. and Turnbull, S. M. (1995), "Pricing derivatives on financial securities
    subject to credit risk", Journal of Finance 50(1), 53-85,
    doi:10.1111/j.1540-6261.1995.tb05167.x.
    Duffie, D. and Singleton, K. J. (1999), "Modeling term structures of defaultable bonds",
    Review of Financial Studies 12(4), 687-720, doi:10.1093/rfs/12.4.687.
    Hull, J. C., Options, Futures, and Other Derivatives, Pearson (the CDS valuation example
    with a 2% hazard rate used in the tests; edition and section not checked against the
    text).

Not covered: the ISDA standard model date logic (IMM dates, Actual/360 accruals, the extra
accrual day, business-day adjustment, cash settlement lag), accrued premium at the trade date,
stochastic hazard rates, correlation between default and interest rates, recovery of market
value or of Treasury, and accrued coupon claims on bonds.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from vietquant.numerics import RootError, bracket_root, brentq
from vietquant.stats._validate import finite_series, int_at_least, same_length

__all__ = [
    "HazardCurve",
    "bond_implied_hazard",
    "bond_z_spread",
    "bootstrap_hazard_curve",
    "cds_mtm",
    "cds_par_spread",
    "cds_premium_leg",
    "cds_protection_leg",
    "cds_risky_annuity",
    "cds_upfront",
    "credit_triangle_hazard",
    "credit_triangle_spread",
    "risky_bond_price",
    "risky_zero_price",
]

Discount = float | Callable[[float], float]

_MAX_HAZARD = 1.0e4
_INV_PHI = 0.5 * (math.sqrt(5.0) - 1.0)  # golden-section ratio


def _check_finite(**values: float) -> None:
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")


def _check_positive(**values: float) -> None:
    for name, value in values.items():
        if value <= 0.0:
            raise ValueError(f"{name} must be positive")


def _check_recovery(recovery: float) -> None:
    _check_finite(recovery=recovery)
    if not 0.0 <= recovery < 1.0:
        raise ValueError("recovery must lie in [0, 1)")


def _check_frequency(frequency: int | None) -> None:
    if frequency is not None:
        int_at_least(frequency, "frequency")


@dataclass(frozen=True, slots=True)
class HazardCurve:
    """Piecewise-constant hazard rate curve.

    ``hazards[i]`` applies on ``(times[i-1], times[i]]`` with ``times[-1] = 0`` for the first
    interval; the last hazard rate also applies after ``times[-1]``.

    Attributes:
        times: Strictly increasing positive node times in years.
        hazards: Non-negative hazard rate for the interval ending at each node.
    """

    times: tuple[float, ...]
    hazards: tuple[float, ...]
    _cumulative: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        times = tuple(finite_series(self.times, "times"))
        hazards = tuple(finite_series(self.hazards, "hazards"))
        same_length(times=times, hazards=hazards)
        if times[0] <= 0.0 or any(b <= a for a, b in zip(times[:-1], times[1:], strict=True)):
            raise ValueError("times must be positive and strictly increasing")
        if min(hazards) < 0.0:
            raise ValueError("hazards must be non-negative")
        cumulative: list[float] = []
        total, prev = 0.0, 0.0
        for t, h in zip(times, hazards, strict=True):
            total += h * (t - prev)
            cumulative.append(total)
            prev = t
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "hazards", hazards)
        object.__setattr__(self, "_cumulative", tuple(cumulative))

    @classmethod
    def flat(cls, hazard: float) -> HazardCurve:
        """Curve with one hazard rate for all times."""
        return cls((1.0,), (hazard,))

    def _check_time(self, t: float, name: str = "t") -> None:
        _check_finite(**{name: t})
        if t < 0.0:
            raise ValueError(f"{name} must be non-negative")

    def hazard(self, t: float) -> float:
        """Hazard rate of the interval ``(times[i-1], times[i]]`` that contains ``t``."""
        self._check_time(t)
        return self.hazards[min(bisect_left(self.times, t), len(self.times) - 1)]

    def cumulative_hazard(self, t: float) -> float:
        """``integral_0^t h(u) du``."""
        self._check_time(t)
        i = min(bisect_left(self.times, t), len(self.times) - 1)
        if i == 0:
            return self.hazards[0] * t
        return self._cumulative[i - 1] + self.hazards[i] * (t - self.times[i - 1])

    def survival(self, t: float) -> float:
        """Survival probability ``S(t) = exp(-cumulative_hazard(t))``; ``S(0) = 1``."""
        return math.exp(-self.cumulative_hazard(t))

    def default_probability(self, t: float) -> float:
        """Probability of default by ``t``: ``1 - S(t)``."""
        return -math.expm1(-self.cumulative_hazard(t))

    def default_density(self, t: float) -> float:
        """Density of the default time, ``h(t) S(t)`` (left-continuous at the nodes)."""
        return self.hazard(t) * self.survival(t)

    def conditional_default_probability(self, t1: float, t2: float) -> float:
        """Probability of default in ``(t1, t2]`` given survival to ``t1``: ``1 - S(t2)/S(t1)``."""
        self._check_time(t1, "t1")
        self._check_time(t2, "t2")
        if t2 < t1:
            raise ValueError("t2 must not be earlier than t1")
        return -math.expm1(self.cumulative_hazard(t1) - self.cumulative_hazard(t2))


# ----------------------------------------------------------------------------- integration
def _discount_fn(discount: Discount) -> Callable[[float], float]:
    if callable(discount):

        def checked(t: float) -> float:
            value = discount(t)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError("discount(t) must return a number")
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError("discount(t) must return a positive finite number")
            return float(value)

        return checked
    _check_finite(discount=discount)
    rate = float(discount)
    return lambda t: math.exp(-rate * t)


def _schedule(maturity: float, frequency: int) -> list[float]:
    """Payment times counted back from ``maturity``; the first period may be short."""
    n = max(1, math.ceil(maturity * frequency - 1e-9))
    return [maturity - (n - i) / frequency for i in range(1, n)] + [maturity]


def _phi0(x: float) -> float:
    """``(1 - exp(-x)) / x``."""
    return 1.0 - 0.5 * x if abs(x) < 1e-9 else -math.expm1(-x) / x


def _phi1(x: float) -> float:
    """``(1 - exp(-x) (1 + x)) / x^2``."""
    if abs(x) < 1e-2:
        return 0.5 - x / 3.0 + x * x / 8.0 - x**3 / 30.0 + x**4 / 144.0 - x**5 / 840.0
    return (-math.expm1(-x) - x * math.exp(-x)) / (x * x)


def _refine(nodes: list[float], steps_per_year: int | None) -> list[float]:
    """Sorted unique nodes, each gap split so that no step exceeds ``1 / steps_per_year``."""
    nodes = sorted(set(nodes))
    if steps_per_year is None:
        return nodes
    out = [nodes[0]]
    for a, b in zip(nodes[:-1], nodes[1:], strict=True):
        pieces = max(1, math.ceil((b - a) * steps_per_year - 1e-9))
        out.extend(a + (b - a) * j / pieces for j in range(1, pieces))
        out.append(b)
    return out


def _legs(
    curve: HazardCurve,
    maturity: float,
    discount: Discount,
    frequency: int | None,
    steps_per_year: int,
) -> tuple[float, float, float, float]:
    """``(coupon annuity, accrued-on-default annuity, default PV, D(T) S(T))`` per unit notional.

    The coupon annuity is ``sum a_i D(t_i) S(t_i)`` (or ``integral D S dt`` for a continuous
    premium, in which case the accrued term is zero); the default PV is
    ``integral_0^T D(t) h(t) S(t) dt``.
    """
    df = _discount_fn(discount)
    refine = steps_per_year if callable(discount) else None
    periods = [maturity] if frequency is None else _schedule(maturity, frequency)
    coupons: list[float] = []
    accrued: list[float] = []
    defaults: list[float] = []
    start = 0.0
    d_a = df(0.0)
    g_a = d_a  # D(t) S(t) at the start of the step; S(0) = 1
    for end in periods:
        inner = [t for t in curve.times if start < t < end]
        grid = _refine([start, *inner, end], refine)
        for a, b in zip(grid[:-1], grid[1:], strict=True):
            d_b = df(b)
            h = curve.hazard(b)
            dt = b - a
            x = h * dt + math.log(d_a / d_b)  # (hazard + forward rate) * dt
            integral = g_a * dt * _phi0(x)  # integral of D S over the step
            defaults.append(h * integral)
            if frequency is None:
                coupons.append(integral)
            else:
                accrued.append(h * ((a - start) * integral + g_a * dt * dt * _phi1(x)))
            d_a, g_a = d_b, g_a * math.exp(-x)
        if frequency is not None:
            coupons.append((end - start) * g_a)
        start = end
    return math.fsum(coupons), math.fsum(accrued), math.fsum(defaults), g_a


def _check_cds(
    curve: HazardCurve, maturity: float, frequency: int | None, steps_per_year: int
) -> None:
    if not isinstance(curve, HazardCurve):
        raise ValueError("curve must be a HazardCurve")
    _check_finite(maturity=maturity)
    _check_positive(maturity=maturity)
    _check_frequency(frequency)
    int_at_least(steps_per_year, "steps_per_year")


def _annuity(
    curve: HazardCurve,
    maturity: float,
    discount: Discount,
    frequency: int | None,
    accrual_on_default: bool,
    steps_per_year: int,
) -> tuple[float, float]:
    coupons, accrued, defaults, _ = _legs(curve, maturity, discount, frequency, steps_per_year)
    return (coupons + accrued if accrual_on_default else coupons), defaults


# ------------------------------------------------------------------------------------- CDS
def cds_risky_annuity(
    curve: HazardCurve,
    maturity: float,
    discount: Discount,
    *,
    frequency: int | None = 4,
    accrual_on_default: bool = True,
    steps_per_year: int = 24,
) -> float:
    """Risky annuity (RPV01): present value of a premium of 1 per year paid until default.

    Includes the premium accrued up to the default time when ``accrual_on_default`` is true.
    ``frequency=None`` gives the continuous-premium annuity ``integral_0^T D(t) S(t) dt``.
    """
    _check_cds(curve, maturity, frequency, steps_per_year)
    return _annuity(curve, maturity, discount, frequency, accrual_on_default, steps_per_year)[0]


def cds_premium_leg(
    curve: HazardCurve,
    maturity: float,
    spread: float,
    discount: Discount,
    *,
    frequency: int | None = 4,
    accrual_on_default: bool = True,
    steps_per_year: int = 24,
) -> float:
    """Present value of the premium payments: ``spread`` times the risky annuity."""
    _check_finite(spread=spread)
    return spread * cds_risky_annuity(
        curve,
        maturity,
        discount,
        frequency=frequency,
        accrual_on_default=accrual_on_default,
        steps_per_year=steps_per_year,
    )


def cds_protection_leg(
    curve: HazardCurve,
    maturity: float,
    discount: Discount,
    *,
    recovery: float = 0.4,
    steps_per_year: int = 24,
) -> float:
    """Present value of ``1 - recovery`` paid at the default time if it is before ``maturity``."""
    _check_cds(curve, maturity, None, steps_per_year)
    _check_recovery(recovery)
    return (1.0 - recovery) * _legs(curve, maturity, discount, None, steps_per_year)[2]


def cds_par_spread(
    curve: HazardCurve,
    maturity: float,
    discount: Discount,
    *,
    recovery: float = 0.4,
    frequency: int | None = 4,
    accrual_on_default: bool = True,
    steps_per_year: int = 24,
) -> float:
    """Spread at which the premium leg equals the protection leg."""
    _check_cds(curve, maturity, frequency, steps_per_year)
    _check_recovery(recovery)
    annuity, defaults = _annuity(
        curve, maturity, discount, frequency, accrual_on_default, steps_per_year
    )
    return (1.0 - recovery) * defaults / annuity


def cds_upfront(
    curve: HazardCurve,
    maturity: float,
    coupon: float,
    discount: Discount,
    *,
    recovery: float = 0.4,
    frequency: int | None = 4,
    accrual_on_default: bool = True,
    steps_per_year: int = 24,
) -> float:
    """Upfront payment, as a fraction of notional, for a CDS with running ``coupon``.

    ``protection leg - coupon * risky annuity``: positive means the protection buyer pays.
    Equal to ``(par spread - coupon) * risky annuity`` and zero when ``coupon`` is the par
    spread.  Premium accrued before the trade date is not included (clean upfront).
    """
    _check_cds(curve, maturity, frequency, steps_per_year)
    _check_recovery(recovery)
    _check_finite(coupon=coupon)
    annuity, defaults = _annuity(
        curve, maturity, discount, frequency, accrual_on_default, steps_per_year
    )
    return (1.0 - recovery) * defaults - coupon * annuity


def cds_mtm(
    curve: HazardCurve,
    maturity: float,
    contract_spread: float,
    discount: Discount,
    *,
    recovery: float = 0.4,
    notional: float = 1.0,
    side: Literal["buyer", "seller"] = "buyer",
    frequency: int | None = 4,
    accrual_on_default: bool = True,
    steps_per_year: int = 24,
) -> float:
    """Mark-to-market of an existing CDS with remaining ``maturity`` and ``contract_spread``.

    For the protection buyer: ``notional * (par spread - contract_spread) * risky annuity``.
    The seller's value is the negative.  ``curve`` is today's hazard curve.
    """
    _check_finite(notional=notional)
    if side not in ("buyer", "seller"):
        raise ValueError("side must be 'buyer' or 'seller'")
    value = notional * cds_upfront(
        curve,
        maturity,
        contract_spread,
        discount,
        recovery=recovery,
        frequency=frequency,
        accrual_on_default=accrual_on_default,
        steps_per_year=steps_per_year,
    )
    return value if side == "buyer" else -value


def bootstrap_hazard_curve(
    maturities: Sequence[float],
    spreads: Sequence[float],
    discount: Discount,
    *,
    recovery: float = 0.4,
    frequency: int | None = 4,
    accrual_on_default: bool = True,
    steps_per_year: int = 24,
) -> HazardCurve:
    """Piecewise-constant hazard curve that reprices par CDS spreads.

    The maturities are processed in increasing order.  For each one the hazard rate of the
    interval since the previous maturity is the root of
    ``protection leg - spread * risky annuity = 0`` with the earlier hazard rates kept fixed.
    The pricing options must match those used later to reprice.

    Raises:
        ValueError: if the inputs are invalid, or if a spread cannot be matched by a
            non-negative hazard rate (the quotes imply a negative forward default
            probability) or needs a hazard rate above 10000.
    """
    times = finite_series(maturities, "maturities")
    quotes = finite_series(spreads, "spreads")
    same_length(maturities=times, spreads=quotes)
    if times[0] <= 0.0 or any(b <= a for a, b in zip(times[:-1], times[1:], strict=True)):
        raise ValueError("maturities must be positive and strictly increasing")
    if min(quotes) < 0.0:
        raise ValueError("spreads must be non-negative")
    _check_recovery(recovery)
    _check_frequency(frequency)
    int_at_least(steps_per_year, "steps_per_year")
    lgd = 1.0 - recovery
    hazards: list[float] = []
    for k, (maturity, spread) in enumerate(zip(times, quotes, strict=True)):
        nodes = tuple(times[: k + 1])

        def gap(
            h: float,
            nodes: tuple[float, ...] = nodes,
            maturity: float = maturity,
            spread: float = spread,
        ) -> float:
            trial = HazardCurve(nodes, (*hazards, h))
            annuity, defaults = _annuity(
                trial, maturity, discount, frequency, accrual_on_default, steps_per_year
            )
            return lgd * defaults - spread * annuity

        if gap(0.0) > 0.0:
            raise ValueError(
                f"spreads[{k}] at maturity {maturity!r} needs a negative hazard rate: "
                "the quotes are not consistent with a non-negative default density"
            )
        hi = max(2.0 * spread / lgd, 1e-4)
        while gap(hi) < 0.0:
            hi *= 2.0
            if hi > _MAX_HAZARD:
                raise ValueError(
                    f"spreads[{k}] at maturity {maturity!r} cannot be matched by a hazard rate "
                    f"below {_MAX_HAZARD:g}"
                )
        hazards.append(brentq(gap, 0.0, hi, xtol=1e-16))
    return HazardCurve(tuple(times), tuple(hazards))


def credit_triangle_spread(hazard: float, recovery: float = 0.4) -> float:
    """Credit triangle: ``spread = hazard * (1 - recovery)``.

    Exact for a flat hazard rate and a continuously paid premium; an approximation otherwise.
    """
    _check_finite(hazard=hazard)
    if hazard < 0.0:
        raise ValueError("hazard must be non-negative")
    _check_recovery(recovery)
    return hazard * (1.0 - recovery)


def credit_triangle_hazard(spread: float, recovery: float = 0.4) -> float:
    """Credit triangle solved for the hazard rate: ``hazard = spread / (1 - recovery)``."""
    _check_finite(spread=spread)
    if spread < 0.0:
        raise ValueError("spread must be non-negative")
    _check_recovery(recovery)
    return spread / (1.0 - recovery)


# ----------------------------------------------------------------------------------- bonds
def _check_bond(
    maturity: float, coupon: float, recovery: float, frequency: int, face: float
) -> None:
    _check_finite(maturity=maturity, coupon=coupon, face=face)
    _check_positive(maturity=maturity, face=face)
    if coupon < 0.0:
        raise ValueError("coupon must be non-negative")
    _check_recovery(recovery)
    int_at_least(frequency, "frequency")


def risky_bond_price(
    curve: HazardCurve,
    maturity: float,
    coupon: float,
    discount: Discount,
    *,
    recovery: float = 0.4,
    frequency: int = 2,
    face: float = 1.0,
    steps_per_year: int = 24,
) -> float:
    """Dirty price of a fixed-coupon bond with recovery of face value paid at default.

        price = face * (coupon / frequency * sum_i D(t_i) S(t_i) + D(T) S(T)
                        + recovery * integral_0^T D(t) h(t) S(t) dt)

    ``coupon`` is the annual rate.  Every payment date ``t_i``, counted back from maturity,
    pays the full coupon ``coupon * face / frequency`` if the issuer has survived to it, as
    :class:`vietquant.rates.bonds.FixedCouponBond` does.  Between coupon dates the price is
    therefore the dirty (full) price; the clean price is this minus the accrued interest
    ``coupon * face * (1 / frequency - t_1)``.  A coupon accrued at the default time is lost.
    """
    _check_cds(curve, maturity, frequency, steps_per_year)
    _check_bond(maturity, coupon, recovery, frequency, face)
    df = _discount_fn(discount)
    paid = math.fsum(df(t) * curve.survival(t) for t in _schedule(maturity, frequency))
    _, _, defaults, principal = _legs(curve, maturity, discount, frequency, steps_per_year)
    return face * (coupon / frequency * paid + principal + recovery * defaults)


def risky_zero_price(
    curve: HazardCurve,
    maturity: float,
    discount: Discount,
    *,
    recovery: float = 0.0,
    face: float = 1.0,
    steps_per_year: int = 24,
) -> float:
    """Price of a zero-coupon bond: ``face * (D(T) S(T) + recovery * integral D h S dt)``.

    With ``recovery = 0`` this is ``face * D(T) * S(T)``.
    """
    return risky_bond_price(
        curve,
        maturity,
        0.0,
        discount,
        recovery=recovery,
        frequency=1,
        face=face,
        steps_per_year=steps_per_year,
    )


def bond_implied_hazard(
    price: float,
    maturity: float,
    coupon: float,
    discount: Discount,
    *,
    recovery: float = 0.4,
    frequency: int = 2,
    face: float = 1.0,
    steps_per_year: int = 24,
) -> float:
    """Flat hazard rate at which :func:`risky_bond_price` equals the dirty ``price``.

    The model price is not monotone in the hazard rate.  It starts at the default-free value,
    falls to a minimum, and then rises back towards ``recovery * face`` (with a very high
    hazard rate the bond defaults at once and pays the recovery).  The minimum is just below
    ``recovery * face`` for an ordinary bond, and well below it when the coupon is small
    compared with ``recovery`` times the interest rate.  A price between the minimum and
    ``recovery * face`` therefore has two solutions.  This function searches only the falling
    branch that starts at a hazard rate of zero and returns the root on it, which is the
    smallest solution.

    Raises:
        ValueError: if ``price`` is above the default-free value of the bond (no solution on
            the falling branch; the message says so when the price could only be matched on
            the rising branch), or below the lowest price the model reaches for this recovery.
    """
    _check_finite(price=price)
    _check_positive(price=price)
    _check_bond(maturity, coupon, recovery, frequency, face)
    int_at_least(steps_per_year, "steps_per_year")

    def gap(h: float) -> float:
        return (
            risky_bond_price(
                HazardCurve.flat(h),
                maturity,
                coupon,
                discount,
                recovery=recovery,
                frequency=frequency,
                face=face,
                steps_per_year=steps_per_year,
            )
            - price
        )

    start = gap(0.0)
    if start < 0.0:
        if price < recovery * face:
            raise ValueError(
                "price is above the default-free value of the bond; it could only be matched "
                "on the branch where the price rises with the hazard rate towards "
                "recovery * face, which is not searched"
            )
        raise ValueError("price is above the default-free value of the bond")
    if start == 0.0:
        return 0.0
    # walk up the falling branch until the price is crossed or starts to rise again
    left, mid, f_mid = 0.0, 0.0, start
    right = 0.05
    f_right = gap(right)
    while 0.0 < f_right < f_mid and right < _MAX_HAZARD:
        left, mid, f_mid = mid, right, f_right
        right *= 2.0
        f_right = gap(right)
    if f_right <= 0.0:
        return brentq(gap, mid, right, xtol=1e-16)
    # the minimum lies in [left, right]: golden-section search, then test its sign
    a, b = left, right
    c, d = b - _INV_PHI * (b - a), a + _INV_PHI * (b - a)
    f_c, f_d = gap(c), gap(d)
    for _ in range(200):
        if b - a <= 1e-12 * max(1.0, b):
            break
        if f_c < f_d:
            b, d, f_d = d, c, f_c
            c = b - _INV_PHI * (b - a)
            f_c = gap(c)
        else:
            a, c, f_c = c, d, f_d
            d = a + _INV_PHI * (b - a)
            f_d = gap(d)
    lowest, f_lowest = (c, f_c) if f_c < f_d else (d, f_d)
    if f_lowest > 0.0:
        raise ValueError(
            f"price is below the lowest model price {price + f_lowest!r}, reached at a hazard "
            f"rate of about {lowest:.6g}: no hazard rate reproduces it for this recovery"
        )
    return brentq(gap, left, lowest, xtol=1e-16)


def bond_z_spread(
    price: float,
    maturity: float,
    coupon: float,
    discount: Discount,
    *,
    frequency: int = 2,
    face: float = 1.0,
) -> float:
    """Z-spread: the constant ``z`` with ``price = sum_i cashflow_i D(t_i) exp(-z t_i)``.

    ``price`` is the dirty price.  ``z`` is continuously compounded and is added to every zero
    rate of the discount curve.  The cash flows are the promised ones (no default, no
    recovery): the full coupon ``face * coupon / frequency`` on every payment date and ``face``
    at maturity, so with ``recovery = 0`` the Z-spread equals :func:`bond_implied_hazard`.  The
    search covers ``-1 < z < 100``.
    """
    _check_finite(price=price)
    _check_positive(price=price)
    _check_bond(maturity, coupon, 0.0, frequency, face)
    df = _discount_fn(discount)
    flows = [(t, face * coupon / frequency * df(t)) for t in _schedule(maturity, frequency)]
    flows.append((maturity, face * df(maturity)))

    def gap(z: float) -> float:
        return math.fsum(pv * math.exp(-z * t) for t, pv in flows) - price

    try:
        lo, hi = bracket_root(gap, -0.01, 0.05, lower=-1.0, upper=100.0)
        return brentq(gap, lo, hi, xtol=1e-16)
    except RootError as exc:
        raise ValueError(f"no z-spread between -1 and 100 reproduces price={price!r}") from exc
