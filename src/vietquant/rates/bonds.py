"""Fixed-coupon bond arithmetic: day counts, price, yield, duration, convexity, bills.

A bond is a list of cash flows ``(time, amount)`` with ``time`` in years from settlement.
Its dirty price at a yield ``y`` is ``P = sum_i c_i * D(y, t_i)`` with the discount factor

    continuous        D = exp(-y t)
    m times a year    D = (1 + y / m) ** (-m t)
    simple            D = 1 / (1 + y t)

Sensitivities are derivatives with respect to ``y`` in the stated compounding:

    Macaulay duration   sum_i t_i c_i D_i / P
    modified duration   -(dP/dy) / P       (= Macaulay / (1 + y / m); = Macaulay if continuous)
    convexity           (d2P/dy2) / P      (= sum_i t_i (t_i + 1/m) c_i D_i / (1 + y/m)^2 / P)
    DV01                -(dP/dy) * 1e-4    (price units per basis point, positive for a bond)

* :func:`year_fraction` -- day-count fraction between two dates (ACT/365F, ACT/360, 30/360 US,
  ACT/ACT ISDA).
* :func:`discount_factor` -- discount factor of a rate with a stated compounding.
* :func:`rate_from_discount` -- the rate, in a stated compounding, of a discount factor.
* :class:`FixedCouponBond` -- coupon rate, maturity in years, frequency and face value;
  ``cash_flows()`` lists the remaining payments.
* :func:`accrued_interest` -- coupon accrued since the last coupon date of a
  :class:`FixedCouponBond` (time based).
* :func:`accrued_interest_dates` -- coupon accrued between two dates with a day count.
* :func:`dirty_price`, :func:`clean_price` -- price from a yield.
* :func:`price_from_curve` -- dirty price from a zero curve (any object with ``discount(t)``).
* :func:`yield_to_maturity` -- the yield that reproduces a price (Brent root search).
* :func:`macaulay_duration`, :func:`modified_duration`, :func:`convexity`, :func:`dv01`.
* :func:`price_change_approximation` -- second-order price change for a yield change.
* :func:`zero_coupon_price`, :func:`zero_coupon_yield` -- single cash flow.
* :func:`bill_price`, :func:`discount_yield`, :func:`money_market_yield`,
  :func:`bond_equivalent_yield` -- bill quotations.

Units and conventions: rates and yields are decimals per year (0.05 is 5%).  Times are years
from settlement.  Prices are in the units of ``face`` (default 100).  ``compounding`` is
``"continuous"``, ``"simple"``, ``"annual"``, ``"semiannual"``, ``"quarterly"``, ``"monthly"``
or an integer number of periods per year.  For a :class:`FixedCouponBond` the default
compounding is its coupon frequency (the street convention); a bare cash-flow list has no
default and ``compounding`` must be given.  Clean price is dirty price minus accrued interest.

References:
    Hull, J. C., Options, Futures, and Other Derivatives, Pearson.
    Fabozzi, F. J. and Fabozzi, F. A. (2021), Bond Markets, Analysis, and Strategies, MIT
    Press.
    ISDA, 2006 ISDA Definitions (day count fractions).
    The 30/360 and ACT/ACT rules implemented here are the ones of QuantLib 1.44
    (``Thirty360(USA)``, ``ActualActual(ISDA)``), which the tests check against.

Not covered: business-day calendars and date rolling, ex-dividend periods, ACT/ACT ICMA,
odd first or last coupons other than a short first period, callable or floating-rate bonds,
inflation-linked bonds and credit risk.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal, Protocol

from vietquant.numerics.roots import RootError, bracket_root, brentq
from vietquant.plugins import Registry

__all__ = [
    "Compounding",
    "DayCount",
    "FixedCouponBond",
    "accrued_interest",
    "accrued_interest_dates",
    "bill_price",
    "bond_equivalent_yield",
    "clean_price",
    "convexity",
    "day_counts",
    "dirty_price",
    "discount_factor",
    "discount_yield",
    "dv01",
    "macaulay_duration",
    "modified_duration",
    "money_market_yield",
    "price_change_approximation",
    "price_from_curve",
    "rate_from_discount",
    "year_fraction",
    "yield_to_maturity",
    "zero_coupon_price",
    "zero_coupon_yield",
]

Compounding = Literal["continuous", "simple", "annual", "semiannual", "quarterly", "monthly"] | int
DayCount = Literal["ACT/365F", "ACT/360", "30/360", "ACT/ACT"]
CashFlows = Sequence[tuple[float, float]]

_FREQUENCIES = {"annual": 1, "semiannual": 2, "quarterly": 4, "monthly": 12}
_TIME_EPS = 1e-12


class _Discounter(Protocol):
    def discount(self, t: float) -> float: ...


# --------------------------------------------------------------------------------- validation
def _check_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _check_positive(value: float, name: str) -> float:
    v = _check_finite(value, name)
    if v <= 0.0:
        raise ValueError(f"{name} must be positive")
    return v


def _check_frequency(value: object, name: str = "frequency") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _periods(compounding: Compounding) -> int:
    """Periods per year; 0 for continuous, -1 for simple."""
    if compounding == "continuous":
        return 0
    if compounding == "simple":
        return -1
    if isinstance(compounding, str):
        if compounding not in _FREQUENCIES:
            raise ValueError(
                "compounding must be 'continuous', 'simple', 'annual', 'semiannual', "
                "'quarterly', 'monthly' or a positive integer"
            )
        return _FREQUENCIES[compounding]
    return _check_frequency(compounding, "compounding")


def _check_cash_flows(cash_flows: CashFlows) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for item in cash_flows:
        if len(item) != 2:
            raise ValueError("cash_flows must be (time, amount) pairs")
        t = _check_finite(item[0], "cash_flows time")
        c = _check_finite(item[1], "cash_flows amount")
        if t < 0.0:
            raise ValueError("cash_flows time must be non-negative")
        out.append((t, c))
    if not out:
        raise ValueError("cash_flows must not be empty")
    return out


# --------------------------------------------------------------------------------- day counts
def _calendar_date(value: date, name: str) -> date:
    """``value`` as a plain calendar date: a ``datetime`` (or pandas ``Timestamp``) drops its time.

    Day counts count calendar days, so 18:00 on one day to 06:00 the next is one day in every
    convention.
    """
    if not isinstance(value, date):
        raise ValueError(f"{name} must be a datetime.date")
    return date(value.year, value.month, value.day)


def _is_last_of_february(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _act_365f(start: date, end: date) -> float:
    return (end - start).days / 365.0


def _act_360(start: date, end: date) -> float:
    return (end - start).days / 360.0


def _thirty_360(start: date, end: date) -> float:
    d1, d2 = start.day, end.day
    if _is_last_of_february(start):
        if _is_last_of_february(end):
            d2 = 30
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return (360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)) / 360.0


def _act_act(start: date, end: date) -> float:
    if start.year == end.year:
        return (end - start).days / (366.0 if calendar.isleap(start.year) else 365.0)
    first = (date(start.year + 1, 1, 1) - start).days / (
        366.0 if calendar.isleap(start.year) else 365.0
    )
    last = (end - date(end.year, 1, 1)).days / (366.0 if calendar.isleap(end.year) else 365.0)
    return first + (end.year - start.year - 1) + last


_BUILTIN_DAY_COUNTS: dict[str, Callable[[date, date], float]] = {
    "ACT/365F": _act_365f,
    "ACT/360": _act_360,
    "30/360": _thirty_360,
    "ACT/ACT": _act_act,
}

day_counts: Registry[Callable[[date, date], float]] = Registry(
    "day count",
    "vietquant.day_counts",
    callable,
    "a callable day_count(start, end) -> float: the fraction of a year between two "
    "datetime.date values with start <= end",
    lambda: _BUILTIN_DAY_COUNTS,
    usage="year_fraction(start, end, N); the convention argument of accrued_interest_dates "
    "and forward_rate_dates",
    name_pattern=r"[A-Za-z0-9][A-Za-z0-9_/.+-]{0,31}",
)


def year_fraction(start: date, end: date, convention: DayCount | str = "ACT/365F") -> float:
    """Day-count fraction of a year from ``start`` to ``end``.

    ``"ACT/365F"``: actual days / 365.  ``"ACT/360"``: actual days / 360.  ``"30/360"``: the US
    (NASD) rule with the end-of-February adjustments: a start date on the last day of February
    counts as day 30, and so does the end date when both are the last day of February; then
    ``d1 = 31 -> 30`` and ``d2 = 31 -> 30`` when ``d1`` is 30.  ``"ACT/ACT"``: ISDA, the days
    falling in each calendar year divided by that year's length (365 or 366).  Any other name
    of the :data:`day_counts` slot is accepted too.  The result is negative when
    ``end < start``.  A ``datetime`` (or pandas ``Timestamp``) counts as its calendar date.
    """
    start = _calendar_date(start, "start")
    end = _calendar_date(end, "end")
    day_count = day_counts.get(convention)
    if end < start:
        return -day_count(end, start)
    return day_count(start, end)


# ----------------------------------------------------------------------------- discount factors
def _df(y: float, t: float, m: int) -> float:
    if m == 0:
        return math.exp(-y * t)
    if m == -1:
        base = 1.0 + y * t
        if base <= 0.0:
            raise ValueError("rate must satisfy 1 + rate * t > 0 for simple compounding")
        return 1.0 / base
    base = 1.0 + y / m
    if base <= 0.0:
        raise ValueError("rate must be greater than -compounding frequency")
    return base ** (-m * t)


def discount_factor(rate: float, t: float, compounding: Compounding = "continuous") -> float:
    """Discount factor for time ``t >= 0`` of ``rate`` with the stated compounding."""
    y = _check_finite(rate, "rate")
    tt = _check_finite(t, "t")
    if tt < 0.0:
        raise ValueError("t must be non-negative")
    return _df(y, tt, _periods(compounding))


def rate_from_discount(discount: float, t: float, compounding: Compounding = "continuous") -> float:
    """Rate, in the stated compounding, whose discount factor for time ``t > 0`` is ``discount``."""
    d = _check_positive(discount, "discount")
    tt = _check_positive(t, "t")
    m = _periods(compounding)
    return _rate_from_log(-math.log(d), tt, m)


def _rate_from_log(rate_time: float, t: float, m: int) -> float:
    """Rate over ``t`` from ``rate_time = -ln(discount)``; ``expm1`` keeps small values exact."""
    if m == 0:
        return rate_time / t
    if m == -1:
        return math.expm1(rate_time) / t
    return m * math.expm1(rate_time / (m * t))


# ---------------------------------------------------------------------------------------- bond
@dataclass(frozen=True, slots=True)
class FixedCouponBond:
    """A bullet bond paying ``coupon_rate * face / frequency`` every ``1 / frequency`` years.

    Attributes:
        coupon_rate: annual coupon rate as a decimal of face (0 for a zero-coupon bond).
        maturity: time to maturity in years from settlement, positive.
        frequency: coupon payments per year.
        face: redemption amount paid at maturity.

    Coupon times run backwards from maturity: ``maturity, maturity - 1/frequency, ...`` while
    positive.  When ``maturity * frequency`` is not a whole number the settlement date lies
    inside a coupon period; the next coupon is still a full coupon and the elapsed part of the
    period carries accrued interest.
    """

    coupon_rate: float
    maturity: float
    frequency: int = 2
    face: float = 100.0

    def __post_init__(self) -> None:
        rate = _check_finite(self.coupon_rate, "coupon_rate")
        _check_positive(self.maturity, "maturity")
        _check_frequency(self.frequency)
        _check_positive(self.face, "face")
        if rate < 0.0:
            raise ValueError("coupon_rate must be non-negative")

    def periods(self) -> int:
        """Number of remaining coupon payments."""
        return max(1, math.ceil(self.maturity * self.frequency - _TIME_EPS))

    def cash_flows(self) -> list[tuple[float, float]]:
        """Remaining ``(time, amount)`` payments in time order; the last includes ``face``."""
        n = self.periods()
        coupon = self.coupon_rate * self.face / self.frequency
        flows = [(self.maturity - (n - 1 - i) / self.frequency, coupon) for i in range(n)]
        flows[-1] = (self.maturity, coupon + self.face)
        return flows

    def accrued_fraction(self) -> float:
        """Elapsed fraction of the current coupon period, in ``[0, 1)``."""
        frac = self.periods() - self.maturity * self.frequency
        return frac if frac > _TIME_EPS else 0.0


def _flows_and_periods(
    bond: FixedCouponBond | CashFlows, compounding: Compounding | None
) -> tuple[list[tuple[float, float]], int]:
    if isinstance(bond, FixedCouponBond):
        return bond.cash_flows(), _periods(bond.frequency if compounding is None else compounding)
    if compounding is None:
        raise ValueError("compounding must be given for a cash-flow list")
    return _check_cash_flows(bond), _periods(compounding)


def _pv(flows: Sequence[tuple[float, float]], y: float, m: int) -> float:
    return math.fsum(c * _df(y, t, m) for t, c in flows)


def _dpv(flows: Sequence[tuple[float, float]], y: float, m: int) -> float:
    """First derivative of the price with respect to the yield."""
    if m == 0:
        return -math.fsum(t * c * math.exp(-y * t) for t, c in flows)
    if m == -1:
        return -math.fsum(t * c * _df(y, t, m) ** 2 for t, c in flows)
    return -math.fsum(t * c * _df(y, t, m) for t, c in flows) / (1.0 + y / m)


def _d2pv(flows: Sequence[tuple[float, float]], y: float, m: int) -> float:
    """Second derivative of the price with respect to the yield."""
    if m == 0:
        return math.fsum(t * t * c * math.exp(-y * t) for t, c in flows)
    if m == -1:
        return math.fsum(2.0 * t * t * c * _df(y, t, m) ** 3 for t, c in flows)
    return math.fsum(t * (t + 1.0 / m) * c * _df(y, t, m) for t, c in flows) / (1.0 + y / m) ** 2


def accrued_interest(bond: FixedCouponBond) -> float:
    """Coupon accrued since the last coupon date: ``coupon * elapsed fraction of the period``.

    Zero when settlement falls on a coupon date (``maturity * frequency`` is a whole number).
    """
    if not isinstance(bond, FixedCouponBond):
        raise ValueError("bond must be a FixedCouponBond")
    return bond.coupon_rate * bond.face / bond.frequency * bond.accrued_fraction()


def accrued_interest_dates(
    coupon_rate: float,
    last_coupon: date,
    settlement: date,
    *,
    face: float = 100.0,
    convention: DayCount | str = "30/360",
) -> float:
    """Accrued interest ``face * coupon_rate * year_fraction(last_coupon, settlement)``.

    This is the simple accrual used with ACT/365F, ACT/360 and 30/360 bonds.  It is not the
    ACT/ACT ICMA rule (actual days over actual days in the coupon period).  A ``datetime``
    counts as its calendar date.
    """
    rate = _check_finite(coupon_rate, "coupon_rate")
    f = _check_positive(face, "face")
    if rate < 0.0:
        raise ValueError("coupon_rate must be non-negative")
    last_coupon = _calendar_date(last_coupon, "last_coupon")
    settlement = _calendar_date(settlement, "settlement")
    if settlement < last_coupon:
        raise ValueError("settlement must not be before last_coupon")
    return f * rate * year_fraction(last_coupon, settlement, convention)


def dirty_price(
    bond: FixedCouponBond | CashFlows,
    yield_: float,
    *,
    compounding: Compounding | None = None,
) -> float:
    """Present value of the remaining cash flows at ``yield_`` (the full or invoice price)."""
    flows, m = _flows_and_periods(bond, compounding)
    return _pv(flows, _check_finite(yield_, "yield_"), m)


def clean_price(
    bond: FixedCouponBond, yield_: float, *, compounding: Compounding | None = None
) -> float:
    """Quoted price: :func:`dirty_price` minus :func:`accrued_interest`."""
    return dirty_price(bond, yield_, compounding=compounding) - accrued_interest(bond)


def price_from_curve(bond: FixedCouponBond | CashFlows, curve: _Discounter) -> float:
    """Dirty price ``sum_i c_i * curve.discount(t_i)`` from a zero curve.

    ``curve`` is any object with a ``discount(t)`` method, for example
    :class:`vietquant.rates.curves.ZeroCurve`.  The curve's own extrapolation rule applies.
    """
    flows = bond.cash_flows() if isinstance(bond, FixedCouponBond) else _check_cash_flows(bond)
    return math.fsum(c * curve.discount(t) for t, c in flows)


def yield_to_maturity(
    bond: FixedCouponBond | CashFlows,
    price: float,
    *,
    compounding: Compounding | None = None,
    clean: bool = False,
) -> float:
    """Yield at which the bond's price equals ``price``.

    ``price`` is the dirty price unless ``clean=True`` (then accrued interest of the
    :class:`FixedCouponBond` is added first).  The root is bracketed outward from
    ``[0, 0.1]`` and refined with Brent's method to about 1e-14.  Raises ``ValueError`` when no
    yield in the admissible range reproduces the price (for example a non-positive price with
    positive cash flows).
    """
    flows, m = _flows_and_periods(bond, compounding)
    target = _check_finite(price, "price")
    if clean:
        if not isinstance(bond, FixedCouponBond):
            raise ValueError("clean=True needs a FixedCouponBond")
        target += accrued_interest(bond)
    if m == 0:
        lower = -math.inf
    elif m == -1:
        lower = -1.0 / max(t for t, _ in flows) + 1e-9 if any(t > 0.0 for t, _ in flows) else -1.0
    else:
        lower = -float(m) + 1e-9

    def f(y: float) -> float:
        try:
            return _pv(flows, y, m) - target
        except OverflowError:
            return math.inf

    try:
        a, b = bracket_root(f, max(0.0, lower), 0.1, lower=max(lower, -50.0), upper=1e4)
        return brentq(f, a, b, xtol=1e-15)
    except RootError as exc:
        raise ValueError(f"price {price!r} has no yield to maturity: {exc}") from exc


def macaulay_duration(
    bond: FixedCouponBond | CashFlows,
    yield_: float,
    *,
    compounding: Compounding | None = None,
) -> float:
    """Present-value weighted average time of the cash flows, in years."""
    flows, m = _flows_and_periods(bond, compounding)
    y = _check_finite(yield_, "yield_")
    return math.fsum(t * c * _df(y, t, m) for t, c in flows) / _pv(flows, y, m)


def modified_duration(
    bond: FixedCouponBond | CashFlows,
    yield_: float,
    *,
    compounding: Compounding | None = None,
) -> float:
    """``-(dP/dy) / P`` for the yield in the stated compounding, in years."""
    flows, m = _flows_and_periods(bond, compounding)
    y = _check_finite(yield_, "yield_")
    return -_dpv(flows, y, m) / _pv(flows, y, m)


def convexity(
    bond: FixedCouponBond | CashFlows,
    yield_: float,
    *,
    compounding: Compounding | None = None,
) -> float:
    """``(d2P/dy2) / P`` for the yield in the stated compounding, in years squared."""
    flows, m = _flows_and_periods(bond, compounding)
    y = _check_finite(yield_, "yield_")
    return _d2pv(flows, y, m) / _pv(flows, y, m)


def dv01(
    bond: FixedCouponBond | CashFlows,
    yield_: float,
    *,
    compounding: Compounding | None = None,
) -> float:
    """Price value of a basis point: ``-(dP/dy) * 1e-4`` in price units (dirty price).

    This is the analytic first-order number, positive for positive cash flows.  The exact
    price change for a one basis point move differs by the convexity term.
    """
    flows, m = _flows_and_periods(bond, compounding)
    return -_dpv(flows, _check_finite(yield_, "yield_"), m) * 1e-4


def price_change_approximation(
    price: float, modified_duration: float, convexity: float, yield_change: float
) -> float:
    """Second-order price change ``price * (-D * dy + 0.5 * C * dy**2)``.

    ``modified_duration`` and ``convexity`` must be measured in the same compounding as
    ``yield_change``.  The result is a change, not a new price.
    """
    p = _check_finite(price, "price")
    d = _check_finite(modified_duration, "modified_duration")
    c = _check_finite(convexity, "convexity")
    dy = _check_finite(yield_change, "yield_change")
    return p * (-d * dy + 0.5 * c * dy * dy)


# ------------------------------------------------------------------------------ zeros and bills
def zero_coupon_price(
    yield_: float,
    maturity: float,
    *,
    compounding: Compounding = "annual",
    face: float = 100.0,
) -> float:
    """Price ``face * D(yield_, maturity)`` of a single payment of ``face``."""
    f = _check_positive(face, "face")
    return f * discount_factor(yield_, _check_positive(maturity, "maturity"), compounding)


def zero_coupon_yield(
    price: float,
    maturity: float,
    *,
    compounding: Compounding = "annual",
    face: float = 100.0,
) -> float:
    """Yield of a zero-coupon bond priced at ``price``; inverse of :func:`zero_coupon_price`."""
    p = _check_positive(price, "price")
    f = _check_positive(face, "face")
    return rate_from_discount(p / f, _check_positive(maturity, "maturity"), compounding)


def _check_bill(price: float, days: float, face: float, basis: float) -> tuple[float, float]:
    p = _check_positive(price, "price")
    d = _check_positive(days, "days")
    f = _check_positive(face, "face")
    _check_positive(basis, "basis")
    return p / f, d


def bill_price(
    discount_yield: float, days: float, *, face: float = 100.0, basis: float = 360.0
) -> float:
    """Bill price from a bank discount yield: ``face * (1 - d * days / basis)``."""
    d = _check_finite(discount_yield, "discount_yield")
    n = _check_positive(days, "days")
    f = _check_positive(face, "face")
    b = _check_positive(basis, "basis")
    price = f * (1.0 - d * n / b)
    if price <= 0.0:
        raise ValueError("discount_yield must satisfy discount_yield * days / basis < 1")
    return price


def discount_yield(
    price: float, days: float, *, face: float = 100.0, basis: float = 360.0
) -> float:
    """Bank discount yield ``(face - price) / face * basis / days``."""
    unit, d = _check_bill(price, days, face, basis)
    return (1.0 - unit) * basis / d


def money_market_yield(
    price: float, days: float, *, face: float = 100.0, basis: float = 360.0
) -> float:
    """Money-market (CD equivalent) yield ``(face - price) / price * basis / days``."""
    unit, d = _check_bill(price, days, face, basis)
    return (1.0 / unit - 1.0) * basis / d


def bond_equivalent_yield(
    price: float, days: float, *, face: float = 100.0, basis: float = 365.0
) -> float:
    """Bond-equivalent yield of a bill.

    With ``x = days / basis``: for ``days <= basis / 2`` the simple yield
    ``(face - price) / price / x``.  For longer bills the semi-annual yield ``y`` that solves
    ``price * (1 + y / 2) * (1 + (y / 2) * (2 x - 1)) = face``, which assumes one compounding
    date half a year before maturity:

        y = (-2 x + 2 sqrt(x^2 - (2 x - 1) (1 - face / price))) / (2 x - 1)
          = 2 (face / price - 1) / (sqrt(x^2 - (2 x - 1) (1 - face / price)) + x)
    """
    unit, d = _check_bill(price, days, face, basis)
    x = d / basis
    if x <= 0.5:
        return (1.0 / unit - 1.0) / x
    disc = x * x - (2.0 * x - 1.0) * (1.0 - 1.0 / unit)
    if disc < 0.0:
        raise ValueError("price is too high for a bond-equivalent yield to exist")
    # the same root written without the 0/0 at x = 1/2
    return 2.0 * (1.0 / unit - 1.0) / (math.sqrt(disc) + x)
