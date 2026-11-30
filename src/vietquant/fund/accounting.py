"""Fund fee accounting: management fee accrual, performance fee, hurdle, high-water mark.

Everything is ``Decimal``. Nothing is rounded unless a ``places`` argument is passed (money) or
a documented share quantisation is applied (shares: 3 dp, see ``round_shares``); intermediate
arithmetic keeps the context precision (28 significant digits unless the caller widens it).

Conventions (stated once, used by every function):

* **Management fee**: ``base * rate * year_fraction``. ``base`` is GAV (before the performance
  fee accrual, the usual wording) or NAV (after it, the compounding variant) according to
  ``FeeTerms.management_base``. The management fee is deducted *before* the performance fee is
  computed: the performance fee base is the value after the management fee.
* **Day count** (``FeeTerms.day_count``): ``ACT/365`` and ``ACT/360`` use calendar days;
  ``BUS/252`` counts Monday-Friday days (minus any ``holidays``) in ``(start, end]`` over 252;
  ``monthly`` counts whole calendar-month steps (``year*12 + month`` difference) over 12 and
  accepts month-end dates only (ValueError otherwise), so Jan 31 -> Feb 28 is one month and
  the fee is ``rate / 12``.
* **Performance fee** is per unit (per share) of *gross* value after management fee. ``hwm`` is
  the high-water mark on the net-of-performance-fee basis: after a crystallisation that charged a
  fee, ``hwm = gav - fee`` (the post-fee NAV). A fee is charged only on the excess over the
  HWM (``high_water_mark=True``, which gives the loss carry-forward: a loss must be recouped
  before any fee). With ``high_water_mark=False`` the reference level resets to the post-fee
  value at every crystallisation, so losses are not carried forward.
* **Hurdle** (``hurdle_kind``) is measured from the HWM, from the date the HWM was last set
  (``FeeState.hwm_date``), at ``hurdle_rate`` per year, simple or compounded
  (``hurdle_compounding``): ``level = hwm * (1 + h * t)`` or ``hwm * (1 + h) ** t`` with ``t``
  the day-count year fraction. With gain ``x = gav - hwm`` and hurdle level ``L``:

  - ``none``: ``fee = phi * max(0, gav - hwm)``;
  - ``hard``: ``fee = phi * max(0, gav - max(L, hwm))`` (only the excess over the hurdle);
  - ``soft``: ``fee = phi * x`` if ``gav > L`` else 0 (full catch-up once cleared);
  - ``catch_up``: 0 if ``gav <= L`` else ``min(c * (gav - L), phi * x)`` with ``c`` the
    ``catch_up`` fraction (``c = 1`` is the full 100% catch-up; smaller ``c`` is partial).

  The hurdle clock is cumulative: it runs from the last date the HWM was set, so years in which
  the hurdle was missed do not reset it. This is a document-dependent choice (some funds measure
  the hurdle per period); override by passing your own ``hurdle`` level to ``performance_fee``.
* **Pooled HWM on flows** (``adjust_hwm_for_flow``): a subscription adds its amount to the pooled
  HWM capital; a redemption reduces it pro rata, so the loss still to be recouped shrinks in the
  same proportion as the capital (Trinity: "the loss the manager has to recoup is reduced pro
  rata"). A per-share HWM is invariant under redemptions by construction.

Sources (formula-level worked examples are re-derived in ``tests/test_fund_accounting.py``):
Crowe Horwath, *Equalisation Accounting* (Oct 2017); Trinity Fund Administration, *Equalisation*
v1.0; CAIA hedge-fund fee chapters for hurdle/HWM vocabulary. Rounding, day-count and base choices
are fund-document terms, not market conventions; every one is a parameter here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal

ZERO = Decimal(0)
ONE = Decimal(1)

DAY_COUNTS = ("ACT/365", "ACT/360", "BUS/252", "monthly")
MANAGEMENT_BASES = ("GAV", "NAV")
ACCRUAL_FREQUENCIES = ("daily", "monthly")
HURDLE_KINDS = ("none", "hard", "soft", "catch_up")
HURDLE_COMPOUNDING = ("simple", "compound")
CRYSTALLISATIONS = ("monthly", "quarterly", "annual")

__all__ = [
    "DAY_COUNTS",
    "CrystallisationResult",
    "FeeState",
    "FeeTerms",
    "InvestorFeeAccount",
    "accrual_due",
    "adjust_hwm_for_flow",
    "as_decimal",
    "crystallise",
    "crystallise_investors",
    "crystallisation_due",
    "hurdle_level",
    "investor_performance_fees",
    "loss_carryforward",
    "management_fee",
    "performance_fee",
    "round_money",
    "round_shares",
    "year_fraction",
]


def as_decimal(name: str, value: object) -> Decimal:
    """Convert int/float/str/Decimal to a finite ``Decimal`` (floats via ``str``)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got bool")
    if isinstance(value, Decimal):
        out = value
    elif isinstance(value, int | str):
        try:
            out = Decimal(value)
        except Exception as exc:  # decimal.InvalidOperation
            raise ValueError(f"{name} is not a number: {value!r}") from exc
    elif isinstance(value, float):
        out = Decimal(repr(value))
    else:
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    if not out.is_finite():
        raise ValueError(f"{name} must be finite, got {out}")
    return out


def round_money(x: Decimal, places: int = 2, rounding: str = ROUND_HALF_EVEN) -> Decimal:
    """Quantise money to ``places`` decimals (default cents, banker's rounding)."""
    return x.quantize(Decimal(1).scaleb(-places), rounding=rounding)


def round_shares(x: Decimal, places: int = 3, rounding: str = ROUND_DOWN) -> Decimal:
    """Quantise a share count to ``places`` decimals (default 3 dp, toward zero).

    Toward zero is the convention that reproduces the published Crowe table (18.518 from
    2,000 / 108 = 18.5185...); the Trinity series roll-up table (853.890 from 853.88994...)
    instead rounds half up, so the series ledger takes its own ``rounding`` parameter.
    """
    return x.quantize(Decimal(1).scaleb(-places), rounding=rounding)


@dataclass(frozen=True)
class FeeTerms:
    """Fee terms of a fund share class.

    Rates are annual fractions (0.02 = 2%). ``management_base`` is ``"GAV"`` or ``"NAV"``;
    ``day_count`` one of ``DAY_COUNTS``; ``accrual_frequency`` ``"daily"`` (accrue at every
    valuation date) or ``"monthly"`` (accrue only at the last valuation date of each calendar
    month and at the final date). ``hurdle_kind`` is ``none|hard|soft|catch_up`` with
    ``hurdle_rate`` per year, ``hurdle_compounding`` ``simple|compound`` and ``catch_up`` the
    catch-up fraction in (0, 1]. ``crystallisation`` is ``monthly|quarterly|annual``;
    ``crystallise_on_redemption`` charges the fee on redeemed shares at the redemption date.
    ``high_water_mark`` enables HWM / loss carry-forward.
    """

    management_rate: Decimal = ZERO
    management_base: str = "GAV"
    day_count: str = "ACT/365"
    accrual_frequency: str = "daily"
    performance_rate: Decimal = ZERO
    hurdle_kind: str = "none"
    hurdle_rate: Decimal = ZERO
    hurdle_compounding: str = "simple"
    catch_up: Decimal = ONE
    crystallisation: str = "annual"
    crystallise_on_redemption: bool = True
    high_water_mark: bool = True

    def __post_init__(self) -> None:
        for name in ("management_rate", "performance_rate", "hurdle_rate", "catch_up"):
            v = getattr(self, name)
            if not isinstance(v, Decimal) or not v.is_finite():
                raise ValueError(f"{name} must be a finite Decimal, got {v!r}")
        if not ZERO <= self.management_rate < ONE:
            raise ValueError(f"management_rate must be in [0, 1), got {self.management_rate}")
        if not ZERO <= self.performance_rate < ONE:
            raise ValueError(f"performance_rate must be in [0, 1), got {self.performance_rate}")
        if self.hurdle_rate < ZERO:
            raise ValueError(f"hurdle_rate must be >= 0, got {self.hurdle_rate}")
        if not ZERO < self.catch_up <= ONE:
            raise ValueError(f"catch_up must be in (0, 1], got {self.catch_up}")
        for name, allowed in (
            ("management_base", MANAGEMENT_BASES),
            ("day_count", DAY_COUNTS),
            ("accrual_frequency", ACCRUAL_FREQUENCIES),
            ("hurdle_kind", HURDLE_KINDS),
            ("hurdle_compounding", HURDLE_COMPOUNDING),
            ("crystallisation", CRYSTALLISATIONS),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.hurdle_kind != "none" and self.hurdle_rate == ZERO:
            raise ValueError("hurdle_rate must be > 0 when hurdle_kind is not 'none'")


# ---------------------------------------------------------------- day count and accrual


def _business_days(start: date, end: date, holidays: frozenset[date]) -> int:
    n = 0
    d = start + timedelta(days=1)
    while d <= end:
        if d.weekday() < 5 and d not in holidays:
            n += 1
        d += timedelta(days=1)
    return n


def year_fraction(
    start: date, end: date, day_count: str, holidays: frozenset[date] = frozenset()
) -> Decimal:
    """Year fraction of ``(start, end]`` under ``day_count`` (see the module docstring)."""
    if day_count not in DAY_COUNTS:
        raise ValueError(f"day_count must be one of {DAY_COUNTS}, got {day_count!r}")
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    if day_count == "ACT/365":
        return Decimal((end - start).days) / Decimal(365)
    if day_count == "ACT/360":
        return Decimal((end - start).days) / Decimal(360)
    if day_count == "BUS/252":
        return Decimal(_business_days(start, end, holidays)) / Decimal(252)
    for d in (start, end):
        if (d + timedelta(days=1)).month == d.month:
            raise ValueError(f"monthly day count needs month-end dates, got {d}")
    months = (end.year - start.year) * 12 + end.month - start.month
    return Decimal(months) / Decimal(12)


def management_fee(
    base: Decimal,
    terms: FeeTerms,
    start: date,
    end: date,
    places: int | None = None,
    holidays: frozenset[date] = frozenset(),
) -> Decimal:
    """Management fee for ``(start, end]``: ``base * management_rate * year_fraction``.

    ``base`` is the GAV or NAV (currency) the caller selected via ``terms.management_base``;
    this function does not look at the base type. Unrounded unless ``places`` is given (cents:
    ``places=2``, banker's rounding).
    """
    if base < ZERO:
        raise ValueError(f"base must be >= 0, got {base}")
    fee = base * terms.management_rate * year_fraction(start, end, terms.day_count, holidays)
    return fee if places is None else round_money(fee, places)


def accrual_due(dates: list[date], index: int, terms: FeeTerms) -> bool:
    """Whether management fee is recognised at ``dates[index]`` (see ``accrual_frequency``)."""
    if terms.accrual_frequency == "daily" or index == len(dates) - 1:
        return True
    nxt, cur = dates[index + 1], dates[index]
    return (nxt.year, nxt.month) != (cur.year, cur.month)


def crystallisation_due(
    dates: list[date], index: int, terms: FeeTerms, at_end: bool = False
) -> bool:
    """Whether ``dates[index]`` is the last valuation date of a crystallisation period.

    The period is the calendar month / quarter / year of ``terms.crystallisation``; the last
    date in the list closes a period only if its successor would have been in a new one, i.e.
    it is crystallised when ``at_end`` is true (the caller wants a final settlement).
    """
    cur = dates[index]
    if index == len(dates) - 1:
        return at_end

    def key(d: date) -> tuple[int, int]:
        if terms.crystallisation == "monthly":
            return (d.year, d.month)
        if terms.crystallisation == "quarterly":
            return (d.year, (d.month - 1) // 3)
        return (d.year, 0)

    return key(dates[index + 1]) != key(cur)


# ---------------------------------------------------------------- performance fee


def hurdle_level(
    base: Decimal,
    terms: FeeTerms,
    start: date,
    end: date,
    holidays: frozenset[date] = frozenset(),
) -> Decimal:
    """Hurdle level per unit: ``base`` grown at ``hurdle_rate`` over ``(start, end]``.

    ``base`` is the HWM (or the period-start value without HWM). Returns ``base`` when the
    terms have no hurdle.
    """
    if terms.hurdle_kind == "none":
        return base
    t = year_fraction(start, end, terms.day_count, holidays)
    if terms.hurdle_compounding == "simple":
        return base * (ONE + terms.hurdle_rate * t)
    return base * (ONE + terms.hurdle_rate) ** t


def performance_fee(
    gav: Decimal, hwm: Decimal, terms: FeeTerms, hurdle: Decimal | None = None
) -> Decimal:
    """Performance fee per unit (per share) on value ``gav`` (after management fee).

    ``hwm`` is the reference level (high-water mark, or the period-start value when
    ``terms.high_water_mark`` is false). ``hurdle`` is the hurdle level from ``hurdle_level``;
    it is required when ``terms.hurdle_kind != 'none'``. Formulas: see the module docstring.
    Unrounded; multiply by shares for money.
    """
    if gav < ZERO or hwm < ZERO:
        raise ValueError("gav and hwm must be >= 0")
    phi = terms.performance_rate
    gain = gav - hwm
    if phi == ZERO or gain <= ZERO:
        return ZERO
    kind = terms.hurdle_kind
    if kind == "none":
        return phi * gain
    if hurdle is None:
        raise ValueError("hurdle level is required when hurdle_kind is not 'none'")
    level = max(hurdle, hwm)
    if kind == "hard":
        return phi * max(ZERO, gav - level)
    if gav <= level:
        return ZERO
    if kind == "soft":
        return phi * gain
    return min(terms.catch_up * (gav - level), phi * gain)


@dataclass(frozen=True)
class FeeState:
    """High-water mark per unit and the date it was set (starts of the hurdle clock)."""

    hwm: Decimal
    hwm_date: date


@dataclass(frozen=True)
class CrystallisationResult:
    """One crystallisation per unit: ``fee``, post-fee ``nav``, hurdle used, state transition."""

    fee: Decimal
    nav: Decimal
    hurdle: Decimal
    before: FeeState
    after: FeeState


def crystallise(
    gav: Decimal,
    state: FeeState,
    terms: FeeTerms,
    on: date,
    holidays: frozenset[date] = frozenset(),
) -> CrystallisationResult:
    """Crystallise the performance fee per unit at ``on`` and roll the high-water mark.

    ``gav`` is value per unit after management fee, before performance fee. The new HWM is
    the post-fee NAV when a fee was charged (or always, without ``high_water_mark``); otherwise
    the old HWM and its date are kept (so hurdle clock and loss carry-forward continue).
    """
    level = (
        hurdle_level(state.hwm, terms, state.hwm_date, on, holidays)
        if terms.hurdle_kind != "none"
        else None
    )
    fee = performance_fee(gav, state.hwm, terms, level)
    nav = gav - fee
    if fee > ZERO or not terms.high_water_mark:
        after = FeeState(nav, on)
    else:
        after = state
    return CrystallisationResult(fee, nav, level if level is not None else state.hwm, state, after)


# ---------------------------------------------------------------- pooled HWM and loss


def loss_carryforward(hwm_capital: Decimal, nav: Decimal) -> Decimal:
    """Pooled loss still to be recouped: ``max(0, hwm_capital - nav)`` (currency)."""
    return max(ZERO, hwm_capital - nav)


def adjust_hwm_for_flow(hwm_capital: Decimal, nav_before: Decimal, flow: Decimal) -> Decimal:
    """Pooled HWM capital after a flow at the dealing NAV ``nav_before``.

    ``flow > 0`` is a subscription (HWM capital rises by the amount); ``flow < 0`` a redemption
    of ``-flow`` (HWM capital falls by the redeemed fraction ``-flow / nav_before`` of itself, so
    the loss to recoup is reduced pro rata).
    """
    if nav_before < ZERO or hwm_capital < ZERO:
        raise ValueError("nav_before and hwm_capital must be >= 0")
    if flow >= ZERO:
        return hwm_capital + flow
    if nav_before == ZERO or -flow > nav_before:
        raise ValueError("redemption exceeds nav_before")
    return hwm_capital * (ONE + flow / nav_before)


# ---------------------------------------------------------------- per-investor accounts


@dataclass(frozen=True)
class InvestorFeeAccount:
    """Per-investor ledger line: ``units`` held, own HWM per unit and its date."""

    units: Decimal
    hwm: Decimal
    hwm_date: date


def _gross_for(gav: Decimal | Mapping[str, Decimal], name: str) -> Decimal:
    return gav[name] if isinstance(gav, Mapping) else gav


def investor_performance_fees(
    accounts: Mapping[str, InvestorFeeAccount],
    gav_per_unit: Decimal | Mapping[str, Decimal],
    terms: FeeTerms,
    on: date,
    places: int | None = None,
    holidays: frozenset[date] = frozenset(),
) -> dict[str, Decimal]:
    """Performance fee per investor (currency) at ``on``, each against its own HWM.

    ``gav_per_unit`` is a single value or one per investor. This is the partnership-style
    benchmark that equalisation methods approximate with a single NAV per share.
    """
    out: dict[str, Decimal] = {}
    for name, acc in accounts.items():
        g = _gross_for(gav_per_unit, name)
        level = (
            hurdle_level(acc.hwm, terms, acc.hwm_date, on, holidays)
            if terms.hurdle_kind != "none"
            else None
        )
        fee = performance_fee(g, acc.hwm, terms, level) * acc.units
        out[name] = fee if places is None else round_money(fee, places)
    return out


def crystallise_investors(
    accounts: Mapping[str, InvestorFeeAccount],
    gav_per_unit: Decimal | Mapping[str, Decimal],
    terms: FeeTerms,
    on: date,
    holidays: frozenset[date] = frozenset(),
) -> tuple[dict[str, Decimal], dict[str, InvestorFeeAccount]]:
    """Crystallise every investor's fee (currency) and roll each HWM; returns (fees, accounts)."""
    fees: dict[str, Decimal] = {}
    new: dict[str, InvestorFeeAccount] = {}
    for name, acc in accounts.items():
        g = _gross_for(gav_per_unit, name)
        res = crystallise(g, FeeState(acc.hwm, acc.hwm_date), terms, on, holidays)
        fees[name] = res.fee * acc.units
        new[name] = InvestorFeeAccount(acc.units, res.after.hwm, res.after.hwm_date)
    return fees, new
