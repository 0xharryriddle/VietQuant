"""Generic CME Globex futures profile plus contract-month and expiry helpers.

Model and sources (checked 2026-11-20; verify product-specific details at
https://www.cmegroup.com/trading-hours.html and https://www.cmegroup.com/tools-information/holiday-calendar.html):

* **Week** in America/Chicago: Globex opens Sunday 17:00 and closes Friday 16:00, with a
  daily maintenance break 16:00-17:00 Monday-Thursday (the break is a gap: ``Phase.CLOSED``).
  Stored per weekday in :class:`~vietquant.markets.fx.WeeklyCalendar` because sessions cannot
  cross midnight.  Not every product keeps this schedule (many agricultural and some metals
  products have extra daily halts); that is why this is the *generic* profile.
* **Holidays, approximated by rule**: full closure on Good Friday; on December 25 and
  January 1 trading stays closed until the 17:00 reopening; early halt at 12:00 CT on Martin
  Luther King Jr. Day, Washington's Birthday, Memorial Day, Juneteenth (from 2022),
  Independence Day (observed), Labor Day, Thanksgiving and the day after, and December 24
  (no evening reopening).  Equity-index products follow this; other products halt at other
  times, CME occasionally trades Good Friday when the jobs report falls on it, and weekend
  holidays are not shifted.  This is a documented simplification, not CME's calendar.
* **Contract specs are per product**: ``multiplier``, tick and margin vary (E-mini S&P 500:
  multiplier 50, tick 0.25).  :func:`cme` is the multiplier-1 placeholder; :func:`contract`
  builds specific rules.  Margin is a fraction of notional; CME sets dollar margins per
  contract via SPAN and changes them, so pass the current figure.
* **Fees**: ``per_contract`` 2.00 per side is a round placeholder for exchange plus
  clearing plus commission, *not* a quoted CME rate; pass your own.
* **Settlement**: daily mark-to-market, modelled as ``settlement_days=0``.
* **Month codes**: F G H J K M N Q U V X Z for January to December (CME contract codes).
"""

from __future__ import annotations

import re
from datetime import date, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from vietquant.markets.base import FeeSchedule, MarketRules, Phase, Session, TickLadder
from vietquant.markets.fx import END_OF_DAY, WeeklyCalendar
from vietquant.markets.holidays import (
    FRIDAY,
    MONDAY,
    THURSDAY,
    easter,
    last_weekday,
    nth_weekday,
    observed,
)

CHICAGO = ZoneInfo("America/Chicago")
MONTH_CODES = "FGHJKMNQUVXZ"
_SYMBOL = re.compile(r"(?P<root>[A-Z0-9]+?)(?P<month>[FGHJKMNQUVXZ])(?P<year>\d{1,4})")
#: Months of the quarterly (H M U Z) cycle used by index and interest-rate futures.
QUARTERLY_MONTHS = (3, 6, 9, 12)

_DEFAULT_PER_CONTRACT = Decimal("2.00")
_DEFAULT_MARGIN = Decimal("0.05")

_MORNING = Session(Phase.CONTINUOUS, time(0, 0), time(16, 0))
_EVENING = Session(Phase.CONTINUOUS, time(17, 0), END_OF_DAY)
_EARLY_MORNING = Session(Phase.CONTINUOUS, time(0, 0), time(12, 0))


def month_code(month: int) -> str:
    """``3`` -> ``"H"``."""
    if not 1 <= month <= 12:
        raise ValueError(f"month must be 1..12, got {month}")
    return MONTH_CODES[month - 1]


def month_from_code(code: str) -> int:
    """``"H"`` -> ``3``."""
    if len(code) != 1 or code.upper() not in MONTH_CODES:
        raise ValueError(f"month code must be one of {MONTH_CODES}, got {code!r}")
    return MONTH_CODES.index(code.upper()) + 1


def contract_symbol(root: str, year: int, month: int, *, year_digits: int = 1) -> str:
    """Globex-style symbol, e.g. ``contract_symbol("ES", 2026, 12)`` -> ``"ESZ6"``."""
    if not root or not root.isalnum():
        raise ValueError("root must be a non-empty alphanumeric string")
    if year_digits not in (1, 2, 4):
        raise ValueError("year_digits must be 1, 2 or 4")
    return f"{root.upper()}{month_code(month)}{str(year)[-year_digits:].zfill(year_digits)}"


def parse_contract_symbol(symbol: str, *, decade: int = 2020) -> tuple[str, int, int]:
    """Split ``"ESZ6"`` into ``("ES", 2026, 12)``; one-digit years resolve inside the decade
    starting at ``decade`` (CME reuses digits every ten years).  Two- and four-digit years are
    taken literally."""
    match = _SYMBOL.fullmatch(symbol.upper())
    if match is None or len(match["year"]) == 3:
        raise ValueError(
            f"cannot parse futures symbol {symbol!r}; expected ROOT + month code + 1, 2 or 4 "
            "digit year"
        )
    digits = match["year"]
    year = {1: decade + int(digits), 2: 2000 + int(digits), 4: int(digits)}[len(digits)]
    return match["root"], year, month_from_code(match["month"])


def expiry_date(year: int, month: int, weekday: int = FRIDAY, n: int = 3) -> date:
    """Generic nth-weekday expiry (third Friday by default; CME equity-index futures settle
    on it).  No holiday adjustment is applied: contracts whose rule says "business day before"
    or "third Wednesday" need the matching ``weekday``/``n`` and a calendar roll."""
    return nth_weekday(year, month, weekday, n)


def third_friday(year: int, month: int) -> date:
    return expiry_date(year, month, FRIDAY, 3)


def quarterly_expiries(year: int) -> list[date]:
    """Third Fridays of March, June, September and December."""
    return [third_friday(year, m) for m in QUARTERLY_MONTHS]


def _early_closes(year: int) -> dict[date, tuple[Session, ...]]:
    out: dict[date, tuple[Session, ...]] = {}
    days = [
        nth_weekday(year, 1, MONDAY, 3),
        nth_weekday(year, 2, MONDAY, 3),
        last_weekday(year, 5, MONDAY),
        observed(date(year, 7, 4), "nearest_workday"),
        nth_weekday(year, 9, MONDAY, 1),
        nth_weekday(year, 11, THURSDAY, 4),
    ]
    if year >= 2022:
        days.append(observed(date(year, 6, 19), "nearest_workday"))
    for d in days:
        out[d] = (_EARLY_MORNING, _EVENING) if d.weekday() < FRIDAY else (_EARLY_MORNING,)
    friday_after = nth_weekday(year, 11, THURSDAY, 4) + timedelta(days=1)
    out[friday_after] = (_EARLY_MORNING,)
    out[date(year, 12, 24)] = (_EARLY_MORNING,)
    # Closed until the 17:00 reopening.
    out[date(year, 12, 25)] = (_EVENING,)
    out[date(year, 1, 1)] = (_EVENING,)
    return out


def calendar() -> WeeklyCalendar:
    special: dict[date, tuple[Session, ...]] = {}
    for year in range(2000, 2101):
        special.update({d: s for d, s in _early_closes(year).items() if d.weekday() < 5})
    weekday = (_MORNING, _EVENING)
    return WeeklyCalendar(
        "CME Globex",
        CHICAGO,
        {
            6: (_EVENING,),
            0: weekday,
            1: weekday,
            2: weekday,
            3: weekday,
            FRIDAY: (_MORNING,),
        },
        special=special,
        holiday_rule=lambda d: d == easter(d.year) - timedelta(days=2),
    )


def _rules(
    id_: str,
    name: str,
    tick: Decimal,
    multiplier: Decimal,
    margin: Decimal,
    per_contract: Decimal,
) -> MarketRules:
    return MarketRules(
        id=id_,
        name=name,
        currency="USD",
        calendar=calendar(),
        ticks=TickLadder.flat(tick),
        lot_size=Decimal(1),
        odd_lot_allowed=False,
        settlement_days=0,
        allow_short=True,
        fees=FeeSchedule(per_contract=per_contract),
        order_types=("STOP", "STOP_LIMIT", "MIT"),
        multiplier=multiplier,
        margin=margin,
        notes=(
            "Generic Globex week: Sunday 17:00 to Friday 16:00 CT, daily break 16:00-17:00 CT.",
            "Holidays/early closes are rule-based approximations (Good Friday closed, 12:00 CT "
            "halts on US holidays); products and years differ: see cmegroup.com/trading-hours.",
            "per_contract fee and margin are placeholders; CME margin is a per-contract dollar "
            "SPAN figure that changes: pass the current one via contract().",
            "No daily price limits are enforced (CME dynamic circuit breakers / equity-index "
            "price limits are not modelled).",
        ),
    )


def cme() -> MarketRules:
    """The ``futures.cme`` generic profile: multiplier 1, tick 0.01, margin 5%."""
    return _rules(
        "futures.cme",
        "CME Globex futures (generic)",
        Decimal("0.01"),
        Decimal(1),
        _DEFAULT_MARGIN,
        _DEFAULT_PER_CONTRACT,
    )


def contract(
    symbol: str,
    multiplier: Decimal | str | int,
    tick: Decimal | str,
    margin: Decimal | str,
    *,
    per_contract: Decimal | str | None = None,
) -> MarketRules:
    """Rules for one product, e.g. ``contract("ES", 50, "0.25", "0.06")``.

    ``multiplier`` is the dollar value of one price point, ``tick`` the minimum increment and
    ``margin`` the initial-margin fraction of notional (look the real figure up at CME).  The
    id is ``futures.cme.<symbol>``; the profile is not registered.
    """
    for label, value in (("multiplier", multiplier), ("tick", tick), ("margin", margin)):
        if isinstance(value, float):
            raise TypeError(f"{label} must be a Decimal, str or int, not float")
    if not symbol or not symbol.isalnum():
        raise ValueError("symbol must be a non-empty alphanumeric product root")
    mult, tck, mar = Decimal(multiplier), Decimal(tick), Decimal(margin)
    if not mult > 0:
        raise ValueError("multiplier must be positive")
    fee = _DEFAULT_PER_CONTRACT if per_contract is None else Decimal(per_contract)
    if fee < 0:
        raise ValueError("per_contract must be nonnegative")
    return _rules(f"futures.cme.{symbol.lower()}", f"CME {symbol.upper()}", tck, mult, mar, fee)
