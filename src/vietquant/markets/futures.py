"""CME Globex futures profiles by product group, plus contract-month and expiry helpers.

Model and sources (checked 2026-12-23; CME publishes each holiday's hours at
https://www.cmegroup.com/trading-hours.html):

* **Product groups.** :func:`contract` takes ``group``, one of :data:`GROUPS` (the sector keys
  of ``vietquant.fund.universe.SECTOR_MARGIN``); the ``futures.cme`` profile is
  ``equity_index``.  ``equity_index`` covers ES NQ RTY YM, ``rates`` ZN ZB ZF ZT, ``energy``
  CL NG, ``metals`` GC SI HG, ``fx`` the 6x currency futures, ``crypto`` BTC MBT ETH and
  ``agriculture`` the CBOT grains and oilseeds (ZC ZS ZW); livestock, dairy and lumber keep
  other hours and have no group.
* **Week** in America/Chicago, stored per weekday in
  :class:`~vietquant.markets.fx.WeeklyCalendar` because sessions cannot cross midnight: Globex
  opens Sunday 17:00 and closes Friday 16:00 with a 16:00-17:00 break Monday to Thursday (the
  break is a gap: ``Phase.CLOSED``); grains and oilseeds trade 19:00-07:45 and 08:30-13:20,
  from Sunday 19:00 to Friday 13:20.
* **Earlier and later weeks**, each from its first trade date (CME's notices):
  equity, energy and metals closed at 16:15 until 2015-09-18 ("Beginning on Sunday, September
  20, 2015 for trade date Monday, September 21, 2015, CME Globex ... will close 15 minutes
  earlier ... at 16:00 CT for all products currently subject to a 16:15 CT closing time", CME
  submission 15-384); equity paused 15:15-15:30 in "Pre-Open" status (``Phase.PRE_OPEN``)
  until 2021-06-25 (Globex notice 20210614: eliminated from trade date 2021-06-28); grains
  closed at 13:15 and their short days at 12:00 until 2015-07-03 (SER-7395R: 08:30-13:20 "as
  of trade date July 6, 2015"); crypto trades around the clock from 2026-05-29 except
  Monday-Friday 16:00-16:02 and Saturday 02:00-04:00 (SER-9740R: "24/7 with the exception of
  the following maintenance windows").  Hours before the equity week of 2012-11-19 and the
  grain week of 2013-04-08 (17:00-14:00 since May 2012, CBOT submission 13-092) are not
  modelled: those years use the oldest week here.
* **Full closures**: Good Friday, Christmas (Saturday observed on Friday, Sunday on Monday) and
  New Year's Day (Sunday observed on Monday, Saturday not observed).  No session runs the
  evening before (the Sunday before a Monday closure stays closed); a closure from Monday to
  Thursday reopens at 17:00 that day.  When the jobs report falls on Good Friday (1-7 April:
  2015, 2021, 2023, 2026) equity trades until 08:15 and rates, FX and crypto until 10:15
  (crypto 08:15 in 2021), with no evening session; energy, metals and grains stay closed.
* **Other US holidays** (Martin Luther King Jr. Day, Washington's Birthday, Memorial Day,
  Juneteenth from 2022, Independence Day observed, Labor Day, Thanksgiving) from Monday to
  Thursday: equity and rates halt at 12:00 and reopen at 17:00 (rates 13:30 on 2027-07-05);
  energy and metals halt at 12:00, at 13:30 from 2022; FX and crypto halt at 12:00 until 2021
  and trade a regular session from 2022.  On a Friday every group closes at 12:00.
* **Early closes without an evening session**: the day after Thanksgiving at 12:15 (equity,
  rates), 12:45 and from 2024 13:45 (energy, metals), 12:15 and from 2024 13:45 (FX), 12:15,
  from 2021 12:45 and from 2024 13:45 (crypto); December 24 from Monday to Thursday at 12:15
  (equity, rates), 12:45 (energy, metals), 12:15 and from 2024 12:45 (FX, crypto).  On July 3,
  when July 4 falls Tuesday to Friday, equity (and crypto until 2021) closes at 12:15 and
  reopens at 17:00.  Until 2015 rates and FX closed at 15:15 on the Friday before Martin
  Luther King Jr. Day, Washington's Birthday and Memorial Day (Labor Day until 2014).
* **Grains and oilseeds** close on all ten holidays and the evening before; they reopen at
  19:00 on Martin Luther King Jr. Day, Washington's Birthday, Memorial Day, Juneteenth and
  Labor Day, and at 08:30 the next day after Independence Day, Thanksgiving, Christmas and New
  Year's Day.  December 24 (Monday to Thursday) and the day after Thanksgiving close at 12:05
  (12:00 until 2014).
* **One-off closures** in CME's notices, each reopening at the regular time: Hurricane Sandy
  (equity until 08:15 on 2012-10-29 and 2012-10-30, rates until 11:00 on 2012-10-29) and the
  national days of mourning 2018-12-05 (equity until 08:30; rates closed from 16:00 on
  2018-12-04 to 17:00 on 2018-12-05) and 2025-01-09 (equity until 08:30, rates and grains
  until 12:15).  The calendar packages disagree with CME's notices on both days of mourning:
  exchange_calendars ``CMES`` and pandas_market_calendars ``CME_Equity`` close them completely,
  its CME Globex calendars keep them regular.
* **Evidence.**  Confirmed by CME text: the 2015 Thanksgiving and Christmas and 2016 New Year
  schedules, the 2023 Memorial Day, Juneteenth, Good Friday, Labor Day, Thanksgiving and
  Christmas and 2024 New Year schedules, the Good Friday clearing advisories of 2015 and 2026
  (equity, rates and FX trade), the 2027 closure dates and the one-off closures.  Reported by
  secondary sources only (pandas_market_calendars 5.7.2, DTN IQFeed holiday pages, broker
  schedules): the other years, the Good Friday times of 2015, 2021 and 2026, July 3, the
  closes from 2024, the 15:15 pre-holiday closes (CME's 2015-02-13 schedule was read as a
  copy), the grain reopening after Independence Day, rates on 2027-07-05 and every 2026-2027
  halt time.  CME says holiday hours "are usually finalized approximately two weeks prior to
  the holiday", so the 2026-2027 times are its plans; years outside 2015-2027 apply the same
  rules unchecked, and holidays are carried for 1980-2200 only (outside them only weekends
  close).
* **Crypto from 2026-05-29** keeps no holiday hours: it trades through every holiday and
  weekend, and "All holiday or weekend trading from Friday evening through Sunday evening has a
  trade date of the following business day" (CME's crypto FAQ).  A Good Friday with a jobs
  report keeps its own trade date, as in 2026 (inference: the next one is in 2034).
* **Sessions are calendar days in Chicago, daily bars are trade dates.**  The Sunday evening,
  each 17:00 (grains 19:00, crypto 16:02) reopening and every session of a US holiday, Friday
  holidays included, belong to the next business day (``Session.next_day``), so
  ``is_trading_day`` counts the Sunday and the holidays and ``is_trade_date`` and
  ``trade_dates`` do not: about 251 trade dates a year, as on the NYSE.  December 24, the day
  after Thanksgiving, July 3, a jobs-report Good Friday and the days of mourning keep their own
  trade date (rates excepted on 2018-12-05).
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
from dataclasses import dataclass, replace
from datetime import date, time, timedelta
from decimal import Decimal
from functools import cache
from typing import TypeVar
from zoneinfo import ZoneInfo

from vietquant.markets.base import FeeSchedule, MarketRules, Phase, Session, TickLadder
from vietquant.markets.fx import END_OF_DAY, WeeklyCalendar
from vietquant.markets.holidays import (
    FRIDAY,
    MONDAY,
    SATURDAY,
    SUNDAY,
    THURSDAY,
    easter,
    nth_weekday,
)

CHICAGO = ZoneInfo("America/Chicago")
MONTH_CODES = "FGHJKMNQUVXZ"
_SYMBOL = re.compile(r"(?P<root>[A-Z0-9]+?)(?P<month>[FGHJKMNQUVXZ])(?P<year>\d{1,4})")
#: Months of the quarterly (H M U Z) cycle used by index and interest-rate futures.
QUARTERLY_MONTHS = (3, 6, 9, 12)

_DEFAULT_PER_CONTRACT = Decimal("2.00")
_DEFAULT_MARGIN = Decimal("0.05")

#: Product groups accepted by :func:`contract` (the sector keys of the fund catalogue).
GROUPS = ("equity_index", "rates", "energy", "metals", "fx", "crypto", "agriculture")
_YEARS = range(1980, 2201)  # years whose holidays the calendars carry
_DAY = timedelta(days=1)

_Week = dict[int, tuple[Session, ...]]
_MIDNIGHT = time(0, 0)
_NOON = time(12, 0)


def _session(start: time, end: time, *, next_day: bool = False) -> Session:
    return Session(Phase.CONTINUOUS, start, end, next_day=next_day)


def _week(evening: Session, *day: Session) -> _Week:
    """Sunday ``evening``, ``day`` and ``evening`` Monday to Thursday, ``day`` on Friday."""
    return {
        SUNDAY: (evening,),
        **dict.fromkeys(range(MONDAY, FRIDAY), (*day, evening)),
        FRIDAY: day,
    }


_MORNING = _session(_MIDNIGHT, time(16, 0))
_EVENING = _session(time(17, 0), END_OF_DAY, next_day=True)  # the next trade date's start
_GLOBEX_WEEK = _week(_EVENING, _MORNING)
_EQUITY_PAUSE = Session(Phase.PRE_OPEN, time(15, 15), time(15, 30))
_TO_1515 = _session(_MIDNIGHT, time(15, 15))
_TO_1615 = _session(_MIDNIGHT, time(16, 15))
CRYPTO_24_7 = date(2026, 5, 29)  # first day of the 24/7 crypto week (SER-9740R)
_CRYPTO_DAY = (_MORNING, _session(time(16, 2), END_OF_DAY, next_day=True))
_CRYPTO_WEEK: _Week = {
    **dict.fromkeys(range(MONDAY, SATURDAY), _CRYPTO_DAY),
    SATURDAY: (
        _session(_MIDNIGHT, time(2, 0), next_day=True),
        _session(time(4, 0), END_OF_DAY, next_day=True),
    ),
    SUNDAY: (_session(_MIDNIGHT, END_OF_DAY, next_day=True),),
}
_GRAIN_NIGHT = _session(_MIDNIGHT, time(7, 45))
_GRAIN_OPEN = time(8, 30)
_GRAIN_EVENING = _session(time(19, 0), END_OF_DAY, next_day=True)
_GRAIN_1320 = date(2015, 7, 6)  # SER-7395R: the day session ends 13:20, not 13:15
# Each group's weeks in date order, from the first day each is in force (see the module notes).
_WEEKS: dict[str, tuple[tuple[date, _Week], ...]] = {
    "equity_index": (
        (date.min, _week(_EVENING, _TO_1515, _EQUITY_PAUSE, _session(time(15, 30), time(16, 15)))),
        (
            date(2015, 9, 21),
            _week(_EVENING, _TO_1515, _EQUITY_PAUSE, _session(time(15, 30), time(16))),
        ),
        (date(2021, 6, 28), _GLOBEX_WEEK),
    ),
    "rates": ((date.min, _GLOBEX_WEEK),),
    "energy": ((date.min, _week(_EVENING, _TO_1615)), (date(2015, 9, 21), _GLOBEX_WEEK)),
    "fx": ((date.min, _GLOBEX_WEEK),),
    "crypto": ((date.min, _GLOBEX_WEEK), (CRYPTO_24_7, _CRYPTO_WEEK)),
    "agriculture": (
        (date.min, _week(_GRAIN_EVENING, _GRAIN_NIGHT, _session(_GRAIN_OPEN, time(13, 15)))),
        (_GRAIN_1320, _week(_GRAIN_EVENING, _GRAIN_NIGHT, _session(_GRAIN_OPEN, time(13, 20)))),
    ),
}
_WEEKS["metals"] = _WEEKS["energy"]


def _week_at(weeks: tuple[tuple[date, _Week], ...], day: date) -> _Week:
    week = weeks[0][1]
    for first, later in weeks[1:]:
        if first > day:
            break
        week = later
    return week


# ``((first year, close), ...)``: the close in force from each year on, the first from year 0.
_Closes = tuple[tuple[int, time], ...]
_Steps = tuple[tuple[int, time | None], ...]  # None: see the field
_T = TypeVar("_T")
_GRAIN_SHORT: _Closes = ((0, _NOON), (2015, time(12, 5)))  # December 24, Thanksgiving Friday
_T0815, _T1015, _T1215 = time(8, 15), time(10, 15), time(12, 15)
_T1245, _T1330, _T1345 = time(12, 45), time(13, 30), time(13, 45)


@dataclass(frozen=True, slots=True)
class _Holidays:
    """Holiday rules of one Globex group (see the module notes)."""

    halt: _Steps = ((0, _NOON),)  # US holiday Monday to Thursday; None: regular session
    thanksgiving_friday: _Closes = ((0, _T1215),)
    december_24: _Closes = ((0, _T1215),)
    july_3: _Steps = ((0, None),)  # when July 4 falls Tuesday to Friday; None: regular
    jobs_good_friday: _Steps = ((0, None),)  # Good Friday on 1-7 April; None: closed
    pre_holiday_friday: bool = False  # 15:15 close until 2015


_ENERGY_METALS = _Holidays(
    halt=((0, _NOON), (2022, _T1330)),
    thanksgiving_friday=((0, _T1245), (2024, _T1345)),
    december_24=((0, _T1245),),
)
_FX_HALT: _Steps = ((0, _NOON), (2022, None))
_RULES = {
    "equity_index": _Holidays(july_3=((0, _T1215),), jobs_good_friday=((0, _T0815),)),
    "rates": _Holidays(jobs_good_friday=((0, _T1015),), pre_holiday_friday=True),
    "energy": _ENERGY_METALS,
    "metals": _ENERGY_METALS,
    "fx": _Holidays(
        halt=_FX_HALT,
        thanksgiving_friday=((0, _T1215), (2024, _T1345)),
        december_24=((0, _T1215), (2024, _T1245)),
        jobs_good_friday=((0, _T1015),),
        pre_holiday_friday=True,
    ),
    "crypto": _Holidays(
        halt=_FX_HALT,
        thanksgiving_friday=((0, _T1215), (2021, _T1245), (2024, _T1345)),
        december_24=((0, _T1215), (2024, _T1245)),
        july_3=((0, _T1215), (2022, None)),
        jobs_good_friday=((0, _T1015), (2021, _T0815), (2022, _T1015)),
    ),
}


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


@cache
def _until(close: time) -> tuple[Session, ...]:
    return (_session(_MIDNIGHT, close),)


@cache
def _until_evening(close: time) -> tuple[Session, ...]:
    return (*_until(close), _EVENING)


@cache
def _booked_next(sessions: tuple[Session, ...]) -> tuple[Session, ...]:
    """``sessions`` of a holiday: CME books them on the next business day."""
    return tuple(replace(s, next_day=True) for s in sessions)


@cache
def _halted(close: time) -> tuple[Session, ...]:
    """A US holiday from Monday to Thursday: halt at ``close``, reopen at 17:00."""
    return (*_booked_next(_until(close)), _EVENING)


@cache
def _grain_until(close: time, evening: bool = False) -> tuple[Session, ...]:
    day = (_GRAIN_NIGHT, _session(_GRAIN_OPEN, close))
    return (*day, _GRAIN_EVENING) if evening else day


#: Closures that no rule predicts, from CME's notices (see the module notes).
_ONE_OFF: dict[str, dict[date, tuple[Session, ...]]] = {
    "equity_index": {
        date(2012, 10, 29): _until_evening(_T0815),
        date(2012, 10, 30): _until_evening(_T0815),
        date(2018, 12, 5): _until_evening(time(8, 30)),
        date(2025, 1, 9): _until_evening(time(8, 30)),
    },
    "rates": {
        date(2012, 10, 29): _until_evening(time(11, 0)),
        date(2018, 12, 4): (_MORNING,),
        date(2018, 12, 5): (_EVENING,),
        date(2025, 1, 9): _until_evening(_T1215),
        date(2027, 7, 5): _halted(_T1330),
    },
    "agriculture": {date(2025, 1, 9): _grain_until(_T1215, evening=True)},
}


def _at(steps: tuple[tuple[int, _T], ...], year: int) -> _T:
    value = steps[0][1]
    for first, step in steps:
        if first > year:
            break
        value = step
    return value


_AHEAD = tuple(timedelta(days=k) for k in range(7))


def _on_or_after(day: date, weekday: int) -> date:
    return day + _AHEAD[(weekday - day.weekday()) % 7]


def _nearest_workday(day: date) -> date:
    """``observed(day, "nearest_workday")`` without the rule lookup (the build is hot)."""
    weekday = day.weekday()
    if weekday == SATURDAY:
        return day - _DAY
    return day + _DAY if weekday == SUNDAY else day


def _us_holidays(year: int) -> tuple[tuple[date, ...], tuple[date, ...], tuple[date, ...]]:
    """``(evening, next_morning, closures)``: the holidays after which grains reopen at 19:00
    (Globex halts on both kinds), those after which they reopen at 08:30 the next day, and Good
    Friday, Christmas and New Year's Day as CME observes them.  The Mondays and Thursday are
    found from the first day they can fall on (the third Monday of January lies in 15-21)."""
    evening = (
        _on_or_after(date(year, 1, 15), MONDAY),  # Martin Luther King Jr. Day
        _on_or_after(date(year, 2, 15), MONDAY),  # Washington's Birthday
        _on_or_after(date(year, 5, 25), MONDAY),  # Memorial Day, the last Monday of May
        _on_or_after(date(year, 9, 1), MONDAY),  # Labor Day
    )
    if year >= 2022:
        evening += (_nearest_workday(date(year, 6, 19)),)  # Juneteenth
    next_morning = (
        _nearest_workday(date(year, 7, 4)),
        _on_or_after(date(year, 11, 22), THURSDAY),  # Thanksgiving
    )
    closures = (easter(year) - 2 * _DAY, _nearest_workday(date(year, 12, 25)))
    new_year = date(year, 1, 1)
    weekday = new_year.weekday()
    if weekday != SATURDAY:  # a Saturday New Year's Day is not observed
        closures += (new_year + _DAY if weekday == SUNDAY else new_year,)
    return evening, next_morning, closures


def _globex_year(
    year: int,
    rules: _Holidays,
    weeks: tuple[tuple[date, _Week], ...],
    special: dict[date, tuple[Session, ...]],
    closed: set[date],
) -> None:
    evening, next_morning, closures = _us_holidays(year)
    halt = _at(rules.halt, year)
    for day in evening + next_morning:
        if day.weekday() == FRIDAY:
            special[day] = _booked_next(_until(_NOON))
        elif halt is not None:
            special[day] = _halted(halt)
        else:  # a regular session, booked on the next business day
            special[day] = _booked_next(_week_at(weeks, day)[day.weekday()])
    if rules.pre_holiday_friday and year <= 2015:
        for monday in evening[: 3 if year == 2015 else 4]:  # Labor Day until 2014
            special[monday - 3 * _DAY] = _until(time(15, 15))
    july_3 = _at(rules.july_3, year)
    if july_3 is not None and MONDAY < date(year, 7, 4).weekday() <= FRIDAY:
        special[date(year, 7, 3)] = _until_evening(july_3)
    good_friday = closures[0]
    jobs_report = date(year, 4, 1) <= good_friday <= date(year, 4, 7)
    jobs = _at(rules.jobs_good_friday, year) if jobs_report else None
    if jobs is not None:
        special[good_friday] = _until(jobs)
        closures = closures[1:]
    for day in closures:
        if day.weekday() == FRIDAY:
            closed.add(day)
        else:
            special[day] = (_EVENING,)
        before = day - _DAY
        if before.weekday() == SUNDAY:
            closed.add(before)
        else:  # the Friday sessions of the week: no evening
            special[before] = _week_at(weeks, before)[FRIDAY]
    december_24 = date(year, 12, 24)
    if december_24.weekday() < FRIDAY:
        special[december_24] = _until(_at(rules.december_24, year))
    special[next_morning[1] + _DAY] = _until(_at(rules.thanksgiving_friday, year))


def _crypto_year(year: int, special: dict[date, tuple[Session, ...]]) -> None:
    """The holidays of the 24/7 crypto week: regular sessions booked on the next business day
    (a Good Friday with a jobs report keeps its trade date)."""
    evening, next_morning, (good_friday, *closures) = _us_holidays(year)
    if not date(year, 4, 1) <= good_friday <= date(year, 4, 7):
        closures.append(good_friday)
    for day in (*evening, *next_morning, *closures):
        if day >= CRYPTO_24_7:
            special[day] = _booked_next(_CRYPTO_WEEK[day.weekday()])


def _grain_year(
    year: int,
    weeks: tuple[tuple[date, _Week], ...],
    special: dict[date, tuple[Session, ...]],
    closed: set[date],
) -> None:
    evening, next_morning, closures = _us_holidays(year)
    for day in evening + next_morning + closures:
        weekday = day.weekday()
        if weekday == FRIDAY or day not in evening:
            closed.add(day)
        else:
            special[day] = (_GRAIN_EVENING,)
        before = day - _DAY
        if before.weekday() == SUNDAY:
            closed.add(before)
        else:  # night and day session, no evening
            special[before] = _week_at(weeks, before)[FRIDAY]
        if weekday < FRIDAY and day not in evening:
            after = day + _DAY
            opening = _week_at(weeks, after)[FRIDAY][1:]  # the day session
            special[after] = (*opening, _GRAIN_EVENING) if weekday < THURSDAY else opening
    short = _at(_GRAIN_SHORT, year)
    december_24 = date(year, 12, 24)
    if december_24.weekday() < FRIDAY:
        special[december_24] = _grain_until(short)
    special[next_morning[1] + _DAY] = _grain_until(short)[1:]


def calendar(group: str = "equity_index") -> WeeklyCalendar:
    """The Globex calendar of one product ``group`` (see :data:`GROUPS` and the module notes)."""
    if group not in GROUPS:
        raise ValueError(f"unknown CME product group {group!r}; choose from {', '.join(GROUPS)}")
    special: dict[date, tuple[Session, ...]] = {}
    closed: set[date] = set()
    weeks = _WEEKS[group]
    if group == "agriculture":
        for year in _YEARS:
            _grain_year(year, weeks, special, closed)
    elif group == "crypto":  # Globex holiday hours until the 24/7 week, then none
        for year in range(_YEARS.start, CRYPTO_24_7.year + 1):
            _globex_year(year, _RULES[group], weeks, special, closed)
        special = {day: s for day, s in special.items() if day < CRYPTO_24_7}
        closed = {day for day in closed if day < CRYPTO_24_7}
        for year in range(CRYPTO_24_7.year, _YEARS.stop):
            _crypto_year(year, special)
    else:
        rules = _RULES[group]
        for year in _YEARS:
            _globex_year(year, rules, weeks, special, closed)
    special.update(_ONE_OFF.get(group, {}))
    return WeeklyCalendar(
        f"CME Globex {group}",
        CHICAGO,
        weeks[0][1],
        changes=weeks[1:],
        holidays=closed,
        special=special,
    )


_WEEK_NOTE = "Week (CT): Sunday 17:00 to Friday 16:00, daily break 16:00-17:00."
_TO_2015 = "16:15 close until trade date 2015-09-18"
_WEEK_NOTES = {
    "equity_index": f"{_WEEK_NOTE} Earlier: {_TO_2015}, 15:15-15:30 pause until 2021-06-25.",
    "energy": f"{_WEEK_NOTE} Earlier: {_TO_2015}.",
    "metals": f"{_WEEK_NOTE} Earlier: {_TO_2015}.",
    "agriculture": "Week (CT): Sunday 19:00 to Friday 13:20, trading 19:00-07:45 and "
    "08:30-13:20 (CBOT grains and oilseeds; 13:15 until trade date 2015-07-03).",
    "crypto": f"{_WEEK_NOTE} From 2026-05-29: 24/7 with maintenance Monday-Friday 16:00-16:02 "
    "and Saturday 02:00-04:00 (SER-9740R).",
}


def _rules(
    id_: str,
    name: str,
    tick: Decimal,
    multiplier: Decimal,
    margin: Decimal,
    per_contract: Decimal,
    group: str,
) -> MarketRules:
    return MarketRules(
        id=id_,
        name=name,
        currency="USD",
        calendar=calendar(group),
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
            _WEEK_NOTES.get(group, _WEEK_NOTE),
            f"Holidays and early closes: CME's rules for the {group} group, checked against CME "
            "notices and secondary sources for 2015-2027 (vietquant.markets.futures); CME "
            "finalises each holiday's hours about two weeks before it: see "
            "cmegroup.com/trading-hours.",
            "Sessions are calendar days in Chicago; CME books the Sunday evening, each evening "
            "reopening and every holiday session on the next business day, so daily bars fall "
            "on calendar.trade_dates(), not on every trading day.",
            "per_contract fee and margin are placeholders; CME margin is a per-contract dollar "
            "SPAN figure that changes: pass the current one via contract().",
            "No daily price limits are enforced (CME dynamic circuit breakers / equity-index "
            "price limits are not modelled).",
        ),
    )


def cme() -> MarketRules:
    """The ``futures.cme`` generic profile: multiplier 1, tick 0.01, margin 5%, the
    ``equity_index`` calendar."""
    return _rules(
        "futures.cme",
        "CME Globex futures (generic)",
        Decimal("0.01"),
        Decimal(1),
        _DEFAULT_MARGIN,
        _DEFAULT_PER_CONTRACT,
        "equity_index",
    )


def contract(
    symbol: str,
    multiplier: Decimal | str | int,
    tick: Decimal | str,
    margin: Decimal | str,
    *,
    per_contract: Decimal | str | None = None,
    group: str = "equity_index",
) -> MarketRules:
    """Rules for one product, e.g. ``contract("CL", 1000, "0.01", "0.08", group="energy")``.

    ``multiplier`` is the dollar value of one price point, ``tick`` the minimum increment and
    ``margin`` the initial-margin fraction of notional (look the real figure up at CME).
    ``group`` (one of :data:`GROUPS`) picks the week and holiday rules.  The id is
    ``futures.cme.<symbol>``; the profile is not registered.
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
    return _rules(
        f"futures.cme.{symbol.lower()}", f"CME {symbol.upper()}", tck, mult, mar, fee, group
    )
