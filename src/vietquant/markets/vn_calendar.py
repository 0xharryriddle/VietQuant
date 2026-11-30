"""Vietnamese trading calendar: lunar converter, baseline holiday rule, official closures.

Vietnamese exchanges (HOSE, HNX, UPCoM and the derivatives market) follow one holiday
calendar in Asia/Ho_Chi_Minh (UTC+7, no daylight saving).  This module builds it from two
layers, and the second always wins for the years it covers:

1. **Computed baseline** (:func:`computed_holidays`) from the Labour Code (Art. 112, Law
   45/2019/QH14) and the lunar calendar.  The Vietnamese lunar calendar is converted with the
   public algorithm of Hồ Ngọc Đức (astronomical new moons and sun longitude at UTC+7;
   https://www.informatik.uni-leipzig.de/~duc/amlich/).  The baseline is an *approximation* of
   what the government and exchanges later announce: the exact bridging days of Tet and
   National Day change from year to year.
2. **Official closures** (:data:`OFFICIAL_HOLIDAYS`) transcribed from the exchanges' and the
   State Securities Commission's announcements for 2023-2026, each year with source URLs in
   :data:`OFFICIAL_SOURCES`.  A year listed there uses *only* its official list.

Years without an official list (before 2023 or after 2026) use the baseline; check
:func:`holiday_source` to see which one applies.  The baseline reproduces the official 2023-2026
Tet closures exactly; for other holidays treat it as a best guess and register the official list
when the exchange publishes it (add the year to the two dicts below).

Saturday make-up working days are *not* trading days: the exchanges stay closed on them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache, lru_cache
from zoneinfo import ZoneInfo

from vietquant.markets.base import Session, TradingCalendar

TZ_NAME = "Asia/Ho_Chi_Minh"
UTC_PLUS_7 = 7.0

_JDN_OFFSET = 1721425  # date.toordinal() + offset = Julian day number (Gregorian proleptic)
_PI = math.pi
_SYNODIC = 29.530588853
_EPOCH = 2415021.076998695


@dataclass(frozen=True, slots=True)
class LunarDate:
    """A Vietnamese lunar date; ``leap`` marks a leap month (tháng nhuận)."""

    day: int
    month: int
    year: int
    leap: bool = False


def _jdn(day: date) -> int:
    return day.toordinal() + _JDN_OFFSET


def _from_jdn(jdn: int) -> date:
    return date.fromordinal(jdn - _JDN_OFFSET)


def _new_moon(k: int) -> float:
    """Julian date of the k-th new moon since 1900-01-01 (Meeus-style series)."""
    t = k / 1236.85
    t2, t3 = t * t, t * t * t
    dr = _PI / 180
    jd1 = 2415020.75933 + 29.53058868 * k + 0.0001178 * t2 - 0.000000155 * t3
    jd1 += 0.00033 * math.sin((166.56 + 132.87 * t - 0.009173 * t2) * dr)
    m = 359.2242 + 29.10535608 * k - 0.0000333 * t2 - 0.00000347 * t3
    mpr = 306.0253 + 385.81691806 * k + 0.0107306 * t2 + 0.00001236 * t3
    f = 21.2964 + 390.67050646 * k - 0.0016528 * t2 - 0.00000239 * t3
    c1 = (0.1734 - 0.000393 * t) * math.sin(m * dr) + 0.0021 * math.sin(2 * dr * m)
    c1 -= 0.4068 * math.sin(mpr * dr)
    c1 += 0.0161 * math.sin(dr * 2 * mpr)
    c1 -= 0.0004 * math.sin(dr * 3 * mpr)
    c1 += 0.0104 * math.sin(dr * 2 * f) - 0.0051 * math.sin(dr * (m + mpr))
    c1 -= 0.0074 * math.sin(dr * (m - mpr))
    c1 += 0.0004 * math.sin(dr * (2 * f + m))
    c1 -= 0.0004 * math.sin(dr * (2 * f - m))
    c1 -= 0.0006 * math.sin(dr * (2 * f + mpr))
    c1 += 0.0010 * math.sin(dr * (2 * f - mpr)) + 0.0005 * math.sin(dr * (2 * mpr + m))
    if t < -11:
        delta_t = 0.001 + 0.000839 * t + 0.0002261 * t2 - 0.00000845 * t3 - 0.000000081 * t * t3
    else:
        delta_t = -0.000278 + 0.000265 * t + 0.000262 * t2
    return jd1 + c1 - delta_t


def _new_moon_day(k: int, tz: float) -> int:
    return int(_new_moon(k) + 0.5 + tz / 24)


def _sun_longitude(jdn: int, tz: float) -> int:
    """Sun longitude at local midnight in 30-degree sectors (0..11)."""
    t = (jdn - 2451545.5 - tz / 24) / 36525
    t2 = t * t
    dr = _PI / 180
    m = 357.52910 + 35999.05030 * t - 0.0001559 * t2 - 0.00000048 * t * t2
    l0 = 280.46645 + 36000.76983 * t + 0.0003032 * t2
    dl = (1.914600 - 0.004817 * t - 0.000014 * t2) * math.sin(dr * m)
    dl += (0.019993 - 0.000101 * t) * math.sin(dr * 2 * m) + 0.000290 * math.sin(dr * 3 * m)
    longitude = (l0 + dl) * dr
    longitude -= _PI * 2 * int(longitude / (_PI * 2))
    return int(longitude / _PI * 6)


def _lunar_month_11(year: int, tz: float) -> int:
    """Julian day number of the new moon starting lunar month 11 of ``year``."""
    off = _jdn(date(year, 12, 31)) - 2415021
    k = int(off / _SYNODIC)
    nm = _new_moon_day(k, tz)
    if _sun_longitude(nm, tz) >= 9:
        nm = _new_moon_day(k - 1, tz)
    return nm


def _leap_month_offset(a11: int, tz: float) -> int:
    k = int((a11 - _EPOCH) / _SYNODIC + 0.5)
    i = 1
    arc = _sun_longitude(_new_moon_day(k + i, tz), tz)
    while True:
        last = arc
        i += 1
        arc = _sun_longitude(_new_moon_day(k + i, tz), tz)
        if arc == last or i >= 14:
            break
    return i - 1


def solar_to_lunar(day: date, tz: float = UTC_PLUS_7) -> LunarDate:
    """Gregorian date to the Vietnamese lunar date (UTC+7 by default)."""
    number = _jdn(day)
    k = int((number - _EPOCH) / _SYNODIC)
    month_start = _new_moon_day(k + 1, tz)
    if month_start > number:
        month_start = _new_moon_day(k, tz)
    a11 = _lunar_month_11(day.year, tz)
    b11 = a11
    if a11 >= month_start:
        lunar_year = day.year
        a11 = _lunar_month_11(day.year - 1, tz)
    else:
        lunar_year = day.year + 1
        b11 = _lunar_month_11(day.year + 1, tz)
    lunar_day = number - month_start + 1
    diff = int((month_start - a11) / 29)
    leap = False
    lunar_month = diff + 11
    if b11 - a11 > 365:
        leap_diff = _leap_month_offset(a11, tz)
        if diff >= leap_diff:
            lunar_month = diff + 10
            if diff == leap_diff:
                leap = True
    if lunar_month > 12:
        lunar_month -= 12
    if lunar_month >= 11 and diff < 4:
        lunar_year -= 1
    return LunarDate(lunar_day, lunar_month, lunar_year, leap)


def lunar_to_solar(
    day: int, month: int, year: int, leap: bool = False, tz: float = UTC_PLUS_7
) -> date:
    """Vietnamese lunar date to Gregorian; raises ``ValueError`` for a nonexistent date."""
    if not 1 <= month <= 12:
        raise ValueError("lunar month must be 1..12")
    if not 1 <= day <= 30:
        raise ValueError("lunar day must be 1..30")
    if month < 11:
        a11 = _lunar_month_11(year - 1, tz)
        b11 = _lunar_month_11(year, tz)
    else:
        a11 = _lunar_month_11(year, tz)
        b11 = _lunar_month_11(year + 1, tz)
    k = int(0.5 + (a11 - _EPOCH) / _SYNODIC)
    off = month - 11
    if off < 0:
        off += 12
    if b11 - a11 > 365:
        leap_off = _leap_month_offset(a11, tz)
        leap_month = leap_off - 2
        if leap_month < 0:
            leap_month += 12
        if leap and month != leap_month:
            raise ValueError(f"lunar year {year} has no leap month {month}")
        if leap or off >= leap_off:
            off += 1
    elif leap:
        raise ValueError(f"lunar year {year} has no leap month")
    month_start = _new_moon_day(k + off, tz)
    result = _from_jdn(month_start + day - 1)
    if day == 30 and solar_to_lunar(result, tz) != LunarDate(day, month, year, leap):
        raise ValueError(f"lunar {year}-{month:02d} has no day {day}")
    return result


@cache
def tet_date(year: int) -> date:
    """Gregorian date of Tet (lunar 1 January) of ``year``."""
    return lunar_to_solar(1, 1, year)


@cache
def hung_kings_day(year: int) -> date:
    """Gregorian date of the Hung Kings commemoration (lunar 10 March) of ``year``."""
    return lunar_to_solar(10, 3, year)


# --- official exchange closures --------------------------------------------------------------
# Weekday closures only (weekends are closed anyway).  Years listed here replace the baseline.
# Sources are in OFFICIAL_SOURCES; "(HNX)" means the HNX notice was the document read.


def _days(*items: tuple[date, str]) -> dict[date, str]:
    return dict(items)


OFFICIAL_HOLIDAYS: dict[int, dict[date, str]] = {
    2023: _days(
        (date(2023, 1, 2), "New Year (compensation for Sunday 1 Jan)"),
        (date(2023, 1, 20), "Tet"),
        (date(2023, 1, 23), "Tet"),
        (date(2023, 1, 24), "Tet"),
        (date(2023, 1, 25), "Tet"),
        (date(2023, 1, 26), "Tet"),
        (date(2023, 5, 1), "Reunification Day / Labour Day / Hung Kings (compensation)"),
        (date(2023, 5, 2), "Reunification Day / Labour Day / Hung Kings (compensation)"),
        (date(2023, 5, 3), "Reunification Day / Labour Day / Hung Kings (compensation)"),
        (date(2023, 9, 1), "National Day"),
        (date(2023, 9, 4), "National Day (compensation)"),
    ),
    2024: _days(
        (date(2024, 1, 1), "New Year"),
        (date(2024, 2, 8), "Tet"),
        (date(2024, 2, 9), "Tet"),
        (date(2024, 2, 12), "Tet"),
        (date(2024, 2, 13), "Tet"),
        (date(2024, 2, 14), "Tet"),
        (date(2024, 4, 18), "Hung Kings"),
        (date(2024, 4, 30), "Reunification Day"),
        (date(2024, 5, 1), "Labour Day"),
        (date(2024, 9, 2), "National Day"),
        (date(2024, 9, 3), "National Day (adjacent day)"),
    ),
    2025: _days(
        (date(2025, 1, 1), "New Year"),
        (date(2025, 1, 27), "Tet"),
        (date(2025, 1, 28), "Tet"),
        (date(2025, 1, 29), "Tet"),
        (date(2025, 1, 30), "Tet"),
        (date(2025, 1, 31), "Tet"),
        (date(2025, 4, 7), "Hung Kings"),
        (date(2025, 4, 30), "Reunification Day"),
        (date(2025, 5, 1), "Labour Day"),
        (date(2025, 5, 2), "Reunification/Labour bridge day"),
        (date(2025, 9, 1), "National Day (adjacent day)"),
        (date(2025, 9, 2), "National Day"),
    ),
    2026: _days(
        (date(2026, 1, 1), "New Year"),
        (date(2026, 1, 2), "New Year bridge day (Saturday 10 Jan is a non-trading make-up day)"),
        (date(2026, 2, 16), "Tet"),
        (date(2026, 2, 17), "Tet"),
        (date(2026, 2, 18), "Tet"),
        (date(2026, 2, 19), "Tet"),
        (date(2026, 2, 20), "Tet"),
        (date(2026, 4, 27), "Hung Kings (compensation for Sunday 26 Apr)"),
        (date(2026, 4, 30), "Reunification Day"),
        (date(2026, 5, 1), "Labour Day"),
        (date(2026, 8, 31), "National Day (Saturday 22 Aug is a non-trading make-up day)"),
        (date(2026, 9, 1), "National Day"),
        (date(2026, 9, 2), "National Day"),
        (date(2026, 11, 24), "Vietnam Culture Day"),
    ),
}

OFFICIAL_SOURCES: dict[int, tuple[str, ...]] = {
    2023: (
        # SSC dispatch 8235/UBCK-PTTT (12 Dec 2022) and the HNX 2023 closure table, quoted at:
        "https://xaydungchinhsach.chinhphu.vn/uy-ban-chung-khoan-nha-nuoc-thong-bao-lich-nghi-tet-nguyen-dan-va-quoc-khanh-nam-2023-119221213171856686.htm",
    ),
    2024: (
        # VSDC / HNX / HOSE 2024 schedule (SSC dispatch 2780/UBCK-PTTT) as reported at:
        "https://www.vietnam.vn/en/lich-nghi-giao-dich-chung-khoan-tet-2024-moi-nhat",
        "https://hnx.vn/en-gb/chi-tiet-lich-nghi-gd-60017882.html",
    ),
    2025: (
        "https://hnx.vn/vi-vn/chi-tiet-lich-nghi-gd-60020153.html",  # HNX notice 24 Dec 2024
        "https://tinhieuviet.com/lich-giao-dich",  # table citing each HNX notice of 2025
    ),
    2026: (
        "https://vietstock.vn/2025/12/hose-thong-bao-lich-nghi-giao-dich-nam-2026-830-1379614.htm",
        "https://www.hsx.vn/vi/tin-tuc/hose-thong-bao-lich-nghi-giao-dich-nam-2026/2437411",
        "https://kinhtechungkhoan.vn/lich-nghi-giao-dich-chung-khoan-dip-tet-nguyen-dan-2026-1427731.html",
        "https://www.tinnhanhchungkhoan.vn/lich-nghi-giao-dich-chung-khoan-dip-gio-to-hung-vuong-va-304-15-post389245.html",
        "https://tinhieuviet.com/lich-giao-dich",  # incl. HNX notice of 25 Dec 2025 (2 Jan closed)
        "http://en.stockbiz.vn/News/2026/11/11/1923761/hose-notice-of-the-2026-vietnam-culture-day-trading-holiday.aspx",
    ),
}


# --- computed baseline ------------------------------------------------------------------------


def _is_weekend(day: date) -> bool:
    return day.weekday() >= 5


def _next_weekday(day: date, taken: set[date]) -> date:
    nxt = day + timedelta(days=1)
    while _is_weekend(nxt) or nxt in taken:
        nxt += timedelta(days=1)
    return nxt


def _observed(fixed: Iterable[date]) -> set[date]:
    """Weekday closures: weekday holidays stay, weekend ones move to the next free weekday."""
    days = sorted(set(fixed))
    taken = {d for d in days if not _is_weekend(d)}
    for d in days:
        if _is_weekend(d):
            moved = _next_weekday(d, taken)
            taken.add(moved)
    return taken


#: Years in which the government announced the second National Day holiday as the day *after*
#: 2 September instead of the day before (the baseline default).  2027: leave 2-5 September
#: (https://xaydungchinhsach.chinhphu.vn/lich-nghi-tet-nghi-le-2027-119261115134738791.htm).
_NATIONAL_DAY_AFTER = frozenset({2027})


def computed_holidays(year: int) -> frozenset[date]:
    """Baseline closures for ``year`` from the Labour Code and the lunar calendar.

    * 1 Jan; 30 Apr and 1 May; 2 Sep and the day before (the day after in
      ``_NATIONAL_DAY_AFTER`` years); the Hung Kings day (lunar 10/3);
      from 2026 also 24 Nov (Vietnam Culture Day).  Weekend dates move to the next free weekday.
    * Tet: five weekdays starting at the first weekday on or after ``Tet - 2 days``.  This
      reproduces the announced closures of 2023, 2024, 2025 and 2026.
    """
    fixed = [
        date(year, 1, 1),
        date(year, 4, 30),
        date(year, 5, 1),
        date(year, 9, 3 if year in _NATIONAL_DAY_AFTER else 1),
        date(year, 9, 2),
        hung_kings_day(year),
    ]
    if year >= 2026:
        fixed.append(date(year, 11, 24))
    days = _observed(fixed)
    cursor = tet_date(year) - timedelta(days=2)
    tet: list[date] = []
    while len(tet) < 5:
        if not _is_weekend(cursor):
            tet.append(cursor)
        cursor += timedelta(days=1)
    days.update(tet)
    return frozenset(d for d in days if d.year == year)


def holiday_source(year: int) -> str:
    """``"official"`` if ``year`` uses an announced exchange list, else ``"computed"``."""
    return "official" if year in OFFICIAL_HOLIDAYS else "computed"


def vn_holidays(year: int) -> frozenset[date]:
    """Weekday trading closures of ``year`` (official list when known, baseline otherwise)."""
    if year in OFFICIAL_HOLIDAYS:
        return frozenset(OFFICIAL_HOLIDAYS[year])
    return computed_holidays(year)


@lru_cache(maxsize=64)
def _holidays_cached(year: int) -> frozenset[date]:
    return vn_holidays(year)


def vn_is_holiday(day: date) -> bool:
    """True if the exchanges are closed on the weekday ``day`` by holiday."""
    return day in _holidays_cached(day.year)


def vn_trading_calendar(name: str, sessions: Iterable[Session]) -> TradingCalendar:
    """A Monday-Friday calendar in Asia/Ho_Chi_Minh with the Vietnamese holiday list."""
    return TradingCalendar(
        name,
        ZoneInfo(TZ_NAME),
        sessions,
        weekmask=(0, 1, 2, 3, 4),
        holiday_rule=vn_is_holiday,
    )
