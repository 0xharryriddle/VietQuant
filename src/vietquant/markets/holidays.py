"""Rule-based calendar arithmetic shared by the venue profiles (stdlib only).

Holidays are computed, never tabulated, so a calendar works for any year: Easter by the
anonymous Gregorian computus, "n-th weekday of a month" and "last weekday of a month" rules,
and weekend observance rules.  Weekdays use Python's numbering (Monday is 0).
"""

from __future__ import annotations

from datetime import date, timedelta

MONDAY, TUESDAY, WEDNESDAY, THURSDAY, FRIDAY, SATURDAY, SUNDAY = range(7)

#: Observance rules accepted by :func:`observed`.
OBSERVANCE_RULES = ("none", "nearest_workday", "sunday_to_monday", "saturday_to_friday")


def easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm, Meeus/Jones/Butcher).

    Valid for the Gregorian calendar, so ``year >= 1583``.  Good Friday is
    ``easter(year) - timedelta(days=2)``.
    """
    if year < 1583:
        raise ValueError("year must be 1583 or later (Gregorian calendar)")
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _check_weekday(weekday: int) -> None:
    if not 0 <= weekday <= 6:
        raise ValueError(f"weekday must be 0 (Monday) .. 6 (Sunday), got {weekday}")


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The ``n``-th (1-based) ``weekday`` of a month, e.g. the third Friday ``(.., 4, 3)``.

    Raises ``ValueError`` if the month has fewer than ``n`` such weekdays.
    """
    _check_weekday(weekday)
    if n < 1:
        raise ValueError("n must be at least 1; use last_weekday for the final one")
    first = date(year, month, 1)
    day = first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    if day.month != month:
        raise ValueError(f"{year}-{month:02d} has no occurrence number {n} of weekday {weekday}")
    return day


def last_weekday(year: int, month: int, weekday: int) -> date:
    """The last ``weekday`` of a month (Memorial Day is ``(year, 5, MONDAY)``)."""
    _check_weekday(weekday)
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def observed(day: date, rule: str) -> date:
    """The day a fixed-date holiday is observed under a weekend ``rule``.

    * ``"none"``: never moved.
    * ``"nearest_workday"``: Saturday to Friday, Sunday to Monday (US federal style).
    * ``"sunday_to_monday"``: Sunday to Monday; Saturday is left alone, so the holiday simply
      lapses (NYSE's rule for New Year's Day, which is not observed on the previous Friday).
    * ``"saturday_to_friday"``: Saturday to Friday only.
    """
    if rule not in OBSERVANCE_RULES:
        raise ValueError(f"unknown observance rule {rule!r}; choose from {OBSERVANCE_RULES}")
    weekday = day.weekday()
    if weekday == SATURDAY and rule in ("nearest_workday", "saturday_to_friday"):
        return day - timedelta(days=1)
    if weekday == SUNDAY and rule in ("nearest_workday", "sunday_to_monday"):
        return day + timedelta(days=1)
    return day
