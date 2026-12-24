"""Calendar-aware scheduling: date rules, time rules and bar-time evaluation.

A :class:`DateRule` selects trading days from a trading calendar (a
:class:`~vietquant.markets.base.TradingCalendar`, so Tet and the national holidays of
``vn.hose`` are real closures); a :class:`TimeRule` selects times within a trading day's
sessions; a :class:`Schedule` joins them and tells a strategy whether the interval between two
consecutive bars contains a scheduled event (:meth:`Schedule.fires`).  The days are the
calendar's *trade dates* (``trade_dates``), the dates of its daily bars: a CME Globex Sunday
evening or holiday session belongs to the next business day, so ``month_end()`` of April 2023
is Friday the 28th, not Sunday the 30th.

Date rules (factories below): :func:`every_day`, :func:`weekdays`, :func:`week_start`,
:func:`week_end`, :func:`month_start`, :func:`month_end`, :func:`quarter_start`,
:func:`quarter_end`, :func:`year_start`, :func:`year_end`, :func:`on`, :func:`day_of_month`.
Period rules count *trading days*: ``month_end(0)`` is the last trading day of each month,
``month_end(2)`` the third from last, ``month_start(1)`` the second trading day; a period with
too few trading days yields nothing.  Rules naming calendar dates (``on``, ``weekdays``,
``day_of_month``) take ``carry``: ``"next"`` / ``"previous"`` move a closed day to the next /
previous trading day, ``"skip"`` drops it.  Rules combine with ``|`` (union), ``&``
(intersection) and ``~`` (the other trading days).

Time rules: :func:`at`, :func:`after_open`, :func:`before_close`, :func:`every`; open and close
are the first start and last end of the day's sessions in the chosen phases (continuous trading
by default, so the HOSE call auctions are excluded unless ``phases`` says otherwise).

Not modelled: half-day closes beyond what the calendar's ``special`` sessions say; the
calendars' own limits (see ``docs/markets.md``).
"""

from __future__ import annotations

import bisect
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import TYPE_CHECKING, Any, Protocol

from vietquant.core.domain import from_ns, to_ns

if TYPE_CHECKING:
    from vietquant.markets.base import Phase

__all__ = [
    "DateRule",
    "Schedule",
    "TimeRule",
    "after_open",
    "at",
    "before_close",
    "date_rule_from",
    "day_of_month",
    "every",
    "every_day",
    "month_end",
    "month_start",
    "on",
    "quarter_end",
    "quarter_start",
    "resolve_calendar",
    "week_end",
    "week_start",
    "weekdays",
    "year_end",
    "year_start",
]

CARRY = ("next", "previous", "skip")
_WEEKDAY_NAMES = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


class CalendarLike(Protocol):
    """What the rules need from a calendar.  A calendar that also has ``is_trade_date`` and
    ``trade_dates`` (every :class:`~vietquant.markets.base.TradingCalendar`) is read by those;
    one without them has its trading days as trade dates."""

    tz: tzinfo

    def is_trading_day(self, day: date) -> bool: ...

    def trading_days(self, start: date, end: date) -> list[date]: ...


def _is_trade_date(calendar: CalendarLike, day: date) -> bool:
    test = getattr(calendar, "is_trade_date", None)
    return calendar.is_trading_day(day) if test is None else test(day)


def _trade_dates(calendar: CalendarLike, start: date, end: date) -> list[date]:
    dates = getattr(calendar, "trade_dates", None)
    return calendar.trading_days(start, end) if dates is None else dates(start, end)


def resolve_calendar(spec: object = None) -> Any:
    """A calendar from ``None`` / ``"weekdays"`` (Monday-Friday, no holidays, UTC), ``"always"``
    (every day), a market id such as ``"vn.hose"``, or a calendar object (returned as is)."""
    from vietquant.markets.base import TradingCalendar

    if spec is None or spec == "weekdays":
        return TradingCalendar("weekdays", UTC, ())
    if spec == "always":
        return TradingCalendar("always", UTC, (), weekmask=range(7))
    if isinstance(spec, str):
        from vietquant.markets import get_market

        return get_market(spec).calendar
    if hasattr(spec, "is_trading_day") and hasattr(spec, "trading_days"):
        return spec
    raise ValueError("calendar must be None, 'weekdays', 'always', a market id or a calendar")


def _check_carry(carry: str) -> str:
    if carry not in CARRY:
        raise ValueError(f"carry must be one of {CARRY}")
    return carry


def _carry(day: date, calendar: CalendarLike, carry: str) -> date | None:
    if _is_trade_date(calendar, day):
        return day
    if carry == "skip":
        return None
    step = timedelta(days=1 if carry == "next" else -1)
    for _ in range(400):
        day += step
        if _is_trade_date(calendar, day):
            return day
    raise ValueError("no trading day found within 400 days")


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise ValueError(f"cannot read a date from {value!r}")


def _period_bounds(day: date, period: str) -> tuple[date, date]:
    if period == "week":
        first = day - timedelta(days=day.weekday())
        return first, first + timedelta(days=6)
    if period == "month":
        first = day.replace(day=1)
        nxt = (first + timedelta(days=32)).replace(day=1)
        return first, nxt - timedelta(days=1)
    if period == "quarter":
        month = 3 * ((day.month - 1) // 3) + 1
        first = date(day.year, month, 1)
        nxt = (first + timedelta(days=93)).replace(day=1)
        return first, nxt - timedelta(days=1)
    return date(day.year, 1, 1), date(day.year, 12, 31)


class DateRule(ABC):
    """Selects dates from a calendar.  Subclasses implement :meth:`dates`."""

    @abstractmethod
    def dates(self, start: date, end: date, calendar: CalendarLike) -> list[date]:
        """Sorted trading dates in ``[start, end]`` the rule selects."""

    def __or__(self, other: DateRule) -> DateRule:
        return _Combined("or", self, other)

    def __and__(self, other: DateRule) -> DateRule:
        return _Combined("and", self, other)

    def __invert__(self) -> DateRule:
        return _Combined("not", self, None)


@dataclass(frozen=True)
class _EveryDay(DateRule):
    def dates(self, start: date, end: date, calendar: CalendarLike) -> list[date]:
        return _trade_dates(calendar, start, end)


@dataclass(frozen=True)
class _Period(DateRule):
    period: str
    anchor: str
    n: int

    def dates(self, start: date, end: date, calendar: CalendarLike) -> list[date]:
        if end < start:
            return []
        lo = _period_bounds(start, self.period)[0]
        hi = _period_bounds(end, self.period)[1]
        out: list[date] = []
        group: list[date] = []
        key = None
        for day in [*_trade_dates(calendar, lo, hi), None]:
            k = None if day is None else _period_bounds(day, self.period)[0]
            if group and k != key:
                if len(group) > self.n:
                    pick = group[self.n] if self.anchor == "start" else group[-1 - self.n]
                    if start <= pick <= end:
                        out.append(pick)
                group = []
            if day is not None:
                group.append(day)
                key = k
        return out


@dataclass(frozen=True)
class _Weekdays(DateRule):
    days: frozenset[int]
    carry: str

    def dates(self, start: date, end: date, calendar: CalendarLike) -> list[date]:
        found: set[date] = set()
        day = start - timedelta(days=10)
        while day <= end + timedelta(days=10):
            if day.weekday() in self.days:
                hit = _carry(day, calendar, self.carry)
                if hit is not None and start <= hit <= end:
                    found.add(hit)
            day += timedelta(days=1)
        return sorted(found)


@dataclass(frozen=True)
class _DayOfMonth(DateRule):
    day: int
    carry: str

    def dates(self, start: date, end: date, calendar: CalendarLike) -> list[date]:
        found: set[date] = set()
        month = (start - timedelta(days=40)).replace(day=1)
        while month <= end + timedelta(days=40):
            last = _period_bounds(month, "month")[1]
            nominal = month.replace(day=min(self.day, last.day))
            hit = _carry(nominal, calendar, self.carry)
            if hit is not None and start <= hit <= end:
                found.add(hit)
            month = last + timedelta(days=1)
        return sorted(found)


@dataclass(frozen=True)
class _On(DateRule):
    chosen: tuple[date, ...]
    carry: str

    def dates(self, start: date, end: date, calendar: CalendarLike) -> list[date]:
        found = set()
        for day in self.chosen:
            hit = _carry(day, calendar, self.carry)
            if hit is not None and start <= hit <= end:
                found.add(hit)
        return sorted(found)


@dataclass(frozen=True)
class _Combined(DateRule):
    op: str
    left: DateRule
    right: DateRule | None

    def dates(self, start: date, end: date, calendar: CalendarLike) -> list[date]:
        a = set(self.left.dates(start, end, calendar))
        if self.op == "not":
            return sorted(set(_trade_dates(calendar, start, end)) - a)
        assert self.right is not None
        b = set(self.right.dates(start, end, calendar))
        return sorted(a | b if self.op == "or" else a & b)


def _offset(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("the day offset must be a nonnegative integer")
    return n


def every_day() -> DateRule:
    """Every trading day."""
    return _EveryDay()


def weekdays(*days: int | str, carry: str = "next") -> DateRule:
    """Given weekdays (``0``-``6`` from Monday, or ``"mon"``..``"sun"``); a closed day carries."""
    chosen = set()
    for d in days:
        if isinstance(d, str):
            if d.lower()[:3] not in _WEEKDAY_NAMES:
                raise ValueError(f"unknown weekday {d!r}")
            chosen.add(_WEEKDAY_NAMES[d.lower()[:3]])
        elif isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= 6:
            chosen.add(d)
        else:
            raise ValueError(f"unknown weekday {d!r}")
    if not chosen:
        raise ValueError("give at least one weekday")
    return _Weekdays(frozenset(chosen), _check_carry(carry))


def week_start(n: int = 0) -> DateRule:
    """The ``n``-th (0-based) trading day of each ISO week."""
    return _Period("week", "start", _offset(n))


def week_end(n: int = 0) -> DateRule:
    """The ``n``-th trading day from the end of each ISO week (0 = the last)."""
    return _Period("week", "end", _offset(n))


def month_start(n: int = 0) -> DateRule:
    """The ``n``-th (0-based) trading day of each month."""
    return _Period("month", "start", _offset(n))


def month_end(n: int = 0) -> DateRule:
    """The ``n``-th trading day from the end of each month (0 = the last)."""
    return _Period("month", "end", _offset(n))


def quarter_start(n: int = 0) -> DateRule:
    """The ``n``-th trading day of each calendar quarter."""
    return _Period("quarter", "start", _offset(n))


def quarter_end(n: int = 0) -> DateRule:
    """The ``n``-th trading day from the end of each calendar quarter."""
    return _Period("quarter", "end", _offset(n))


def year_start(n: int = 0) -> DateRule:
    """The ``n``-th trading day of each year."""
    return _Period("year", "start", _offset(n))


def year_end(n: int = 0) -> DateRule:
    """The ``n``-th trading day from the end of each year."""
    return _Period("year", "end", _offset(n))


def on(*dates: object, carry: str = "next") -> DateRule:
    """Explicit dates (``date``, ``datetime`` or ISO strings); a closed day carries."""
    if not dates:
        raise ValueError("give at least one date")
    return _On(tuple(sorted({_as_date(d) for d in dates})), _check_carry(carry))


def day_of_month(day: int, carry: str = "next") -> DateRule:
    """Calendar day ``day`` of each month (clipped to the month's last day); closed days carry."""
    if isinstance(day, bool) or not isinstance(day, int) or not 1 <= day <= 31:
        raise ValueError("day must be an integer in 1..31")
    return _DayOfMonth(day, _check_carry(carry))


_FREQ = {"D": "every_day", "W": "week", "M": "month", "Q": "quarter", "Y": "year", "A": "year"}


def date_rule_from(spec: object) -> DateRule:
    """Build a rule from a JSON-friendly spec.

    * a :class:`DateRule` (returned as is);
    * ``"D"`` / ``"W"`` / ``"M"`` / ``"Q"`` / ``"Y"`` (the period's last trading day) or a name
      such as ``"month_end"``, ``"week_start"``, ``"every_day"``;
    * ``{"every": "M", "anchor": "last" | "first", "offset": 0}``;
    * ``{"on": ["2025-01-31", ...], "carry": "next"}``;
    * ``{"weekdays": ["mon", "fri"], "carry": "next"}`` and ``{"day_of_month": 15}``.
    """
    if isinstance(spec, DateRule):
        return spec
    if isinstance(spec, str):
        return date_rule_from({"every": spec})
    if not isinstance(spec, Mapping):
        raise ValueError("a date rule is a name, a mapping or a DateRule")
    if "on" in spec:
        return on(*spec["on"], carry=spec.get("carry", "next"))
    if "weekdays" in spec:
        return weekdays(*spec["weekdays"], carry=spec.get("carry", "next"))
    if "day_of_month" in spec:
        return day_of_month(spec["day_of_month"], spec.get("carry", "next"))
    name = spec.get("every")
    if not isinstance(name, str):
        raise ValueError("a date rule needs 'every', 'on', 'weekdays' or 'day_of_month'")
    anchor = spec.get("anchor", "last")
    if anchor not in ("first", "last"):
        raise ValueError("anchor must be 'first' or 'last'")
    offset = spec.get("offset", 0)
    if name in ("every_day", "D"):
        return every_day()
    named = {
        "week_start": week_start, "week_end": week_end, "month_start": month_start,
        "month_end": month_end, "quarter_start": quarter_start, "quarter_end": quarter_end,
        "year_start": year_start, "year_end": year_end,
    }  # fmt: skip
    if name in named:
        return named[name](offset)
    if name in _FREQ and _FREQ[name] != "every_day":
        period = _FREQ[name]
        return _Period(period, "start" if anchor == "first" else "end", _offset(offset))
    raise ValueError(f"unknown date rule {name!r}")


# ----------------------------------------------------------------------------------------
# Time rules
# ----------------------------------------------------------------------------------------


def _parse_time(value: object) -> time:
    if isinstance(value, time):
        return value
    if isinstance(value, str):
        return time.fromisoformat(value)
    raise ValueError(f"cannot read a time of day from {value!r}")


def _dated_sessions(day: date, calendar: Any) -> list[tuple[date, Any]]:
    """The sessions of trade date ``day`` with their calendar dates: a Globex Monday starts with
    Sunday's evening (``TradingCalendar.trade_date_sessions``); a calendar object without trade
    dates has the sessions of the day itself."""
    dated = getattr(calendar, "trade_date_sessions", None)
    return [(day, s) for s in calendar.sessions(day)] if dated is None else dated(day)


def _instant(day: date, clock: time, tz: tzinfo) -> datetime:
    """The UTC instant at which the clock of ``tz`` first reads ``clock`` on ``day``: the first
    of the two on the autumn change, and the change itself for a time the spring change skips
    (02:30 on a day that jumps from 02:00 to 03:00 is the jump, 03:00 summer time)."""
    local = datetime.combine(day, clock, tz)
    instant = local.astimezone(UTC)
    if local.utcoffset() == local.replace(fold=1).utcoffset():  # no clock change at this time
        return instant
    wall = local.replace(tzinfo=None)
    if instant.astimezone(tz).replace(tzinfo=None) == wall:  # the first of a repeated time
        return instant
    # skipped: the clock reads earlier at the later offset's reading, later at the earlier one's
    lo, hi = to_ns(local.replace(fold=1)), to_ns(instant)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if from_ns(mid).astimezone(tz).replace(tzinfo=None) >= wall:
            hi = mid
        else:
            lo = mid
    return from_ns(hi).astimezone(UTC)


def _spans(
    dated: list[tuple[date, Any]], tz: tzinfo, phases: tuple[Phase, ...] | None
) -> list[tuple[datetime, datetime]]:
    """The sessions as UTC ``(start, end)`` instants (an end of ``time.max`` is 24:00)."""
    return [
        (
            _instant(d, s.start, tz),
            _instant(d + timedelta(days=1), time.min, tz)
            if s.end == time.max
            else _instant(d, s.end, tz),
        )
        for d, s in dated
        if phases is None or s.phase in phases
    ]


def _session_spans(
    day: date, calendar: Any, phases: tuple[Phase, ...] | None
) -> list[tuple[datetime, datetime]]:
    return _spans(_dated_sessions(day, calendar), calendar.tz, phases)


def _continuous() -> tuple[Phase, ...]:
    from vietquant.markets.base import Phase

    return (Phase.CONTINUOUS,)


class TimeRule(ABC):
    """Selects aware datetimes within one trading day: the sessions of a trade date, which on
    Globex begin the evening before.  Offsets in minutes are elapsed time (the hour a clock
    change adds or skips counts once), and the times come back in the calendar's zone."""

    @abstractmethod
    def times(self, day: date, calendar: CalendarLike) -> list[datetime]:
        """Sorted event times of ``day`` (empty if the day is closed)."""


@dataclass(frozen=True)
class _At(TimeRule):
    when: time
    phases: tuple[Phase, ...] | None

    def times(self, day: date, calendar: Any) -> list[datetime]:
        dated = _dated_sessions(day, calendar)
        if not dated:
            return []
        tz = calendar.tz
        (first, _), (_, last) = _spans(dated[:1], tz, None)[0], _spans(dated[-1:], tz, None)[0]
        # the clock time on each calendar date of the trading day that falls inside it (Sunday
        # 18:00 for a Globex Monday), else on the trade date itself (a time outside the sessions)
        moments = [
            m
            for d in sorted({d for d, _ in dated})
            if first <= (m := _instant(d, self.when, tz)) < last
        ] or [_instant(day, self.when, tz)]
        if self.phases is not None:
            spans = _spans(dated, tz, self.phases)
            moments = [m for m in moments if any(a <= m < b for a, b in spans)]
        return [m.astimezone(tz) for m in moments]


@dataclass(frozen=True)
class _FromOpen(TimeRule):
    minutes: float
    phases: tuple[Phase, ...]

    def times(self, day: date, calendar: Any) -> list[datetime]:
        spans = _session_spans(day, calendar, self.phases)
        if not spans:
            return []
        moment = spans[0][0] + timedelta(minutes=self.minutes)
        return [moment.astimezone(calendar.tz)] if any(a <= moment < b for a, b in spans) else []


@dataclass(frozen=True)
class _BeforeClose(TimeRule):
    minutes: float
    phases: tuple[Phase, ...]

    def times(self, day: date, calendar: Any) -> list[datetime]:
        spans = _session_spans(day, calendar, self.phases)
        if not spans:
            return []
        moment = spans[-1][1] - timedelta(minutes=self.minutes)
        return [moment.astimezone(calendar.tz)] if any(a <= moment <= b for a, b in spans) else []


@dataclass(frozen=True)
class _Every(TimeRule):
    minutes: float
    phases: tuple[Phase, ...]

    def times(self, day: date, calendar: Any) -> list[datetime]:
        spans = _session_spans(day, calendar, self.phases)
        if not spans:
            return []
        out = []
        tz = calendar.tz
        moment, close = spans[0][0], spans[-1][1]
        while moment < close:
            if any(a <= moment < b for a, b in spans):
                out.append(moment.astimezone(tz))
            moment += timedelta(minutes=self.minutes)
        return out


def at(when: time | str, *, phases: Sequence[Phase] | None = None) -> TimeRule:
    """A fixed local time (``"14:30"``); with ``phases`` only if it falls in such a session."""
    return _At(_parse_time(when), None if phases is None else tuple(phases))


def after_open(minutes: float = 0, *, phases: Sequence[Phase] | None = None) -> TimeRule:
    """``minutes`` after the first session start (continuous trading by default)."""
    if not minutes >= 0:
        raise ValueError("minutes must be nonnegative")
    return _FromOpen(float(minutes), tuple(phases) if phases else _continuous())


def before_close(minutes: float = 0, *, phases: Sequence[Phase] | None = None) -> TimeRule:
    """``minutes`` before the last session end (continuous trading by default)."""
    if not minutes >= 0:
        raise ValueError("minutes must be nonnegative")
    return _BeforeClose(float(minutes), tuple(phases) if phases else _continuous())


def every(minutes: float, *, phases: Sequence[Phase] | None = None) -> TimeRule:
    """Every ``minutes`` on a grid anchored at the open, only inside open sessions (so a lunch
    break has no events)."""
    if not minutes > 0:
        raise ValueError("minutes must be positive")
    return _Every(float(minutes), tuple(phases) if phases else _continuous())


# ----------------------------------------------------------------------------------------
# Schedule
# ----------------------------------------------------------------------------------------


@dataclass
class Schedule:
    """A date rule (default every trading day), an optional time rule and a calendar.

    ``fires(prev_ns, now_ns)`` is the bar-time test: ``True`` if an event lies in the interval
    after the previous bar up to and including this one.  Without a time rule an event is a whole
    trading day, due on the first bar whose local date reaches it (a rule date missing from the
    data fires on the next bar, and the first bar, with no previous one, fires only for its own
    date).  With a time rule the event is a datetime, due on the first bar closing at or after it;
    the times of a trade date lie in its sessions, so on Globex those of Monday start on Sunday
    evening.
    ``tz`` converts bar timestamps (default: the calendar's zone).
    """

    date_rule: DateRule = field(default_factory=every_day)
    time_rule: TimeRule | None = None
    calendar: Any = None
    tz: tzinfo | None = None

    def __post_init__(self) -> None:
        self.calendar = resolve_calendar(self.calendar)
        self._tz = self.tz or self.calendar.tz
        self._cache: dict[int, list[date]] = {}
        self._times: dict[date, list[int]] = {}  # time-rule events per scheduled date, UTC ns
        # events of the next trade date can come before it ends (Globex: Sunday evening)
        self._ahead = bool(getattr(self.calendar, "rolls_over", False))

    def _times_of(self, day: date) -> list[int]:
        got = self._times.get(day)
        if got is None:
            assert self.time_rule is not None
            got = self._times[day] = [to_ns(t) for t in self.time_rule.times(day, self.calendar)]
        return got

    def _year(self, year: int) -> list[date]:
        got = self._cache.get(year)
        if got is None:
            got = self._cache[year] = self.date_rule.dates(
                date(year, 1, 1), date(year, 12, 31), self.calendar
            )
        return got

    def dates(self, start: date, end: date) -> list[date]:
        """Scheduled trading dates in ``[start, end]``."""
        out: list[date] = []
        for year in range(start.year, end.year + 1):
            days = self._year(year)
            out.extend(days[bisect.bisect_left(days, start) : bisect.bisect_right(days, end)])
        return out

    def events(self, start: date, end: date) -> list[datetime] | list[date]:
        """Events in ``[start, end]``: datetimes with a time rule, else dates."""
        days = self.dates(start, end)
        if self.time_rule is None:
            return days
        return [t for d in days for t in self.time_rule.times(d, self.calendar)]

    def fires(self, prev_ns: int | None, now_ns: int) -> bool:
        """Whether an event lies in ``(prev, now]`` (see the class docstring)."""
        now = from_ns(now_ns).astimezone(self._tz)
        prev = None if prev_ns is None else from_ns(prev_ns).astimezone(self._tz)
        if self.time_rule is None:
            lo = now.date() if prev is None else prev.date() + timedelta(days=1)
            return bool(lo <= now.date() and self.dates(lo, now.date()))
        # instants compare in UTC: 01:30 before and after an autumn clock change are two times
        lo_ns = to_ns(_instant(now.date(), time.min, self._tz)) if prev_ns is None else prev_ns
        first = now.date() if prev is None else prev.date()
        hi = self.calendar.next_trade_date(now.date()) if self._ahead else now.date()
        for d in self.dates(first, hi):
            for t in self._times_of(d):
                if lo_ns < t <= now_ns:
                    return True
        return False

    def bar_indices(self, timestamps_ns: Iterable[int]) -> list[int]:
        """Indices of the bars on which the schedule fires, in order."""
        out = []
        prev: int | None = None
        for i, ts in enumerate(timestamps_ns):
            if self.fires(prev, ts):
                out.append(i)
            prev = ts
        return out
