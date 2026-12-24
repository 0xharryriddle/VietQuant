"""Spot foreign exchange: a 24/5 market from Sunday 17:00 to Friday 17:00 New York time.

Model and sources (checked 2026-11-20):

* **Week representation**: the calendar contract has same-day sessions only (``start < end``,
  no wrap past midnight), so the week is stored per weekday in :class:`WeeklyCalendar`:
  Sunday 17:00-24:00, Monday-Thursday all day, Friday 00:00-17:00 (America/New_York, so
  daylight-saving changes move the UTC instants but not the local close), Saturday closed.
  The 17:00 New York roll is the common dealer/ECN convention for the weekly open and close,
  not a regulation; venues differ (verify with yours; the hours were not checked against a
  venue document).  Trading after 17:00 belongs to the next trade date (``next_day``), so the
  trade dates are Monday to Friday.  Bank holidays are not modelled; liquidity thins around
  Christmas and New Year's Day but the market stays open.
* **Ticks**: the pip is 0.0001 (0.01 for JPY quotes) and most retail/ECN venues quote a
  fractional pip, so the default tick is 0.00001 and 0.001 for JPY-quoted pairs
  (:func:`pair`).  Some venues quote whole pips; pass ``tick``.
* **Size**: lot 1 unit of base currency, any integer multiple (``odd_lot_allowed``); standard
  / mini / micro lots are 100,000 / 10,000 / 1,000 units.
* **Settlement**: T+2 for most pairs and T+1 for USD/CAD (standard market convention; not
  checked against a venue document).  :func:`value_date` and
  ``TradingCalendar.add_trade_dates`` give the same date (``add_trading_days`` would count the
  Sunday session as a day).  Currency holidays are ignored in value dates.
* **Fees**: none by default (spread-based market); costs belong in the spread or broker model.
  Leverage/margin is broker-specific and not set.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Mapping
from datetime import date, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from vietquant.markets.base import MarketRules, Phase, Session, TickLadder, TradingCalendar
from vietquant.markets.holidays import FRIDAY, MONDAY, SATURDAY, SUNDAY

NEW_YORK = ZoneInfo("America/New_York")
#: Last representable instant of a day; the calendar contract has no 24:00.
END_OF_DAY = time(23, 59, 59, 999999)

DEFAULT_TICK = Decimal("0.00001")
JPY_TICK = Decimal("0.001")
#: Pairs whose value date is T+1 (market convention).
T1_PAIRS = frozenset({("USD", "CAD")})


def _week(name: str, by_weekday: Mapping[int, Iterable[Session]]) -> dict[int, tuple[Session, ...]]:
    if not by_weekday:
        raise ValueError(f"{name}: by_weekday must not be empty")
    schedule: dict[int, tuple[Session, ...]] = {}
    for weekday, sessions in by_weekday.items():
        ordered = tuple(sorted(sessions, key=lambda s: s.start))
        if not ordered:
            raise ValueError(f"{name}: weekday {weekday} has no sessions; omit it instead")
        for a, b in zip(ordered, ordered[1:], strict=False):
            if b.start < a.end:
                raise ValueError(f"{name}: sessions overlap on weekday {weekday}")
        schedule[weekday] = ordered
    return schedule


class WeeklyCalendar(TradingCalendar):
    """A calendar whose intraday schedule differs by weekday (24/5 markets, Globex).

    ``by_weekday`` maps weekday (0 = Monday) to that day's sessions; its keys are the trading
    weekdays.  ``changes`` lists later weeks as ``(first day, by_weekday)`` pairs in date order:
    each week is in force from its first day until the next one starts (an hours change).
    Holidays and ``special`` days behave as in :class:`TradingCalendar`.  The ``by_weekday``
    attribute, the inherited ``weekmask`` and ``regular`` (a mid-week day's sessions, for
    ``describe()``) describe the week in force since the last change.
    """

    def __init__(
        self,
        name: str,
        tz: ZoneInfo,
        by_weekday: Mapping[int, Iterable[Session]],
        *,
        changes: Iterable[tuple[date, Mapping[int, Iterable[Session]]]] = (),
        holidays: Iterable[date] = (),
        special: Mapping[date, Iterable[Session]] | None = None,
    ) -> None:
        weeks = [_week(name, by_weekday)]
        starts: list[date] = []
        for first, week in changes:
            if starts and not first > starts[-1]:
                raise ValueError(f"{name}: changes must be in increasing date order")
            starts.append(first)
            weeks.append(_week(name, week))
        current = weeks[-1]
        super().__init__(
            name,
            tz,
            current.get(2) or next(iter(current.values())),
            weekmask=current.keys(),
            holidays=holidays,
            special=special,
        )
        self.by_weekday = current
        self._starts = tuple(starts)
        self._weeks = tuple(weeks)
        self._last = starts[-1] if starts else date.min  # the week from here on is ``current``
        self._rolls = self._rolls or any(
            s.next_day for week in weeks for sessions in week.values() for s in sessions
        )

    def _week_at(self, day: date) -> dict[int, tuple[Session, ...]]:
        return self._weeks[bisect_right(self._starts, day)]

    def is_trading_day(self, day: date) -> bool:
        if day < self._last:
            return day.weekday() in self._week_at(day) and day not in self.holidays
        return day.weekday() in self.weekmask and day not in self.holidays

    def sessions(self, day: date) -> tuple[Session, ...]:
        regular = (self.by_weekday if day >= self._last else self._week_at(day)).get(day.weekday())
        if regular is None or day in self.holidays:
            return ()
        return self.special.get(day, regular)


def calendar() -> WeeklyCalendar:
    day = Session(Phase.CONTINUOUS, time(0, 0), time(17, 0))
    evening = Session(Phase.CONTINUOUS, time(17, 0), END_OF_DAY, next_day=True)
    full = (day, evening)
    return WeeklyCalendar(
        "FX",
        NEW_YORK,
        {SUNDAY: (evening,), MONDAY: full, 1: full, 2: full, 3: full, FRIDAY: (day,)},
    )


def _split(symbol: str) -> tuple[str, str]:
    cleaned = symbol.strip().upper().replace("/", "").replace("_", "").replace("-", "")
    if len(cleaned) != 6 or not cleaned.isalpha():
        raise ValueError(f"fx pair {symbol!r} must be two 3-letter currency codes, e.g. EUR/USD")
    return cleaned[:3], cleaned[3:]


def settlement_days_for(symbol: str) -> int:
    """Spot value-date offset in business days: 1 for USD/CAD, otherwise 2."""
    return 1 if _split(symbol) in T1_PAIRS else 2


def pair(symbol: str, *, tick: Decimal | str | None = None) -> MarketRules:
    """Rules for one pair such as ``"EUR/USD"``: 0.001 tick for JPY quotes (0.00001 otherwise,
    or ``tick``), T+1 for USD/CAD.  The id is ``fx.spot.eurusd``; the profile is not registered."""
    base, quote = _split(symbol)
    if tick is None:
        chosen = JPY_TICK if quote == "JPY" else DEFAULT_TICK
    else:
        if isinstance(tick, float):
            raise TypeError("tick must be a Decimal or str, not float")
        chosen = Decimal(tick)
    return _rules(
        f"fx.spot.{base.lower()}{quote.lower()}",
        f"FX spot {base}/{quote}",
        quote,
        chosen,
        settlement_days_for(symbol),
    )


def _rules(id_: str, name: str, currency: str, tick: Decimal, settlement: int) -> MarketRules:
    return MarketRules(
        id=id_,
        name=name,
        currency=currency,
        calendar=calendar(),
        ticks=TickLadder.flat(tick),
        lot_size=Decimal(1),
        odd_lot_allowed=True,
        band=None,
        settlement_days=settlement,
        sell_unsettled=True,
        allow_short=True,
        notes=(
            "Open Sunday 17:00 to Friday 17:00 America/New_York, represented per weekday by "
            "WeeklyCalendar (sessions cannot cross midnight in the calendar contract).",
            "Tick 0.00001 (fractional pip); 0.001 for JPY quotes via pair(). 1 pip = 0.0001 "
            "(0.01 JPY).",
            "Lot 1 base unit; standard/mini/micro lots are 100,000/10,000/1,000 units.",
            "Settlement T+2 (T+1 for USD/CAD): value_date() or calendar.add_trade_dates(), not "
            "add_trading_days (the Sunday session is a trading day).  Currency holidays are not "
            "modelled.",
        ),
    )


def spot() -> MarketRules:
    """The generic ``fx.spot`` profile (tick 0.00001, T+2, quote currency USD)."""
    return _rules("fx.spot", "FX spot", "USD", DEFAULT_TICK, 2)


def value_date(trade_date: date, settlement_days: int = 2) -> date:
    """Spot value date: ``settlement_days`` Monday-Friday business days after the trade date.

    A trade in the Sunday-evening session belongs to Monday.  Saturday is rejected.  Currency
    holidays are ignored.
    """
    if settlement_days < 0:
        raise ValueError("settlement_days must be nonnegative")
    day = trade_date
    if day.weekday() == SATURDAY:
        raise ValueError(f"{trade_date} is a Saturday: the FX market is closed")
    if day.weekday() == SUNDAY:
        day += timedelta(days=1)
    for _ in range(settlement_days):
        day += timedelta(days=1)
        while day.weekday() >= SATURDAY:
            day += timedelta(days=1)
    return day
