"""Spot foreign exchange: a 24/5 market from Sunday 17:00 to Friday 17:00 New York time.

Model and sources (checked 2026-11-20):

* **Week representation**: the calendar contract has same-day sessions only (``start < end``,
  no wrap past midnight), so the week is stored per weekday in :class:`WeeklyCalendar`:
  Sunday 17:00-24:00, Monday-Thursday all day, Friday 00:00-17:00 (America/New_York, so
  daylight-saving changes move the UTC instants but not the local close), Saturday closed.
  The 17:00 New York roll is the common dealer/ECN convention for the weekly open and close,
  not a regulation; venues differ (verify with yours; the hours were not checked against a
  venue document).  Bank holidays are not modelled; liquidity thins around Christmas and
  New Year's Day but the market stays open.
* **Ticks**: the pip is 0.0001 (0.01 for JPY quotes) and most retail/ECN venues quote a
  fractional pip, so the default tick is 0.00001 and 0.001 for JPY-quoted pairs
  (:func:`pair`).  Some venues quote whole pips; pass ``tick``.
* **Size**: lot 1 unit of base currency, any integer multiple (``odd_lot_allowed``); standard
  / mini / micro lots are 100,000 / 10,000 / 1,000 units.
* **Settlement**: T+2 for most pairs and T+1 for USD/CAD (standard market convention; not
  checked against a venue document).  Use :func:`value_date`;
  ``TradingCalendar.add_trading_days`` would count the Sunday session as a day.  Currency
  holidays are ignored in value dates.
* **Fees**: none by default (spread-based market); costs belong in the spread or broker model.
  Leverage/margin is broker-specific and not set.
"""

from __future__ import annotations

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


class WeeklyCalendar(TradingCalendar):
    """A calendar whose intraday schedule differs by weekday (24/5 markets, Globex).

    ``by_weekday`` maps weekday (0 = Monday) to that day's sessions; its keys are the trading
    weekdays.  Holidays and ``special`` days behave as in :class:`TradingCalendar`.  The
    inherited ``regular`` attribute holds a mid-week day's sessions (for ``describe()``).
    """

    def __init__(
        self,
        name: str,
        tz: ZoneInfo,
        by_weekday: Mapping[int, Iterable[Session]],
        *,
        holidays: Iterable[date] = (),
        special: Mapping[date, Iterable[Session]] | None = None,
        holiday_rule=None,
    ) -> None:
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
        reference = schedule.get(2) or next(iter(schedule.values()))
        super().__init__(
            name,
            tz,
            reference,
            weekmask=schedule.keys(),
            holidays=holidays,
            special=special,
            holiday_rule=holiday_rule,
        )
        self.by_weekday = schedule

    def sessions(self, day: date) -> tuple[Session, ...]:
        if not self.is_trading_day(day):
            return ()
        if day in self.special:
            return self.special[day]
        return self.by_weekday[day.weekday()]


def calendar() -> WeeklyCalendar:
    full = (Session(Phase.CONTINUOUS, time(0, 0), END_OF_DAY),)
    return WeeklyCalendar(
        "FX",
        NEW_YORK,
        {
            SUNDAY: (Session(Phase.CONTINUOUS, time(17, 0), END_OF_DAY),),
            MONDAY: full,
            1: full,
            2: full,
            3: full,
            FRIDAY: (Session(Phase.CONTINUOUS, time(0, 0), time(17, 0)),),
        },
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
            "Settlement T+2 (T+1 for USD/CAD): use value_date(), not add_trading_days "
            "(the Sunday session is a trading day).  Currency holidays are not modelled.",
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
