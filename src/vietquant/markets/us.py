"""US equities (NYSE / Nasdaq / NYSE Arca) as one ``us.equity`` profile.

Model and sources (checked 2026-11-20):

* **Holidays** are computed by rule from the NYSE calendar
  (https://www.nyse.com/trade/hours-calendars, which lists 2026-2028 and matches the rules
  below): New Year's Day (Sunday moves to Monday, Saturday is *not* observed on the Friday),
  Martin Luther King Jr. Day (3rd Monday of January), Washington's Birthday (3rd Monday of
  February), Good Friday (Easter - 2 days), Memorial Day (last Monday of May), Juneteenth (from
  2022; Saturday to Friday, Sunday to Monday), Independence Day and Christmas (same observance),
  Labor Day (1st Monday of September), Thanksgiving (4th Thursday of November).  Unscheduled
  closures that the rules cannot predict are listed explicitly in ``UNSCHEDULED_CLOSURES``.
* **Early closes** (13:00 ET, extended hours to 17:00) are ``special`` days: the day after
  Thanksgiving, December 24 and July 3 when they are trading weekdays (NYSE page footnotes for
  2026-2028).  Rule years are generated for 2000-2100; pre-2013 early-close practice differed.
* **Phases** (Eastern time), a deliberate simplification of the venues' order-entry cutoffs:
  ``PRE_OPEN`` 04:00-09:29 (NYSE Arca early session opens 04:00; this is extended-hours, so the
  engine does not match here: conservative), ``OPENING_AUCTION`` 09:29-09:30 (MOO/LOO
  cancellation cutoff 09:29, uncross at 09:30), ``CONTINUOUS`` 09:30-15:50,
  ``CLOSING_AUCTION`` 15:50-16:00 (NYSE closing imbalance period; the real market keeps
  trading continuously until 16:00 and uncrosses at 16:00), ``POST_CLOSE`` 16:00-20:00 (late
  trading session, NYSE Arca/American/National/Texas).  Early-close days shift the regular
  close to 13:00 and the late session to 17:00.
* **Ticks**: Regulation NMS Rule 612 (17 CFR 242.612): $0.01 at or above $1.00, $0.0001
  below.  The 2024 amendment adding a $0.005 tick for tight-spread stocks and a $0.001 tick
  for sub-dollar quotes is exempted until the first business day of November 2027
  (SEC Release 34-105656, 2026-06-11), so it is *not* modelled.
* **Settlement**: T+1 since 2024-05-28 (SEC Rule 15c6-1 as amended).  The profile is the
  current rule; earlier dates settled T+2 (T+3 before 2017-09-05).
* **Fees** (defaults; brokers differ): SEC Section 31 fee is $20.60 per $1 million of sales
  from 2026-04-04 (FINRA Information Notice 3/17/26; SEC FY2026 advisory 2026-02-27), i.e.
  0.206 bps as ``sell_tax_bps``.  The FINRA Trading Activity Fee is $0.000195 per share sold
  (max $9.79 per trade) in 2026 and 2027-2028 (FINRA By-Laws Schedule A s.1) but is set to $0
  from 2026-10-01 to 2026-12-31 (SR-FINRA-2026-021); it is per share, which
  ``FeeSchedule`` cannot express, so it is documented here rather than charged.  Commission
  is 0 (zero-commission retail default).
* **Not enforced** (notes only): Limit Up-Limit Down bands (5%/10% of a rolling reference
  price, wider at the open and close), market-wide circuit breakers (7%/13%/20% S&P 500
  declines), the short-sale locate/Reg SHO uptick rule, pattern-day-trader limits.

Limits: no ADRs/OTC specifics, no halts, no half-day auctions for non-listed venues.
"""

from __future__ import annotations

from datetime import date, time, timedelta
from decimal import Decimal
from functools import cache
from zoneinfo import ZoneInfo

from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    Phase,
    Session,
    TickLadder,
    TradingCalendar,
)
from vietquant.markets.holidays import (
    FRIDAY,
    MONDAY,
    THURSDAY,
    easter,
    last_weekday,
    nth_weekday,
    observed,
)

NEW_YORK = ZoneInfo("America/New_York")

#: Closures no rule predicts (sources: NYSE announcements).  September 11 attacks (2001-09-11
#: to 09-14), Hurricane Sandy (2012-10-29/30), national day of mourning for President George
#: H. W. Bush (2018-12-05) and for President Carter (2025-01-09), and the national days of mourning
#: for President Reagan (2004-06-11) and President Ford (2007-01-02).
UNSCHEDULED_CLOSURES = frozenset(
    {
        date(2001, 9, 11),
        date(2001, 9, 12),
        date(2001, 9, 13),
        date(2001, 9, 14),
        date(2012, 10, 29),
        date(2012, 10, 30),
        date(2004, 6, 11),
        date(2007, 1, 2),
        date(2018, 12, 5),
        date(2025, 1, 9),
    }
)

#: Early closes the rules above do not predict (NYSE announcements): the Friday after July 4th
#: 2002 and the day after Christmas 2003 closed at 13:00; Wednesday 2002-07-03 was a full day.
_IRREGULAR_EARLY = {
    date(2002, 7, 5): "Day after Independence Day",
    date(2003, 12, 26): "Day after Christmas",
}
_NOT_EARLY = frozenset({date(2002, 7, 3)})

#: First year Juneteenth is an NYSE holiday (announced 2021-06; first closure 2022-06-20).
JUNETEENTH_FIRST_YEAR = 2022
#: Years for which early-close ``special`` days are generated.
RULE_YEARS = range(2000, 2101)

REGULAR_SESSIONS = (
    Session(Phase.PRE_OPEN, time(4, 0), time(9, 29)),
    Session(Phase.OPENING_AUCTION, time(9, 29), time(9, 30)),
    Session(Phase.CONTINUOUS, time(9, 30), time(15, 50)),
    Session(Phase.CLOSING_AUCTION, time(15, 50), time(16, 0)),
    Session(Phase.POST_CLOSE, time(16, 0), time(20, 0)),
)
EARLY_CLOSE_SESSIONS = (
    Session(Phase.PRE_OPEN, time(4, 0), time(9, 29)),
    Session(Phase.OPENING_AUCTION, time(9, 29), time(9, 30)),
    Session(Phase.CONTINUOUS, time(9, 30), time(12, 50)),
    Session(Phase.CLOSING_AUCTION, time(12, 50), time(13, 0)),
    Session(Phase.POST_CLOSE, time(13, 0), time(17, 0)),
)

ORDER_TYPES = ("MOO", "MOC", "LOO", "LOC")


@cache
def nyse_holidays(year: int) -> dict[date, str]:
    """Full-day NYSE closures of one calendar year, ``{date: name}`` (weekday closures only
    matter; a Saturday New Year's Day appears on the Saturday and so closes nothing)."""
    out: dict[date, str] = {
        observed(date(year, 1, 1), "sunday_to_monday"): "New Year's Day",
        nth_weekday(year, 1, MONDAY, 3): "Martin Luther King Jr. Day",
        nth_weekday(year, 2, MONDAY, 3): "Washington's Birthday",
        easter(year) - timedelta(days=2): "Good Friday",
        last_weekday(year, 5, MONDAY): "Memorial Day",
        observed(date(year, 7, 4), "nearest_workday"): "Independence Day",
        nth_weekday(year, 9, MONDAY, 1): "Labor Day",
        nth_weekday(year, 11, THURSDAY, 4): "Thanksgiving Day",
        observed(date(year, 12, 25), "nearest_workday"): "Christmas Day",
    }
    if year >= JUNETEENTH_FIRST_YEAR:
        out[observed(date(year, 6, 19), "nearest_workday")] = "Juneteenth"
    return out


def is_nyse_holiday(day: date) -> bool:
    return day in nyse_holidays(day.year) or day in UNSCHEDULED_CLOSURES


def nyse_early_closes(year: int) -> dict[date, str]:
    """13:00 ET closes of one year, ``{date: reason}``: the day after Thanksgiving, December 24
    and July 3, each only when it is a trading weekday."""
    candidates = {
        nth_weekday(year, 11, THURSDAY, 4) + timedelta(days=1): "Day after Thanksgiving",
        date(year, 12, 24): "Christmas Eve",
        date(year, 7, 3): "Day before Independence Day",
    }
    out = {
        d: why for d, why in candidates.items() if d.weekday() <= FRIDAY and not is_nyse_holiday(d)
    }
    for gone in _NOT_EARLY.intersection(out):
        del out[gone]
    out.update(d_why for d_why in _IRREGULAR_EARLY.items() if d_why[0].year == year)
    return out


def calendar() -> TradingCalendar:
    special = {d: EARLY_CLOSE_SESSIONS for year in RULE_YEARS for d in nyse_early_closes(year)}
    return TradingCalendar(
        "NYSE",
        NEW_YORK,
        REGULAR_SESSIONS,
        holidays=UNSCHEDULED_CLOSURES,
        special=special,
        holiday_rule=lambda d: d in nyse_holidays(d.year),
    )


def equity() -> MarketRules:
    """The ``us.equity`` profile."""
    return MarketRules(
        id="us.equity",
        name="US equities (NYSE / Nasdaq)",
        currency="USD",
        calendar=calendar(),
        ticks=TickLadder(((Decimal(0), Decimal("0.0001")), (Decimal(1), Decimal("0.01")))),
        lot_size=Decimal(1),
        odd_lot_allowed=True,
        band=None,
        settlement_days=1,
        sell_unsettled=True,
        allow_short=True,
        fees=FeeSchedule(commission_bps=Decimal(0), sell_tax_bps=Decimal("0.206")),
        order_types=ORDER_TYPES,
        notes=(
            "Tick: Reg NMS Rule 612, $0.01 at or above $1.00, $0.0001 below; the half-penny "
            "amendment is exempted until 2027-11-01 (SEC Release 34-105656).",
            "Settlement T+1 since 2024-05-28 (SEC Rule 15c6-1).",
            "sell_tax_bps is the SEC Section 31 fee, $20.60 per $1M of sales from 2026-04-04 "
            "(FINRA Information Notice 3/17/26); the rate is reset by the SEC each fiscal year.",
            "FINRA TAF, not charged by FeeSchedule: $0.000195 per share sold, max $9.79 per "
            "trade (FINRA By-Laws Schedule A); $0 from 2026-10-01 to 2026-12-31.",
            "Phases: pre-open 04:00-09:29, opening auction 09:29-09:30, continuous 09:30-15:50, "
            "closing auction 15:50-16:00 (imbalance period; real continuous trading continues "
            "to 16:00), after-hours 16:00-20:00 ET; early closes 13:00 with after-hours to 17:00.",
            "Not enforced: Limit Up-Limit Down bands, market-wide circuit breakers "
            "(7%/13%/20% S&P 500 decline), short-sale locates, pattern-day-trader limits.",
            "Source: https://www.nyse.com/trade/hours-calendars",
        ),
    )
