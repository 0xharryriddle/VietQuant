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
  current rule; :func:`equity_rulebook` (``get_rulebook("us.equity")``) dates the cycle by trade
  date: T+3 from 1995-06-07, T+2 from 2017-09-05, T+1 from 2024-05-28 (sources in
  :data:`HISTORY_SOURCES`, read 2026-12-18), and refuses earlier dates.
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

from dataclasses import replace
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
from vietquant.markets.rulebook import Rulebook, RuleVersion

NEW_YORK = ZoneInfo("America/New_York")

#: Where the dated ``us.equity`` versions were read (2026-12-18), with what each establishes.
HISTORY_SOURCES: dict[str, str] = {
    "finra_ntm_95_26": "https://www.finra.org/rules-guidance/notices/95-26",
    # NASD Notice to Members 95-26, published 1995-04-01: SEC Rule 15c6-1 (T+3) is effective
    # 1995-06-07, "the first trade date for the three business day settlement period"; trades of
    # 1995-06-05 and 06-06 settled in four business days, earlier ones T+5
    "sec_t2_2017": "https://www.sec.gov/newsroom/press-releases/2017-68-0",
    # SEC press release 2017-68, 2017-03-22: Rule 15c6-1(a) amended from T+3 to T+2, compliance
    # date 2017-09-05
    "finra_rn_24_04": "https://www.finra.org/rules-guidance/notices/24-04",
    # FINRA Regulatory Notice 24-04, published 2024-02-26, operative 2024-05-28: the SEC adopted
    # T+2 -> T+1 on 2023-02-15 with that compliance date
    "finra_rn_23_15": "https://www.finra.org/rules-guidance/notices/23-15",
    "sec_t1_bulletin": (
        "https://www.investor.gov/introduction-investing/general-resources/news-alerts/"
        "alerts-bulletins/investor-bulletins/new-t1-settlement-cycle-what-investors-need-know-"
        "investor-bulletin"
    ),  # SEC investor bulletin, 2024-03-27: T+2 -> T+1 from 2024-05-28
    "finra_section31_2026": (
        "https://www.finra.org/rules-guidance/notices/information-notice-20260317"
    ),  # Section 31 fee $20.60 per $1M of sales from 2026-04-04
    "sec_612_exemption": "https://www.sec.gov/files/rules/exorders/2026/34-105656.pdf",
    # SEC Release 34-105656, 2026-06-11: the 2024 Rule 612 amendment (stayed 2024-12-12,
    # exempted 2025-10-31) is exempted until the first business day of November 2027
    "nyse_calendar": "https://www.nyse.com/trade/hours-calendars",
}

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
    # closing-cross orders are collected while the book trades on until 16:00
    Session(Phase.CLOSING_AUCTION, time(15, 50), time(16, 0), book_matches=True),
    Session(Phase.POST_CLOSE, time(16, 0), time(20, 0)),
)
EARLY_CLOSE_SESSIONS = (
    Session(Phase.PRE_OPEN, time(4, 0), time(9, 29)),
    Session(Phase.OPENING_AUCTION, time(9, 29), time(9, 30)),
    Session(Phase.CONTINUOUS, time(9, 30), time(12, 50)),
    Session(Phase.CLOSING_AUCTION, time(12, 50), time(13, 0), book_matches=True),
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
            "Not modelled: the overnight session of NYSE Arca and Nasdaq, 21:00-04:00 ET from "
            "Sunday 2026-12-06 (trades before midnight carry the next day's trade date; NYSE "
            "Extended Hours FAQ, nasdaq.com/23-5-trading); NYSE itself keeps 04:00-20:00.",
            "Not enforced: Limit Up-Limit Down bands, market-wide circuit breakers "
            "(7%/13%/20% S&P 500 decline), short-sale locates, pattern-day-trader limits.",
            "Source: https://www.nyse.com/trade/hours-calendars",
        ),
    )


def _settled_in(latest: MarketRules, effective: date, days: int) -> MarketRules:
    note = (
        f"Historical us.equity rules for trades from {effective}: settlement T+{days}. Every "
        "other field is the current profile's, carried and not verified for that era "
        "(RuleVersion.carried)."
    )
    return replace(latest, settlement_days=days, notes=(note,))


def equity_rulebook(latest: MarketRules) -> Rulebook:
    """``us.equity`` dated by settlement cycle (trade date), ending at ``latest``.

    * 1995-06-07: T+3, the first trade date of SEC Rule 15c6-1 (``finra_ntm_95_26``);
    * 2017-09-05: T+2 (``sec_t2_2017``);
    * 2024-05-28: T+1 (``finra_rn_24_04``, ``sec_t1_bulletin``, ``finra_rn_23_15``);
    * 2026-04-04: the current profile, documented in full: the Section 31 rate of that date
      (``finra_section31_2026``), the unamended Rule 612 ladder (``sec_612_exemption``) and the
      NYSE calendar page.

    The first three versions document the settlement cycle only; every other field is
    ``carried`` from the current profile (the Section 31 rate is reset each fiscal year, and the
    rates of those years are not encoded), so ``policy="strict"`` accepts dates from 2026-04-04
    on.  The cycle changes on a trade date: a trade of Friday 2024-05-24 settles T+2 on
    2024-05-29 (Memorial Day in between), and one of Tuesday 2024-05-28 settles T+1, also on
    2024-05-29.
    """
    s = HISTORY_SOURCES
    t3, t2, t1 = date(1995, 6, 7), date(2017, 9, 5), date(2024, 5, 28)
    return Rulebook(
        latest.id,
        [
            RuleVersion.partial(
                t3,
                _settled_in(latest, t3, 3),
                ("settlement_days",),
                (s["finra_ntm_95_26"],),
                "T+3: first trade date of SEC Rule 15c6-1",
                published=date(1995, 4, 1),
            ),
            RuleVersion.partial(
                t2,
                _settled_in(latest, t2, 2),
                ("settlement_days",),
                (s["sec_t2_2017"],),
                "T+3 -> T+2: Rule 15c6-1(a) amended 2017-03-22, compliance 2017-09-05",
                published=date(2017, 3, 22),
            ),
            RuleVersion.partial(
                t1,
                _settled_in(latest, t1, 1),
                ("settlement_days",),
                (s["finra_rn_24_04"], s["sec_t1_bulletin"], s["finra_rn_23_15"]),
                "T+2 -> T+1: Rule 15c6-1 amended 2023-02-15, compliance 2024-05-28",
                published=date(2023, 2, 15),
            ),
            RuleVersion(
                date(2026, 4, 4),
                latest,
                (
                    s["finra_section31_2026"],
                    s["sec_612_exemption"],
                    s["finra_rn_24_04"],
                    s["nyse_calendar"],
                ),
                "current profile: Section 31 fee $20.60 per $1M of sales from 2026-04-04, "
                "Rule 612 ladder as before its exempted 2024 amendment, T+1",
                published=date(2026, 3, 17),
            ),
        ],
        before=(
            "Before 1995-06-07 regular-way trades settled T+5 (T+4 for trades of 1995-06-05 and "
            "1995-06-06; NASD Notice to Members 95-26): not encoded."
        ),
    )
