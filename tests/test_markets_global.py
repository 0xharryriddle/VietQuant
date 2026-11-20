"""US equity, crypto, FX and CME futures profiles plus the holiday rule helpers.

NYSE expectations are the published lists: 2026-2027 and the 2025 early closes from
https://www.nyse.com/trade/hours-calendars (Wayback capture of 2026-01-09 and the live page);
2024-2025 holidays from NYSE's calendar of those years.  2025-01-09 was the national day of
mourning for President Carter (NYSE closed).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from vietquant.core.domain import Side
from vietquant.markets import Phase, crypto, futures, fx, get_market, holidays, us

D = Decimal
NY = ZoneInfo("America/New_York")
CT = ZoneInfo("America/Chicago")

NYSE_HOLIDAYS = {
    2024: [
        date(2024, 1, 1),
        date(2024, 1, 15),
        date(2024, 2, 19),
        date(2024, 3, 29),
        date(2024, 5, 27),
        date(2024, 6, 19),
        date(2024, 7, 4),
        date(2024, 9, 2),
        date(2024, 11, 28),
        date(2024, 12, 25),
    ],
    2025: [
        date(2025, 1, 1),
        date(2025, 1, 9),  # national day of mourning (President Carter)
        date(2025, 1, 20),
        date(2025, 2, 17),
        date(2025, 4, 18),
        date(2025, 5, 26),
        date(2025, 6, 19),
        date(2025, 7, 4),
        date(2025, 9, 1),
        date(2025, 11, 27),
        date(2025, 12, 25),
    ],
    2026: [
        date(2026, 1, 1),
        date(2026, 1, 19),
        date(2026, 2, 16),
        date(2026, 4, 3),
        date(2026, 5, 25),
        date(2026, 6, 19),
        date(2026, 7, 3),
        date(2026, 9, 7),
        date(2026, 11, 26),
        date(2026, 12, 25),
    ],
    2027: [
        date(2027, 1, 1),
        date(2027, 1, 18),
        date(2027, 2, 15),
        date(2027, 3, 26),
        date(2027, 5, 31),
        date(2027, 6, 18),
        date(2027, 7, 5),
        date(2027, 9, 6),
        date(2027, 11, 25),
        date(2027, 12, 24),
    ],
}
NYSE_EARLY_CLOSES = {
    2024: [date(2024, 7, 3), date(2024, 11, 29), date(2024, 12, 24)],
    2025: [date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)],
    2026: [date(2026, 11, 27), date(2026, 12, 24)],
    2027: [date(2027, 11, 26)],
}


def _ny(y: int, m: int, d: int, hh: int, mm: int = 0) -> datetime:
    return datetime(y, m, d, hh, mm, tzinfo=NY)


# --- holiday helpers ---------------------------------------------------------------------------


def test_easter_matches_known_dates() -> None:
    known = {
        2000: date(2000, 4, 23),
        2019: date(2019, 4, 21),
        2024: date(2024, 3, 31),
        2025: date(2025, 4, 20),
        2026: date(2026, 4, 5),
        2027: date(2027, 3, 28),
        2038: date(2038, 4, 25),  # latest possible Easter
        1818: date(1818, 3, 22),  # earliest possible Easter
    }
    for year, expected in known.items():
        assert holidays.easter(year) == expected
    with pytest.raises(ValueError, match="1583"):
        holidays.easter(1500)


def test_nth_and_last_weekday() -> None:
    assert holidays.nth_weekday(2026, 1, holidays.MONDAY, 3) == date(2026, 1, 19)
    assert holidays.nth_weekday(2026, 11, holidays.THURSDAY, 4) == date(2026, 11, 26)
    assert holidays.nth_weekday(2026, 2, holidays.SUNDAY, 4) == date(2026, 2, 22)
    assert holidays.nth_weekday(2026, 3, holidays.SUNDAY, 1) == date(2026, 3, 1)  # the 1st itself
    assert holidays.last_weekday(2026, 5, holidays.MONDAY) == date(2026, 5, 25)
    assert holidays.last_weekday(2026, 12, holidays.THURSDAY) == date(2026, 12, 31)  # December
    assert holidays.last_weekday(2024, 2, holidays.THURSDAY) == date(2024, 2, 29)  # leap year
    with pytest.raises(ValueError, match="no occurrence"):
        holidays.nth_weekday(2026, 2, holidays.SUNDAY, 5)  # February 2026 has four Sundays
    with pytest.raises(ValueError, match="at least 1"):
        holidays.nth_weekday(2026, 2, holidays.SUNDAY, 0)
    with pytest.raises(ValueError, match="weekday"):
        holidays.nth_weekday(2026, 2, 7, 1)


def test_observed_rules() -> None:
    sat, sun, wed = date(2026, 7, 4), date(2027, 7, 4), date(2029, 7, 4)
    assert (sat.weekday(), sun.weekday(), wed.weekday()) == (5, 6, 2)
    assert holidays.observed(sat, "nearest_workday") == date(2026, 7, 3)
    assert holidays.observed(sun, "nearest_workday") == date(2027, 7, 5)
    assert holidays.observed(wed, "nearest_workday") == wed
    assert holidays.observed(sat, "sunday_to_monday") == sat  # Saturday lapses
    assert holidays.observed(sun, "sunday_to_monday") == date(2027, 7, 5)
    assert holidays.observed(sat, "saturday_to_friday") == date(2026, 7, 3)
    assert holidays.observed(sun, "saturday_to_friday") == sun
    assert holidays.observed(sat, "none") == sat
    with pytest.raises(ValueError, match="unknown observance rule"):
        holidays.observed(sat, "whenever")


# --- US equities -------------------------------------------------------------------------------


@pytest.mark.parametrize("year", sorted(NYSE_HOLIDAYS))
def test_nyse_weekday_closures_match_the_published_lists(year: int) -> None:
    market = get_market("us.equity")
    start = date(year, 1, 1)
    closed = [
        d
        for d in (start + timedelta(n) for n in range((date(year + 1, 1, 1) - start).days))
        if d.weekday() < 5 and not market.calendar.is_trading_day(d)
    ]
    assert sorted(closed) == NYSE_HOLIDAYS[year]


def test_nyse_unscheduled_closure_and_saturday_new_year() -> None:
    cal = get_market("us.equity").calendar
    assert not cal.is_trading_day(date(2025, 1, 9))  # day of mourning for President Carter
    # January 1, 2028 is a Saturday: NYSE does not observe it on Friday December 31, 2027.
    assert date(2028, 1, 1).weekday() == 5
    assert cal.is_trading_day(date(2027, 12, 31))
    # A Sunday New Year (2023) moves to Monday January 2.
    assert not cal.is_trading_day(date(2023, 1, 2))
    # Juneteenth is a holiday only from 2022.
    assert cal.is_trading_day(date(2021, 6, 18))
    assert not cal.is_trading_day(date(2022, 6, 20))  # Sunday June 19 observed Monday
    # Good Friday follows Easter.
    assert not cal.is_trading_day(date(2027, 3, 26))


@pytest.mark.parametrize("year", sorted(NYSE_EARLY_CLOSES))
def test_nyse_early_closes_match_the_published_lists(year: int) -> None:
    assert sorted(us.nyse_early_closes(year)) == NYSE_EARLY_CLOSES[year]
    cal = get_market("us.equity").calendar
    for day in NYSE_EARLY_CLOSES[year]:
        assert cal.is_trading_day(day)
        assert cal.sessions(day)[-2].end == time(13, 0)  # closing auction ends at 13:00
        assert cal.sessions(day)[-1].end == time(17, 0)


def test_early_close_phases_and_no_july_2_in_2026() -> None:
    cal = get_market("us.equity").calendar
    # July 3, 2026 is the observed holiday, and July 2 stays a full day.
    assert not cal.is_trading_day(date(2026, 7, 3))
    assert cal.sessions(date(2026, 7, 2)) == us.REGULAR_SESSIONS
    # Monday July 3, 2028 closes early because July 4 is a Tuesday.
    assert date(2028, 7, 3) in us.nyse_early_closes(2028)
    day = date(2026, 12, 24)
    assert cal.phase_at(_ny(2026, 12, 24, 12, 49)) is Phase.CONTINUOUS
    assert cal.phase_at(_ny(2026, 12, 24, 12, 50)) is Phase.CLOSING_AUCTION
    assert cal.phase_at(_ny(2026, 12, 24, 13, 0)) is Phase.POST_CLOSE
    assert cal.phase_at(_ny(2026, 12, 24, 17, 0)) is Phase.CLOSED
    assert day in cal.special


def test_us_regular_day_phases_and_timezone() -> None:
    cal = get_market("us.equity").calendar
    expectations = [
        ((3, 59), Phase.CLOSED),
        ((4, 0), Phase.PRE_OPEN),
        ((9, 29), Phase.OPENING_AUCTION),
        ((9, 30), Phase.CONTINUOUS),
        ((15, 49), Phase.CONTINUOUS),
        ((15, 50), Phase.CLOSING_AUCTION),
        ((16, 0), Phase.POST_CLOSE),
        ((19, 59), Phase.POST_CLOSE),
        ((20, 0), Phase.CLOSED),
    ]
    for (hh, mm), phase in expectations:
        assert cal.phase_at(_ny(2026, 3, 2, hh, mm)) is phase, (hh, mm)
    # 14:30 UTC is 09:30 EST in January and 10:30 EDT in July: daylight saving is respected.
    assert cal.phase_at(datetime(2026, 1, 5, 14, 30, tzinfo=UTC)) is Phase.CONTINUOUS
    assert cal.phase_at(datetime(2026, 1, 5, 14, 29, tzinfo=UTC)) is Phase.OPENING_AUCTION
    assert cal.phase_at(datetime(2026, 7, 6, 14, 30, tzinfo=UTC)) is Phase.CONTINUOUS
    assert cal.phase_at(datetime(2026, 7, 6, 13, 29, tzinfo=UTC)) is Phase.OPENING_AUCTION


def test_t_plus_one_settlement_skips_holidays_and_weekends() -> None:
    market = get_market("us.equity")
    assert market.settlement_days == 1
    cal = market.calendar
    # Friday before Memorial Day 2026 (May 25): T+1 is Tuesday.
    assert cal.add_trading_days(date(2026, 5, 22), market.settlement_days) == date(2026, 5, 26)
    # Wednesday before Thanksgiving, then the day after Thanksgiving is the next trading day.
    assert cal.add_trading_days(date(2026, 11, 25), 1) == date(2026, 11, 27)
    # Friday December 24, 2027 is the observed Christmas: Thursday's trade settles Monday.
    assert cal.add_trading_days(date(2027, 12, 23), 1) == date(2027, 12, 27)


def test_us_ticks_change_at_one_dollar() -> None:
    market = get_market("us.equity")
    assert market.ticks.tick(D("0.9999")) == D("0.0001")
    assert market.ticks.tick(D("1.00")) == D("0.01")
    assert market.check_order(Side.BUY, D(10), D("0.9999"), None) is None
    assert market.check_order(Side.BUY, D(10), D("1.00"), None) is None
    assert "tick grid" in market.check_order(Side.BUY, D(10), D("1.005"), None)
    assert "tick grid" in market.check_order(Side.BUY, D(10), D("0.99995"), None)
    # Odd lots are fine, a fractional share is not, and there is no daily band.
    assert market.check_order(Side.SELL, D(7), D("250.12"), D("100")) is None
    assert market.check_order(Side.SELL, D("0.5"), D("250.12"), None) is None
    assert market.limits(D("100")) is None


def test_us_profile_metadata() -> None:
    market = get_market("us.equity")
    assert market.currency == "USD" and market.band is None
    assert set(market.order_types) == {"MOO", "MOC", "LOO", "LOC"}
    # SEC Section 31 fee: $20.60 per $1M of sales = $20.60 on a $1M sale, nothing on buys.
    sale = market.fees.fee(Side.SELL, D(10_000), D(100), D(1))
    assert sale == D("20.60")
    assert market.fees.fee(Side.BUY, D(10_000), D(100), D(1)) == 0
    assert any("TAF" in note for note in market.notes)
    assert any("Limit Up-Limit Down" in note for note in market.notes)


# --- crypto ------------------------------------------------------------------------------------


@pytest.mark.parametrize("market_id", ["crypto.spot", "crypto.perp"])
def test_crypto_is_always_open(market_id: str) -> None:
    cal = get_market(market_id).calendar
    for moment in (
        datetime(2026, 1, 1, 0, 0, tzinfo=UTC),  # New Year's Day
        datetime(2026, 12, 25, 12, 0, tzinfo=UTC),
        datetime(2026, 11, 22, 23, 59, 59, tzinfo=UTC),  # Sunday
        datetime(2026, 11, 21, 3, 0, tzinfo=NY),  # Saturday, aware in another zone
    ):
        assert cal.phase_at(moment) is Phase.CONTINUOUS
    assert len(cal.trading_days(date(2026, 11, 20), date(2026, 11, 26))) == 7
    assert cal.add_trading_days(date(2026, 11, 20), 2) == date(2026, 11, 22)


def test_crypto_spot_and_perp_rules() -> None:
    spot, perp = get_market("crypto.spot"), get_market("crypto.perp")
    assert (spot.settlement_days, spot.allow_short, spot.margin) == (0, False, None)
    assert (perp.settlement_days, perp.allow_short, perp.margin) == (0, True, D("0.1"))
    assert spot.band is None and perp.band is None
    assert perp.fees.commission_bps < spot.fees.commission_bps


def test_spot_for_builds_symbol_specific_rules() -> None:
    btc = crypto.spot_for("0.01", "0.00001", symbol="BTC/USDT")
    assert btc.id == "crypto.spot.btcusdt" and btc.lot_size == D("0.00001")
    assert btc.check_order(Side.BUY, D("0.00123"), D("65000.01"), None) is None
    assert "tick grid" in btc.check_order(Side.BUY, D("0.001"), D("65000.005"), None)
    assert "lot size" in btc.check_order(Side.BUY, D("0.000015"), D("65000.01"), None)
    shib = crypto.spot_for(D("0.00000001"), 1000)
    assert shib.id == "crypto.spot" and shib.ticks.tick(D("0.00002")) == D("0.00000001")
    assert crypto.perpetual_for("0.1", "0.001", symbol="ETHUSDT", margin="0.05").margin == D("0.05")
    with pytest.raises(TypeError, match="tick"):
        crypto.spot_for(0.01, "0.001")  # floats are inexact
    with pytest.raises(ValueError, match="lot"):
        crypto.spot_for("0.01", "0")
    with pytest.raises(ValueError, match="tick"):
        crypto.spot_for("-0.01", "0.1")
    with pytest.raises(ValueError, match="margin"):
        crypto.perpetual_for("0.1", "0.001", margin="0")
    with pytest.raises(ValueError, match="symbol"):
        crypto.spot_for("0.01", "0.1", symbol=" / ")


# --- FX ----------------------------------------------------------------------------------------


def test_fx_weekend_boundary_phases() -> None:
    cal = get_market("fx.spot").calendar
    # Week of 2026-11-15 (Sunday) to 2026-11-20 (Friday); New York is on EST in November.
    assert cal.phase_at(_ny(2026, 11, 15, 16, 59)) is Phase.CLOSED
    assert cal.phase_at(_ny(2026, 11, 15, 17, 0)) is Phase.CONTINUOUS  # Sunday open
    assert cal.phase_at(_ny(2026, 11, 16, 3, 0)) is Phase.CONTINUOUS
    assert cal.phase_at(_ny(2026, 11, 20, 16, 59)) is Phase.CONTINUOUS
    assert cal.phase_at(_ny(2026, 11, 20, 17, 0)) is Phase.CLOSED  # Friday close
    assert cal.phase_at(_ny(2026, 11, 21, 12, 0)) is Phase.CLOSED  # Saturday
    assert cal.phase_at(_ny(2026, 11, 22, 16, 59)) is Phase.CLOSED
    # The UTC instants shift with daylight saving; the local roll does not (EDT in July).
    assert cal.phase_at(datetime(2026, 7, 5, 20, 59, tzinfo=UTC)) is Phase.CLOSED
    assert cal.phase_at(datetime(2026, 7, 5, 21, 0, tzinfo=UTC)) is Phase.CONTINUOUS
    assert cal.phase_at(datetime(2026, 11, 15, 21, 59, tzinfo=UTC)) is Phase.CLOSED
    assert cal.phase_at(datetime(2026, 11, 15, 22, 0, tzinfo=UTC)) is Phase.CONTINUOUS


def test_fx_calendar_days_and_weekly_validation() -> None:
    cal = get_market("fx.spot").calendar
    assert not cal.is_trading_day(date(2026, 11, 21))
    assert cal.is_trading_day(date(2026, 11, 22))  # Sunday evening session
    assert cal.regular == cal.by_weekday[2]
    with pytest.raises(ValueError, match="overlap"):
        fx.WeeklyCalendar(
            "bad",
            NY,
            {
                0: (
                    fx.Session(Phase.CONTINUOUS, time(0), time(12)),
                    fx.Session(Phase.CONTINUOUS, time(11), time(13)),
                )
            },
        )
    with pytest.raises(ValueError, match="no sessions"):
        fx.WeeklyCalendar("bad", NY, {0: ()})


def test_fx_pairs_ticks_and_settlement() -> None:
    eur = fx.pair("EUR/USD")
    jpy = fx.pair("usd_jpy")
    cad = fx.pair("USDCAD")
    assert eur.id == "fx.spot.eurusd" and jpy.id == "fx.spot.usdjpy"
    assert eur.ticks.tick(D("1.1")) == D("0.00001")
    assert jpy.ticks.tick(D("150")) == D("0.001")
    assert (eur.settlement_days, jpy.settlement_days, cad.settlement_days) == (2, 2, 1)
    assert eur.check_order(Side.BUY, D(1), D("1.10005"), None) is None  # one unit is allowed
    assert "tick grid" in jpy.check_order(Side.BUY, D(1000), D("150.0005"), None)
    assert fx.pair("EUR/USD", tick="0.0001").ticks.tick(D(1)) == D("0.0001")
    with pytest.raises(ValueError, match="3-letter"):
        fx.pair("EURUSDX")
    with pytest.raises(ValueError, match="3-letter"):
        fx.pair("EU/USD1")
    with pytest.raises(TypeError, match="tick"):
        fx.pair("EUR/USD", tick=0.0001)  # type: ignore[arg-type]


def test_fx_value_date_skips_weekends_not_the_sunday_session() -> None:
    assert fx.value_date(date(2026, 11, 18)) == date(2026, 11, 20)  # Wed + 2
    assert fx.value_date(date(2026, 11, 19)) == date(2026, 11, 23)  # Thu + 2 skips the weekend
    assert fx.value_date(date(2026, 11, 20)) == date(2026, 11, 24)  # Fri + 2
    assert fx.value_date(date(2026, 11, 22)) == date(2026, 11, 25)  # Sunday trades as Monday
    assert fx.value_date(date(2026, 11, 20), 1) == date(2026, 11, 23)  # USD/CAD on Friday
    assert fx.value_date(date(2026, 11, 20), 0) == date(2026, 11, 20)
    with pytest.raises(ValueError, match="Saturday"):
        fx.value_date(date(2026, 11, 21))
    with pytest.raises(ValueError, match="nonnegative"):
        fx.value_date(date(2026, 11, 18), -1)


# --- CME futures -------------------------------------------------------------------------------


def test_month_codes_round_trip() -> None:
    assert futures.MONTH_CODES == "FGHJKMNQUVXZ"
    assert [futures.month_code(m) for m in range(1, 13)] == list("FGHJKMNQUVXZ")
    assert all(futures.month_from_code(futures.month_code(m)) == m for m in range(1, 13))
    assert futures.month_from_code("z") == 12
    for bad in (0, 13):
        with pytest.raises(ValueError, match="month"):
            futures.month_code(bad)
    for bad in ("A", "FG", ""):
        with pytest.raises(ValueError, match="month code"):
            futures.month_from_code(bad)


def test_contract_symbols_build_and_parse() -> None:
    assert futures.contract_symbol("es", 2026, 12) == "ESZ6"
    assert futures.contract_symbol("ES", 2026, 3, year_digits=2) == "ESH26"
    assert futures.contract_symbol("6E", 2027, 6, year_digits=4) == "6EM2027"
    assert futures.parse_contract_symbol("ESZ6") == ("ES", 2026, 12)
    assert futures.parse_contract_symbol("ESH26") == ("ES", 2026, 3)
    assert futures.parse_contract_symbol("6EM2027") == ("6E", 2027, 6)
    assert futures.parse_contract_symbol("NQH9", decade=2010) == ("NQ", 2019, 3)
    assert futures.parse_contract_symbol("ZNZ6") == ("ZN", 2026, 12)  # root ends in a month code
    for bad in ("ES", "ESZ", "ESA6", "ESZ123", "Z6"):
        with pytest.raises(ValueError, match="cannot parse"):
            futures.parse_contract_symbol(bad)
    with pytest.raises(ValueError, match="year_digits"):
        futures.contract_symbol("ES", 2026, 12, year_digits=3)


def test_expiry_helpers() -> None:
    assert futures.third_friday(2026, 12) == date(2026, 12, 18)
    assert futures.third_friday(2027, 3) == date(2027, 3, 19)
    assert futures.quarterly_expiries(2026) == [
        date(2026, 3, 20),
        date(2026, 6, 19),
        date(2026, 9, 18),
        date(2026, 12, 18),
    ]
    assert all(d.weekday() == 4 and 15 <= d.day <= 21 for d in futures.quarterly_expiries(2030))
    # Generic nth weekday: third Wednesday (Treasury-style options) and second Thursday.
    assert futures.expiry_date(2026, 12, 2, 3) == date(2026, 12, 16)
    assert futures.expiry_date(2026, 12, 3, 2) == date(2026, 12, 10)


def test_globex_week_and_maintenance_break() -> None:
    cal = get_market("futures.cme").calendar

    def at(y: int, m: int, d: int, hh: int, mm: int = 0) -> Phase:
        return cal.phase_at(datetime(y, m, d, hh, mm, tzinfo=CT))

    assert at(2026, 11, 15, 16, 59) is Phase.CLOSED  # Sunday before the open
    assert at(2026, 11, 15, 17, 0) is Phase.CONTINUOUS
    assert at(2026, 11, 17, 15, 59) is Phase.CONTINUOUS  # Tuesday
    assert at(2026, 11, 17, 16, 0) is Phase.CLOSED  # maintenance break
    assert at(2026, 11, 17, 16, 59) is Phase.CLOSED
    assert at(2026, 11, 17, 17, 0) is Phase.CONTINUOUS
    assert at(2026, 11, 20, 15, 59) is Phase.CONTINUOUS  # Friday
    assert at(2026, 11, 20, 17, 0) is Phase.CLOSED  # no Friday evening session
    assert at(2026, 11, 21, 10, 0) is Phase.CLOSED  # Saturday


def test_globex_holidays_and_early_halts() -> None:
    cal = get_market("futures.cme").calendar
    assert not cal.is_trading_day(date(2026, 4, 3))  # Good Friday
    # Labor Day 2026: halts at 12:00 CT and reopens at 17:00 CT.
    labor = date(2026, 9, 7)
    assert cal.phase_at(datetime(2026, 9, 7, 11, 59, tzinfo=CT)) is Phase.CONTINUOUS
    assert cal.phase_at(datetime(2026, 9, 7, 12, 0, tzinfo=CT)) is Phase.CLOSED
    assert cal.phase_at(datetime(2026, 9, 7, 17, 0, tzinfo=CT)) is Phase.CONTINUOUS
    assert labor in cal.special
    # Christmas: closed until the evening reopening.  December 24 halts at noon, no reopening.
    assert cal.phase_at(datetime(2026, 12, 25, 10, 0, tzinfo=CT)) is Phase.CLOSED
    assert cal.phase_at(datetime(2026, 12, 25, 17, 0, tzinfo=CT)) is Phase.CONTINUOUS
    assert cal.phase_at(datetime(2026, 12, 24, 12, 0, tzinfo=CT)) is Phase.CLOSED
    assert cal.phase_at(datetime(2026, 12, 24, 18, 0, tzinfo=CT)) is Phase.CLOSED
    # A Sunday December 24 keeps its normal evening open (no weekday-only special applied).
    assert cal.phase_at(datetime(2028, 12, 24, 18, 0, tzinfo=CT)) is Phase.CONTINUOUS
    # Juneteenth only from 2022.
    assert date(2021, 6, 18) not in cal.special and date(2026, 6, 19) in cal.special


def test_cme_generic_and_specific_contracts() -> None:
    generic = get_market("futures.cme")
    assert generic.multiplier == 1 and generic.margin is not None and generic.allow_short
    es = futures.contract("ES", 50, "0.25", "0.06")
    assert es.id == "futures.cme.es" and es.multiplier == D(50) and es.margin == D("0.06")
    assert es.check_order(Side.BUY, D(2), D("5000.25"), None) is None
    assert "tick grid" in es.check_order(Side.BUY, D(2), D("5000.10"), None)
    assert "lot size" in es.check_order(Side.BUY, D("1.5"), D("5000.25"), None)
    # One-contract fee is per contract, independent of notional and side.
    fee = es.fees.fee(Side.SELL, D(3), D("5000"), es.multiplier)
    assert fee == 3 * es.fees.per_contract
    assert futures.contract("MES", 5, "0.25", "0.06", per_contract="0.5").fees.per_contract == D(
        "0.5"
    )
    with pytest.raises(TypeError, match="tick"):
        futures.contract("ES", 50, 0.25, "0.06")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="multiplier"):
        futures.contract("ES", 0, "0.25", "0.06")
    with pytest.raises(ValueError, match="margin"):
        futures.contract("ES", 50, "0.25", "0")
    with pytest.raises(ValueError, match="symbol"):
        futures.contract("", 50, "0.25", "0.06")
    with pytest.raises(ValueError, match="per_contract"):
        futures.contract("ES", 50, "0.25", "0.06", per_contract="-1")


# --- registry wiring ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "market_id", ["us.equity", "crypto.spot", "crypto.perp", "fx.spot", "futures.cme"]
)
def test_get_market_serves_each_global_profile(market_id: str) -> None:
    rules = get_market(market_id)
    assert rules.id == market_id
    assert get_market(market_id) is rules  # cached
    described = rules.describe()
    assert described["id"] == market_id and described["notes"]
