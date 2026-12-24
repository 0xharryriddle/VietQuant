"""Vietnamese venue rules: bands, ticks, order checks, sessions, lunar calendar, holidays, VN30F."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from vietquant.core.domain import Side
from vietquant.markets import Phase, get_market, list_markets
from vietquant.markets import vn as vnmod
from vietquant.markets import vn_calendar as cal

D = Decimal
TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def at(day: date, hh: int, mm: int, ss: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hh, mm, ss, tzinfo=TZ)


MON = date(2026, 11, 16)  # an ordinary Monday


# --- registry ------------------------------------------------------------------------------------


@pytest.mark.parametrize("market_id", ["vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"])
def test_registry_returns_profiles(market_id):
    rules = get_market(market_id)
    assert rules.id == market_id and rules.currency == "VND"
    assert str(rules.calendar.tz) == "Asia/Ho_Chi_Minh"
    assert market_id in list_markets()
    assert any("http" in note for note in rules.notes)  # sources are cited
    assert rules.describe()["id"] == market_id


# --- ticks and bands -----------------------------------------------------------------------------


def test_hose_tick_ladder_tiers_and_grid():
    t = vnmod.HOSE_STOCK_TICKS
    assert [t.tick(D(p)) for p in (1, 9_990, 10_000, 49_950, 50_000, 120_000)] == [
        D(10),
        D(10),
        D(50),
        D(50),
        D(100),
        D(100),
    ]
    assert t.on_grid(D(9_990)) and not t.on_grid(D(9_995))
    assert t.on_grid(D(10_050)) and not t.on_grid(D(10_025))
    assert t.on_grid(D(50_100)) and not t.on_grid(D(50_050))
    # buys round down, sells up, never more aggressive
    assert t.round(D(10_025), Side.BUY) == D(10_000)
    assert t.round(D(10_025), Side.SELL) == D(10_050)
    assert vnmod.HOSE_ETF_TICKS.tick(D(80_000)) == D(10)
    assert vnmod.HNX_TICKS.tick(D(5_000)) == D(100)
    assert vnmod.VN30F_TICKS.tick(D(1_850)) == D("0.1")


@pytest.mark.parametrize(
    ("reference", "floor", "ceiling"),
    [
        (20_000, 18_600, 21_400),  # exact 7%
        (9_990, 9_300, 10_650),  # ceiling 10,689.3 lands in the 50-VND tier
        (46_600, 43_350, 49_850),  # ceiling 49,862 stays under the 50,000 step
        (48_000, 44_650, 51_300),  # ceiling 51,360 in the 100 tier; floor 44,640 up to 44,650
        (52_000, 48_400, 55_600),  # floor 48,360 sits in the 50-VND tier: rounded up
        (10_050, 9_350, 10_750),  # floor 9,346.5 is in the 10-VND tier: rounded up to 9,350
    ],
)
def test_hose_band_rounds_inward_at_tier_boundaries(reference, floor, ceiling):
    rules = get_market("vn.hose")
    assert rules.limits(D(reference)) == (D(floor), D(ceiling))


def test_band_pct_per_venue_and_first_day():
    ref = D(20_000)
    assert get_market("vn.hnx").limits(ref) == (D(18_000), D(22_000))
    assert get_market("vn.upcom").limits(ref) == (D(17_000), D(23_000))
    assert vnmod.price_limits(get_market("vn.hose"), ref, first_day=True) == (D(16_000), D(24_000))
    assert vnmod.price_limits(get_market("vn.hnx"), ref, first_day=True) == (D(14_000), D(26_000))
    assert vnmod.price_limits(get_market("vn.upcom"), ref, first_day=True) == (
        D(12_000),
        D(28_000),
    )
    assert vnmod.price_limits(get_market("vn.hnx"), ref) == (D(18_000), D(22_000))
    with pytest.raises(ValueError, match="not a Vietnamese profile"):
        vnmod.price_limits(get_market("us.equity"), ref)


def test_band_on_tiny_reference_uses_one_tick_adjustment():
    hnx = get_market("vn.hnx")
    # 10% of 100 VND is below one tick: ceiling = ref + 1 tick, floor = ref (no non-positive price)
    assert hnx.limits(D(100)) == (D(100), D(200))
    assert hnx.limits(D(300)) == (D(200), D(400))


def test_vn30f_band_in_index_points():
    f = get_market("vn.vn30f")
    assert f.limits(D("1900.0")) == (D("1767.0"), D("2033.0"))
    assert f.limits(D("1850.3")) == (D("1720.8"), D("1979.8"))  # inward rounding to 0.1


# --- check_order ---------------------------------------------------------------------------------


def test_hose_check_order_accepts_and_rejects():
    r = get_market("vn.hose")
    ref = D(20_000)
    ok = r.check_order
    assert ok(Side.BUY, D(100), D(20_000), ref) is None
    assert ok(Side.SELL, D(99), D(20_000), ref) is None  # odd lot 1-99
    assert ok(Side.BUY, D(1), D(20_000), ref) is None
    assert ok(Side.BUY, D(500_000), D(20_000), ref) is None
    assert "neither a board lot" in ok(Side.BUY, D(150), D(20_000), ref)
    assert "neither a board lot" in ok(Side.BUY, D(101), D(20_000), ref)
    assert "whole number" in ok(Side.BUY, D("100.5"), D(20_000), ref)
    assert "exceeds the venue maximum" in ok(Side.BUY, D(500_100), D(20_000), ref)
    assert "tick grid" in ok(Side.BUY, D(100), D(20_025), ref)
    assert "outside the daily band" in ok(Side.BUY, D(100), D(21_450), ref)  # > ceiling 21,400
    assert ok(Side.BUY, D(100), D(21_400), ref) is None
    assert ok(Side.SELL, D(100), D(18_600), ref) is None
    assert "outside the daily band" in ok(Side.SELL, D(100), D(18_550), ref)
    assert ok(Side.BUY, D(100), None, ref) is None  # ATO/ATC/market orders carry no price
    assert "positive" in ok(Side.BUY, D(0), D(20_000), ref)


def test_hnx_and_upcom_orders():
    hnx, up = get_market("vn.hnx"), get_market("vn.upcom")
    assert hnx.check_order(Side.BUY, D(100), D(20_000), D(20_000)) is None
    assert "tick grid" in hnx.check_order(Side.BUY, D(100), D(20_050), D(20_000))
    assert "daily band" in hnx.check_order(Side.BUY, D(100), D(22_100), D(20_000))
    assert up.check_order(Side.BUY, D(100), D(22_900), D(20_000)) is None  # within +15%
    assert "daily band" in up.check_order(Side.BUY, D(100), D(23_100), D(20_000))
    assert up.check_order(Side.SELL, D(40), D(20_000), D(20_000)) is None  # odd lot


def test_vn30f_orders_use_whole_contracts_and_500_cap():
    f = get_market("vn.vn30f")
    ref = D("1900.0")
    assert f.check_order(Side.BUY, D(500), D("1900.1"), ref) is None
    assert "exceeds the venue maximum" in f.check_order(Side.BUY, D(501), D("1900.0"), ref)
    assert "lot size" in f.check_order(Side.BUY, D("1.5"), D("1900.0"), ref)
    assert "tick grid" in f.check_order(Side.BUY, D(1), D("1900.05"), ref)
    assert "daily band" in f.check_order(Side.SELL, D(1), D("2033.1"), ref)
    assert f.check_order(Side.SELL, D(1), D("2033.0"), ref) is None
    assert f.multiplier == D(100_000) and f.margin == D("0.17") and f.allow_short


def test_equity_rules_forbid_shorting_and_unsettled_sales():
    for market_id in ("vn.hose", "vn.hnx", "vn.upcom"):
        r = get_market(market_id)
        assert not r.allow_short and not r.sell_unsettled and r.settlement_days == 2


# --- sessions ------------------------------------------------------------------------------------


def test_hose_phases_at_boundaries():
    cal_ = get_market("vn.hose").calendar
    cases = [
        ((8, 59, 59), Phase.CLOSED),
        ((9, 0, 0), Phase.OPENING_AUCTION),
        ((9, 14, 59), Phase.OPENING_AUCTION),
        ((9, 15, 0), Phase.CONTINUOUS),
        ((11, 29, 59), Phase.CONTINUOUS),
        ((11, 30, 0), Phase.BREAK),
        ((12, 59, 59), Phase.BREAK),
        ((13, 0, 0), Phase.CONTINUOUS),
        ((14, 29, 59), Phase.CONTINUOUS),
        ((14, 30, 0), Phase.CLOSING_AUCTION),
        ((14, 44, 59), Phase.CLOSING_AUCTION),
        ((14, 45, 0), Phase.CLOSED),  # no PLO on HOSE
    ]
    for (h, m, s), phase in cases:
        assert cal_.phase_at(at(MON, h, m, s)) is phase, (h, m, s)


def test_hnx_upcom_vn30f_phases():
    hnx = get_market("vn.hnx").calendar
    assert hnx.phase_at(at(MON, 9, 0)) is Phase.CONTINUOUS  # no ATO on HNX
    assert hnx.phase_at(at(MON, 14, 45)) is Phase.POST_CLOSE  # PLO
    assert hnx.phase_at(at(MON, 14, 59, 59)) is Phase.POST_CLOSE
    assert hnx.phase_at(at(MON, 15, 0)) is Phase.CLOSED
    up = get_market("vn.upcom").calendar
    assert up.phase_at(at(MON, 14, 59, 59)) is Phase.CONTINUOUS
    assert up.phase_at(at(MON, 15, 0)) is Phase.CLOSED
    assert up.phase_at(at(MON, 14, 31)) is Phase.CONTINUOUS  # no closing auction on UPCoM
    fut = get_market("vn.vn30f").calendar
    assert fut.phase_at(at(MON, 8, 45)) is Phase.OPENING_AUCTION
    assert fut.phase_at(at(MON, 8, 44, 59)) is Phase.CLOSED
    assert fut.phase_at(at(MON, 9, 0)) is Phase.CONTINUOUS
    assert fut.phase_at(at(MON, 14, 30)) is Phase.CLOSING_AUCTION
    assert fut.phase_at(at(MON, 14, 45)) is Phase.CLOSED


def test_phase_is_timezone_aware_and_closed_on_weekend_and_holiday():
    hose = get_market("vn.hose").calendar
    utc_open = datetime(2026, 11, 16, 2, 15, tzinfo=ZoneInfo("UTC"))  # 09:15 in Ho Chi Minh
    assert hose.phase_at(utc_open) is Phase.CONTINUOUS
    assert hose.phase_at(at(date(2026, 11, 14), 10, 0)) is Phase.CLOSED  # Saturday
    assert hose.phase_at(at(date(2026, 2, 17), 10, 0)) is Phase.CLOSED  # Tet 2026
    with pytest.raises(ValueError, match="timezone-aware"):
        hose.phase_at(datetime(2026, 11, 16, 10, 0))


# --- lunar calendar ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("year", "tet", "hung_kings"),
    [
        (2018, date(2018, 2, 16), date(2018, 4, 25)),
        (2020, date(2020, 1, 25), date(2020, 4, 2)),
        (2021, date(2021, 2, 12), date(2021, 4, 21)),
        (2022, date(2022, 2, 1), date(2022, 4, 10)),
        (2023, date(2023, 1, 22), date(2023, 4, 29)),
        (2024, date(2024, 2, 10), date(2024, 4, 18)),
        (2025, date(2025, 1, 29), date(2025, 4, 7)),
        (2026, date(2026, 2, 17), date(2026, 4, 26)),
        (2027, date(2027, 2, 6), date(2027, 4, 16)),
    ],
)
def test_tet_and_hung_kings_dates(year, tet, hung_kings):
    assert cal.tet_date(year) == tet
    assert cal.hung_kings_day(year) == hung_kings


@pytest.mark.parametrize(
    ("year", "tet"),
    [
        (1985, date(1985, 1, 21)),
        (1987, date(1987, 1, 29)),
        (1990, date(1990, 1, 27)),
        (1993, date(1993, 1, 23)),
        (1998, date(1998, 1, 28)),
        (2024, date(2024, 2, 10)),
        (2034, date(2034, 2, 19)),
    ],
)
def test_tet_before_2000_is_not_a_month_late(year, tet):
    # the sun longitude is negative before J2000: a truncated sector put Tet a month late
    assert cal.tet_date(year) == tet
    assert cal.solar_to_lunar(tet) == cal.LunarDate(1, 1, year, False)


def test_lunar_round_trip_has_no_day_zero_over_1901_2100():
    day = date(1901, 1, 1)
    while day < date(2100, 12, 1):
        lunar = cal.solar_to_lunar(day)
        assert cal.lunar_to_solar(lunar.day, lunar.month, lunar.year, lunar.leap) == day
        day += timedelta(days=1)
    assert cal.solar_to_lunar(date(2054, 5, 7)) == cal.LunarDate(30, 3, 2054, False)


def test_lunar_round_trip_and_leap_month():
    day = date(2000, 1, 1)
    while day < date(2036, 1, 1):
        lunar = cal.solar_to_lunar(day)
        assert cal.lunar_to_solar(lunar.day, lunar.month, lunar.year, lunar.leap) == day
        day += timedelta(days=7)
    # 2023 has a leap second month starting 22 March
    assert cal.solar_to_lunar(date(2023, 3, 22)) == cal.LunarDate(1, 2, 2023, True)
    assert cal.lunar_to_solar(1, 2, 2023, leap=True) == date(2023, 3, 22)
    assert cal.solar_to_lunar(date(2023, 4, 20)) == cal.LunarDate(1, 3, 2023, False)
    with pytest.raises(ValueError, match="no leap month"):
        cal.lunar_to_solar(1, 5, 2023, leap=True)
    with pytest.raises(ValueError, match="no leap month"):
        cal.lunar_to_solar(1, 2, 2024, leap=True)
    with pytest.raises(ValueError, match="lunar month"):
        cal.lunar_to_solar(1, 13, 2024)


# --- holidays ------------------------------------------------------------------------------------


def test_official_lists_cover_2023_2027_with_sources():
    for year in (2023, 2024, 2025, 2026, 2027):
        assert cal.holiday_source(year) == "official"
        assert cal.OFFICIAL_SOURCES[year] and all(
            url.startswith("http") for url in cal.OFFICIAL_SOURCES[year]
        )
        days = cal.vn_holidays(year)
        assert all(d.year == year and d.weekday() < 5 for d in days)
    assert cal.holiday_source(2028) == "computed" and cal.holiday_source(2022) == "computed"


def test_official_list_overrides_computed_baseline():
    # 2025: the exchanges also closed Friday 2 May (bridge day); the Labour-Code baseline does not
    assert date(2025, 5, 2) in cal.vn_holidays(2025)
    assert date(2025, 5, 2) not in cal.computed_holidays(2025)
    # 2026: 2 Jan and 31 Aug were bridge days announced by the exchanges
    assert {date(2026, 1, 2), date(2026, 8, 31)} <= cal.vn_holidays(2026)
    assert not {date(2026, 1, 2), date(2026, 8, 31)} & cal.computed_holidays(2026)
    for market_id in ("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"):
        c = get_market(market_id).calendar
        assert not c.is_trading_day(date(2025, 5, 2))
        assert c.is_trading_day(date(2025, 5, 5))
        assert not c.is_trading_day(date(2026, 11, 24))  # Vietnam Culture Day
    # a year without an official list falls back to the baseline
    assert cal.vn_holidays(2028) == cal.computed_holidays(2028)


def test_known_closures_and_baseline_reproduces_tet():
    # reported HOSE/HNX closures
    assert not cal.vn_is_holiday(date(2024, 4, 29)) and cal.vn_is_holiday(date(2024, 4, 30))
    assert cal.vn_is_holiday(date(2024, 4, 18)) and cal.vn_is_holiday(date(2026, 4, 27))
    assert cal.vn_is_holiday(date(2023, 9, 4)) and cal.vn_is_holiday(date(2023, 1, 2))
    # baseline Tet closure equals the announced one for 2023-2027
    for year in (2023, 2024, 2025, 2026, 2027):
        official = {d for d in cal.vn_holidays(year) if d.month in (1, 2) and d.day != 1}
        baseline = {d for d in cal.computed_holidays(year) if d.month in (1, 2) and d.day != 1}
        official.discard(date(2026, 1, 2))
        assert baseline == official, year
    # computed years always give 5 Tet weekdays and weekday-only holidays
    for year in (2022, 2027, 2028, 2030):
        days = cal.computed_holidays(year)
        assert all(d.weekday() < 5 for d in days)
        tet = cal.tet_date(year)
        assert len([d for d in days if abs((d - tet).days) <= 6]) == 5


@pytest.mark.parametrize(
    ("year", "closed"),
    [
        # one day under the Labour Code 2012; a weekend 2 Sep moves to the Monday
        (2016, {date(2016, 9, 2)}),
        (2017, {date(2017, 9, 4)}),
        (2018, {date(2018, 9, 3)}),
        (2019, {date(2019, 9, 2)}),
        (2020, {date(2020, 9, 2)}),
        # two days from 2021 (Labour Code 2019): 2021 took the day after, 2022 the day before
        (2021, {date(2021, 9, 2), date(2021, 9, 3)}),
        (2022, {date(2022, 9, 1), date(2022, 9, 2)}),
    ],
)
def test_national_day_closures_match_the_notices(year, closed):
    assert cal.holiday_source(year) == "computed"
    assert cal.NATIONAL_DAY_SOURCES[year].startswith("https://")
    got = {d for d in cal.vn_holidays(year) if (d.month, d.day) >= (8, 25) and d.month <= 9}
    assert got == closed


def test_one_day_national_day_moves_settlement_by_one_day():
    hose = get_market("vn.hose").calendar
    # 2019: only Monday 2 Sep was closed, so a Friday 30 Aug order fills on Tuesday 3 Sep
    assert hose.next_trading_day(date(2019, 8, 30)) == date(2019, 9, 3)
    assert hose.add_trading_days(date(2019, 8, 30), 3) == date(2019, 9, 5)
    # 2021: Thursday 2 and Friday 3 Sep closed, Wednesday 1 Sep open
    assert hose.is_trading_day(date(2021, 9, 1)) and not hose.is_trading_day(date(2021, 9, 3))
    assert hose.add_trading_days(date(2021, 8, 31), 2) == date(2021, 9, 6)


def test_war_invalids_and_martyrs_day_from_2027():
    from vietquant.markets.vn_history import share_release

    # HOSE 2356/TB-SGDHCM and HNX 5288/TB: Tuesday 27 Jul 2027 is closed
    assert cal.vn_is_holiday(date(2027, 7, 27))
    hose = get_market("vn.hose")
    # bought Monday 26 Jul: T+1 is Wednesday 28, T+2 Thursday 29 (13:00)
    assert share_release(hose, date(2027, 7, 26)).day == date(2027, 7, 29)
    # Law 52/2026/QH16 makes it a holiday every year from 2027: the 2028 baseline has Thursday
    # 27 Jul, 2026 and earlier years do not
    assert date(2028, 7, 27) in cal.computed_holidays(2028)
    assert not any(d.month == 7 for d in cal.computed_holidays(2026))


# --- settlement across holidays ------------------------------------------------------------------


def test_add_trading_days_across_tet_and_holidays():
    c = get_market("vn.hose").calendar
    assert c.add_trading_days(date(2026, 2, 13), 2) == date(2026, 2, 24)  # Fri -> Tue after Tet
    assert c.add_trading_days(date(2026, 2, 13), 1) == date(2026, 2, 23)
    assert c.add_trading_days(date(2025, 1, 24), 2) == date(2025, 2, 4)
    assert c.add_trading_days(date(2024, 2, 7), 2) == date(2024, 2, 16)  # 8-14 Feb closed
    assert c.add_trading_days(date(2026, 4, 24), 2) == date(2026, 4, 29)  # 27 Apr closed
    assert c.add_trading_days(date(2026, 4, 29), 2) == date(2026, 5, 5)  # 30 Apr, 1 May closed
    assert c.add_trading_days(date(2026, 11, 23), 1) == date(2026, 11, 25)  # 24 Nov closed
    assert c.trading_days(date(2026, 2, 12), date(2026, 2, 24)) == [
        date(2026, 2, 12),
        date(2026, 2, 13),
        date(2026, 2, 23),
        date(2026, 2, 24),
    ]


# --- VN30F contracts -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("year", "month", "expiry"),
    [
        (2026, 12, date(2026, 12, 17)),
        (2026, 11, date(2026, 11, 19)),
        (2026, 9, date(2026, 9, 17)),
        (2026, 4, date(2026, 4, 16)),
        (2025, 1, date(2025, 1, 16)),
        (2024, 4, date(2024, 4, 17)),  # third Thursday 18 Apr is the Hung Kings holiday
        (2026, 2, date(2026, 2, 13)),  # third Thursday 19 Feb is in the Tet closure (16-20)
    ],
)
def test_vn30f_expiry_is_third_thursday_rolled_back(year, month, expiry):
    assert vnmod.vn30f_expiry(year, month) == expiry
    assert expiry <= date(year, month, 21)
    with pytest.raises(ValueError, match="month"):
        vnmod.vn30f_expiry(year, 13)


def test_vn30f_contract_months_roll_after_expiry():
    f = vnmod.vn30f_contract_months
    assert f(date(2026, 11, 19)) == ((2026, 11), (2026, 12), (2027, 3), (2027, 6))
    assert f(date(2026, 11, 20)) == ((2026, 12), (2027, 1), (2027, 3), (2027, 6))
    assert f(date(2026, 7, 1)) == ((2026, 7), (2026, 8), (2026, 9), (2026, 12))
    assert f(date(2026, 8, 3)) == ((2026, 8), (2026, 9), (2026, 12), (2027, 3))
    assert f(date(2026, 9, 1)) == ((2026, 9), (2026, 10), (2026, 12), (2027, 3))
    assert f(date(2026, 12, 18)) == ((2027, 1), (2027, 2), (2027, 3), (2027, 6))


def test_vn30f_symbols_round_trip():
    assert vnmod.vn30f_symbol(2026, 12) == "VN30F2612"
    assert vnmod.vn30f_symbol(2026, 2, "krx") == "41I1G2000"
    assert vnmod.vn30f_symbol(2025, 6, "krx") == "41I1F6000"  # MBS example
    assert vnmod.vn30f_symbol(2026, 12, "krx") == "41I1GC000"
    assert vnmod.vn30f_symbol(2026, 10, "krx") == "41I1GA000"
    for year in range(2020, 2040):
        for month in range(1, 13):
            for style in ("legacy", "krx"):
                code = vnmod.vn30f_symbol(year, month, style)
                assert vnmod.parse_vn30f_symbol(code) == (year, month)
    assert vnmod.vn30f_symbol(2039, 12, "krx") == "41I1WC000"
    for bad in ("VN30F2613", "41I1XC000", "AAPL", "VN30F26"):
        with pytest.raises(ValueError, match="not a VN30F"):
            vnmod.parse_vn30f_symbol(bad)
    with pytest.raises(ValueError, match="style"):
        vnmod.vn30f_symbol(2026, 1, "other")
    with pytest.raises(ValueError, match="2020-2039"):
        vnmod.vn30f_symbol(2040, 1, "krx")


# --- fees and unit handling ----------------------------------------------------------------------


def test_equity_fees_tax_only_on_sales():
    fees = get_market("vn.hose").fees
    buy = fees.fee(Side.BUY, D(100), D(25_000), D(1))
    sell = fees.fee(Side.SELL, D(100), D(25_000), D(1))
    assert buy == D("3750")  # 15 bps of 2,500,000
    assert sell - buy == D("2500")  # 0.1% income tax on sale proceeds


def test_vn30f_fee_matches_published_tax_example():
    f = get_market("vn.vn30f")
    tax_only = type(f.fees)(commission_bps=f.fees.commission_bps)
    # Yuanta example: 1 contract at 850 points -> 7,225 VND personal income tax
    assert tax_only.fee(Side.BUY, D(1), D(850), f.multiplier) == D("7225")
    total = f.fees.fee(Side.SELL, D(2), D(850), f.multiplier)
    assert total == D("14450") + D(2) * D(7_250)


def test_price_scale_helpers_are_exact():
    assert vnmod.to_vnd(25.35) == D(25_350)
    assert vnmod.to_vnd("9.99") == D(9_990)
    assert vnmod.to_vnd(25_350, "vnd") == D(25_350)
    assert vnmod.from_vnd(D(25_350)) == D("25.35")
    assert get_market("vn.hose").ticks.on_grid(vnmod.to_vnd(25.35))
    with pytest.raises(ValueError, match="unit"):
        vnmod.to_vnd(1, "usd")
    with pytest.raises(ValueError, match="price"):
        vnmod.to_vnd(float("nan"))
    with pytest.raises(ValueError, match="price"):
        vnmod.to_vnd(True)
