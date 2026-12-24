"""Session dates of daily bars at the ingest boundary (vietquant.data.sessions).

Every expected instant below is written out by hand from the venue's clock (Vietnam UTC+7 without
DST; New York UTC-5 in winter and UTC-4 in summer; Chicago one hour behind New York), never read
back from the implementation.  Data are synthetic.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, from_ns, to_ns
from vietquant.data import sessions as ss
from vietquant.data.bars import MarketData
from vietquant.data.frames import DataError, market_data_from_frame
from vietquant.data.pack import PANEL_CLOSE_UTC
from vietquant.data.sessions import SessionError, normalize_daily, session_date
from vietquant.lab.config import with_market_instruments
from vietquant.markets import get_market
from vietquant.tables import Table

HOSE = get_market("vn.hose")
US = get_market("us.equity")


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def ns(*parts: int) -> int:
    return to_ns(utc(*parts))


def weekdays(start: date, n: int) -> list[date]:
    out, day = [], start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def flat(symbol: str, ts_ns: int, price: str = "20000") -> Bar:
    p = D(price)
    return Bar(symbol, ts_ns, p, p, p, p, D(1_000_000))


class BuyEveryBar(Strategy):
    name = "buy_every_bar"

    def __init__(self, *symbols: str) -> None:
        super().__init__()
        self.symbols = symbols

    def on_bar(self, ctx: Context) -> None:
        for symbol in self.symbols:
            ctx.order(symbol, D(100))


def run_vn(bars: list[Bar]):
    data = MarketData.from_bars(bars)
    markets = dict.fromkeys(data.symbols, HOSE)
    instruments = with_market_instruments({s: Instrument(s) for s in markets}, markets)
    cfg = BacktestConfig(
        initial_cash=D(10**10), base_currency="VND", markets=markets, allow_short=False
    )
    return run_backtest(data, instruments, BuyEveryBar(*data.symbols), cfg)


# Mon 2026-01-05 .. Fri 2026-01-16: ten HOSE sessions (no Vietnamese holiday in between)
VN_DAYS = weekdays(date(2026, 1, 5), 10)


def vn_series(stamp, symbol: str = "AAA") -> list[Bar]:
    return [flat(symbol, stamp(d), str(20_000 + 50 * i)) for i, d in enumerate(VN_DAYS)]


def at_08z(d: date) -> int:  # 15:00 Vietnam time: the data pack
    return ns(d.year, d.month, d.day, 8)


def at_17z(d: date) -> int:  # the next Vietnamese midnight: the old SSI / vnstock stamp
    return ns(d.year, d.month, d.day, 17)


# ------------------------------------------------------------------ R08 case 6: one day, one date


def test_every_vietnamese_convention_names_friday_and_restamps_to_15_00() -> None:
    friday = date(2026, 1, 9)
    stamps = {
        "close": ns(2026, 1, 9, 8),  # data pack, 15:00 ICT
        "end": ns(2026, 1, 9, 17),  # SSI / vnstock: tradingDate + 1 day = Sat 00:00 ICT
        "utc_date": ns(2026, 1, 9),  # 00:00 UTC labels
        "start": ns(2026, 1, 8, 17),  # a date column localized with tz=Asia/Ho_Chi_Minh
    }
    for label, ts in stamps.items():
        assert session_date(ts, label, HOSE.calendar.tz) == friday, label
        [bar] = normalize_daily([flat("AAA", ts)], label, "vn.hose")
        assert bar.ts_ns == ns(2026, 1, 9, 8), label
    assert ss.daily_close(friday, "vn.hose") == datetime.combine(friday, PANEL_CLOSE_UTC, UTC)


def test_ssi_and_pack_stamps_trade_the_same_vietnamese_sessions() -> None:
    pack = run_vn(normalize_daily(vn_series(at_08z), "close", HOSE))
    ssi = run_vn(normalize_daily(vn_series(at_17z), "end", HOSE))
    for result in (pack, ssi):
        # an order sent on each bar fills on the next one: sessions 2..10, Fridays included
        fill_days = [from_ns(f.ts_ns).astimezone(HOSE.calendar.tz).date() for f in result.fills]
        assert fill_days == VN_DAYS[1:]
    assert [(f.ts_ns, f.price) for f in pack.fills] == [(f.ts_ns, f.price) for f in ssi.fills]


def test_unlabelled_17z_bars_warn_about_the_fridays_the_engine_cannot_trade() -> None:
    result = run_vn(vn_series(at_17z))
    # 17:00 UTC is Saturday 00:00 in Vietnam: both Fridays (9 and 16 January) never fill
    fill_days = {from_ns(f.ts_ns).date() for f in result.fills}
    assert date(2026, 1, 9) not in fill_days and date(2026, 1, 16) not in fill_days
    assert any(w.startswith("AAA: 2 daily bar(s)") for w in result.warnings)
    clean = run_vn(vn_series(at_08z))
    assert not any("daily bar(s)" in w for w in clean.warnings)


def test_cme_daily_bars_at_the_true_early_close_are_on_one_clock() -> None:
    """The close of a CME weekday is 16:00, not the end of its evening (booked on the next trade
    date): bars stamped at the real close, 12:15 on December 24, are one series."""
    rules = get_market("futures.cme")
    days = [date(2024, 12, d) for d in (19, 20, 23, 24, 26, 27)]
    closes = {date(2024, 12, 24): time(12, 15)}
    tz = rules.calendar.tz
    bars = [
        flat("ES", to_ns(datetime.combine(d, closes.get(d, time(16)), tzinfo=tz))) for d in days
    ]
    assert ss.venue_close(rules.calendar, date(2024, 12, 23)) == time(16)
    assert len(normalize_daily(bars, "close", rules)) == len(days)


def test_off_calendar_bars_of_symbols_alike_share_one_message() -> None:
    # 08:00 UTC is 15:00 in Vietnam: Saturday 10 and Sunday 11 January are not HOSE sessions
    def series(symbol: str, days: tuple[int, ...]) -> list[Bar]:
        return [flat(symbol, ns(2026, 1, d, 8)) for d in days]

    data = MarketData.from_bars(
        [
            *series("AAA", (9, 10, 11, 12)),
            *series("BBB", (9, 10, 11, 12)),
            *series("CCC", (9, 10, 12)),
        ]
    )
    calendars = {s: HOSE.calendar for s in ("AAA", "BBB", "CCC")}
    tail = (
        'the engine never fills them. Check the stamps and declare their label (session="utc_date" '
        "for bars stamped 00:00 UTC of their trade date; vietquant.data.sessions.normalize_daily)"
    )
    first = "(first 2026-01-10T08:00:00Z = 2026-01-10 Sat local);"
    assert ss.off_calendar_daily(data, calendars) == [
        f"AAA, BBB: 2 daily bar(s) each fall on days that are not trade dates of vn.hose {first} "
        f"{tail}",
        f"CCC: 1 daily bar(s) fall on days that are not trade dates of vn.hose {first} {tail}",
    ]


def test_a_stray_second_clock_is_refused_not_run_as_intraday() -> None:
    stray = [*vn_series(at_08z), flat("AAA", at_17z(VN_DAYS[4]), "20200")]
    with pytest.raises(ValueError, match="daily bars on two clocks"):
        run_vn(stray)
    with pytest.raises(SessionError, match="local midnight"):  # 17Z is midnight in Vietnam
        normalize_daily(stray, "close", HOSE)
    with pytest.raises(SessionError, match="neither 24 h after"):  # 08Z is not a day's end
        normalize_daily(stray, "end", HOSE)


def test_two_clean_sources_on_two_clocks_are_refused_until_each_is_normalized() -> None:
    aaa, bbb = vn_series(at_08z, "AAA"), vn_series(at_17z, "BBB")
    with pytest.raises(ValueError, match="AAA at .* and BBB at"):
        run_vn(aaa + bbb)
    fixed = normalize_daily(aaa, "close", HOSE) + normalize_daily(bbb, "end", HOSE)
    result = run_vn(fixed)
    assert sorted(f.symbol for f in result.fills) == ["AAA"] * 9 + ["BBB"] * 9


def test_two_bars_of_one_session_are_refused() -> None:
    bars = [flat("AAA", ns(2026, 1, 9, 8)), flat("AAA", ns(2026, 1, 9, 9))]  # 15:00 and 16:00
    with pytest.raises(SessionError, match="two bars for session 2026-01-09"):
        normalize_daily(bars, "close", HOSE)


def test_a_session_off_the_calendar_raises_keeps_or_drops() -> None:
    saturday = flat("AAA", ns(2026, 1, 10, 8))
    friday = flat("AAA", ns(2026, 1, 9, 8))
    with pytest.raises(SessionError, match=r"2026-01-10 \(Saturday\).*not a trade date"):
        normalize_daily([friday, saturday], "close", HOSE)
    kept = normalize_daily([friday, saturday], "close", HOSE, off_calendar="keep")
    assert [b.ts_ns for b in kept] == [ns(2026, 1, 9, 8), ns(2026, 1, 10, 8)]
    dropped = normalize_daily([friday, saturday], "close", HOSE, off_calendar="drop")
    assert [b.ts_ns for b in dropped] == [ns(2026, 1, 9, 8)]
    with pytest.raises(ValueError, match="off_calendar"):
        normalize_daily([friday], "close", HOSE, off_calendar="ignore")


# ------------------------------------------------------------------ R05 F1: SPY on its own dates

# 2026-01-12 .. 2026-01-30 without Martin Luther King Jr. Day (Monday 19 January, NYSE closed)
SPY_DAYS = [d for d in weekdays(date(2026, 1, 12), 15) if d != date(2026, 1, 19)]


def spy(stamp) -> list[Bar]:
    return [flat("SPY", stamp(d), "500") for d in SPY_DAYS]


def run_us(bars: list[Bar]):
    data = MarketData.from_bars(bars)
    cfg = BacktestConfig(initial_cash=D(10**8), cost=ZeroCost(), markets={"SPY": US})
    instruments = {"SPY": Instrument("SPY", tick_size=D("0.01"))}
    return run_backtest(data, instruments, BuyEveryBar("SPY"), cfg)


def test_spy_trades_mondays_and_fridays_under_every_declared_stamp() -> None:
    conventions = {
        "utc_date": lambda d: ns(d.year, d.month, d.day),  # 00:00 UTC (the old fund stamp)
        "close": lambda d: ns(d.year, d.month, d.day, 21),  # 16:00 EST
        "end": lambda d: ns(d.year, d.month, d.day + 1, 5),  # Alpaca/Yahoo start + 24 h
    }
    expected = [ns(d.year, d.month, d.day, 21) for d in SPY_DAYS]  # 16:00 EST = 21:00 UTC
    for label, stamp in conventions.items():
        bars = normalize_daily(spy(stamp), label, "us.equity")
        assert [b.ts_ns for b in bars] == expected, label
        result = run_us(bars)
        filled = [from_ns(f.ts_ns).date() for f in result.fills]
        assert filled == SPY_DAYS[1:], label  # Monday 12 is the first bar; Tuesday 20 follows MLK
        assert date(2026, 1, 26) in filled  # a Monday
        assert date(2026, 1, 16) in filled and date(2026, 1, 23) in filled  # Fridays
    # unlabelled 00:00 UTC is the previous evening in New York: Mondays 12 and 26 fall on
    # Sundays and Tuesday 20 on Martin Luther King Jr. Day
    raw = run_us(spy(conventions["utc_date"]))
    assert any(w.startswith("SPY: 3 daily bar(s)") for w in raw.warnings)


def test_a_bar_on_a_venue_holiday_is_refused_unless_kept() -> None:
    mlk = flat("SPY", ns(2026, 1, 19, 21))
    with pytest.raises(SessionError, match="2026-01-19 .Monday.*us.equity"):
        normalize_daily([*spy(lambda d: ns(d.year, d.month, d.day, 21)), mlk], "close", US)


# ------------------------------------------------------------------ DST, both directions


def test_new_york_close_moves_in_utc_across_both_dst_changes() -> None:
    # spring forward 2026-03-08: Friday 6 at 16:00 EST, Monday 9 at 16:00 EDT
    assert ss.daily_close(date(2026, 3, 6), "us") == utc(2026, 3, 6, 21)
    assert ss.daily_close(date(2026, 3, 9), "us") == utc(2026, 3, 9, 20)
    # fall back 2026-11-01: Friday 30 October at 16:00 EDT, Monday 2 November at 16:00 EST
    assert ss.daily_close(date(2026, 10, 30), "us") == utc(2026, 10, 30, 20)
    assert ss.daily_close(date(2026, 11, 2), "us") == utc(2026, 11, 2, 21)
    # CME closes an hour later in UTC terms: 16:00 Chicago = 22:00 UTC in winter
    assert ss.daily_close(date(2026, 1, 9), "futures.cme") == utc(2026, 1, 9, 22)


def test_one_local_clock_or_one_utc_clock_passes_across_dst_but_a_mix_does_not() -> None:
    days = [date(2026, 3, 5), date(2026, 3, 6), date(2026, 3, 9), date(2026, 3, 10)]
    # 16:00 New York is 21:00Z before 8 March (EST) and 20:00Z after (EDT); a fixed 21:00Z is
    # 17:00 EDT after the change
    expected = [ns(2026, 3, 5, 21), ns(2026, 3, 6, 21), ns(2026, 3, 9, 20), ns(2026, 3, 10, 20)]
    local_close = [flat("SPY", t, "500") for t in expected]
    fixed_utc = [flat("SPY", ns(d.year, d.month, d.day, 21), "500") for d in days]
    assert [b.ts_ns for b in normalize_daily(local_close, "close", US)] == expected
    assert [b.ts_ns for b in normalize_daily(fixed_utc, "close", US)] == expected
    mixed = [*fixed_utc[:3], local_close[3]]  # 17:00 local on the 9th, then 16:00 on the 10th
    with pytest.raises(SessionError, match="two clocks"):
        normalize_daily(mixed, "close", US)
    assert ss.mixed_daily_clocks(MarketData.from_bars(local_close)) is None  # one clock


def test_end_stamps_name_the_day_before_on_either_side_of_a_dst_change() -> None:
    ny = US.calendar.tz
    # spring: Sunday 8 March opens at 00:00 EST (05:00Z); +24 h is 01:00 EDT, the next
    # local midnight is 00:00 EDT (04:00Z on the 9th)
    assert session_date(ns(2026, 3, 9, 5), "end", ny) == date(2026, 3, 8)
    assert session_date(ns(2026, 3, 9, 4), "end", ny) == date(2026, 3, 8)
    # fall: Sunday 1 November opens at 00:00 EDT (04:00Z); +24 h is 23:00 EST, the next
    # local midnight is 00:00 EST (05:00Z on the 2nd)
    assert session_date(ns(2026, 11, 2, 4), "end", ny) == date(2026, 11, 1)
    assert session_date(ns(2026, 11, 2, 5), "end", ny) == date(2026, 11, 1)
    with pytest.raises(SessionError, match="neither 24 h after"):
        session_date(ns(2026, 11, 2, 21), "end", ny)


def test_a_half_day_stamped_at_its_own_close_is_on_the_venue_clock() -> None:
    # Friday 27 November 2026 (after Thanksgiving) closes at 13:00 EST = 18:00Z
    days = [date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 27), date(2026, 11, 30)]
    stamps = [ns(2026, 11, d, h) for d, h in ((24, 21), (25, 21), (27, 18), (30, 21))]
    bars = normalize_daily([flat("SPY", t, "500") for t in stamps], "close", US)
    assert [b.ts_ns for b in bars] == [ns(d.year, d.month, d.day, 21) for d in days]


# ------------------------------------------------------------------ labels, clocks, venues


def test_labels_refuse_the_stamps_they_cannot_read() -> None:
    vn = HOSE.calendar.tz
    with pytest.raises(SessionError, match="'start' stamp"):
        session_date(ns(2026, 1, 9, 8), "start", vn)
    with pytest.raises(SessionError, match="unknown daily label"):
        session_date(ns(2026, 1, 9, 8), "midday", vn)
    assert session_date(ns(2026, 1, 9, 23, 30), "utc_date", vn) == date(2026, 1, 9)
    with pytest.raises(SessionError, match="two clocks"):
        normalize_daily(
            [flat("AAA", ns(2026, 1, 8)), flat("AAA", ns(2026, 1, 9, 8))], "utc_date", HOSE
        )


def test_venue_clocks_and_their_overrides() -> None:
    day = date(2026, 1, 9)
    assert ss.daily_close(day, "fx.spot") == utc(2026, 1, 9, 22)  # 17:00 EST roll
    assert ss.daily_close(day, "crypto.spot") == datetime.combine(day, time.max, UTC)
    assert ss.daily_close(day, "us.equity", close=time(20)) == utc(2026, 1, 10, 1)
    with pytest.raises(SessionError):
        ss.daily_clock("nowhere.exchange")


def test_frames_normalize_only_when_label_and_venue_are_declared() -> None:
    days = VN_DAYS[:3]
    frame = Table(
        {
            "symbol": ["AAA"] * 3,
            "ts": [d.isoformat() for d in days],  # date-only cells
            "open": [10.0] * 3,
            "high": [10.0] * 3,
            "low": [10.0] * 3,
            "close": [10.0] * 3,
        }
    )
    kept = market_data_from_frame(frame, tz="Asia/Ho_Chi_Minh")  # date input: local midnight
    assert kept.timeline[0] == ns(2026, 1, 4, 17)
    labelled = market_data_from_frame(
        frame, tz="Asia/Ho_Chi_Minh", session="start", market="vn.hose"
    )
    assert labelled.timeline == tuple(at_08z(d) for d in days)
    with pytest.raises(DataError, match="go together"):
        market_data_from_frame(frame, tz="Asia/Ho_Chi_Minh", session="start")
    with pytest.raises(DataError, match="local midnight"):
        market_data_from_frame(frame, tz="Asia/Ho_Chi_Minh", session="close", market="vn.hose")


@pytest.mark.parametrize("missing", [{3}, set(range(0, 40, 5))])
def test_two_bars_a_session_stay_intraday_when_some_are_missing(missing: set[int]) -> None:
    # 14:30 and 18:30 UTC: gaps of 4 h and 20 h, so half of them or fewer look short
    stamps = [ns(2026, 1, 5 + day, hour, 30) for day in range(20) for hour in (14, 18)]
    bars = [flat("AAA", t) for i, t in enumerate(stamps) if i not in missing]
    assert ss.mixed_daily_clocks(MarketData.from_bars(bars)) is None
    # one bar a day that changes its stamp from 14:30 to 08:30 halfway is still two clocks
    daily = [flat("AAA", t) for t in stamps[:20:2]]
    daily += [flat("AAA", t - 6 * 3600 * 10**9) for t in stamps[20::2]]
    assert ss.mixed_daily_clocks(MarketData.from_bars(daily)) is not None


def test_mixed_clock_check_leaves_intraday_and_single_clock_data_alone() -> None:
    five_min = [flat("AAA", ns(2026, 1, 9, 2, 20) + k * 300_000_000_000) for k in range(12)]
    five_min += [flat("BBB", ns(2026, 1, 9, 2, 20) + k * 300_000_000_000) for k in range(12)]
    assert ss.mixed_daily_clocks(MarketData.from_bars(five_min)) is None
    spy_bars = [flat("SPY", ss.daily_close_ns(d, "us"), "500") for d in SPY_DAYS]
    es_bars = [flat("ES", ss.daily_close_ns(d, "futures.cme"), "5000") for d in SPY_DAYS]
    message = ss.mixed_daily_clocks(MarketData.from_bars(spy_bars + es_bars))
    assert message is not None and "1.0 h apart" in message
