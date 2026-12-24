"""A session that ends at 24:00 holds the bar that ends at midnight.

Sessions store their end as a ``datetime.time``, so a day that trades until midnight ends at
``time.max`` (23:59:59.999999).  The bar engine reads an intraday bar one nanosecond before its
stamp, which ``datetime`` truncates to 23:59:59.999999 for a bar ending at 00:00: that instant
is inside a session that ends at 24:00.  On crypto, spot FX and CME Globex the bar ending at
midnight fills, triggers stops, takes DAY orders and is consolidated like any other; a day
whose session ends earlier (the FX Friday, a CME early close before a holiday) has no such bar.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.detail import IntrabarData
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, OrderStatus, from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.consolidate import TimeBars
from vietquant.fund.universe import cme_rules
from vietquant.markets import get_market
from vietquant.markets.base import MarketRules

# 24-hour markets: (rules, an hourly first stamp before a weekday midnight)
MARKETS = ("crypto.perp", "fx.spot", "futures.cme")


def series(
    rules: MarketRules, first: datetime, n: int, step: int, wide: int | None = None
) -> list[Bar]:
    """``n`` bars of ``step`` minutes, the first ending at ``first`` (venue-local), all at 100;
    the bar of index ``wide`` ranges from 99 to 105."""
    tz = rules.calendar.tz
    start = first.replace(tzinfo=tz)
    out = []
    for i in range(n):
        stamp = to_ns((start + timedelta(minutes=step * i)).astimezone(UTC))
        high, low = (D(105), D(99)) if i == wide else (D(100), D(100))
        out.append(Bar("X", stamp, D(100), high, low, D(100), D(1000)))
    return out


def fill_times(rules: MarketRules, bars: list[Bar], strategy: Strategy) -> list[datetime]:
    config = BacktestConfig(markets={"X": rules}, initial_cash=D(1_000_000), cost=ZeroCost())
    instruments = {"X": Instrument("X", currency=rules.currency)}
    result = run_backtest(MarketData({"X": bars}), instruments, strategy, config)
    return [
        from_ns(f.ts_ns).astimezone(rules.calendar.tz).replace(tzinfo=None) for f in result.fills
    ]


class EveryBar(Strategy):
    name = "every_bar"

    def on_bar(self, ctx: Context) -> None:
        ctx.order("X", D(1))


class SendOnce(Strategy):
    """One buy of ``quantity`` ``symbol`` on the bar stamped ``at`` (default the first bar):
    ``kind`` is ``"stop"`` (a stop at 103), ``"day"`` (a DAY limit at 99.5), ``"day_market"``,
    ``"bracket"`` (target 1145, stop 900), ``"basket"`` (with one ``H``) or an order type such
    as ``"market"`` or ``"at_close"``."""

    name = "send_once"

    def __init__(self, kind: str, at: int | None = None, symbol: str = "X", quantity: int = 1):
        super().__init__()
        self.kind, self.at, self.symbol, self.sent = kind, at, symbol, False
        self.quantity = D(quantity)

    def on_bar(self, ctx: Context) -> None:
        if self.sent or (self.at is not None and ctx.ts_ns != self.at):
            return
        self.sent = True
        symbol, quantity = self.symbol, self.quantity
        if self.kind == "stop":
            ctx.stop(symbol, quantity, D(103))
        elif self.kind == "day":
            ctx.order(symbol, quantity, limit=D("99.5"), tif="day")
        elif self.kind == "day_market":
            ctx.order(symbol, quantity, tif="day")
        elif self.kind == "bracket":
            ctx.bracket(symbol, quantity, stop=D(900), target=D(1145))
        elif self.kind == "basket":
            ctx.basket([(symbol, quantity), ("H", D(1))])
        else:
            ctx.order(symbol, quantity, type=self.kind)


MIDNIGHT = datetime(2026, 3, 11)  # Tuesday to Wednesday
HOURLY, FIVE_MINUTE = (datetime(2026, 3, 10, 22), 60, 5), (datetime(2026, 3, 10, 23, 40), 5, 8)


@pytest.mark.parametrize("market", MARKETS)
@pytest.mark.parametrize(("first", "step", "n"), [HOURLY, FIVE_MINUTE])
def test_the_bar_ending_at_midnight_fills_a_market_order(
    market: str, first: datetime, step: int, n: int
) -> None:
    rules = get_market(market)
    bars = series(rules, first, n, step)
    stamps = [first + timedelta(minutes=step * i) for i in range(n)]
    # an order sent on each bar fills on the next one, midnight included
    assert fill_times(rules, bars, EveryBar()) == stamps[1:]


@pytest.mark.parametrize("market", MARKETS)
def test_a_stop_triggers_and_a_day_order_fills_in_the_bar_ending_at_midnight(market: str) -> None:
    rules = get_market(market)
    # bars end 22:00, 23:00, 00:00, 01:00: only the midnight bar reaches 105 and 99
    bars = series(rules, datetime(2026, 3, 10, 22), 4, 60, wide=2)
    assert fill_times(rules, bars, SendOnce("stop")) == [MIDNIGHT]
    # a DAY limit sent at 22:00: the midnight bar is in its day on every one of these markets
    # (crypto: the order's first bar is dated Tuesday; FX and CME: Tuesday's evening belongs
    # to Wednesday's trade date)
    assert fill_times(rules, bars, SendOnce("day")) == [MIDNIGHT]


@pytest.mark.parametrize(
    ("market", "sent", "filled"),
    [
        ("futures.cme", datetime(2026, 3, 10, 15), datetime(2026, 3, 10, 16)),
        ("futures.cme", datetime(2026, 3, 10, 16), datetime(2026, 3, 11, 16)),
        ("futures.cme", datetime(2026, 3, 10, 18, 30), datetime(2026, 3, 11, 16)),
        ("fx.spot", datetime(2026, 3, 10, 15), datetime(2026, 3, 10, 17)),
        ("fx.spot", datetime(2026, 3, 10, 18, 30), datetime(2026, 3, 11, 17)),
    ],
)
def test_an_at_close_order_fills_at_the_close_of_its_trade_date(
    market: str, sent: datetime, filled: datetime
) -> None:
    """The evening that opens the next trade date is not part of the day's close: an order sent
    on the close or in the evening fills at the next day's close (16:00 Chicago, 17:00 New
    York), not in the evening or at midnight."""
    rules = get_market(market)
    bars = series(rules, datetime(2026, 3, 10, 14, 5), 12 * 28, 5)  # Tuesday 14:05 to Wednesday
    at = to_ns(sent.replace(tzinfo=rules.calendar.tz))
    assert fill_times(rules, bars, SendOnce("at_close", at)) == [filled]


@pytest.mark.parametrize("market", ["fx.spot", "futures.cme"])
def test_an_at_open_order_fills_at_the_evening_reopening(market: str) -> None:
    """A trade date opens with the evening before (17:00): an order sent on Tuesday morning
    fills on the first bar of Wednesday's trade date, ending Tuesday at 18:00."""
    rules = get_market(market)
    bars = series(rules, datetime(2026, 3, 10, 10), 17, 60)  # Tuesday 10:00 to Wednesday 02:00
    assert fill_times(rules, bars, SendOnce("at_open")) == [datetime(2026, 3, 10, 18)]


def test_no_bar_at_midnight_before_the_fx_weekend_or_a_cme_holiday() -> None:
    fx = get_market("fx.spot")
    # Thursday 22:00 to Saturday 01:00 New York: Friday closes at 17:00
    bars = series(fx, datetime(2026, 3, 12, 22), 28, 60)
    fills = fill_times(fx, bars, EveryBar())
    assert datetime(2026, 3, 13, 0) in fills
    assert max(fills) == datetime(2026, 3, 13, 17)
    # CME equity closes at 12:15 on Thursday 24 December 2026 and reopens on Sunday: the bar
    # ending on Christmas Day at 00:00 does not trade, the one ending on the 24th does
    cme = get_market("futures.cme")
    fills = fill_times(cme, series(cme, datetime(2026, 12, 23, 22), 28, 60), EveryBar())
    assert datetime(2026, 12, 24, 0) in fills
    assert max(fills) == datetime(2026, 12, 24, 12)


def test_cme_crypto_trades_through_the_weekend_midnights_of_2026() -> None:
    """CME crypto trades around the clock from 29 May 2026 (SER-9740R) with a 02:00-04:00
    Saturday maintenance: the bars ending Saturday and Sunday at 00:00 fill."""
    btc = cme_rules("BTC")
    bars = series(btc, datetime(2026, 6, 26, 22), 30, 60)  # Friday 22:00 to Sunday 03:00
    fills = set(fill_times(btc, bars, EveryBar()))
    assert {datetime(2026, 6, 27, 0), datetime(2026, 6, 28, 0)} <= fills
    assert not fills & {datetime(2026, 6, 27, 3), datetime(2026, 6, 27, 4)}


@pytest.mark.parametrize("market", MARKETS)
def test_time_bars_keep_the_bar_ending_at_midnight(market: str) -> None:
    rules = get_market(market)
    bars = series(rules, datetime(2026, 3, 10, 23, 5), 24, 5)  # 23:05 to 01:00
    cons = TimeBars("1h", symbol="X", calendar=rules)
    hourly = cons.feed(bars)
    tz = rules.calendar.tz
    assert cons.skipped == 0
    closes = [from_ns(b.ts_ns).astimezone(tz).replace(tzinfo=None) for b in hourly]
    assert closes == [MIDNIGHT, MIDNIGHT + timedelta(hours=1)]
    assert [b.volume for b in hourly] == [12 * 1000, 12 * 1000]


def mixed_run(
    market: str | None,
    stamps: dict[date, datetime],
    sent: datetime,
    kind: str = "market",
    *,
    tz: Any = None,
    flat: bool = False,
    detail: bool = False,
) -> Any:
    """Hourly bars of ``H`` (no market rules) from 1 to 31 March 2026 beside one bar of ``D`` per
    entry of ``stamps`` (venue-local stamp of the bar of that day, opening at 100 times the day
    of the month and ranging over -10/+50 around it; ``flat``: one price, 20,000), and one buy
    of ``D`` sent at ``sent`` (venue-local).  ``market=None`` runs ``D`` without market rules,
    in zone ``tz``.  ``detail`` adds hourly detail bars of ``D`` stamped 10:00 to 16:00 on the
    day of each bar, the one stamped at h:00 opening at the bar's open plus h."""
    rules = None if market is None else get_market(market)
    zone = tz if rules is None else rules.calendar.tz
    start = datetime(2026, 3, 1, tzinfo=UTC)
    one = (D(50), D(50), D(50), D(50), D(1))
    hourly = [Bar("H", to_ns(start + timedelta(hours=i)), *one) for i in range(1, 24 * 30)]
    daily, finer = [], []
    for day, stamp in stamps.items():
        o = D(20_000) if flat else D(100 * day.day)
        high, low, close = (o, o, o) if flat else (o + 50, o - 10, o + 40)
        daily.append(Bar("D", to_ns(stamp.replace(tzinfo=zone)), o, high, low, close, D(900)))
        for h in range(10, 17) if detail else ():
            p = o + h
            finer.append(Bar("D", to_ns(datetime.combine(day, time(h), zone)), p, p, p, p, D(9)))
    currency = "USD" if rules is None else rules.currency
    config = BacktestConfig(
        markets={} if rules is None else {"D": rules},
        initial_cash=D(10**8),
        base_currency=currency,
        cost=ZeroCost(),
        detail=IntrabarData(finer) if detail else None,
    )
    instruments = {s: Instrument(s, currency=currency) for s in ("H", "D")}
    lot = 100 if market is not None and market.startswith("vn.") else 1
    strategy = SendOnce(kind, to_ns(sent.replace(tzinfo=zone)), "D", lot)
    return run_backtest(MarketData({"H": hourly, "D": daily}), instruments, strategy, config)


WEEK = [date(2026, 3, d) for d in range(9, 14)]  # Monday 9 to Friday 13 March
TUE_10, TUE_20 = datetime(2026, 3, 10, 10), datetime(2026, 3, 10, 20)


def at_clock(clock: time) -> Any:
    return lambda d: datetime.combine(d, clock)


def at_next_midnight(d: date) -> datetime:
    return datetime.combine(d + timedelta(days=1), time.min)


@pytest.mark.parametrize(
    ("market", "stamp", "sent", "price"),
    [
        ("crypto.spot", at_next_midnight, TUE_20, 1100),
        ("crypto.spot", at_clock(time.max), TUE_20, 1100),
        ("fx.spot", at_clock(time(17)), TUE_20, 1200),
        ("fx.spot", at_next_midnight, TUE_10, 1100),
        ("fx.spot", at_next_midnight, TUE_20, 1200),
        ("futures.cme", at_clock(time(16)), TUE_10, 1100),
        ("futures.cme", at_clock(time(16)), TUE_20, 1200),
        ("futures.cme", at_next_midnight, TUE_10, 1100),
        ("futures.cme", at_next_midnight, TUE_20, 1200),
        ("us.equity", at_clock(time(16)), TUE_10, 1100),
        ("us.equity", at_clock(time(16)), TUE_20, 1100),
        ("us.equity", at_next_midnight, TUE_10, 1100),
        ("us.equity", at_next_midnight, TUE_20, 1100),
        ("vn.hose", at_clock(time(15)), TUE_10, 1100),
        ("vn.hose", at_next_midnight, TUE_10, 1100),
        ("vn.hose", at_next_midnight, TUE_20, 1100),
    ],
)
def test_a_daily_bar_beside_hourly_ones_fills_only_orders_sent_before_it_began(
    market: str, stamp: Any, sent: datetime, price: int
) -> None:
    """A daily bar holds a whole trade date, whatever its stamp (at the close, at the next local
    midnight, at 23:59:59.999999, at 17:00 New York): an order sent on Tuesday fills at the open
    of the first trade date that opens after it, never at Tuesday's open (1000).  A Globex or FX
    trade date opens at 17:00 the evening before: Wednesday's (1100) for an order sent on
    Tuesday at 10:00, Thursday's (1200) for one sent at 20:00."""
    result = mixed_run(market, {d: stamp(d) for d in WEEK}, sent)
    assert [f.price for f in result.fills] == [D(price)]


@pytest.mark.parametrize(
    ("kind", "detail", "fills"),
    [
        ("bracket", False, [("D", 1100), ("D", 1200)]),
        ("basket", False, [("D", 1100), ("H", 50)]),
        ("market", True, [("D", 1110)]),
    ],
)
def test_brackets_baskets_and_detail_bars_of_a_daily_symbol_wait_for_its_next_bar(
    kind: str, detail: bool, fills: list[tuple[str, int]]
) -> None:
    """NYSE daily bars stamped at the next midnight, an order sent on Tuesday at 20:00: a
    bracket's entry fills at Wednesday's open and its target (1145, inside Wednesday's range) on
    Thursday's bar, not on the bar of the entry; a basket waits for Wednesday's bar of ``D``;
    with detail bars the order fills on Wednesday's first one (10:00, 1110), not Tuesday's."""
    result = mixed_run("us.equity", {d: at_next_midnight(d) for d in WEEK}, TUE_20, kind,
                       detail=detail)  # fmt: skip
    assert [(f.symbol, f.price) for f in result.fills] == [(s, D(p)) for s, p in fills]


HALTED = {d: datetime.combine(d, time(16)) for d in (date(2026, 3, x) for x in (5, 6, 9, 13, 16))}


def test_a_daily_bar_after_a_halt_and_a_weekly_bar_begin_on_their_own_day() -> None:
    """NYSE daily bars with a halt from Tuesday 10 to Thursday 12 March: an order sent on
    Wednesday fills at Friday's open (1300).  Weekly bars stamped on Fridays: an order sent on
    Wednesday 11 March fills at the open of the next week (the bar of Friday 20 March, 2000), not
    at that week's Monday open (the bar of Friday 13 March)."""
    halted = mixed_run("us.equity", HALTED, datetime(2026, 3, 11, 10))
    assert [f.price for f in halted.fills] == [D(1300)]
    fridays = {d: datetime.combine(d, time(16)) for d in (date(2026, 3, x) for x in (6, 13, 20))}
    weekly = mixed_run("us.equity", fridays, datetime(2026, 3, 11, 10))
    assert [f.price for f in weekly.fills] == [D(2000)]


def test_a_day_order_of_a_daily_symbol_ends_with_its_trade_date() -> None:
    """A DAY order sent on Monday evening is for Tuesday; the symbol is halted until Friday, so
    the order expires at Tuesday's close, as in a run of daily bars."""
    result = mixed_run("us.equity", HALTED, datetime(2026, 3, 9, 20), "day_market")
    (order,) = result.orders
    assert (order.status, result.fills) == (OrderStatus.EXPIRED, ())
    tz = get_market("us.equity").calendar.tz
    assert order.history[-1].ts_ns == to_ns(datetime(2026, 3, 10, 16, tzinfo=tz))


def test_daily_bars_without_rules_stay_daily_across_a_clock_change() -> None:
    """Without market rules, daily bars stamped at 16:00 New York move from 21:00 to 20:00 UTC
    on 8 March 2026 and are still daily: an order sent on Tuesday 10 March at 11:00 fills at
    Wednesday's open, not Tuesday's."""
    days = [date(2026, 3, d) for d in (4, 5, 6, 9, 10, 11, 12)]
    stamps = {d: datetime.combine(d, time(16)) for d in days}
    plain = mixed_run(None, stamps, datetime(2026, 3, 10, 11), tz=ZoneInfo("America/New_York"))
    assert [f.price for f in plain.fills] == [D(1100)]


def test_a_daily_bar_off_the_calendar_beside_hourly_ones_is_reported() -> None:
    saturday = {d: datetime.combine(d, time(16)) for d in [*WEEK, date(2026, 3, 14)]}
    result = mixed_run("us.equity", saturday, TUE_10)
    assert any(w.startswith("D: 1 daily bar(s) fall on days that are not") for w in result.warnings)


def test_a_stock_printing_only_in_the_closing_auction_stays_intraday() -> None:
    """A HOSE stock whose only prints are at 14:45 has one price at its stamp: an at_close order
    sent on Tuesday at 10:00 fills at Tuesday's 14:45 bar."""
    stamps = {d: datetime.combine(d, time(14, 45)) for d in WEEK}
    result = mixed_run("vn.hose", stamps, TUE_10, "at_close", flat=True)
    tz = get_market("vn.hose").calendar.tz
    assert [from_ns(f.ts_ns).astimezone(tz).replace(tzinfo=None) for f in result.fills] == [
        datetime(2026, 3, 10, 14, 45)
    ]


@pytest.mark.parametrize(
    ("root", "step", "filled"),
    [
        (None, 60, (13, 0)),
        (None, 30, (12, 30)),
        (None, 5, (12, 15)),
        ("CL", 60, (14, 0)),
        ("CL", 30, (14, 0)),
    ],
)
def test_an_at_close_order_fills_on_a_globex_half_day(
    root: str | None, step: int, filled: tuple[int, int]
) -> None:
    """CME equity closes at 12:15 Chicago on Friday 27 November 2026, energy at 13:45, and both
    reopen on Sunday: the bar that holds the close (stamped 13:00 on hourly bars, 12:30 on
    half-hour bars, 14:00 for energy) fills an at_close order sent that morning."""
    rules = get_market("futures.cme") if root is None else cme_rules(root)
    bars = series(rules, datetime(2026, 11, 27, 8), 8 * 60 // step, step)
    at = to_ns(datetime(2026, 11, 27, 9, tzinfo=rules.calendar.tz))
    assert fill_times(rules, bars, SendOnce("at_close", at)) == [datetime(2026, 11, 27, *filled)]


class Signals(Strategy):
    """``from_signals`` with ``size_type="amount"`` (long only) in the bar engine."""

    name = "signals"

    def __init__(self, entries: Any, exits: Any) -> None:
        super().__init__()
        self.entries, self.exits, self.bar = entries, exits, 0

    def on_bar(self, ctx: Context) -> None:
        t = self.bar
        self.bar += 1
        held = ctx._held("X")
        if self.entries[t, 0] and not self.exits[t, 0] and held <= 0:
            ctx.order("X", D(1))
        elif self.exits[t, 0] and not self.entries[t, 0] and held > 0:
            ctx.order_target_quantity("X", D(0))


@pytest.mark.parametrize("market", MARKETS)
def test_the_bar_engine_fills_the_midnight_bar_as_the_fast_engine_does(market: str) -> None:
    np = pytest.importorskip("numpy")
    from vietquant.fast.panel import Panel
    from vietquant.fast.portfolio import from_signals

    rules = get_market(market)
    tz = rules.calendar.tz
    rng = np.random.default_rng(7)
    start = datetime(2026, 3, 9, 18, tzinfo=tz)  # Monday evening to Thursday morning
    bars, close = [], 100.0
    for i in range(60):
        end = start + timedelta(hours=i)
        if market == "futures.cme" and end.hour == 17:
            continue  # the Globex 16:00-17:00 pause
        opening = close
        close = round(opening + float(rng.normal(0, 1)), 2)
        high, low = max(opening, close) + 0.5, min(opening, close) - 0.5
        prices = (D(str(opening)), D(f"{high:.2f}"), D(f"{low:.2f}"), D(str(close)))
        bars.append(Bar("X", to_ns(end.astimezone(UTC)), *prices, D(1000)))
    hours = [from_ns(b.ts_ns).astimezone(tz).hour for b in bars]
    entries = np.array([[h == 23] for h in hours])  # fills in the bar ending at 00:00
    exits = np.array([[h == 5] for h in hours])
    config = BacktestConfig(markets={"X": rules}, initial_cash=D(100_000), cost=ZeroCost())
    instruments = {"X": Instrument("X", currency=rules.currency)}
    data = MarketData({"X": bars})
    event = run_backtest(data, instruments, Signals(entries, exits), config)
    midnights = [f for f in event.fills if from_ns(f.ts_ns).astimezone(tz).hour == 0]
    assert len(midnights) == 3  # Tuesday, Wednesday and Thursday
    fast = from_signals(
        Panel.from_market_data(data),
        entries,
        exits,
        size=1,
        size_type="amount",
        direction="long",
        leverage=None,
        init_cash=100_000.0,
        freq=365 * 24,
    )
    expected = np.array([float(x) for x in event.equity])
    assert np.abs(fast.equity[0] / expected - 1).max() < 1e-12
