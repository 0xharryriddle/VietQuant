"""Audit of the bar engine: fills on the venue tick ladder, input validation, and cross-checks
against hand-rolled references (cash/position bookkeeping, T+2 sell lock, bonus shares, causal
higher timeframes)."""

from __future__ import annotations

import random
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage, TouchFill
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.corporate import ActionType, CorporateAction
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    Phase,
    PriceBand,
    Session,
    TickLadder,
    TradingCalendar,
)

ICT = timezone(timedelta(hours=7))
SYM = "AAA"


class Script(Strategy):
    """Run ``plan[i](ctx)`` on the i-th bar."""

    name = "script"

    def __init__(self, plan) -> None:
        super().__init__()
        self._plan, self._i = plan, -1

    def on_start(self, ctx: Context) -> None:
        self._i = -1

    def on_bar(self, ctx: Context) -> None:
        self._i += 1
        step = self._plan.get(self._i)
        if step is not None:
            step(ctx)


def hose_like() -> MarketRules:
    sessions = [
        Session(Phase.OPENING_AUCTION, time(9, 0), time(9, 15)),
        Session(Phase.CONTINUOUS, time(9, 15), time(11, 30)),
        Session(Phase.BREAK, time(11, 30), time(13, 0)),
        Session(Phase.CONTINUOUS, time(13, 0), time(14, 30)),
        Session(Phase.CLOSING_AUCTION, time(14, 30), time(14, 45)),
    ]
    return MarketRules(
        id="test.hose",
        name="HOSE-like",
        currency="VND",
        calendar=TradingCalendar("TEST", ICT, sessions),
        ticks=TickLadder(((D(0), D(10)), (D(10_000), D(50)), (D(50_000), D(100)))),
        lot_size=D(100),
        band=PriceBand(D("0.07")),
        settlement_days=2,
        sell_unsettled=False,
        allow_short=False,
        fees=FeeSchedule(commission_bps=D(15), sell_tax_bps=D(10)),
    )


def vn_daily(rows, start=date(2026, 3, 2)) -> MarketData:
    """One bar per calendar day stamped 00:00 UTC (the same date in Hanoi)."""
    bars = []
    for i, (o, h, low, c) in enumerate(rows):
        day = datetime.combine(start + timedelta(days=i), time(0), tzinfo=UTC)
        bars.append(Bar(SYM, to_ns(day), D(o), D(h), D(low), D(c), D(1_000_000)))
    return MarketData.from_bars(bars)


def run_vn(rows, plan, **config):
    instrument = Instrument(SYM, currency="VND", tick_size=D(10), lot_size=D(1))
    cfg = BacktestConfig(
        initial_cash=D(10_000_000_000),
        base_currency="VND",
        markets={SYM: hose_like()},
        **config,
    )
    return run_backtest(vn_daily(rows), {SYM: instrument}, Script(plan), cfg)


def flat(price):
    return (price, price, price, price)


# ------------------------------------------------------------------ fills stay on the ladder


def test_slippage_fill_is_snapped_to_the_ladder_not_the_flat_tick():
    rows = [flat(60_000)] * 3 + [(60_000, 60_500, 59_000, 60_000)] * 3
    plan = {
        0: lambda c: c.order(SYM, D(100)),
        2: lambda c: c.order(SYM, D(-100)),
    }
    result = run_vn(rows, plan, slippage=FixedBpsSlippage(D(5)))
    sell = next(f for f in result.fills if f.side is Side.SELL)
    # 60_000 less 5 bps = 59_970: above 50_000 the ladder step is 100, an adverse sell snaps down
    assert sell.price == D(59_900)
    assert all(f.price % 100 == 0 for f in result.fills)


def test_through_policy_uses_the_ladder_tick_below_a_ladder_bound():
    # buy limit 50_000: one tick through is 49_950 (the 50-VND step below the 100-VND bound)
    rows = [flat(50_000), flat(50_000), (50_000, 50_000, 49_950, 50_000), flat(50_000)]
    result = run_vn(
        rows, {0: lambda c: c.order(SYM, D(100), limit=D(50_000))}, fill=TouchFill("through")
    )
    assert [(f.price, f.ts_ns // NS_PER_DAY) for f in result.fills] == [(D(50_000), 20_516)]


def test_trailing_stop_level_is_on_the_ladder():
    rows = [flat(60_000), flat(60_000), (60_000, 61_000, 60_000, 61_000)] + [
        (61_000, 61_000, 60_500, 60_500)
    ] * 2
    plan = {
        0: lambda c: c.order(SYM, D(100)),
        1: lambda c: c.trailing_stop(SYM, D(-100), D(333)),
    }
    result = run_vn(rows, plan)
    stop = next(r for r in result.orders if r.order.id == 2)
    assert stop.level is not None and stop.level % 100 == 0


# ----------------------------------------------------------------------- input validation


@pytest.mark.parametrize("bad", [D("NaN"), D("Infinity"), D("-Infinity"), None])
def test_non_finite_quantities_raise_value_error(bad):
    rows = [(100, 101, 99, 100)] * 3

    def go(ctx: Context) -> None:
        with pytest.raises(ValueError):
            ctx.order(SYM, bad)
        with pytest.raises(ValueError):
            ctx.order_target_quantity(SYM, bad)

    run_backtest(
        MarketData.from_bars(
            [
                Bar(SYM, i * NS_PER_DAY, D(o), D(h), D(low), D(c), D(1000))
                for i, (o, h, low, c) in enumerate(rows, 1)
            ]
        ),
        {SYM: Instrument(SYM)},
        Script({0: go}),
        BacktestConfig(initial_cash=D(1000)),
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_target_percent_raises_value_error(bad):
    bars = [Bar(SYM, i * NS_PER_DAY, D(100), D(101), D(99), D(100), D(1000)) for i in (1, 2)]

    def go(ctx: Context) -> None:
        with pytest.raises(ValueError, match="finite"):
            ctx.order_target_percent(SYM, bad)

    run_backtest(
        MarketData.from_bars(bars),
        {SYM: Instrument(SYM)},
        Script({0: go}),
        BacktestConfig(initial_cash=D(1000)),
    )


# ------------------------------------------- independent reference: hand-rolled bookkeeping


def _random_bars(seed: int, n: int = 80) -> list[Bar]:
    rng = random.Random(seed)
    price, bars = 100.0, []
    for i in range(1, n + 1):
        o = round(price * (1 + rng.uniform(-0.01, 0.01)), 2)
        c = round(o * (1 + rng.uniform(-0.03, 0.03)), 2)
        h = round(max(o, c) * 1.005, 2)
        low = round(min(o, c) * 0.995, 2)
        bars.append(
            Bar(SYM, i * NS_PER_DAY, D(str(o)), D(str(h)), D(str(low)), D(str(c)), D(10**6))
        )
        price = c
    return bars


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("bps", [0, 10])
def test_target_position_pnl_matches_a_hand_rolled_simulator(seed, bps):
    bars = _random_bars(seed)
    rng = random.Random(seed + 100)
    targets = [D(rng.choice([-50, 0, 100, 150])) for _ in bars]

    class Targets(Strategy):
        name = "targets"

        def __init__(self) -> None:
            super().__init__()
            self.i = 0

        def on_start(self, ctx: Context) -> None:
            self.i = 0

        def on_bar(self, ctx: Context) -> None:
            ctx.order_target_quantity(SYM, targets[self.i])
            self.i += 1

    result = run_backtest(
        MarketData.from_bars(bars),
        {SYM: Instrument(SYM, tick_size=D("0.01"))},
        Targets(),
        BacktestConfig(initial_cash=D(1_000_000), max_leverage=D(5), cost=BpsCommission(D(bps))),
    )
    # reference: a signal on bar i-1 trades at the open of bar i, commission bps of notional
    cash, pos = D(1_000_000), D(0)
    for i in range(1, len(bars)):
        delta = targets[i - 1] - pos
        if delta:
            price = bars[i].open
            cash -= delta * price + abs(delta) * price * D(bps) / 10_000
            pos = targets[i - 1]
    expected = cash + pos * bars[-1].close
    assert result.equity[-1] == expected
    assert result.cash[-1] == cash


def test_no_fill_on_the_signal_bar_and_next_open_is_used():
    bars = [
        Bar(SYM, i * NS_PER_DAY, D(100 + i), D(110 + i), D(90 + i), D(100 + i), D(1000))
        for i in (1, 2, 3)
    ]
    result = run_backtest(
        MarketData.from_bars(bars),
        {SYM: Instrument(SYM)},
        Script({0: lambda c: c.order(SYM, D(1))}),
        BacktestConfig(initial_cash=D(10_000)),
    )
    (fill,) = result.fills
    assert fill.ts_ns == 2 * NS_PER_DAY and fill.price == D(102)


# ------------------------------------------------------------------ T+2 against an independent rule


def test_t_plus_2_sell_lock_matches_an_independent_check():
    rng = random.Random(7)
    start = date(2026, 3, 2)
    days = []
    d = start
    while len(days) < 60:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    bars = [
        Bar(
            SYM,
            to_ns(datetime.combine(day, time(0), tzinfo=UTC)),
            D(50_000),
            D(50_000),
            D(50_000),
            D(50_000),
            D(10**6),
        )
        for day in days
    ]
    sizes = {
        i: rng.choice([-300, -100, 100, 200, 400]) for i in range(len(bars)) if rng.random() < 0.7
    }
    plan = {i: (lambda c, q=q: c.order(SYM, D(q))) for i, q in sizes.items()}
    instrument = Instrument(SYM, currency="VND", tick_size=D(10))
    rules = hose_like()
    result = run_backtest(
        MarketData.from_bars(bars),
        {SYM: instrument},
        Script(plan),
        BacktestConfig(initial_cash=D(10**10), base_currency="VND", markets={SYM: rules}),
    )
    index = {day: i for i, day in enumerate(days)}
    held, bought = D(0), []
    sells = 0
    for fill in result.fills:
        day = datetime.fromtimestamp(fill.ts_ns / 1e9, UTC).date()
        i = index[day]
        if fill.side is Side.BUY:
            bought.append((i, fill.quantity))
            held += fill.quantity
        else:
            sells += 1
            locked = sum(q for j, q in bought if j > i - 2)  # bought on D is sellable on D + 2
            assert fill.quantity <= held - locked
            held -= fill.quantity
    assert sells > 3
    # the fees are exactly commission on both sides and 10 bps tax on sells, charged once
    paid = sum(f.fee for f in result.fills)
    expected = sum(
        f.quantity * f.price * (D(25) if f.side is Side.SELL else D(15)) / 10_000
        for f in result.fills
    )
    assert paid == expected


# ------------------------------------------------------------------ corporate action by hand


def test_bonus_shares_fraction_paid_in_cash_and_equity_is_continuous():
    ex = date(1970, 1, 1) + timedelta(days=3)
    action = CorporateAction(SYM, ex, ActionType.STOCK_DIVIDEND, D("0.15"))
    price_after = D(100) / D("1.15")
    bars = [Bar(SYM, i * NS_PER_DAY, *(D(100),) * 4, D(1000)) for i in (1, 2, 3)]
    bars += [Bar(SYM, i * NS_PER_DAY, *(price_after,) * 4, D(1000)) for i in (4, 5)]
    result = run_backtest(
        MarketData.from_bars(bars),
        {SYM: Instrument(SYM)},
        Script({0: lambda c: c.order(SYM, D(10))}),
        BacktestConfig(initial_cash=D(10_000), corporate_actions=(action,)),
    )
    (position,) = result.final_positions
    assert position.quantity == D(11)  # 10 * 1.15 = 11.5: 11 shares ...
    # ... and the 0.5 share paid in cash at the ex-date reference price 100 / 1.15
    assert result.cash[-1] == D(10_000) - D(1000) + D("0.5") * price_after
    assert abs(result.equity[-1] - D(10_000)) < D("1e-18")


# ------------------------------------------------------------ multi-timeframe causality


def test_higher_timeframe_bars_are_published_only_when_complete():
    hour = 3600 * 10**9
    base = 19_000 * NS_PER_DAY
    bars = [
        Bar(SYM, base + h * hour, D(100 + h), D(101 + h), D(99 + h), D(100 + h), D(10))
        for h in range(1, 24 * 4 + 1)
    ]
    seen: list[tuple[int, list[Bar]]] = []

    class Watch(Strategy):
        name = "watch"

        def on_start(self, ctx: Context) -> None:
            seen.clear()
            self.informative("1d")

        def on_bar(self, ctx: Context) -> None:
            seen.append((ctx.ts_ns, ctx.bars(SYM, 5, "1d")))

    run_backtest(MarketData.from_bars(bars), {SYM: Instrument(SYM)}, Watch(), BacktestConfig())
    for ts, daily in seen:
        hours = (ts - base) // hour
        assert len(daily) == min(hours // 24, 3) or len(daily) == hours // 24
        for bar in daily:
            edge = (bar.ts_ns - base) // hour
            assert bar.ts_ns <= ts and edge % 24 == 0
            assert bar.close == D(100 + edge)  # the close of the last hourly bar of that day
            assert bar.open == D(100 + edge - 23)
            assert bar.high == D(101 + edge) and bar.low == D(99 + edge - 23)


@pytest.mark.parametrize("cash_first", [True, False])
def test_cash_dividend_is_paid_on_pre_bonus_shares_whatever_the_input_order(cash_first):
    ex = date(1970, 1, 1) + timedelta(days=3)
    cash = CorporateAction(SYM, ex, ActionType.CASH_DIVIDEND, D(10))
    bonus = CorporateAction(SYM, ex, ActionType.STOCK_DIVIDEND, D("0.1"))
    actions = (cash, bonus) if cash_first else (bonus, cash)
    bars = [Bar(SYM, i * NS_PER_DAY, *(D(100),) * 4, D(1000)) for i in (1, 2, 3)]
    bars += [Bar(SYM, i * NS_PER_DAY, *(D(90) / D("1.1"),) * 4, D(1000)) for i in (4, 5)]
    result = run_backtest(
        MarketData.from_bars(bars),
        {SYM: Instrument(SYM)},
        Script({0: lambda c: c.order(SYM, D(100))}),
        BacktestConfig(initial_cash=D(100_000), corporate_actions=actions),
    )
    # 100 old shares x 10 = 1000 of dividend (not 110 x 10); the bonus adds 10 shares
    assert result.cash[-1] == D(100_000) - D(10_000) + D(1000)
    assert result.final_positions[0].quantity == D(110)


def test_target_orders_net_resting_orders_while_bars_are_missing():
    def mk(sym, i, p):
        return Bar(sym, (19_000 + i) * NS_PER_DAY, D(p), D(p), D(p), D(p), D(1000))

    class Target(Strategy):
        name = "target"

        def on_bar(self, ctx: Context) -> None:
            ctx.order_target_percent("B", 0.5)

    bars = [mk("A", i, 100) for i in range(8)] + [mk("B", i, 50) for i in (0, 5, 6, 7)]
    result = run_backtest(
        MarketData.from_bars(bars),
        {"A": Instrument("A"), "B": Instrument("B")},
        Target(),
        BacktestConfig(initial_cash=D(100_000)),
    )
    assert [(f.quantity, f.price) for f in result.fills] == [(D(1000), D(50))]
    assert result.final_positions[0].quantity == D(1000)


def test_target_orders_ignore_resting_protective_stops():
    bars = [Bar(SYM, i * NS_PER_DAY, *(D(100),) * 4, D(1000)) for i in range(1, 6)]

    class Held(Strategy):
        name = "held"

        def on_bar(self, ctx: Context) -> None:
            ctx.order_target_quantity(SYM, D(100))
            if ctx.position(SYM).quantity == 100 and not ctx.open_orders(SYM):
                ctx.stop(SYM, D(-100), D(50), reduce_only=True)

    result = run_backtest(
        MarketData.from_bars(bars),
        {SYM: Instrument(SYM)},
        Held(),
        BacktestConfig(initial_cash=D(10**6)),
    )
    assert result.final_positions[0].quantity == D(100)


def test_trailing_exit_extreme_starts_at_the_fill_and_includes_the_fill_bar():
    # entry fills at 100 (bar 2 open); bar 2 then trades up to 130 and closes at 101.  The open
    # fill precedes that range, so the 10-point trail follows it: level 120, which bar 3 (open
    # 101, already below it) gaps through: sold at the open.  Trailing from the fill alone gives 90
    # and no sale on bar 3.
    rows = [(100, 101, 99, 100), (100, 130, 99, 101), (101, 105, 95, 100), (100, 105, 96, 100)]
    bars = [Bar(SYM, i * NS_PER_DAY, *(D(x) for x in r), D(1000)) for i, r in enumerate(rows, 1)]

    result = run_backtest(
        MarketData.from_bars(bars),
        {SYM: Instrument(SYM)},
        Script({0: lambda c: c.bracket(SYM, D(1), trail=D(10))}),
        BacktestConfig(initial_cash=D(10_000)),
    )
    assert [(f.side, f.ts_ns // NS_PER_DAY, f.price) for f in result.fills] == [
        (Side.BUY, 2, D(100)),
        (Side.SELL, 3, D(101)),
    ]
