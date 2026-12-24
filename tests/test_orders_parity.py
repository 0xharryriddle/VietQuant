"""Bar engine vs runtime simulated venue: strategies that use stops, brackets and trailing stops
must produce identical fills, equity and order outcomes."""

from __future__ import annotations

import math
import random
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

import pytest

from vietquant import markets
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import (
    BarExecutionModel,
    BpsCommission,
    FixedBpsSlippage,
    NoSlippage,
    TouchFill,
)
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, Trail, TrailKind, to_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import BarStrategyAdapter
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
START = datetime(2025, 1, 1, tzinfo=UTC)
CASH = D(1_000_000)


class Exits(Strategy):
    """Every ``every`` bars a flat symbol gets an entry with protective exits."""

    name = "exits-plan"

    def __init__(self, mode: str, every: int = 6) -> None:
        super().__init__(mode=mode, every=every)
        self.mode, self.every, self.i = mode, every, -1

    def on_start(self, ctx: Context) -> None:
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        if self.i % self.every:
            return
        for symbol in ctx.symbols:
            price = ctx.price(symbol)
            if price is None or ctx.portfolio.position(symbol).quantity != 0:
                continue
            if ctx.open_orders(symbol):
                continue
            if self.mode == "bracket":
                ctx.bracket(
                    symbol, D(100), stop=price * D("0.97"), target=price * D("1.03"),
                    time_stop_bars=5,
                )  # fmt: skip
            elif self.mode == "trail":
                ctx.bracket(
                    symbol, D(100), stop=price * D("0.95"),
                    trail=Trail(TrailKind.BPS, D(150)),
                )  # fmt: skip


def _universe(seed: int):
    return synthetic_universe(
        ["AAA", "BBB", "CCC"], start=START, periods=200, seed=seed, jump_intensity=25.0
    )


def _runtime(strategy, instruments, bars):
    rules = {
        f"SIM:{s}": rules_from_instrument("SIM", i, currency="USD", commission_bps=D(10))
        for s, i in instruments.items()
    }
    venue = SimulatedVenue(rules.__getitem__, max_leverage=D(1))
    rt = Runtime(rules=rules, venue=venue, initial_cash=CASH, currency="USD")
    rt.add_strategy(
        BarStrategyAdapter(
            strategy, instruments=[f"SIM:{s}" for s in sorted(instruments)], specs=instruments
        )
    )
    rt.run(bar_events(bars))
    return rt


@pytest.mark.parametrize("mode", ["bracket", "trail"])
@pytest.mark.parametrize("seed", [3, 11])
def test_exit_strategies_match_between_engine_and_runtime(mode, seed):
    instruments, bars = _universe(seed)
    expected = run_backtest(
        MarketData.from_bars(bars),
        instruments,
        Exits(mode),
        BacktestConfig(initial_cash=CASH, cost=BpsCommission(D(10))),
    )
    rt = _runtime(Exits(mode), instruments, bars)
    assert len(expected.fills) > 10, "the scenario must trade"
    got = [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init, f.fee)
        for f in rt.cache.fills()
    ]
    assert got == [(f.symbol, f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    assert rt.accounting.cash == expected.cash[-1]
    # the exits really fired as stops / targets / time stops, not only entries
    tags = {r.order.tag for r in expected.orders if r.filled_quantity}
    assert tags & {"stop", "target", "trail", "time_stop"}


# --------------------------------------------------------------------------- VN rules


def _vn_bars(rows):
    out, day = [], date(2026, 11, 9)
    for row in rows:
        while day.weekday() >= 5:
            day += timedelta(days=1)
        out.append(
            Bar("AAA", to_ns(datetime.combine(day, time(0), tzinfo=UTC)), *map(D, row), D(10**6))
        )
        day += timedelta(days=1)
    return out


class VnStops(Strategy):
    """Buy 600, protect each buy fill with a stop; on HOSE that stop is emulated, waits out T+2
    settlement and meets a floor-locked bar."""

    name = "vn-stops"

    def __init__(self, mode: str) -> None:
        super().__init__(mode=mode)
        self.mode, self.i = mode, -1

    def on_start(self, ctx: Context) -> None:
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        if self.i == 0:
            ctx.order("AAA", D(600))

    def on_fill(self, ctx: Context, fill) -> None:
        if fill.side.value == "buy":
            ctx.ouo(
                ctx.stop("AAA", -fill.quantity, D(24_500), reduce_only=True),
                ctx.order("AAA", -fill.quantity, limit=D(26_500), reduce_only=True),
            )


@pytest.mark.parametrize(
    "rows",
    [
        # gap through the stop while the shares are unsettled, then it sells at the T+2 open
        [
            (25_000, 25_000, 25_000, 25_000),
            (25_000, 25_100, 24_900, 25_000),
            (24_000, 24_100, 23_900, 24_000),
            (23_800, 23_900, 23_700, 23_800),
            (23_800, 23_900, 23_700, 23_800),
        ],
        # target hit once settled
        [
            (25_000, 25_000, 25_000, 25_000),
            (25_000, 25_100, 24_900, 25_000),
            (25_000, 25_100, 24_900, 25_000),
            (25_000, 26_600, 24_900, 26_000),
            (26_000, 26_100, 25_900, 26_000),
        ],
        # floor-locked bar after the stop could fire
        [
            (25_000, 25_000, 25_000, 25_000),
            (25_000, 25_100, 24_900, 25_000),
            (25_000, 25_100, 24_900, 25_000),
            (25_000, 25_100, 24_900, 25_000),
            (23_250, 23_250, 23_250, 23_250),
            (23_400, 23_500, 23_300, 23_400),
        ],
    ],
)
def test_vn_stop_and_target_exits_match_between_engine_and_runtime(rows):
    rules = markets.get_market("vn.hose")
    inst = Instrument("AAA", currency="VND", tick_size=D(10), lot_size=D(100))
    bars = _vn_bars(rows)
    cash = D(10**9)
    expected = run_backtest(
        MarketData.from_bars(bars),
        {"AAA": inst},
        VnStops("x"),
        BacktestConfig(initial_cash=cash, base_currency="VND", markets={"AAA": rules}),
    )
    venue = SimulatedVenue({"SIM:AAA": rules}.__getitem__, max_leverage=D(1))
    rt = Runtime(rules={"SIM:AAA": rules}, venue=venue, initial_cash=cash, currency="VND")
    rt.add_strategy(BarStrategyAdapter(VnStops("x"), instruments=["SIM:AAA"], specs={"AAA": inst}))
    rt.run(bar_events(bars))
    got = [(f.side, f.quantity, f.price, f.ts_init, f.fee) for f in rt.cache.fills()]
    assert got == [(f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills]
    assert len(got) >= 2
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    assert rt.accounting.cash == expected.cash[-1]


# --------------------------------------------------------------------------- random books


class RandomBooks(Strategy):
    """Random brackets, limit orders, OCO exits, market exits and cancels on one symbol."""

    name = "random-books"

    def __init__(self, seed: int, short: bool) -> None:
        super().__init__(seed=seed, short=short)
        self.seed, self.short = seed, short

    def on_start(self, ctx: Context) -> None:
        self.rng = random.Random(self.seed)

    def on_bar(self, ctx: Context) -> None:
        rng, name = self.rng, "AAA"
        price, held = ctx.price(name), ctx.portfolio.position(name).quantity
        working = ctx.open_orders(name)
        if working and rng.random() < 0.1:
            ctx.cancel(rng.choice(working).id)
        if rng.random() < 0.55:
            return
        side = -1 if self.short and rng.random() < 0.4 else 1
        size, kind = D(side * rng.choice([100, 300, 1000, 2500])), rng.random()

        def away(steps: int) -> Decimal:
            return ctx.priced(name).shift_price(price, steps)

        if kind < 0.55 and len(working) < 6:
            exits = {
                "stop": away(-side * rng.randint(3, 40)),
                "target": away(side * rng.randint(3, 40)),
                "trail": rng.choice(["2%", "15 ticks", "3%"]),
                "time_stop_bars": rng.randint(1, 8),
            }
            chosen = {k: v for k, v in exits.items() if rng.random() < 0.6} or {"trail": "2%"}
            ctx.bracket(
                name,
                size,
                release=rng.choice(["on_fill", "on_partial"]),
                exit_group=rng.choice(["ouo", "oco"]),
                **chosen,
            )
        elif kind < 0.75:
            tif = rng.choice(["gtc", "day"])
            ctx.order(name, size, limit=away(-side * rng.randint(0, 6)), tif=tif)
        elif held:
            up = 1 if held > 0 else -1
            if kind < 0.9:
                stop = ctx.stop(name, -held, away(-up * rng.randint(3, 25)), reduce_only=True)
                target = away(up * rng.randint(3, 25))
                limit = ctx.order(name, -held, limit=target, reduce_only=True)
                if stop and limit:
                    ctx.oco(stop, limit)
            else:
                ctx.order(name, -held, reduce_only=True)


def _random_bars(rng: random.Random, rules) -> list[Bar]:
    """60 daily bars on the venue's ladder, inside its band where it has one, some locked."""
    price = D(rng.choice([9_800, 25_000, 49_500])) if rules.band else D(rng.choice([25, 400]))
    day, bars = date(2026, 3, 2), []
    while len(bars) < 60:
        if day.weekday() < 5 and rules.calendar.is_trading_day(day):
            low, high = rules.limits(price) or (price / 2, price * 2)
            moves = [D(str(round(math.exp(rng.gauss(0, 0.025)), 6))) for _ in range(4)]
            prints = [min(max(rules.ticks.round(price * m), low), high) for m in moves]
            if rng.random() < 0.06 and rules.band:
                prints = [rng.choice([low, high])] * 4
            stamp = to_ns(datetime.combine(day, time(0), tzinfo=UTC))
            size = D(rng.choice([3_000, 10_000, 50_000]))
            bars.append(Bar("AAA", stamp, prints[0], max(prints), min(prints), prints[1], size))
            price = prints[1]
        day += timedelta(days=1)
    return bars


@pytest.mark.parametrize("oms", ["netting", "hedging"])
@pytest.mark.parametrize("market", ["", "vn.hose", "vn.hnx"])
def test_random_brackets_and_groups_match_between_engine_and_runtime(market, oms):
    fills = 0
    for seed in range(8):
        rng = random.Random(f"{market}/{oms}/{seed}")
        if market:
            rules = markets.get_market(market)
            tick, lot = min(t for _, t in rules.ticks.steps), rules.lot_size
            inst = Instrument("AAA", currency="VND", tick_size=tick, lot_size=lot)
        else:
            inst = Instrument("AAA", tick_size=D("0.01"), lot_size=D(1))
            rules = rules_from_instrument("SIM", inst, currency="USD")
        model = {
            "slippage": rng.choice([NoSlippage(), FixedBpsSlippage(D(20))]),
            "max_participation": rng.choice([None, D("0.05"), D("0.3")]),
            "fill": rng.choice([TouchFill(), TouchFill("through", through_ticks=2)]),
        }
        cost, cash, bars = BpsCommission(D(10)), D(5 * 10**10), _random_bars(rng, rules)
        expected = run_backtest(
            MarketData.from_bars(bars),
            {"AAA": inst},
            RandomBooks(seed, short=not market),
            BacktestConfig(
                initial_cash=cash,
                base_currency=inst.currency,
                markets={"AAA": rules} if market else {},
                cost=cost,
                oms=oms,
                **model,
            ),
        )
        venue = SimulatedVenue(
            {"SIM:AAA": rules}.__getitem__,
            bar_model=BarExecutionModel(cost=cost, **model),
            max_leverage=D(1),
            oms=oms,
        )
        rt = Runtime(
            rules={"SIM:AAA": rules}, venue=venue, initial_cash=cash, currency=inst.currency
        )
        book = RandomBooks(seed, short=not market)
        rt.add_strategy(BarStrategyAdapter(book, instruments=["SIM:AAA"], specs={"AAA": inst}))
        rt.run(bar_events(bars))
        got = [(f.side, f.quantity, f.price, f.ts_init, f.fee) for f in rt.cache.fills()]
        want = [(f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills]
        assert got == want, f"seed {seed}"
        assert [e for _, e in rt.equity_curve] == list(expected.equity), f"seed {seed}"
        fills += len(got)
    assert fills > 200, "the scenarios must trade"
