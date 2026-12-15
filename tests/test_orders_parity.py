"""Bar engine vs runtime simulated venue: strategies that use stops, brackets and trailing stops
must produce identical fills, equity and order outcomes."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Trail, TrailKind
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
    from datetime import date, time, timedelta

    from vietquant.core.domain import Bar, to_ns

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
    from vietquant import markets
    from vietquant.core.domain import Instrument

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
