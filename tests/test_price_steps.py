"""Prices given in ticks follow the venue's tick ladder: HOSE quotes 10, 50 or 100 VND steps, so
"3 ticks" from 25,000 is 150 VND, whatever the smallest step of the venue is."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

import pytest

from vietquant.backtest.algos import AlgoStrategy, Iceberg, ScheduleAlgo
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import VolumeProfile, on_ladder
from vietquant.backtest.protect import ProtectedStrategy
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import Bar, Instrument, Side, Trail, TrailKind, to_ns
from vietquant.data.bars import MarketData
from vietquant.lab.config import with_market_instruments
from vietquant.markets import get_market, get_rulebook
from vietquant.markets.base import TickLadder
from vietquant.markets.vn import HOSE_STOCK_TICKS
from vietquant.runtime.events import BarEvent, LogEvent
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.strategy import BarStrategyAdapter
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
HOSE = get_market("vn.hose")
SYM = "AAA"


def vn_bars(rows, first: date = date(2026, 11, 9)) -> list[Bar]:
    """One bar per HOSE weekday from ``(open, high, low, close[, volume])`` rows."""
    out, day = [], first
    for row in rows:
        while day.weekday() >= 5:
            day += timedelta(days=1)
        o, h, low, c = (D(x) for x in row[:4])
        volume = D(row[4]) if len(row) > 4 else D(1_000_000)
        out.append(
            Bar(SYM, to_ns(datetime.combine(day, time(0), tzinfo=UTC)), o, h, low, c, volume)
        )
        day += timedelta(days=1)
    return out


class Script(Strategy):
    """Runs ``plan[i]`` on bar ``i`` and ``filled`` on every fill."""

    name = "script"

    def __init__(self, plan, filled=None) -> None:
        super().__init__()
        self.plan, self.filled, self.i, self.seen = plan, filled, -1, {}

    def on_start(self, ctx) -> None:
        self.i = -1

    def on_bar(self, ctx) -> None:
        self.i += 1
        if self.i in self.plan:
            self.seen[self.i] = self.plan[self.i](ctx)

    def on_fill(self, ctx, fill) -> None:
        if self.filled is not None:
            self.filled(ctx, fill)


def run(rows, strategy, *, tick=10, **config):
    """A run as the lab builds it: the instrument carries the venue's smallest tick."""
    plain = Instrument(SYM, currency="VND", tick_size=D(tick), lot_size=D(100))
    return run_backtest(
        MarketData.from_bars(vn_bars(rows)),
        with_market_instruments({SYM: plain}, {SYM: HOSE}),
        strategy,
        BacktestConfig(initial_cash=D(10**9), base_currency="VND", markets={SYM: HOSE}, **config),
    )


def runtime_run(rows, strategy, rules=HOSE):
    """The same bars through the runtime's simulated venue: the fills and the warnings."""
    venue = SimulatedVenue(lambda _i: rules)
    rt = Runtime(rules=lambda _i: rules, venue=venue, initial_cash=D(10**9), currency="VND")
    rt.add_strategy(BarStrategyAdapter(strategy, instruments=[f"HOSE:{SYM}"]))
    logs = []
    rt.bus.subscribe(LogEvent, logs.append)
    rt.run(
        BarEvent(
            ts_event=b.ts_ns,
            ts_init=b.ts_ns,
            instrument=f"HOSE:{SYM}",
            interval="1d",
            open=b.open,
            high=b.high,
            low=b.low,
            close=b.close,
            volume=b.volume,
        )
        for b in vn_bars(rows)
    )
    fills = [(f.side, f.quantity, f.price) for f in rt.cache.fills()]
    return fills, [e.message for e in logs if e.level == "warning"]


# ------------------------------------------------------------------------ the ladder


@pytest.mark.parametrize(
    ("price", "ticks", "expected"),
    [
        (25_000, -3, 24_850),
        (25_000, 3, 25_150),
        (50_100, -3, 49_900),  # 50,000, then 49,950 and 49,900 in the lower tick
        (49_950, 2, 50_100),  # 50,000, then one step of 100
        (10_000, -1, 9_990),
        (9_990, 3, 10_100),  # 10,000, 10,050, 10,100
        (25_000, 0, 25_000),
        (50_000, -1_000, 8_000),  # 800 steps of 50 down to 10,000, then 200 of 10
    ],
)
def test_a_move_in_ticks_takes_each_step_in_the_tick_in_force(price, ticks, expected):
    assert HOSE_STOCK_TICKS.shift(D(price), ticks) == expected
    walked = D(price)
    for _ in range(abs(ticks)):
        walked = HOSE_STOCK_TICKS.step(walked, ticks > 0)
    assert walked == expected


def test_part_of_a_step_and_a_flat_ladder():
    assert HOSE_STOCK_TICKS.shift(D(25_000), D("-1.5")) == D(24_925)
    assert TickLadder.flat("0.1").shift(D("1800.5"), D("2.5")) == D("1800.75")
    plain = Instrument(SYM, tick_size=D(10))
    assert plain.shift_price(D(25_000), -3) == D(24_970) and plain.tick_at(D(25_000)) == D(10)
    ruled = on_ladder(plain, HOSE_STOCK_TICKS)
    assert ruled.shift_price(D(25_000), -3) == D(24_850) and ruled.tick_at(D(50_000)) == D(100)


# ------------------------------------------------------------------------ trailing stops


def trailing(ticks):
    def filled(ctx, fill):
        if fill.side is Side.BUY:
            ctx.trailing_stop(SYM, -fill.quantity, Trail(TrailKind.TICKS, D(ticks)))

    return Script({0: lambda ctx: ctx.order(SYM, D(1000))}, filled)


FLAT = (25_000, 25_000, 25_000, 25_000)


def test_a_trailing_stop_in_ticks_is_not_hit_inside_its_distance():
    # the stop trails the 25,000 high by 3 x 50: at 24,850 it survives a low of 24,900
    rows = [FLAT, FLAT, (25_000, 25_000, 24_900, 24_950), FLAT, FLAT, FLAT]
    result = run(rows, trailing(3))
    assert [f.side for f in result.fills] == [Side.BUY]
    assert runtime_run(rows, trailing(3))[0] == [(Side.BUY, D(1000), D(25_000))]


def test_a_trailing_stop_in_ticks_fires_at_its_level_in_both_engines():
    # settled on T+2 (bar 3); the high of 25,300 on bar 3 lifts the level to 25,150
    rows = [FLAT, FLAT, FLAT, (25_000, 25_300, 25_000, 25_300), (25_200, 25_250, 25_100, 25_200)]
    want = [(Side.BUY, D(1000), D(25_000)), (Side.SELL, D(1000), D(25_150))]
    result = run(rows, trailing(3))
    assert [(f.side, f.quantity, f.price) for f in result.fills] == want
    assert runtime_run(rows, trailing(3))[0] == want


# ------------------------------------------------------------------------ algorithms


def test_an_iceberg_offset_in_ticks_quotes_on_the_ladder():
    inner = Script({0: lambda ctx: ctx.order(SYM, D(300))})
    algo = AlgoStrategy(inner, Iceberg(D(300), offset_ticks=2))
    rows = [FLAT, (25_000, 25_050, 24_950, 25_000), (25_000, 25_000, 24_850, 24_900)]
    result = run(rows, algo)
    # two steps of 50 below the close: 24,900, reached on the third bar only
    assert [(f.price, f.liquidity.value) for f in result.fills] == [(D(24_900), "maker")]


def test_schedule_children_priced_in_ticks_use_the_ladder():
    inner = Script({0: lambda ctx: ctx.order(SYM, D(200))})
    schedule = ScheduleAlgo(
        "ac", horizon=1.0, slices=1, sigma=0.3, eta=0.1, child_type="limit", limit_ticks=2
    )
    result = run([FLAT, (25_100, 25_200, 25_050, 25_150), FLAT], AlgoStrategy(inner, schedule))
    # a buy two steps above the close is a limit at 25,100: it takes the open of the next bar
    assert [r.order.limit_price for r in result.orders] == [D(25_100)]
    assert [f.price for f in result.fills] == [D(25_100)]


def test_context_prices_an_instrument_on_the_ladder_of_the_date():
    seen = {}

    def look(ctx):
        inst = ctx.priced(SYM)
        seen["tick"] = inst.tick_at(D(25_000))
        seen["below"] = inst.shift_price(D(50_000), -1)
        seen["snap"] = inst.round_price(D(25_030), Side.BUY)
        with pytest.raises(ValueError, match="unknown symbol"):
            ctx.priced("NOPE")

    run([FLAT] * 3, Script({1: look}))
    assert seen == {"tick": D(50), "below": D(49_950), "snap": D(25_000)}

    def plain(ctx):
        seen["plain"] = ctx.priced(SYM).tick_at(D(25_000))

    run_backtest(
        MarketData.from_bars(vn_bars([FLAT] * 3)),
        {SYM: Instrument(SYM, tick_size=D("0.01"))},
        Script({1: plain}),
        BacktestConfig(initial_cash=D(10**9)),
    )
    assert seen["plain"] == D("0.01")


# ------------------------------------------------------------------------ price limits


def test_a_limit_down_guard_with_its_own_band_rounds_the_floor_on_the_ladder():
    # 7% below 25,150 is 23,389.5: the HOSE floor is 23,400 (step 50), not 23,390 (step 10)
    floor = (23_400,) * 4
    guard = [{"method": "ConsecutiveLimitDownGuard", "days": 1, "stop_duration": "5 bars",
              "band": 0.07}]  # fmt: skip
    strategy = ProtectedStrategy(
        Script({1: lambda ctx: ctx.order(SYM, D(100))}), guard, bar_ns=86_400 * 10**9
    )
    result = run([(25_150,) * 4, floor, (23_400, 23_500, 23_400, 23_500)], strategy)
    assert len(strategy.blocked) == 1 and not result.fills


@pytest.mark.parametrize(
    ("rows", "side", "warned"),
    [
        # the open at the ceiling, one trade a step below it: not locked, and a buy fills there
        ([FLAT, (26_750, 26_750, 26_700, 26_750)], 1, True),
        ([FLAT, (26_700, 26_750, 26_700, 26_750)], 1, False),  # one step under the ceiling
        ([FLAT, FLAT, FLAT, FLAT, (23_250, 23_300, 23_250, 23_250)], -1, True),
        ([FLAT, FLAT, FLAT, FLAT, (23_300, 23_300, 23_250, 23_250)], -1, False),
    ],
)
def test_fills_at_the_days_price_limit_are_flagged(rows, side, warned):
    rows = [*rows, FLAT]
    plan = {len(rows) - 3: lambda ctx: ctx.order(SYM, D(side * 1000))}
    if side < 0:
        plan[0] = lambda ctx: ctx.order(SYM, D(1000))
    result = run(rows, Script(plan))
    fills, logs = runtime_run(rows, Script(plan))
    assert [(f.side, f.quantity, f.price) for f in result.fills] == fills
    assert len(fills) == (1 if side > 0 else 2)
    for warnings in (result.warnings, logs):
        notes = [w for w in warnings if "price limit" in w]
        assert len(notes) == int(warned)
        if warned:
            assert f"1 fill(s) at the day's price limit ({SYM}: 1)" in notes[0]


@pytest.mark.parametrize(("venue", "warned"), [("vn.upcom", True), ("vn.hose", False)])
def test_limits_centred_on_an_average_price_are_called_approximate(venue, warned):
    rules = get_market(venue)
    plan = {0: lambda ctx: ctx.order(SYM, D(100)), 1: lambda ctx: ctx.order(SYM, D(100))}
    plain = Instrument(SYM, currency="VND", tick_size=D(100), lot_size=D(100))
    result = run_backtest(
        MarketData.from_bars(vn_bars([FLAT] * 4)),
        {SYM: plain},
        Script(plan),
        BacktestConfig(initial_cash=D(10**9), base_currency="VND", markets={SYM: rules}),
    )
    fills, logs = runtime_run([FLAT] * 4, Script(plan), rules)
    assert len(result.fills) == len(fills) == 2
    for warnings in (result.warnings, logs):
        notes = [w for w in warnings if "average matched price" in w]
        assert len(notes) == int(warned) and all(
            n.startswith(f"{SYM}: price limits") for n in notes
        )


# ------------------------------------------------------------------------ volume profile


@pytest.mark.parametrize("shape", ["uniform", "triangular", "path"])
def test_a_volume_profile_uses_the_ladder_levels(shape):
    instrument = on_ladder(Instrument(SYM, tick_size=D(10)), HOSE_STOCK_TICKS)
    bar = Bar(SYM, 1, D(49_900), D(50_200), D(49_900), D(50_100), D(500))
    levels = VolumeProfile(shape).distribute(bar, instrument)
    assert [p for p, _ in levels] == [49_900, 49_950, 50_000, 50_100, 50_200]
    assert sum(v for _, v in levels) == 500
    if shape == "uniform":
        assert [v for _, v in levels] == [D(100)] * 5


def test_a_coarse_profile_keeps_its_count_across_a_ladder_bound():
    instrument = on_ladder(Instrument(SYM, tick_size=D(10)), HOSE_STOCK_TICKS)
    bar = Bar(SYM, 1, D(49_000), D(51_000), D(49_000), D(50_000), D(1000))
    levels = VolumeProfile(max_levels=10).distribute(bar, instrument)
    # 20 levels of 50 below 50,000 and 11 of 100 from it: every fourth, and the high
    grid = [49_000 + 50 * i for i in range(20)] + [50_000 + 100 * i for i in range(11)]
    assert [p for p, _ in levels] == [*grid[::4], 51_000]
    assert sum(v for _, v in levels) == 1000


def test_the_ladder_of_a_rulebook_follows_the_date():
    book = get_rulebook("vn.hose")
    seen = []
    plan = {i: lambda ctx: seen.append(ctx.priced(SYM).tick_at(D(25_000))) for i in range(3)}
    run_backtest(
        MarketData.from_bars(vn_bars([FLAT] * 3)),
        {SYM: Instrument(SYM, currency="VND", tick_size=D(10), lot_size=D(1))},
        Script(plan),
        BacktestConfig(initial_cash=D(10**9), base_currency="VND", markets={SYM: book}),
    )
    assert seen == [D(50)] * 3
