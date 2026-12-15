"""Runtime execution algos: the child schedule and fills equal the bar engine's AlgoStrategy on
the same bars, and price-limit locks pause slicing."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

import pytest

from vietquant.backtest.algos import AlgoStrategy, Iceberg, Pov, SpreadGated, Twap, Vwap
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.markets.base import PriceBand
from vietquant.runtime.executors import AlgoExecutor, algo_from_config
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import Strategy as RuntimeStrategy
from vietquant.runtime.strategy import make_strategy
from vietquant.runtime.venues.sim import SimulatedVenue

START = date(2026, 1, 5)
ID = "SIM:AAA"
INSTR = Instrument("AAA", tick_size=D("0.01"), lot_size=D(100))
START_BAR = 3  # the parent arrives on this bar index


def day_ns(i: int) -> int:
    return to_ns(datetime.combine(START + timedelta(days=i), time(0), tzinfo=UTC))


def make_data(rows: list[tuple[int, int, int, int, int]]) -> MarketData:
    """rows of (open, high, low, close, volume) in whole currency units."""
    bars = [
        Bar("AAA", day_ns(i), D(o), D(h), D(lo), D(c), D(v))
        for i, (o, h, lo, c, v) in enumerate(rows)
    ]
    return MarketData.from_bars(bars)


def wavy() -> MarketData:
    volumes = [900, 1100, 1000, 2000, 3000, 1000, 500, 4000, 2500, 1500, 3500, 800, 2200, 1800]
    closes = [100, 101, 100, 102, 103, 101, 100, 104, 105, 103, 106, 104, 103, 105]
    rows, prev = [], closes[0]
    for c, v in zip(closes, volumes, strict=True):
        rows.append((prev, max(prev, c) + 1, min(prev, c) - 1, c, v * 100))
        prev = c
    return make_data(rows)


class Trigger(Strategy):
    name = "trigger"

    def __init__(self, quantity: int, at: int = START_BAR) -> None:
        super().__init__(quantity=quantity)
        self.quantity, self.at, self.i = quantity, at, -1

    def on_start(self, ctx: Context) -> None:
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        if self.i == self.at:
            ctx.order("AAA", D(self.quantity))


class RuntimeTrigger(RuntimeStrategy):
    name = "trigger"

    def __init__(self, executor: AlgoExecutor, quantity: int, at: int = START_BAR) -> None:
        super().__init__("trigger", [ID])
        self.executor, self.quantity, self.at, self.i = executor, quantity, at, -1

    def on_bar(self, event) -> None:
        self.i += 1
        if self.i == self.at:
            self.executor.execute(ID, "buy", self.quantity)


def engine_run(data: MarketData, algo, quantity: int, **algo_kw):
    strategy = AlgoStrategy(Trigger(quantity), algo, **algo_kw)
    result = run_backtest(data, {"AAA": INSTR}, strategy, BacktestConfig(initial_cash=D(10**9)))
    return result, strategy


def runtime_run(data: MarketData, algo, quantity: int, **kw):
    rules = {ID: rules_from_instrument("SIM", INSTR, currency="USD")}
    rt = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__), initial_cash=D(10**9))
    executor = AlgoExecutor(None, [ID], algo=algo, **kw)
    rt.add_strategy(executor)
    rt.add_strategy(RuntimeTrigger(executor, quantity))
    rt.run(bar_events(data))
    return rt, executor


def fills_of(result) -> list[tuple]:
    return [(f.side.value, f.quantity, f.price, f.ts_ns) for f in result.fills]


def runtime_fills(rt) -> list[tuple]:
    return [(f.side.value, f.quantity, f.price, f.ts_init) for f in rt.cache.fills()]


def report_key(r) -> tuple:
    return (
        r.symbol.split(":")[-1],
        r.side,
        r.quantity,
        r.filled,
        r.status,
        r.decision_price,
        r.avg_price,
        r.shortfall,
        r.bars,
    )


ALGOS = {
    "vwap-explicit": lambda: Vwap(profile=[1, 2, 3, 2, 1, 1]),
    "vwap-historical": lambda: Vwap(profile="historical", horizon=3, lookback=2),
    "pov": lambda: Pov(rate=D("0.1"), max_slice=D(400)),
    "twap": lambda: Twap(slices=4, every=2),
    "iceberg": lambda: Iceberg(display=D(200), refresh=1, offset_ticks=1, reprice=True),
    "spread-gated": lambda: SpreadGated(Twap(slices=5), max_spread_bps=250.0, max_wait=3),
}


@pytest.mark.parametrize("name", sorted(ALGOS))
def test_child_schedule_and_fills_equal_the_bar_engine(name: str) -> None:
    data = wavy()
    result, strategy = engine_run(data, ALGOS[name](), 1500)
    rt, executor = runtime_run(data, ALGOS[name](), 1500)
    assert result.fills, "the case must trade"
    assert runtime_fills(rt) == fills_of(result)
    assert [report_key(r) for r in executor.reports()] == [
        report_key(r) for r in strategy.reports()
    ]
    assert executor.parents[-1].children and len(executor.parents[-1].children) == len(
        strategy.parents[-1].children
    )


def test_pov_children_follow_the_closed_form() -> None:
    # constant volume V: each bar sends rate * V of the bar that just closed, lots of 100
    rows = [(100, 101, 99, 100, 10_000)] * 10
    rt, executor = runtime_run(make_data(rows), Pov(rate=D("0.1")), 3000)
    sizes = [f[1] for f in runtime_fills(rt)]
    # arrives on bar 3 -> children from bar 3 (traded on bar 4 ...): 1000 shares per child
    assert sizes == [D(1000)] * 3
    report = executor.reports()[0]
    assert report.status == "done" and report.filled == 3000


def test_locked_ceiling_pauses_slicing() -> None:
    # bar 5 is locked at the +7% ceiling (all four prices equal): no child is sent on it
    rows = (
        [(100, 101, 99, 100, 5000)] * 5
        + [(107, 107, 107, 107, 5000)]
        + [(107, 108, 106, 107, 5000)] * 6
    )
    data = make_data(rows)
    band = D("0.07")
    result, strategy = engine_run(data, Twap(slices=8), 800, band=band)
    rt, executor = runtime_run(data, Twap(slices=8), 800, band=band)
    assert runtime_fills(rt) == fills_of(result)
    # children sent on bar 5 would trade on bar 6: the locked bar sends none
    assert all(f[3] != day_ns(6) for f in runtime_fills(rt))
    free_rt, _ = runtime_run(data, Twap(slices=8), 800)
    assert any(f[3] == day_ns(6) for f in runtime_fills(free_rt))


def test_market_rules_band_locks_the_runtime_executor() -> None:
    # the band comes from MarketRules (not the numeric override): the engine's definition
    rows = (
        [(100, 101, 99, 100, 5000)] * 5
        + [(107, 107, 107, 107, 5000)]
        + [(107, 108, 106, 107, 5000)] * 6
    )
    data = make_data(rows)
    banded = replace(rules_from_instrument("SIM", INSTR, currency="USD"), band=PriceBand(D("0.07")))
    rules = {ID: banded}
    rt = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__), initial_cash=D(10**9))
    executor = AlgoExecutor(None, [ID], algo=Twap(slices=8))
    rt.add_strategy(executor)
    rt.add_strategy(RuntimeTrigger(executor, 800))
    rt.run(bar_events(data))
    created = {o.ts_created for o in rt.oms._orders.values()}
    assert day_ns(4) in created and day_ns(6) in created
    assert day_ns(5) not in created  # the locked bar sends no child


def test_max_child_qty_and_lot_rounding() -> None:
    data = wavy()
    result, _ = engine_run(data, Twap(slices=2), 1050, max_child_qty=D(300))
    rt, _ = runtime_run(data, Twap(slices=2), 1050, max_child_qty=D(300))
    assert runtime_fills(rt) == fills_of(result)
    assert all(f[1] % 100 == 0 and f[1] <= 300 for f in runtime_fills(rt))
    assert sum(f[1] for f in runtime_fills(rt)) == 1000  # the 50 shares below a lot never trade


def test_cancel_parent_stops_children() -> None:
    data = wavy()
    rules = {ID: rules_from_instrument("SIM", INSTR, currency="USD")}
    rt = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__), initial_cash=D(10**9))
    executor = AlgoExecutor(None, [ID], algo=Twap(slices=10))

    class Canceller(RuntimeStrategy):
        name = "canceller"

        def __init__(self) -> None:
            super().__init__("canceller", [ID])
            self.i = -1

        def on_bar(self, event) -> None:
            self.i += 1
            if self.i == START_BAR:
                self.parent = executor.execute(ID, "buy", 1000)
            if self.i == START_BAR + 2:
                assert executor.cancel_parent(self.parent) is True

    rt.add_strategy(executor)
    rt.add_strategy(Canceller())
    rt.run(bar_events(data))
    parent = executor.parents[-1]
    assert parent.status == "cancelled"
    assert 0 < parent.filled < 1000


def test_algo_specs_and_errors() -> None:
    assert isinstance(algo_from_config({"type": "pov", "rate": "0.2"}), Pov)
    gated = algo_from_config(
        {"type": "spread_gated", "inner": {"type": "twap", "slices": 3}, "max_spread_bps": 20}
    )
    assert isinstance(gated.inner, Twap) and gated.inner.slices == 3
    with pytest.raises(ValueError, match="algo.type"):
        algo_from_config({"type": "nope"})
    with pytest.raises(ValueError, match=r"algo: unknown keys \['bogus'\]"):
        algo_from_config({"type": "twap", "bogus": 1})
    with pytest.raises(ValueError, match="algo.rate"):
        algo_from_config({"type": "pov", "rate": "0"})
    with pytest.raises(ValueError, match="slices"):
        algo_from_config({"type": "twap", "slices": 0})
    with pytest.raises(ValueError, match="give algo and/or by_tag"):
        AlgoExecutor(None, [ID])


def test_node_strategy_registry_builds_the_executor_from_json() -> None:
    strategy = make_strategy(
        "algo_executor",
        {
            "algo": {"type": "vwap", "profile": [1, 1, 1]},
            "max_child_qty": "200",
            "parents": [{"instrument": ID, "side": "buy", "quantity": "600"}],
        },
        instruments=[ID],
    )
    data = wavy()
    rules = {ID: rules_from_instrument("SIM", INSTR, currency="USD")}
    rt = Runtime(rules=rules, venue=SimulatedVenue(rules.__getitem__), initial_cash=D(10**9))
    rt.add_strategy(strategy)
    rt.run(bar_events(data))
    assert sum(f.quantity for f in rt.cache.fills()) == 600
    assert max(f.quantity for f in rt.cache.fills()) <= 200
