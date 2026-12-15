"""The same executors on the bar engine and on the runtime's simulated venue: identical orders,
fills, fees and equity on scripted and random bar series, plus the runtime-only executors."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission
from vietquant.backtest.executors import (
    Barriers,
    CloseType,
    CreateExecutor,
    DcaConfig,
    DcaLevel,
    ExecutorStrategy,
    GridConfig,
    PositionConfig,
    StopExecutor,
)
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.runtime.executors import RuntimeExecutorStrategy
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
T0 = datetime(2025, 1, 1, tzinfo=UTC)
CASH = D(10**9)
INST = Instrument("A", tick_size=D("0.01"))


def random_rows(seed, n=150, vol=0.012):
    rng = random.Random(seed)
    price, rows = 100.0, []
    for _ in range(n):
        o = max(1.0, price * (1 + rng.gauss(0, vol / 2)))
        c = max(1.0, o * (1 + rng.gauss(0, vol)))
        hi = max(o, c) * (1 + abs(rng.gauss(0, vol / 2)))
        lo = min(o, c) * (1 - abs(rng.gauss(0, vol / 2)))
        o, c, hi, lo = (round(x, 2) for x in (o, c, hi, lo))
        rows.append((o, max(hi, o, c), min(lo, o, c), c))
        price = c
    return rows


def make_bars(rows):
    return [
        Bar("A", to_ns(T0 + timedelta(days=i + 1)), *(D(str(x)) for x in row), D(10**9))
        for i, row in enumerate(rows)
    ]


def cycling(make_config, every=12, stop_after=None):
    """Controller: a new executor every ``every`` bars once the previous one is done."""
    state = {"i": -1}

    def controller(view):
        state["i"] += 1
        symbol = view.symbols[0]
        if view.active or state["i"] % every:
            return []
        return [CreateExecutor(make_config(symbol, view.price(symbol)))]

    return controller


def engine_run(rows, controller):
    strategy = ExecutorStrategy(controller)
    result = run_backtest(
        MarketData.from_bars(make_bars(rows)),
        {"A": INST},
        strategy,
        BacktestConfig(initial_cash=CASH, cost=BpsCommission(D(10))),
    )
    return result, strategy


def runtime_run(rows, controller):
    rules = {"SIM:A": rules_from_instrument("SIM", INST, currency="USD", commission_bps=D(10))}
    venue = SimulatedVenue(rules.__getitem__, max_leverage=D(1))
    rt = Runtime(rules=rules, venue=venue, initial_cash=CASH, currency="USD")
    strategy = RuntimeExecutorStrategy(instruments=["SIM:A"], controllers=controller)
    rt.add_strategy(strategy)
    rt.run(bar_events(make_bars(rows)))
    return rt, strategy


def assert_parity(rows, controller_factory, minimum_fills):
    result, engine = engine_run(rows, controller_factory())
    rt, runtime = runtime_run(rows, controller_factory())
    expected = [(f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in result.fills]
    got = [(f.side, f.quantity, f.price, f.ts_init, f.fee) for f in rt.cache.fills()]
    assert len(expected) >= minimum_fills, "the scenario must trade"
    assert got == expected
    assert [e for _, e in rt.equity_curve] == list(result.equity)
    ids_e = [(e.id, e.status.value, e.close_type) for e in engine.orchestrator.executors.values()]
    ids_r = [(e.id, e.status.value, e.close_type) for e in runtime.orchestrator.executors.values()]
    assert ids_r == ids_e
    nets_e = [e.net_pnl for e in engine.orchestrator.executors.values()]
    nets_r = [e.net_pnl for e in runtime.orchestrator.executors.values()]
    assert nets_r == nets_e
    return engine, runtime


@pytest.mark.parametrize("seed", [1, 5])
def test_position_executor_parity_with_every_barrier(seed):
    barriers = Barriers(
        stop_loss=D("0.02"),
        take_profit=D("0.03"),
        time_limit=7,
        trailing_activation=D("0.015"),
        trailing_delta=D("0.01"),
    )

    def factory():
        return cycling(lambda s, p: PositionConfig(s, "buy", D(100), barriers=barriers))

    engine, _ = assert_parity(random_rows(seed), factory, 10)
    kinds = {e.close_type for e in engine.orchestrator.executors.values()}
    assert len(kinds - {None}) >= 3, kinds


def test_position_executor_parity_limit_entry_short_and_time_limit_open():
    barriers = Barriers(
        stop_loss=D("0.02"), take_profit=D("0.02"), time_limit=5, time_limit_order="open"
    )

    def factory():
        return cycling(
            lambda s, p: PositionConfig(
                s, "sell", D(100), entry="limit", entry_offset=D("0.002"),
                entry_timeout=3, barriers=barriers,
            ), every=9,
        )  # fmt: skip

    assert_parity(random_rows(7), factory, 6)


def test_dca_executor_parity():
    def make(symbol, price):
        levels = [DcaLevel(D(10_000), offset=D(o)) for o in ("0.002", "0.006", "0.01")]
        return DcaConfig(
            symbol, "buy", levels, amount_unit="quote",
            barriers=Barriers(take_profit=D("0.01"), stop_loss=D("0.03"), time_limit=15),
        )  # fmt: skip

    assert_parity(random_rows(2), lambda: cycling(make, every=20), 6)


def test_grid_executor_parity():
    def factory():
        state = {"i": -1}

        def controller(view):
            state["i"] += 1
            if state["i"] == 0:
                symbol = view.symbols[0]
                return [
                    CreateExecutor(
                        GridConfig(
                            symbol,
                            "buy",
                            D(96),
                            D(101),
                            levels=6,
                            quantity_per_level=D(50),
                            max_open_orders=3,
                            stop_price=D(90),
                        )  # fmt: skip
                    )
                ]
            return []

        return controller

    engine, _ = assert_parity(random_rows(4, vol=0.008), factory, 8)
    (grid,) = engine.orchestrator.executors.values()
    assert grid.round_trips >= 2


def test_controller_stop_has_the_same_effect_on_both_engines():
    def factory():
        state = {"i": -1}

        def controller(view):
            state["i"] += 1
            symbol = view.symbols[0]
            if state["i"] == 3:
                return [
                    CreateExecutor(
                        PositionConfig(symbol, "buy", D(100), barriers=Barriers(stop_loss=D("0.3")))
                    )
                ]
            if state["i"] == 9:
                return [StopExecutor("position-1")]
            return []

        return controller

    engine, _ = assert_parity(random_rows(9), factory, 2)
    assert engine.orchestrator.get("position-1").close_type is CloseType.EARLY_STOP
