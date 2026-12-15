"""Config-driven executors, controllers and the aggregate report."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.executors import (
    Barriers,
    CloseType,
    CreateExecutor,
    DcaConfig,
    ExecutorControllerStrategy,
    ExecutorStrategy,
    GridConfig,
    PeriodicController,
    PositionConfig,
    StopExecutor,
    as_controllers,
    executor_config,
)
from vietquant.data.bars import MarketData, synthetic_universe

D = Decimal
START = datetime(2025, 1, 1, tzinfo=UTC)


def test_executor_config_builds_every_kind_from_json_style_mappings():
    position = executor_config(
        {
            "type": "position", "side": "sell", "quantity": "100", "entry": "limit",
            "entry_offset": "0.01",
            "barriers": {"stop_loss": "0.02", "time_limit": 10,
                         "trailing": {"activation": "0.02", "delta": "0.01"}},
        },
        "AAA",
    )  # fmt: skip
    assert isinstance(position, PositionConfig) and position.quantity == D(100)
    assert position.barriers == Barriers(
        stop_loss=D("0.02"), time_limit=10, trailing_activation=D("0.02"), trailing_delta=D("0.01")
    )
    dca = executor_config(
        {"type": "dca", "amount_unit": "quote",
         "levels": [{"offset": "0.01", "amount": "5000"}, {"price": "90", "amount": "5000"}]},
        "AAA",
    )  # fmt: skip
    assert isinstance(dca, DcaConfig) and [lv.price for lv in dca.levels] == [None, D(90)]
    grid = executor_config(
        {"type": "grid", "start_price": "96", "end_price": "100", "levels": 5,
         "quantity_per_level": "10"},
        "AAA",
    )  # fmt: skip
    assert isinstance(grid, GridConfig)


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "twap"},
        {},
        {"type": "position", "quantity": "1", "bogus": 1},
        {"type": "position", "quantity": "0"},
        {
            "type": "grid",
            "start_price": "5",
            "end_price": "4",
            "levels": 3,
            "quantity_per_level": 1,
        },
    ],
)
def test_executor_config_rejects_bad_specs(spec):
    with pytest.raises(ValueError):
        executor_config(spec, "AAA")


def test_periodic_controller_runs_one_executor_per_symbol_and_reports_by_controller():
    instruments, bars = synthetic_universe(["AAA", "BBB"], start=START, periods=120, seed=4)
    spec = {
        "type": "position", "quantity": "100",
        "barriers": {"stop_loss": "0.01", "take_profit": "0.01", "time_limit": 4},
    }  # fmt: skip
    strategy = ExecutorControllerStrategy(spec, every=6)
    result = run_backtest(
        MarketData.from_bars(bars), instruments, strategy, BacktestConfig(initial_cash=D(10**7))
    )
    orch = strategy.orchestrator
    assert len(orch.executors) >= 10
    assert {e.controller_id for e in orch.executors.values()} == {"periodic"}
    assert {e.symbol for e in orch.executors.values()} == {"AAA", "BBB"}
    assert all(not (a.is_active and b.is_active and a.symbol == b.symbol and a is not b)
               for a in orch.executors.values() for b in orch.executors.values())  # fmt: skip
    summary = orch.summary("periodic")
    assert summary["executors"] == len(orch.executors)
    assert sum(summary["close_types"].values()) == summary["closed"]
    assert summary["net_pnl"] == sum(e.net_pnl for e in orch.executors.values())
    assert summary["win_rate"] is not None and result.fills
    report = orch.report("periodic")
    assert len(report) == len(orch.executors)
    assert strategy.params["every"] == 6


def test_two_controllers_keep_separate_books_and_stop_actions_work():
    instruments, bars = synthetic_universe(["AAA"], start=START, periods=40, seed=2)
    state = {"i": -1}

    def entries(view):
        state["i"] += 1
        if state["i"] == 1:
            return [
                CreateExecutor(
                    PositionConfig("AAA", "buy", D(10), barriers=Barriers(stop_loss=D("0.5")))
                )
            ]
        if state["i"] == 8:
            return [StopExecutor(view.active[0].id)]
        return []

    def passive(view):
        return (
            [
                CreateExecutor(
                    PositionConfig("AAA", "buy", D(5), barriers=Barriers(stop_loss=D("0.5")))
                )
            ]
            if view.ts_ns and not view.executors
            else []
        )

    strategy = ExecutorStrategy([entries, passive])
    run_backtest(
        MarketData.from_bars(bars), instruments, strategy, BacktestConfig(initial_cash=D(10**6))
    )
    orch = strategy.orchestrator
    assert {e.controller_id for e in orch.executors.values()} == {"entries", "passive"}
    stopped = [e for e in orch.executors.values() if e.close_type is CloseType.EARLY_STOP]
    assert len(stopped) == 1 and stopped[0].controller_id == "entries"
    assert orch.summary("entries")["close_types"] == {"early_stop": 1}
    assert orch.summary("passive")["active"] == 1


def test_controller_inputs_are_validated():
    with pytest.raises(TypeError):
        as_controllers([42])
    with pytest.raises(ValueError):
        as_controllers([lambda v: [], lambda v: []])  # two lambdas share one id
    with pytest.raises(ValueError):
        PeriodicController({"type": "position", "quantity": "1"}, every=0)
    with pytest.raises(ValueError):
        PeriodicController({"type": "nope"})


def test_lab_json_with_numeric_barriers_runs_the_executor_controller():
    from vietquant.lab import run_backtest_config

    config = {
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 4}},
        "strategy": {
            "name": "executor_controller",
            "params": {
                "executor": {
                    "type": "position", "quantity": 100,
                    "barriers": {"stop_loss": 0.03, "take_profit": 0.05, "time_limit": 10,
                                 "trailing": {"activation": 0.02, "delta": 0.01}},
                },
                "every": 5,
            },
        },
    }  # fmt: skip
    result = run_backtest_config(config)
    assert len(result.result.fills) > 20
    with pytest.raises(TypeError):  # the dataclass API stays strict
        Barriers(stop_loss=0.03)
    assert executor_config({"type": "position", "quantity": 1, "barriers": {"stop_loss": 0.03}},
                           "A").barriers.stop_loss == D("0.03")  # fmt: skip
    with pytest.raises(ValueError, match="bool"):
        executor_config({"type": "position", "quantity": True}, "A")
