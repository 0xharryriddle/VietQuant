"""Lab JSON: the ``execution`` extras and the generic ``exits`` block."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant import lab
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.exits import ExitRules, ExitStrategy
from vietquant.backtest.strategy import Context, SmaCrossover, Strategy
from vietquant.core.domain import Bar, Instrument, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.spec import load_data

D = Decimal

SPEC = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 5}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "account": {"initial_cash": "1000000"},
    "exits": {"stop_loss_pct": "0.03", "take_profit_pct": "0.05"},
}


class HandCoded(SmaCrossover):
    """The same exits written by hand with the public order API."""

    def __init__(self, stop: Decimal, target: Decimal, **params) -> None:
        super().__init__(**params)
        self._stop, self._target = stop, target
        self._exits: dict[str, list[int]] = {}

    def on_start(self, ctx: Context) -> None:
        self._exits = {}
        super().on_start(ctx)

    def on_fill(self, ctx: Context, fill) -> None:
        after = ctx.portfolio.position(fill.symbol).quantity
        if after == 0:
            for order_id in self._exits.pop(fill.symbol, []):
                ctx.cancel(order_id)
            return
        if fill.side is not Side.BUY or after - fill.signed_quantity < 0:
            return
        stop = ctx.stop(
            fill.symbol, -fill.quantity, fill.price * (1 - self._stop), reduce_only=True
        )
        target = ctx.order(
            fill.symbol, -fill.quantity, limit=fill.price * (1 + self._target), reduce_only=True
        )
        ctx.ouo(stop, target)
        self._exits.setdefault(fill.symbol, []).extend([stop, target])


def test_lab_exits_give_the_same_result_as_a_hand_coded_bracket_strategy():
    run = lab.run_backtest_config(SPEC)
    loaded = load_data(SPEC["data"])
    config = lab.backtest_config(SPEC, loaded.data.symbols)
    hand = run_backtest(
        loaded.data, loaded.instruments, HandCoded(D("0.03"), D("0.05"), fast=5, slow=20), config
    )
    assert run.result.fills and any(f.side is Side.SELL for f in run.result.fills)
    plain = lab.run_backtest_config({k: v for k, v in SPEC.items() if k != "exits"})
    assert [f.order_id for f in plain.result.fills] != [f.order_id for f in run.result.fills]
    assert [(f.symbol, f.side, f.quantity, f.price, f.ts_ns) for f in run.result.fills] == [
        (f.symbol, f.side, f.quantity, f.price, f.ts_ns) for f in hand.fills
    ]
    assert run.result.equity == hand.equity
    tags = {r.order.tag for r in run.result.orders if r.filled_quantity}
    assert "exit:stop" in tags or "exit:tp" in tags


def test_exits_block_is_reported_in_the_strategy_params_and_keeps_the_strategy_name():
    run = lab.run_backtest_config(SPEC)
    assert run.result.strategy_name == "sma_crossover"
    assert run.result.strategy_params["exits"] == {
        "stop_loss_pct": "0.03",
        "take_profit_pct": "0.05",
    }
    assert run.result.strategy_params["fast"] == 5


@pytest.mark.parametrize(
    ("exits", "message"),
    [
        ({}, "needs at least one"),
        ({"stop_loss_pct": 1.5}, "stop_loss_pct must be in"),
        ({"stop_loss_pct": -0.1}, "stop_loss_pct must be"),
        ({"stop_loss_pct": "x"}, "stop_loss_pct must be a number"),
        ({"take_profit_pct": 0}, "take_profit_pct must be positive"),
        ({"trailing_activation_pct": 0.1, "stop_loss_pct": 0.1}, "needs trailing_pct"),
        ({"breakeven_after_pct": 0.05, "take_profit_pct": 0.1}, "needs stop_loss_pct"),
        ({"time_stop_bars": 0}, "time_stop_bars must be a positive integer"),
        ({"time_stop_bars": 2.5}, "time_stop_bars must be a positive integer"),
        ({"stop_loss": 0.05}, "unknown keys"),
    ],
)
def test_exits_are_validated_with_clear_errors(exits, message):
    spec = copy.deepcopy(SPEC) | {"exits": exits}
    with pytest.raises(lab.LabConfigError, match=message):
        lab.run_backtest_config(spec)
    with pytest.raises(lab.LabConfigError, match="exits must be an object"):
        lab.run_backtest_config(copy.deepcopy(SPEC) | {"exits": [1]})


@pytest.mark.parametrize(
    ("execution", "message"),
    [
        ({"intrabar": "random"}, "execution.intrabar must be one of"),
        ({"trail_update": "never"}, "execution.trail_update must be one of"),
        ({"emulate_conditional": "yes"}, "emulate_conditional must be a boolean"),
        ({"stop_latency_bars": -1}, "stop_latency_bars must be an integer"),
        ({"stop_latency_bars": 1.5}, "stop_latency_bars must be an integer"),
        ({"intrabarr": "ohlc"}, "unknown keys"),
    ],
)
def test_execution_extras_are_validated(execution, message):
    spec = copy.deepcopy(SPEC) | {"execution": execution}
    with pytest.raises(lab.LabConfigError, match=message):
        lab.run_backtest_config(spec)


def test_execution_extras_reach_the_engine():
    spec = copy.deepcopy(SPEC) | {
        "execution": {
            "intrabar": "olhc",
            "emulate_conditional": False,
            "stop_latency_bars": 2,
            "trail_update": "intrabar",
        }
    }
    config = lab.backtest_config(spec, ("AAA", "BBB"))
    assert (config.intrabar, config.emulate_conditional) == ("olhc", False)
    assert (config.stop_latency_bars, config.trail_update) == (2, "intrabar")
    default = lab.backtest_config({}, ("AAA",))
    assert (default.intrabar, default.emulate_conditional, default.stop_latency_bars) == (
        "pessimistic",
        True,
        0,
    )


def test_exits_apply_inside_a_parameter_sweep():
    spec = copy.deepcopy(SPEC) | {
        "sweep": {
            "x": {"param": "fast", "values": [3, 5]},
            "metric": "total_return",
        }
    }
    run = lab.run_backtest_config(spec)
    exitless = lab.run_backtest_config({k: v for k, v in spec.items() if k != "exits"})
    # the grid point equal to the base params is the run itself, exits included
    cell = run.payload["sweep"]["matrix"][0][1]
    assert cell == pytest.approx(run.summary["performance"]["total_return"], abs=1e-9)
    assert cell != pytest.approx(exitless.summary["performance"]["total_return"], abs=1e-12)


# --------------------------------------------------------------------------- the wrapper itself


def _bars(rows):
    t0 = datetime(2025, 1, 1, tzinfo=UTC)
    return [
        Bar("A", to_ns(t0 + timedelta(days=i + 1)), *(D(str(x)) for x in row), D(10**6))
        for i, row in enumerate(rows)
    ]


class Enter(Strategy):
    name = "enter"

    def __init__(self, qty: int = 10, at: int = 0) -> None:
        super().__init__(qty=qty, at=at)
        self.qty, self.at, self.i = qty, at, -1

    def on_start(self, ctx: Context) -> None:
        self.i = -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        if self.i == self.at:
            ctx.order("A", D(self.qty))


def _run(rows, inner, **exits):
    return run_backtest(
        MarketData.from_bars(_bars(rows)),
        {"A": Instrument("A")},
        ExitStrategy(inner, ExitRules.from_mapping(exits)),
        BacktestConfig(initial_cash=D(100_000)),
    )


def test_breakeven_moves_the_stop_to_the_entry_price_once_in_profit():
    rows = [
        (100, 101, 99, 100),
        (100, 102, 99, 101),  # the buy fills at 100
        (101, 106, 100, 105),  # close 105 >= 100 * 1.04: the stop moves to 100
        (104, 104, 99, 100),  # an unmoved 95 stop would not trigger; the 100 one does
        (100, 101, 99, 100),
    ]
    moved = _run(rows, Enter(), stop_loss_pct="0.05", breakeven_after_pct="0.04")
    assert [(f.side.value, f.price) for f in moved.fills] == [("buy", D(100)), ("sell", D(100))]
    unmoved = _run(rows, Enter(), stop_loss_pct="0.05")
    assert len(unmoved.fills) == 1


def test_trailing_exit_with_activation_and_time_stop():
    rows = [
        (100, 101, 99, 100),
        (100, 102, 99, 101),
        (101, 110, 100, 109),  # +10%: the 5% trail activates at 105 and starts from 110
        (109, 111, 108, 110),
        (110, 110, 100, 101),  # 111 * 0.95 = 105.45 -> triggered at that level
        (101, 102, 100, 101),
    ]
    result = _run(rows, Enter(), trailing_pct="0.05", trailing_activation_pct="0.05")
    sell = result.fills[1]
    assert sell.side is Side.SELL and sell.price == D("105.45")
    timed = _run([(100, 101, 99, 100)] * 8, Enter(), time_stop_bars=3, stop_loss_pct="0.5")
    assert [f.side.value for f in timed.fills] == ["buy", "sell"]
    assert timed.fills[1].ts_ns == timed.timestamps[4]  # entry bar 1, three bars later


def test_exits_follow_every_entry_and_cancel_when_the_position_is_flat():
    class Cycle(Strategy):
        name = "cycle"

        def __init__(self) -> None:
            super().__init__()
            self.i = -1

        def on_start(self, ctx):
            self.i = -1

        def on_bar(self, ctx):
            self.i += 1
            if self.i in (0, 4):
                ctx.order("A", D(10))
            if self.i == 2:
                ctx.order("A", D(-10))  # the strategy itself closes the first position

    rows = [(100, 101, 99, 100)] * 8
    result = _run(rows, Cycle(), stop_loss_pct="0.1", take_profit_pct="0.1")
    exits = [r for r in result.orders if r.order.tag.startswith("exit:")]
    assert len(exits) == 4  # a stop and a target per entry
    first_pair = [r for r in exits if r.order.ts_ns < result.timestamps[3]]
    assert all("cancelled" in r.status.value for r in first_pair)  # flat: the exits were pulled


def test_exits_with_emulation_off_on_hose_record_the_rejection_and_never_raise():
    spec = {
        "data": {"csv": str(Path(__file__).parents[1] / "examples/lab/vn_hose_bars.csv")},
        "market": "vn.hose",
        "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 30}},
        "account": {"initial_cash": "1000000000"},
        "execution": {"emulate_conditional": False},
        "exits": {"stop_loss_pct": "0.05", "take_profit_pct": "0.06", "time_stop_bars": 40},
    }
    result = lab.run_backtest_config(spec).result
    rejected = [r for r in result.orders if r.status.value == "rejected"]
    assert rejected
    assert any("not supported" in (r.reason or "") for r in rejected)
