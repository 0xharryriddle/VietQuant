"""Position executor on the bar engine: triple-barrier outcomes equal the labels' on the same
path, hand-scanned trailing / time-limit exits, validation and rejection."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.executors import (
    Barriers,
    CloseType,
    CreateExecutor,
    ExecutorStrategy,
    PositionConfig,
    StopExecutor,
)
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.features.labels import triple_barrier

D = Decimal
T0 = datetime(2025, 1, 1, tzinfo=UTC)
FINE = Instrument("A", tick_size=D("0.000001"))


def make_bars(rows, symbol="A"):
    return [
        Bar(symbol, to_ns(T0 + timedelta(days=i + 1)), *(D(str(x)) for x in row), D(10**9))
        for i, row in enumerate(rows)
    ]


def run(rows, controller, instrument=FINE, **cfg):
    strategy = ExecutorStrategy(controller, rules=cfg.pop("rules", None))
    config = BacktestConfig(initial_cash=D(10**9), **cfg)
    result = run_backtest(
        MarketData.from_bars(make_bars(rows)), {"A": instrument}, strategy, config
    )
    return result, strategy


def once(config, at=0):
    """Controller that creates ``config`` on the bar with index ``at``."""
    state = {"i": -1}

    def controller(view):
        state["i"] += 1
        return [CreateExecutor(config)] if state["i"] == at else []

    return controller


def random_rows(seed, n=80, vol=0.012):
    rng = random.Random(seed)
    price, rows = 100.0, []
    for _ in range(n):
        o = max(1.0, price * (1 + rng.gauss(0, vol / 2)))
        c = max(1.0, o * (1 + rng.gauss(0, vol)))
        hi = max(o, c) * (1 + abs(rng.gauss(0, vol / 2)))
        lo = min(o, c) * (1 - abs(rng.gauss(0, vol / 2)))
        o, c, hi, lo = (round(x, 2) for x in (o, c, hi, lo))
        hi, lo = max(hi, o, c), min(lo, o, c)
        rows.append((o, hi, lo, c))
        price = c
    return rows


# ---------------------------------------------------------------- triple barrier == labels

TOUCH = {"tp": CloseType.TAKE_PROFIT, "sl": CloseType.STOP_LOSS, "vertical": CloseType.TIME_LIMIT}


def _check_seed(seed, seen, gaps):
    rows = random_rows(seed)
    bars = make_bars(rows)
    stamps = [T0 + timedelta(days=i + 1) for i in range(len(rows))]
    vertical = 6
    labels = triple_barrier(
        [float(b.close) for b in bars],
        stamps,
        events=list(range(0, len(rows) - 12, 5)),
        target=0.0273,
        pt_sl=(1.0, 1.0),
        vertical_bars=vertical,
        open=[r[0] for r in rows],
        high=[r[1] for r in rows],
        low=[r[2] for r in rows],
        entry="next_open",
        min_hold_bars=2,  # exits are first eligible on the bar after the entry bar
    )
    assert len(labels) >= 10
    barriers = Barriers(stop_loss=D("0.0273"), take_profit=D("0.0273"), time_limit=vertical)
    for row in labels.rows():
        i = (row["ts"] - T0).days - 1
        _, strategy = run(rows, once(PositionConfig("A", "buy", D(10), barriers=barriers), i))
        executor = strategy.orchestrator.get("position-1")
        assert executor.close_type is TOUCH[row["touch"]], (seed, i)
        last = executor.fills[-1][1]
        assert float(last.price) == pytest.approx(row["exit_price"], abs=1e-9), (seed, i)
        assert last.ts_ns == to_ns(row["t1"]), (seed, i)
        assert float(executor.avg_entry) == pytest.approx(row["entry_price"], abs=1e-9)
        seen.add(row["touch"])
        gaps.append(bool(row["gap"]))


def test_exits_equal_triple_barrier_labels():
    seen: set[str] = set()
    gaps: list[bool] = []
    for seed in range(10):
        _check_seed(seed, seen, gaps)
    assert seen == {"tp", "sl", "vertical"}, "the paths must exercise every barrier"
    assert any(gaps), "the paths must exercise the gap rule"


# ---------------------------------------------------------------- hand-scanned paths

FLAT = (100, 100, 100, 100)


def test_trailing_stop_with_activation_follows_the_extreme_after_activation():
    rows = [
        FLAT,
        (100, 101, 99, 100),  # entry fills at 100
        (100, 104, 100, 103),  # the high reaches the 103 activation
        (103, 108, 103, 107),  # level from highs <= 104 is 101.92: not touched
        (107, 107.5, 105, 106),  # level 108 * 0.98 = 105.84; low 105 touches it, open above
        FLAT,
    ]
    barriers = Barriers(
        stop_loss=D("0.05"), trailing_activation=D("0.03"), trailing_delta=D("0.02")
    )
    result, strategy = run(rows, once(PositionConfig("A", "buy", D(10), barriers=barriers)))
    executor = strategy.orchestrator.get("position-1")
    assert executor.close_type is CloseType.TRAILING_STOP
    assert executor.avg_exit == D("105.84")
    assert [f.price for f in result.fills] == [D("100"), D("105.84")]


def test_time_limit_open_exits_at_the_open_of_the_bar_after_the_holding_period():
    rows = [FLAT, FLAT, (101, 102, 100, 101), (102, 103, 101, 102), (104, 105, 103, 104), FLAT]
    barriers = Barriers(time_limit=3, time_limit_order="open")
    result, strategy = run(rows, once(PositionConfig("A", "buy", D(10), barriers=barriers)))
    # entry at the open of bar 1 (100); three bars held (1, 2, 3); the market exit at bar 4's open
    assert [f.price for f in result.fills] == [D("100"), D("104")]
    assert strategy.orchestrator.get("position-1").close_type is CloseType.TIME_LIMIT


def test_time_limit_close_exits_at_the_close_of_the_last_holding_bar():
    rows = [FLAT, FLAT, (101, 102, 100, 101), (102, 103, 101, 102.5), (104, 105, 103, 104), FLAT]
    result, strategy = run(
        rows, once(PositionConfig("A", "buy", D(10), barriers=Barriers(time_limit=3)))
    )
    assert [f.price for f in result.fills] == [D("100"), D("102.5")]  # close of bar 3 = bar 1 + 2


def test_short_position_mirrors_the_barriers():
    rows = [FLAT, (100, 101, 99, 100), (100, 101, 97, 98), (98, 103.5, 98, 103), FLAT]
    barriers = Barriers(stop_loss=D("0.03"), take_profit=D("0.05"))
    result, strategy = run(rows, once(PositionConfig("A", "sell", D(10), barriers=barriers)))
    executor = strategy.orchestrator.get("position-1")
    assert executor.close_type is CloseType.STOP_LOSS  # buy stop at 103 touched on bar 3
    assert [(f.side.value, f.price) for f in result.fills] == [
        ("sell", D("100")),
        ("buy", D("103")),
    ]
    assert executor.realized == D("-30")


def test_max_loss_becomes_a_stop_at_the_average_price_minus_loss_per_share():
    rows = [FLAT, (100, 100, 100, 100), (100, 100, 97, 98), FLAT]
    barriers = Barriers(max_loss=D("20"))  # 10 shares: 2 per share
    result, strategy = run(rows, once(PositionConfig("A", "buy", D(10), barriers=barriers)))
    assert strategy.orchestrator.get("position-1").close_type is CloseType.MAX_LOSS
    assert result.fills[-1].price == D("98")


def test_limit_entry_offset_fills_at_the_limit_and_times_out_when_untouched():
    rows = [FLAT, (100, 101, 100, 100), (100, 101, 99, 100), (100, 101, 99.5, 100), FLAT]
    config = PositionConfig(
        "A", "buy", D(10), entry="limit", entry_offset=D("0.01"),
        barriers=Barriers(stop_loss=D("0.5")),
    )  # fmt: skip
    result, strategy = run(rows, once(config))
    assert result.fills[0].price == D("99.00")  # the limit at 100 * 0.99, touched on bar 2
    timeout = PositionConfig(
        "A", "buy", D(10), entry="limit", entry_price=D("90"), entry_timeout=2,
    )  # fmt: skip
    result, strategy = run(rows, once(timeout))
    executor = strategy.orchestrator.get("position-1")
    assert not result.fills
    assert executor.close_type is CloseType.ENTRY_TIMEOUT
    assert executor.is_done


def test_controller_stop_closes_at_market_and_cancels_the_exits():
    rows = [FLAT, FLAT, (101, 102, 100, 101), (103, 104, 102, 103), (104, 105, 103, 104), FLAT]
    state = {"i": -1}

    def controller(view):
        state["i"] += 1
        if state["i"] == 0:
            barriers = Barriers(stop_loss=D("0.5"), take_profit=D("0.5"))
            return [CreateExecutor(PositionConfig("A", "buy", D(10), barriers=barriers))]
        if state["i"] == 2:
            return [StopExecutor("position-1")]
        return []

    result, strategy = run(rows, controller)
    executor = strategy.orchestrator.get("position-1")
    assert executor.close_type is CloseType.EARLY_STOP
    assert [(f.side.value, f.price) for f in result.fills] == [
        ("buy", D("100")),
        ("sell", D("103")),
    ]
    assert all(r.status.value in ("filled", "cancelled") for r in result.orders)


def test_net_pnl_equals_the_portfolio_equity_change():
    from vietquant.backtest.execution import BpsCommission

    rows = random_rows(3)
    barriers = Barriers(stop_loss=D("0.0273"), take_profit=D("0.0273"), time_limit=6)
    result, strategy = run(
        rows,
        once(PositionConfig("A", "buy", D(500), barriers=barriers), 4),
        cost=BpsCommission(D(10)),
    )
    executor = strategy.orchestrator.get("position-1")
    assert executor.is_done and executor.held == 0
    assert executor.fees > 0
    assert executor.net_pnl == result.equity[-1] - D(10**9)
    report = strategy.orchestrator.report()
    assert report["net_pnl"] == (float(executor.net_pnl),)
    assert strategy.orchestrator.summary()["close_types"] == {executor.close_type.value: 1}


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stop_loss": D("1.5")},
        {"stop_loss": D("0")},
        {"take_profit": D("-0.1")},
        {"trailing_activation": D("0.02")},  # no delta
        {"trailing_delta": D("0.02"), "trailing_activation": D("-1")},
        {"time_limit": 0},
        {"time_limit": 1},  # an at-close exit needs two bars
        {"time_limit": timedelta(0)},
        {"stop_loss_order": "market"},
        {"take_profit_order": "stop"},
        {"max_loss": D("0")},
        {"stop_loss": 0.02},  # floats are inexact
    ],
)
def test_barriers_reject_bad_values(kwargs):
    with pytest.raises((ValueError, TypeError)):
        Barriers(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantity": D(0)},
        {"side": "flat"},
        {"entry": "limit"},  # needs a price or an offset
        {"entry": "limit", "entry_price": D(1), "entry_offset": D("0.01")},
        {"entry": "market", "entry_price": D(1)},
        {"entry_timeout": 0},
    ],
)
def test_position_config_rejects_bad_values(kwargs):
    base = {"symbol": "A", "side": "buy", "quantity": D(1)}
    with pytest.raises(ValueError):
        PositionConfig(**{**base, **kwargs})


def test_a_quantity_below_one_lot_fails_the_executor_without_sending_orders():
    inst = Instrument("A", tick_size=D("0.000001"), lot_size=D(100))
    result, strategy = run([FLAT, FLAT, FLAT], once(PositionConfig("A", "buy", D(50))), inst)
    executor = strategy.orchestrator.get("position-1")
    assert executor.close_type is CloseType.FAILED
    assert "zero lots" in executor.reason
    assert not result.orders


def test_exits_follow_an_entry_that_fills_over_several_bars():
    bars = [
        Bar("A", to_ns(T0 + timedelta(days=i + 1)), *(D(str(x)) for x in row), D(10))
        for i, row in enumerate([FLAT] * 6 + [(100, 104, 100, 103)] + [(103, 104, 102, 103)] * 5)
    ]
    strategy = ExecutorStrategy(
        once(PositionConfig("A", "buy", D(20), barriers=Barriers(take_profit=D("0.03"))))
    )
    result = run_backtest(
        MarketData.from_bars(bars),
        {"A": FINE},
        strategy,
        BacktestConfig(initial_cash=D(10**6), max_participation=D("0.5")),
    )
    executor = strategy.orchestrator.get("position-1")
    entries = [f.quantity for r, f in executor.fills if r == "entry"]
    assert entries == [D(5)] * 4  # half of each bar's volume of 10
    exits = [f.quantity for r, f in executor.fills if r == "take_profit"]
    assert sum(exits) == D(20) and executor.held == 0  # the target was amended to the full size
    assert executor.close_type is CloseType.TAKE_PROFIT
    assert executor.net_pnl == result.equity[-1] - D(10**6)


def test_wall_clock_time_limit_on_a_quote_feed():
    from vietquant.runtime.events import QuoteTick
    from vietquant.runtime.executors import RuntimeExecutorStrategy
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.rules import rules_from_instrument
    from vietquant.runtime.venues.sim import SimulatedVenue

    rules = {"SIM:A": rules_from_instrument("SIM", Instrument("A"), currency="USD")}
    rt = Runtime(
        rules=rules,
        venue=SimulatedVenue(rules.__getitem__, max_leverage=D(1)),
        initial_cash=D(10**6),
        currency="USD",
    )
    config = PositionConfig(
        "SIM:A", "buy", D(10), barriers=Barriers(time_limit=timedelta(seconds=3))
    )
    strategy = RuntimeExecutorStrategy(instruments=["SIM:A"], controllers=once(config))
    rt.add_strategy(strategy)
    s = 10**9
    rt.run(
        iter(
            QuoteTick(
                ts_event=i * s, ts_init=i * s, instrument="SIM:A",
                bid=D("99.9") + D(i), bid_size=D(100), ask=D("100.1") + D(i), ask_size=D(100),
            )
            for i in range(1, 9)
        )
    )  # fmt: skip
    executor = strategy.orchestrator.get("position-1")
    assert executor.close_type is CloseType.TIME_LIMIT
    fills = rt.cache.fills()
    assert [f.side.value for f in fills] == ["buy", "sell"]
    # entered on the first quote after creation; the market exit goes out once 3 s have passed
    assert fills[1].ts_init - fills[0].ts_init >= 3 * s
