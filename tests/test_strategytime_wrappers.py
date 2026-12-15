"""Wrapped strategies (protections, audit tap, exit rules, regime gate) keep working with
conditional orders and with schedule callbacks of the inner strategy."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal as D

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.exits import ExitRules, ExitStrategy
from vietquant.backtest.protect import ProtectedStrategy
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.regimes.classify import REGIME_LABELS
from vietquant.regimes.gating import RegimeGatedStrategy
from vietquant.research.lookahead import audit_lookahead, record_decisions
from vietquant.runtime.protections import Lock

CONFIG = BacktestConfig(initial_cash=D(1_000_000))


def _world(periods: int = 80):
    instruments, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=periods, seed=7
    )
    return instruments, MarketData.from_bars(bars)


class Conditional(Strategy):
    """A bracket on AAA (stop + target) and one with a trailing stop on BBB."""

    name = "conditional"

    def __init__(self) -> None:
        super().__init__()
        self.ids: list[object] = []

    def on_bar(self, ctx: Context) -> None:
        if len(ctx.history("AAA", 2)) == 2 and not self.ids:
            a, b = ctx.price("AAA"), ctx.price("BBB")
            self.ids = [
                ctx.bracket("AAA", D(100), stop=a * D("0.9"), target=a * D("1.15"), tag="a"),
                ctx.bracket("BBB", D(100), trail="4%", tag="b"),
            ]
            assert b is not None


def _tags(result) -> set[str]:
    return {r.order.tag for r in result.orders}


def test_protected_strategy_passes_brackets_and_trailing_stops_through():
    instruments, data = _world()
    plain = run_backtest(data, instruments, Conditional(), CONFIG)
    protected = ProtectedStrategy(
        Conditional(),
        [{"method": "CooldownPeriod", "stop_duration": "2 bars"}],
        bar_ns=NS_PER_DAY,
    )
    wrapped = run_backtest(data, instruments, protected, CONFIG)
    assert {"a", "a:stop", "a:target", "b", "b:trail"} <= _tags(wrapped)
    assert wrapped.fills == plain.fills and plain.fills
    assert not protected.blocked


def test_blocked_entry_creates_no_orphan_exits():
    instruments, data = _world()

    class Locked(ProtectedStrategy):
        def on_start(self, ctx: Context) -> None:
            super().on_start(ctx)
            self.manager._add(Lock("test", None, None, 0, 1 << 62, "locked"))

    protected = Locked(
        Conditional(), [{"method": "CooldownPeriod", "stop_duration": "5 bars"}], bar_ns=NS_PER_DAY
    )
    result = run_backtest(data, instruments, protected, CONFIG)
    assert not result.fills and not result.orders
    assert len(protected.blocked) == 2


def test_audit_tap_logs_conditional_orders_and_the_audit_passes():
    instruments, data = _world(120)
    log = record_decisions(Conditional, data, instruments, CONFIG)
    traces = [t for orders in log.orders.values() for t in orders]
    assert sorted(t.kind for t in traces) == ["entry", "entry", "exit", "exit", "exit"]
    assert {t.type for t in traces if t.kind == "exit"} == {"stop", "limit", "trailing_stop"}
    report = audit_lookahead(Conditional, data, instruments, CONFIG, n_signals=3, min_signals=1)
    assert report.status == "pass", str(report)


class ScheduledEntry(Strategy):
    name = "scheduled_entry"

    def __init__(self, how: str = "order") -> None:
        super().__init__()
        self.how = how
        self.schedule(None, None, self.enter)
        self.count = 0

    def on_start(self, ctx: Context) -> None:
        self.count = 0

    def enter(self, ctx: Context) -> None:
        self.count += 1
        if self.count == 3:
            if self.how == "order":
                ctx.order("AAA", D(100))
            else:
                ctx.order_target_percent("AAA", 0.2)

    def on_bar(self, ctx: Context) -> None:
        pass


def test_exit_strategy_attaches_exits_to_entries_placed_by_an_inner_schedule():
    instruments, data = _world()
    exits = ExitRules(stop_loss_pct=D("0.5"), take_profit_pct=D("0.9"))
    result = run_backtest(data, instruments, ExitStrategy(ScheduledEntry(), exits), CONFIG)
    assert any(f.symbol == "AAA" for f in result.fills)
    assert {"exit:stop", "exit:tp"} <= _tags(result)


def _gated(allowed: bool, how: str) -> tuple[RegimeGatedStrategy, MarketData, dict]:
    instruments, data = _world()
    label = REGIME_LABELS[0]
    other = REGIME_LABELS[1]
    labels = [label] * len(data.timeline)
    gate = RegimeGatedStrategy(
        ScheduledEntry(how),
        list(data.timeline),
        labels,
        mode="filter",
        allow=[label if allowed else other],
    )
    return gate, data, instruments


def test_regime_gate_governs_orders_placed_from_an_inner_schedule():
    for how in ("order", "target"):
        gate, data, instruments = _gated(False, how)
        assert not run_backtest(data, instruments, gate, CONFIG).fills, how
        gate, data, instruments = _gated(True, how)
        result = run_backtest(data, instruments, gate, CONFIG)
        assert any(f.symbol == "AAA" for f in result.fills), how
