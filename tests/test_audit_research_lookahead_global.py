"""Audit: documented blind spot -- a peek through a module-level global is invisible to a re-run
audit, while the same signal built inside the factory from ``data`` is flagged."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal as D

from vietquant.backtest.engine import BacktestConfig
from vietquant.backtest.strategy import Context, Strategy
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.research.lookahead import audit_lookahead

INSTRUMENTS, BARS = synthetic_universe(
    ["AAA"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=200, seed=5
)
FULL = MarketData.from_bars(BARS)
_ROWS = FULL.rows("AAA")
GLOBAL_UP = {a.ts_ns for a, b in zip(_ROWS, _ROWS[1:], strict=False) if b.close > a.close}
CONFIG = BacktestConfig(initial_cash=D(1_000_000))


class GlobalPeek(Strategy):
    name = "global_peek"

    def on_bar(self, ctx: Context) -> None:
        ctx.order_target_percent("AAA", 0.5 if ctx.ts_ns in GLOBAL_UP else 0.0)


class FactoryPeek(Strategy):
    name = "factory_peek"

    def __init__(self, data: MarketData) -> None:
        super().__init__()
        rows = data.rows("AAA")
        self.up = {a.ts_ns for a, b in zip(rows, rows[1:], strict=False) if b.close > a.close}

    def on_bar(self, ctx: Context) -> None:
        ctx.order_target_percent("AAA", 0.5 if ctx.ts_ns in self.up else 0.0)


def test_factory_built_peek_is_flagged() -> None:
    report = audit_lookahead(FactoryPeek, FULL, INSTRUMENTS, CONFIG, n_signals=10, seed=1)
    assert report.status == "biased"


def test_module_global_peek_is_a_documented_blind_spot() -> None:
    report = audit_lookahead(lambda: GlobalPeek(), FULL, INSTRUMENTS, CONFIG, n_signals=10, seed=1)
    assert report.status == "pass"  # see docs/strategy-audit.md, "What it cannot see"
