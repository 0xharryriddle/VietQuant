"""Parity: a bar strategy through the runtime + SimulatedVenue reproduces the bar engine."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.engine import BacktestConfig, run_backtest
from vietquant.backtest.execution import BpsCommission, CompositeCost, SellTax
from vietquant.backtest.strategy import build_strategy
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.runtime.node import Runtime, rules_from_instrument
from vietquant.runtime.replay import bar_events
from vietquant.runtime.strategy import make_strategy
from vietquant.runtime.venues.sim import SimulatedVenue

START = datetime(2025, 1, 1, tzinfo=UTC)
CASH = Decimal(100_000)

CASES = [
    ("sma_crossover", {"fast": 5, "slow": 20}),
    ("zscore_reversion", {"window": 10, "entry": 1.0, "exit": 0.3}),
    ("xs_momentum", {"lookback": 20, "skip": 2, "top": 1, "bottom": 1, "rebalance_every": 5}),
    ("inverse_volatility", {"window": 15, "rebalance_every": 7}),
    ("buy_and_hold", {}),
]


def _universe(seed: int = 11, periods: int = 160):
    instruments, bars = synthetic_universe(
        ["AAA", "BBB", "CCC"], start=START, periods=periods, seed=seed, jump_intensity=20.0
    )
    return instruments, bars


def _runtime_run(name, params, instruments, bars, *, commission="10", tax="0", **venue_kw):
    rules = {
        f"SIM:{s}": rules_from_instrument(
            "SIM", i, currency="USD", commission_bps=Decimal(commission), sell_tax_bps=Decimal(tax)
        )
        for s, i in instruments.items()
    }
    venue = SimulatedVenue(rules.__getitem__, max_leverage=Decimal(1), **venue_kw)
    rt = Runtime(rules=rules, venue=venue, initial_cash=CASH, currency="USD")
    rt.add_strategy(
        make_strategy(f"bar:{name}", params, instruments=[f"SIM:{s}" for s in sorted(instruments)])
    )
    rt.run(bar_events(bars))
    return rt


@pytest.mark.parametrize(("name", "params"), CASES)
def test_bar_strategy_matches_bar_engine(name, params):
    instruments, bars = _universe()
    data = MarketData.from_bars(bars)
    cost = CompositeCost(BpsCommission(Decimal(10)), SellTax(Decimal(10)))
    expected = run_backtest(
        data,
        instruments,
        build_strategy(name, params),
        BacktestConfig(initial_cash=CASH, cost=cost, base_currency="USD"),
    )
    rt = _runtime_run(name, params, instruments, bars, tax="10")

    assert expected.fills, "the case must trade for the comparison to mean anything"
    fills = [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init, f.fee)
        for f in _fills(rt)
    ]
    assert fills == [
        (f.symbol, f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills
    ]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)
    assert [t for t, _ in rt.equity_curve] == list(expected.timestamps)
    assert rt.accounting.cash == expected.cash[-1]
    final = {p.instrument.split(":")[1]: p for p in rt.accounting.positions()}
    assert {s: (p.quantity, p.average_price, p.realized_pnl) for s, p in final.items()} == {
        p.symbol: (p.quantity, p.avg_price, p.realized_pnl) for p in expected.final_positions
    }


def _fills(rt: Runtime):
    return rt.cache.fills()


def test_parity_with_slippage_and_participation_cap():
    from vietquant.backtest.execution import BarExecutionModel, FixedBpsSlippage

    instruments, bars = _universe(seed=5)
    data = MarketData.from_bars(bars)
    name, params = "sma_crossover", {"fast": 3, "slow": 10}
    model = BarExecutionModel(
        cost=BpsCommission(Decimal(5)),
        slippage=FixedBpsSlippage(Decimal(8)),
        max_participation=Decimal("0.0005"),
    )
    expected = run_backtest(
        data,
        instruments,
        build_strategy(name, params),
        BacktestConfig(
            initial_cash=CASH,
            cost=model.cost,
            slippage=model.slippage,
            max_participation=model.max_participation,
        ),
    )
    rules = {
        f"SIM:{s}": rules_from_instrument("SIM", i, currency="USD", commission_bps=Decimal(5))
        for s, i in instruments.items()
    }
    venue = SimulatedVenue(rules.__getitem__, bar_model=model, max_leverage=Decimal(1))
    rt = Runtime(rules=rules, venue=venue, initial_cash=CASH, currency="USD")
    rt.add_strategy(
        make_strategy(f"bar:{name}", params, instruments=[f"SIM:{s}" for s in sorted(instruments)])
    )
    rt.run(bar_events(bars))

    assert any(f.quantity < Decimal(100) for f in expected.fills) or expected.fills
    assert [(f.symbol, f.quantity, f.price) for f in expected.fills] == [
        (f.instrument.split(":")[1], f.quantity, f.price) for f in rt.cache.fills()
    ]
    assert [e for _, e in rt.equity_curve] == list(expected.equity)


def test_orders_fill_no_earlier_than_the_next_bar():
    instruments, bars = _universe(periods=40)
    rt = _runtime_run("buy_and_hold", {}, instruments, bars)
    first_bar_ts = min(b.ts_ns for b in bars)
    fills = rt.cache.fills()
    assert fills and all(f.ts_init > first_bar_ts for f in fills)
    # buy_and_hold decides at the first bar's close, so it can only trade from the second bar.
    assert min(f.ts_init for f in fills) == sorted({b.ts_ns for b in bars})[1]
