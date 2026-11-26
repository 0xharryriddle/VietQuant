"""NautilusTrader: ``BacktestEngine`` on daily bars, market orders from ``on_bar``."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common.config import LoggingConfig
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType, OmsType, OrderSide
from nautilus_trader.model.identifiers import TraderId, Venue
from nautilus_trader.model.objects import Money, Quantity
from nautilus_trader.persistence.wranglers import BarDataWrangler
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

from . import _common as c

FRAMEWORK = "nautilus-trader"
DIST = "nautilus_trader"
VENUE = Venue("SIM")

NO_RULES = (
    "Nautilus has no built-in Vietnamese venue model: no price-limit lock, no T+n settlement "
    "cycle, no dated rules (a custom matching/fill model would be needed)."
)


class Bot(Strategy):
    """Per instrument: flat and signal -> buy; held ``exit_age`` bars -> sell.  ``same_bar`` mode:
    buy when close > open, exit next bar."""

    def __init__(self, bar_types, instruments, mode, exit_age, weight, lot):
        super().__init__(StrategyConfig())
        self.bar_types, self.instruments = bar_types, instruments
        self.mode, self.exit_age, self.weight, self.lot = mode, exit_age, weight, lot
        self.last: dict = {}
        self.prev: dict = {}
        self.fill_n: dict = {}
        self.n: dict = {}
        self.curve: dict = {}
        self.trades = 0

    def on_start(self) -> None:
        for bt in self.bar_types:
            self.subscribe_bars(bt)

    def on_order_filled(self, event) -> None:
        if event.order_side == OrderSide.BUY:
            self.fill_n[event.instrument_id] = self.n.get(event.instrument_id, 0)
            self.trades += 1

    def equity(self) -> float:
        total = float(self.portfolio.account(VENUE).balance_total(USD).as_double())
        for iid, px in self.last.items():
            total += float(self.portfolio.net_position(iid)) * px
        return total

    def on_bar(self, bar) -> None:
        iid = bar.bar_type.instrument_id
        self.n[iid] = self.n.get(iid, 0) + 1
        close, open_ = float(bar.close), float(bar.open)
        prev = self.last.get(iid)
        self.last[iid] = close
        held = float(self.portfolio.net_position(iid))
        if held > 0:
            if (
                self.mode == "same_bar"
                or self.n[iid] - self.fill_n.get(iid, self.n[iid]) >= self.exit_age
            ):
                self.submit_order(
                    self.order_factory.market(iid, OrderSide.SELL, Quantity.from_int(int(held)))
                )
        else:
            if self.mode == "same_bar":
                hit = close > open_
            elif prev is None:
                hit = False
            elif self.mode == "drop":
                hit = close <= prev * 0.975
            else:
                hit = close >= c.vn_ceiling(prev)
            if hit:
                value = self.equity()
                lots = math.floor(value * self.weight / close / self.lot)
                if lots > 0:
                    self.submit_order(
                        self.order_factory.market(
                            iid, OrderSide.BUY, Quantity.from_int(lots * self.lot)
                        )
                    )
        self.curve[bar.ts_event] = self.equity()


def _run(trap: c.TrapDir, mode: str, exit_age: int, weight: float, lot: int) -> dict:
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("T-001"), logging=LoggingConfig(log_level="ERROR")
        )
    )
    engine.add_venue(
        venue=VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        base_currency=USD,
        starting_balances=[Money(trap.initial_cash, USD)],
    )
    bar_types, instruments = [], []
    for symbol, frame in trap.bars.groupby("symbol"):
        inst = TestInstrumentProvider.equity(symbol=symbol, venue="SIM")
        engine.add_instrument(inst)
        df = frame.assign(timestamp=pd.to_datetime(frame["date"], utc=True)).set_index("timestamp")
        bar_type = BarType.from_str(f"{inst.id}-1-DAY-LAST-EXTERNAL")
        engine.add_data(
            BarDataWrangler(bar_type, inst).process(
                df[["open", "high", "low", "close", "volume"]].astype(float)
            )
        )
        bar_types.append(bar_type)
        instruments.append(inst)
    bot = Bot(bar_types, instruments, mode, exit_age, weight, lot)
    engine.add_strategy(bot)
    engine.run()
    engine.dispose()
    equity = np.array([bot.curve[k] for k in sorted(bot.curve)])
    return {**c.performance(equity), "trades": bot.trades}


def run(trap_id: str, trap: c.TrapDir) -> dict:
    def done(metrics, remarks, verdict=None):
        return c.record(
            FRAMEWORK,
            trap_id,
            trap,
            mode="measured",
            remarks=remarks,
            metrics=metrics,
            verdict=verdict,
            dist=DIST,
        )

    def na(reason, verdict="n/a"):
        return c.not_applicable(FRAMEWORK, trap_id, trap, reason, dist=DIST, verdict=verdict)

    task = trap.task
    if trap_id == "same_bar":
        return done(
            _run(trap, "same_bar", 1, float(task["weight"]), 1),
            [
                "Bars are stamped at their close and a market order sent from on_bar fills against "
                "that bar's close (the book state after the bar). Shifting the data timestamps to "
                "bar open or adding a fill model is custom code."
            ],
        )
    if trap_id in ("limit_lock", "settlement", "rule_change"):
        mode = "ceiling" if trap_id == "limit_lock" else "drop"
        age = int(task["hold_bars"]) - 1 if trap_id == "limit_lock" else 0
        return done(_run(trap, mode, age, float(task["weight"]), int(task["lot_size"])), [NO_RULES])
    if trap_id == "search":
        return na(
            "A grid of 500 backtests is user code (the engine reports per-run statistics "
            "only); not measured here. The framework has no trial ledger or deflation.",
            verdict="missed",
        )
    if trap_id == "survivorship":
        return na(
            "Instruments are loaded one by one; there is no index-membership or "
            "point-in-time universe concept to test (not measured)."
        )
    if trap_id == "announcement_lag":
        return na("No fundamentals data model.")
    if trap_id == "parity":
        return na(
            "Nautilus shares one code path between backtest and live by design; parity "
            "under VN rules is not expressible (no VN rules). Not measured."
        )
    if trap_id == "lockbox":
        return na("No holdout or lockbox concept.", verdict="missed")
    return na("No MCP server or agent interface in the framework.")
