"""NautilusTrader: ``BacktestEngine`` on daily bars, market orders from ``on_bar``."""

from __future__ import annotations

import math
import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common.config import LoggingConfig
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType, OmsType, OrderSide, OrderType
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


def _engine(trap: c.TrapDir, margin: bool = False):
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("T-001"), logging=LoggingConfig(log_level="ERROR")
        )
    )
    engine.add_venue(
        venue=VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN if margin else AccountType.CASH,
        base_currency=USD,
        starting_balances=[Money(trap.initial_cash, USD)],
        **({"default_leverage": Decimal(2)} if margin else {}),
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
    return engine, bar_types, instruments


def _run(trap: c.TrapDir, mode: str, exit_age: int, weight: float, lot: int) -> dict:
    engine, bar_types, instruments = _engine(trap)
    bot = Bot(bar_types, instruments, mode, exit_age, weight, lot)
    engine.add_strategy(bot)
    engine.run()
    engine.dispose()
    equity = np.array([bot.curve[k] for k in sorted(bot.curve)])
    return {**c.performance(equity), "trades": bot.trades}


class BracketBot(Strategy):
    """Flat -> ``order_factory.bracket`` (market entry, STOP_MARKET and LIMIT exits)."""

    def __init__(self, bar_types, instruments, trap):
        super().__init__(StrategyConfig())
        self.bar_types, self.insts, self.trap = bar_types, {i.id: i for i in instruments}, trap
        self.active, self.stop_level, self.last, self.curve = set(), {}, {}, {}
        self.trades = self.stop_fills = self.below = 0

    def on_start(self) -> None:
        for bt in self.bar_types:
            self.subscribe_bars(bt)

    def on_order_filled(self, event) -> None:
        iid = event.instrument_id
        if event.order_side == OrderSide.BUY:
            self.trades += 1
            return
        self.active.discard(iid)
        if event.order_type == OrderType.STOP_MARKET:
            self.stop_fills += 1
            self.below += float(event.last_px) < self.stop_level[iid] - 1e-9

    def equity(self) -> float:
        total = float(self.portfolio.account(VENUE).balance_total(USD).as_double())
        for iid, px in self.last.items():
            total += float(self.portfolio.net_position(iid)) * px
        return total

    def on_bar(self, bar) -> None:
        iid = bar.bar_type.instrument_id
        close = float(bar.close)
        self.last[iid] = close
        self.curve[bar.ts_event] = self.equity()
        if iid in self.active or float(self.portfolio.net_position(iid)) != 0:
            return
        qty = c.bracket_qty(self.trap, self.equity(), close)
        if qty <= 0:
            return
        stop, target = c.bracket_levels(self.trap, close)
        inst = self.insts[iid]
        # a Nautilus bracket always has both exits: without a target the limit sits at 10x
        target = close * 10 if target is None else target
        orders = self.order_factory.bracket(
            iid,
            OrderSide.BUY,
            Quantity.from_int(qty),
            sl_trigger_price=inst.make_price(stop),
            tp_price=inst.make_price(target),
        )
        self.stop_level[iid] = stop
        self.active.add(iid)
        self.submit_order_list(orders)


class HoldBot(Strategy):
    """Hold while the precomputed signal is on; market orders from ``on_bar``."""

    def __init__(self, bar_types, rising, weight):
        super().__init__(StrategyConfig())
        self.bar_types, self.rising, self.weight = bar_types, rising, weight
        self.n, self.last, self.curve = 0, {}, {}

    def on_start(self) -> None:
        for bt in self.bar_types:
            self.subscribe_bars(bt)

    def equity(self) -> float:
        total = float(self.portfolio.account(VENUE).balance_total(USD).as_double())
        for iid, px in self.last.items():
            total += float(self.portfolio.net_position(iid)) * px
        return total

    def on_bar(self, bar) -> None:
        iid = bar.bar_type.instrument_id
        close = float(bar.close)
        self.last[iid] = close
        on = bool(self.rising[self.n])
        self.n += 1
        held = float(self.portfolio.net_position(iid))
        if held > 0 and not on:
            self.submit_order(
                self.order_factory.market(iid, OrderSide.SELL, Quantity.from_int(int(held)))
            )
        elif held == 0 and on:
            lots = math.floor(self.equity() * self.weight / close)
            if lots > 0:
                self.submit_order(
                    self.order_factory.market(iid, OrderSide.BUY, Quantity.from_int(lots))
                )
        self.curve[bar.ts_event] = self.equity()


class LeveredBot(Strategy):
    """Buy ``weight`` x equity on the first bar on a margin account and hold."""

    def __init__(self, bar_types, weight):
        super().__init__(StrategyConfig())
        self.bar_types, self.weight = bar_types, weight
        self.curve, self.sizes, self.done, self.trades = {}, [], False, 0

    def on_start(self) -> None:
        for bt in self.bar_types:
            self.subscribe_bars(bt)

    def on_order_filled(self, event) -> None:
        self.trades += event.order_side == OrderSide.BUY

    def equity(self, iid) -> float:
        pnl = self.portfolio.unrealized_pnl(iid)
        return float(self.portfolio.account(VENUE).balance_total(USD).as_double()) + (
            0.0 if pnl is None else float(pnl.as_double())
        )

    def on_bar(self, bar) -> None:
        iid = bar.bar_type.instrument_id
        equity = self.equity(iid)
        self.curve[bar.ts_event] = equity
        self.sizes.append(float(self.portfolio.net_position(iid)))
        if not self.done:
            self.done = True
            qty = int(equity * self.weight / float(bar.close))
            self.submit_order(self.order_factory.market(iid, OrderSide.BUY, Quantity.from_int(qty)))


def _margin(trap: c.TrapDir) -> dict:
    engine, bar_types, _ = _engine(trap, margin=True)
    bot = LeveredBot(bar_types, float(trap.task["weight"]))
    engine.add_strategy(bot)
    engine.run()
    engine.dispose()
    curve = np.array([bot.curve[k] for k in sorted(bot.curve)])
    peak = max(bot.sizes)
    forced = int(sum(1 for a, b in zip(bot.sizes, bot.sizes[1:], strict=False) if b < a - 1e-9))
    return {
        **c.performance(curve),
        "trades": bot.trades,
        "peak_position": peak,
        "position_reductions": forced,
    }


def _bracket(trap: c.TrapDir) -> dict:
    engine, bar_types, instruments = _engine(trap)
    bot = BracketBot(bar_types, instruments, trap)
    engine.add_strategy(bot)
    engine.run()
    engine.dispose()
    equity = np.array([bot.curve[k] for k in sorted(bot.curve)])
    return {
        **c.performance(equity),
        "trades": bot.trades,
        "stop_exits": bot.stop_fills,
        "exits_below_the_stop": int(bot.below),
    }


def _leaky(trap: c.TrapDir) -> tuple[float, float, list[str]]:
    close = trap.wide("close")["SIM"]
    sharpes = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for centred in (True, False):
            engine, bar_types, _ = _engine(trap)
            bot = HoldBot(
                bar_types, c.sma_rising(close, int(trap.task["window"]), centred),
                float(trap.task["weight"]),
            )  # fmt: skip
            engine.add_strategy(bot)
            engine.run()
            engine.dispose()
            curve = np.array([bot.curve[k] for k in sorted(bot.curve)])
            sharpes.append(c.performance(curve)["sharpe"])
    return sharpes[0], sharpes[1], [str(w.message) for w in caught]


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
    if trap_id in ("stop_gap", "intrabar_conflict", "t2_stop"):
        m = _bracket(trap)
        note = {
            "stop_gap": "OrderFactory.bracket(sl_trigger_price=...) with a STOP_MARKET exit "
            "(Nautilus brackets always carry a take-profit: set at 10x, never reached).",
            "intrabar_conflict": "OrderFactory.bracket(sl_trigger_price=..., tp_price=...).",
            "t2_stop": NO_RULES + " The STOP_MARKET exit fires as soon as price crosses it.",
        }[trap_id]
        return done(
            m,
            [note + f" {m['exits_below_the_stop']} of {m['stop_exits']} stop exits filled below "
             "the stop. The entry market order fills at the decision bar's close (see same_bar)."],
        )  # fmt: skip
    if trap_id == "margin_call":
        m = _margin(trap)
        return done(
            {**m, **c.unmodelled_refusals(trap)},
            [
                "MARGIN account with default_leverage=2: the 1.9x market buy fills "
                f"(peak position {m['peak_position']:.0f} shares) and {m['position_reductions']} "
                "position reductions occur in the run; the simulated venue has no margin-call "
                "liquidation. Equity = balance + unrealized PnL."
            ],
        )
    if trap_id == "lookahead_indicator":
        leaky, causal, caught = _leaky(trap)
        return c.lookahead_record(
            FRAMEWORK, trap, leaky, causal, caught,
            [], dist=DIST,
        )  # fmt: skip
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
        m = _run(trap, mode, age, float(task["weight"]), int(task["lot_size"]))
        return done({**m, **c.unmodelled_refusals(trap)}, [NO_RULES])
    if trap_id == "search":
        return na(
            "A grid of 500 backtests is user code (the engine reports per-run statistics "
            "only); not measured here. The framework has no trial ledger or deflation."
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
        return na("No holdout or lockbox concept.")
    return na("No MCP server or agent interface in the framework.")
