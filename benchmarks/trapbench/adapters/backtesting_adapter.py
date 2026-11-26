"""backtesting.py: one instrument per ``Backtest``; ``optimize`` for grids."""

from __future__ import annotations

import warnings

import pandas as pd
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

from . import _common as c

FRAMEWORK = "backtesting.py"
DIST = "backtesting"

SINGLE = (
    "backtesting.py runs one instrument per Backtest: a portfolio of many symbols, an index "
    "universe or cross-sectional ranking is not expressible without writing your own portfolio "
    "loop on top of several Backtest objects."
)


def _frame(trap: c.TrapDir, symbol: str) -> pd.DataFrame:
    df = trap.bars[trap.bars.symbol == symbol].set_index("date")
    return df.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]]


class SameBar(Strategy):
    def init(self) -> None:
        pass

    def next(self) -> None:
        if self.position:
            self.position.close()  # exit on the next bar
        elif self.data.Close[-1] > self.data.Open[-1]:
            self.buy(size=0.95)


def _sma(values, n):
    return pd.Series(values).rolling(n).mean()


class SmaCross(Strategy):
    fast = 10
    slow = 40

    def init(self) -> None:
        self.f = self.I(_sma, self.data.Close, self.fast)
        self.s = self.I(_sma, self.data.Close, self.slow)

    def next(self) -> None:
        if crossover(self.f, self.s):
            self.buy(size=0.95)
        elif crossover(self.s, self.f):
            self.position.close()


def run(trap_id: str, trap: c.TrapDir) -> dict:
    warnings.filterwarnings("ignore")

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

    if trap_id == "same_bar":
        stats = Backtest(_frame(trap, "SIM"), SameBar, cash=trap.initial_cash, commission=0.0).run()
        eq = stats["_equity_curve"]["Equity"].to_numpy()
        return done(
            {**c.performance(eq), "trades": int(stats["# Trades"])},
            ["Orders fill at the next bar's open (trade_on_close=False, the default)."],
        )
    if trap_id == "search":
        best, n = float("-inf"), 0
        for symbol in sorted(trap.bars.symbol.unique()):
            bt = Backtest(_frame(trap, symbol), SmaCross, cash=100_000, commission=0.0)
            _, heat = bt.optimize(
                fast=list(trap.task["fast"]),
                slow=list(trap.task["slow"]),
                maximize="Sharpe Ratio",
                constraint=lambda p: p.fast < p.slow,
                return_heatmap=True,
            )
            n += len(heat)
            best = max(best, float(heat.max()))
        return done(
            {"significant": None, "best_sharpe": best, "n_trials": n},
            [
                f"optimize() returns the best Sharpe ({best:.2f}) of {n} runs; no trial "
                "accounting, no deflation. (Sharpe is annualised with a risk-free rate of 0.)"
            ],
            verdict="missed",
        )
    if trap_id in ("survivorship", "limit_lock", "settlement", "rule_change"):
        return na(SINGLE)
    if trap_id == "announcement_lag":
        return na(SINGLE + " It also has no fundamentals model.")
    if trap_id == "parity":
        return na("No simulated venue or live path.")
    if trap_id == "lockbox":
        return na(
            "No holdout or lockbox concept: evaluating the same holdout twice just works.",
            verdict="missed",
        )
    return na("No MCP server or agent interface.")
