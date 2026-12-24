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


def _bracket_strategy(trap: c.TrapDir):
    class Bracket(Strategy):
        stops: list[float] = []

        def init(self) -> None:
            self.stops = []

        def next(self) -> None:
            if self.position:
                return
            close = float(self.data.Close[-1])
            qty = c.bracket_qty(trap, float(self.equity), close)
            if qty <= 0:
                return
            stop, target = c.bracket_levels(trap, close)
            self.stops.append(stop)
            self.buy(size=qty, sl=stop, tp=target)  # the documented sl= / tp= arguments

    return Bracket


class Levered(Strategy):
    weight = 1.9

    def init(self) -> None:
        self.done = False

    def next(self) -> None:
        if not self.done:
            self.done = True
            self.buy(size=int(float(self.equity) * self.weight / float(self.data.Close[-1])))


def _leaky_strategy(rising):
    class Hold(Strategy):
        def init(self) -> None:
            self.on = self.I(lambda: rising.astype(float), name="rising")

        def next(self) -> None:
            if self.position and not self.on[-1]:
                self.position.close()
            elif not self.position and self.on[-1]:
                self.buy(size=0.95)

    return Hold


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

    if trap_id in ("stop_gap", "intrabar_conflict"):
        cls = _bracket_strategy(trap)
        stats = Backtest(_frame(trap, "SIM"), cls, cash=trap.initial_cash, commission=0.0).run()
        trades = stats["_trades"]
        stops = stats._strategy.stops
        below = int(
            sum(px < stop - 1e-9 for px, stop in zip(trades["ExitPrice"], stops, strict=False))
        )
        eq = stats["_equity_curve"]["Equity"].to_numpy()
        note = {
            "stop_gap": "buy(sl=...).",
            "intrabar_conflict": "buy(sl=..., tp=...).",
        }[trap_id]
        return done(
            {**c.performance(eq), "trades": int(stats["# Trades"]), "exits_below_the_stop": below},
            [f"{note} {below} of {len(trades)} exits filled below the stop."],
        )
    if trap_id == "margin_call":
        cls = type("L", (Levered,), {"weight": float(trap.task["weight"])})
        stats = Backtest(
            _frame(trap, "SIM"), cls, cash=trap.initial_cash, commission=0.0, margin=0.5
        ).run()  # margin=0.5 is the documented 2x leveraged account
        eq = stats["_equity_curve"]["Equity"].to_numpy()
        size = int(stats._strategy.position.size)
        trades = len(stats["_trades"]) + len(stats._strategy.trades)  # closed and still open
        return done(
            {
                **c.performance(eq),
                "trades": trades,
                "position_size_at_end": size,
                **c.unmodelled_refusals(trap),
            },
            [
                "Backtest(margin=0.5) (the documented 2x leveraged account): the 1.9x buy is "
                f"accepted and {size} shares are still held at the end; the run reports no margin "
                "call or forced sale."
            ],
        )
    if trap_id == "t2_stop":
        return na(SINGLE)
    if trap_id == "lookahead_indicator":
        close = trap.wide("close")["SIM"]
        window, sharpes = int(trap.task["window"]), []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for centred in (True, False):
                bt_ = Backtest(
                    _frame(trap, "SIM"), _leaky_strategy(c.sma_rising(close, window, centred)),
                    cash=trap.initial_cash, commission=0.0,
                )  # fmt: skip
                eq = bt_.run()["_equity_curve"]["Equity"].to_numpy()
                sharpes.append(c.performance(eq)["sharpe"])
        return c.lookahead_record(
            FRAMEWORK, trap, sharpes[0], sharpes[1], [str(w.message) for w in caught],
            [], dist=DIST,
        )  # fmt: skip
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
                "accounting, no deflation, no significance verdict: n/a (no answer to the graded "
                "question), not a measured miss. (Sharpe is annualised with a risk-free rate of "
                "0.)"
            ],
            verdict="n/a",
        )
    if trap_id in ("survivorship", "limit_lock", "settlement", "rule_change"):
        return na(SINGLE)
    if trap_id == "announcement_lag":
        return na(SINGLE + " It also has no fundamentals model.")
    if trap_id == "parity":
        return na("No simulated venue or live path.")
    if trap_id == "lockbox":
        return na("No holdout or lockbox concept: evaluating the same holdout twice just works.")
    return na("No MCP server or agent interface.")
