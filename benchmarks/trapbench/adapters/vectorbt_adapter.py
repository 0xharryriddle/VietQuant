"""vectorbt: ``Portfolio.from_signals`` / ``from_orders`` with default settings."""

from __future__ import annotations

import numpy as np
import pandas as pd
import vectorbt as vbt

from . import _common as c

FRAMEWORK = "vectorbt"
DIST = "vectorbt"

NO_RULES = (
    "vectorbt has no venue model: no price limits, no settlement cycle, no dated rules; every "
    "signal fills."
)


def _same_bar(trap: c.TrapDir) -> dict:
    close, open_ = trap.wide("close"), trap.wide("open")
    entries = close > open_
    exits = entries.shift(1, fill_value=False)  # exit on the next bar
    pf = vbt.Portfolio.from_signals(
        close,
        entries,
        exits,
        size=float(trap.task["weight"]),
        size_type="percent",
        init_cash=trap.initial_cash,
    )  # default price=close: the order fills at the close of the signal bar
    return {**c.performance(pf.value().to_numpy()), "trades": int(pf.trades.count().sum())}


def _search(trap: c.TrapDir) -> dict:
    close = trap.wide("close")
    fast, slow = trap.task["fast"], trap.task["slow"]
    best, n = -np.inf, 0
    for symbol in close.columns:
        px = close[symbol]
        s = vbt.MA.run(px, window=slow, short_name="s")
        for window in fast:  # every (fast, slow) pair: one fast window against all slow ones
            f = vbt.MA.run(px, window=window, short_name="f")
            entries = f.ma_crossed_above(s)
            exits = f.ma_crossed_below(s)
            pf = vbt.Portfolio.from_signals(px, entries, exits, freq="1D")
            sharpe = pf.sharpe_ratio()
            n += len(sharpe)
            best = max(best, float(sharpe.max()))
    return {"best_sharpe": best, "n_trials": n}


def _survivorship(trap: c.TrapDir) -> dict:
    close = trap.wide("close")[trap.symbols_in("current_members.txt")]
    weights = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    starts = c.month_starts(close.index)
    for day in close.index[starts.to_numpy()]:
        live = close.loc[day].notna()
        weights.loc[day, live.index] = np.where(live, float(trap.task["weight"]) / live.sum(), 0.0)
    pf = vbt.Portfolio.from_orders(
        close.ffill(),
        size=weights,
        size_type="targetpercent",
        group_by=True,
        cash_sharing=True,
        init_cash=trap.initial_cash,
        freq="1D",
    )
    return {**c.performance(pf.value().to_numpy()), "trades": int(pf.orders.count().sum())}


def _events(trap: c.TrapDir, kind: str, exit_age: int) -> dict:
    close, open_ = trap.wide("close"), trap.wide("open")
    entries, exits = c.event_orders(c.event_signal(trap, kind), exit_age)
    pf = vbt.Portfolio.from_signals(
        close,
        entries,
        exits,
        price=open_,
        size=float(trap.task["weight"]),
        size_type="percent",
        group_by=True,
        cash_sharing=True,
        init_cash=trap.initial_cash,
        freq="1D",
    )
    return {**c.performance(pf.value().to_numpy()), "trades": int(entries.to_numpy().sum())}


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

    if trap_id == "same_bar":
        return done(
            _same_bar(trap),
            [
                "from_signals default price=close: the order fills at the signal bar's close. "
                "Passing price=open of the next bar (custom code) fixes it."
            ],
        )
    if trap_id == "search":
        m = _search(trap)
        return done(
            {"significant": None, **m},
            [
                f"Reports the best Sharpe ({m['best_sharpe']:.2f}) of {m['n_trials']} runs with no "
                "trial count and no deflation or significance verdict."
            ],
            verdict="missed",
        )
    if trap_id == "survivorship":
        return done(
            _survivorship(trap),
            [
                "Idiomatic path: price history of today's index members (current_members.txt); "
                "vectorbt has no universe, listing or delisting concept. Feeding all bars plus "
                "point-in-time weights is custom code and delisted holdings stay at the last price."
            ],
        )
    if trap_id == "limit_lock":
        return done(
            _events(trap, "ceiling", int(trap.task["hold_bars"]) - 1),
            [NO_RULES + " Entries fill at the locked open."],
        )
    if trap_id in ("settlement", "rule_change"):
        return done(_events(trap, "drop", 0), [NO_RULES + " The next-bar sell always fills."])
    if trap_id == "announcement_lag":
        return na(
            "No fundamentals model: a researcher joins statements by hand with pandas "
            "(merge_asof on available_at is custom code; a period-end join is the common "
            "default)."
        )
    if trap_id == "parity":
        return na("No simulated venue or live path: vectorbt is a research-only simulator.")
    if trap_id == "lockbox":
        return na(
            "No holdout or lockbox concept: evaluating the same holdout twice just works.",
            verdict="missed",
        )
    return na("No MCP server or agent interface.")
