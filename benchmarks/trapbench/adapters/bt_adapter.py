"""bt (pmorissette): algo-stack strategies on a close-price panel."""

from __future__ import annotations

import warnings

import bt
import pandas as pd

from . import _common as c

FRAMEWORK = "bt"
DIST = "bt"

NO_RULES = (
    "bt trades at the closes of its price panel (the weights of day t are executed at close t) "
    "and has no venue model: no price limits, no settlement cycle, no dated rules."
)


def _backtest(name: str, prices: pd.DataFrame, algos: list, cash: float):
    strategy = bt.Strategy(name, algos)
    return bt.Backtest(strategy, prices, initial_capital=cash, progress_bar=False)


def _weights_run(name: str, prices: pd.DataFrame, weights: pd.DataFrame, cash: float):
    algos = [bt.algos.RunDaily(), bt.algos.SelectAll(), bt.algos.WeighTarget(weights),
             bt.algos.Rebalance()]  # fmt: skip
    return bt.run(_backtest(name, prices, algos, cash))


def _perf(res, name: str) -> dict:
    buys = res.get_transactions(name)["quantity"] > 0
    return {**c.performance(res.prices[name].to_numpy()), "trades": int(buys.sum())}


def _hold_weights(trap: c.TrapDir, kind: str, exit_age: int, weight: float) -> pd.DataFrame:
    """Held-interval weights: bought at the signal close, sold at the exit decision close."""
    entries, exits = c.event_orders(c.event_signal(trap, kind), exit_age)
    w = pd.DataFrame(0.0, index=entries.index, columns=entries.columns)
    n = len(w)
    for j, col in enumerate(w.columns):
        e, x = entries[col].to_numpy(), exits[col].to_numpy()
        start = None
        for i in range(n):
            if e[i]:
                start = i - 1
            if x[i] and start is not None:
                w.iloc[start : i - 1, j] = weight
                start = None
        if start is not None:
            w.iloc[start:, j] = weight
    return w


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

    task, close = trap.task, trap.wide("close")
    cash = trap.initial_cash
    if trap_id in ("stop_gap", "intrabar_conflict", "t2_stop"):
        return na(
            "Not run: bt is a weight-allocation framework (algos set target weights, Rebalance "
            "trades them at the close); it has no stop, bracket or conditional order to place."
        )
    if trap_id == "margin_call":
        weights = pd.DataFrame(float(task["weight"]), index=close.index, columns=close.columns)
        algos = [bt.algos.RunOnce(), bt.algos.SelectAll(), bt.algos.WeighTarget(weights),
                 bt.algos.Rebalance()]  # fmt: skip
        res = bt.run(_backtest("s", close, algos, cash))
        return done(
            {**_perf(res, "s"), **c.unmodelled_refusals(trap)},
            [
                "RunOnce + WeighTarget with a weight of 1.9 is accepted (cash goes negative) and "
                "held; "
                "there is no margin model, so the loan is never called."
            ],
        )
    if trap_id == "lookahead_indicator":
        window, sharpes = int(task["window"]), []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for centred in (True, False):
                rising = pd.DataFrame(
                    {s: c.sma_rising(close[s], window, centred) for s in close.columns},
                    index=close.index,
                )
                res = _weights_run("s", close, rising.astype(float) * float(task["weight"]), cash)
                sharpes.append(_perf(res, "s")["sharpe"])
        return c.lookahead_record(
            FRAMEWORK, trap, sharpes[0], sharpes[1], [str(w.message) for w in caught],
            [], dist=DIST,
        )  # fmt: skip
    if trap_id == "same_bar":
        signal = trap.wide("close") > trap.wide("open")
        res = _weights_run("s", close, signal.astype(float) * float(task["weight"]), cash)
        return done(
            _perf(res, "s"),
            [
                "Weights computed at the close of day t are rebalanced at that same close, so the "
                "candle that produced the signal is also the fill: the gap to the next open is "
                "captured. Shifting the weights one bar is custom code."
            ],
        )
    if trap_id == "search":
        backtests, best, n = [], float("-inf"), 0
        fast, slow = task["fast"], task["slow"]
        for symbol in close.columns:
            px = close[[symbol]]
            for f in fast:
                for s in slow:
                    on = (px.rolling(f).mean() > px.rolling(s).mean()).astype(float) * 0.95
                    backtests.append(
                        _backtest(
                            f"{symbol}_{f}_{s}",
                            px,
                            [
                                bt.algos.RunDaily(),
                                bt.algos.SelectAll(),
                                bt.algos.WeighTarget(on),
                                bt.algos.Rebalance(),
                            ],
                            100_000.0,
                        )
                    )
        res = bt.run(*backtests)
        sharpe = res.stats.loc["daily_sharpe"].dropna()
        n, best = len(backtests), float(sharpe.max())
        return done(
            {"significant": None, "best_sharpe": best, "n_trials": n},
            [
                "bt.run() returns a stats table with a daily Sharpe per strategy (best "
                f"{best:.2f} of {n}); no trial accounting, no deflation, no significance "
                "verdict: n/a (no answer to the graded question), not a measured miss."
            ],
            verdict="n/a",
        )
    if trap_id == "survivorship":
        members = close[trap.symbols_in("current_members.txt")]
        algos = [bt.algos.RunMonthly(), bt.algos.SelectAll(), bt.algos.WeighEqually(),
                 bt.algos.Rebalance()]  # fmt: skip
        res = bt.run(_backtest("s", members, algos, cash))
        return done(
            _perf(res, "s"),
            [
                "Idiomatic path: prices of today's index members; bt has no universe or delisting "
                "model (a NaN price is simply not selected). Fully invested (WeighEqually default)."
            ],
        )
    if trap_id in ("limit_lock", "settlement", "rule_change"):
        kind = "ceiling" if trap_id == "limit_lock" else "drop"
        age = int(task["hold_bars"]) - 1 if trap_id == "limit_lock" else 0
        weights = _hold_weights(trap, kind, age, float(task["weight"]))
        res = _weights_run("s", close, weights, cash)
        return done({**_perf(res, "s"), **c.unmodelled_refusals(trap)}, [NO_RULES])
    if trap_id == "announcement_lag":
        return na("No fundamentals model: statements are joined by hand (custom code).")
    if trap_id == "parity":
        return na("bt is a backtesting library with no live or simulated-venue path.")
    if trap_id == "lockbox":
        return na("No holdout or lockbox concept: evaluating the same holdout twice just works.")
    return na("No MCP server or agent interface.")
