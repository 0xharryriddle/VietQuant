"""The traps: world, oracle truth, VietQuant runner, naive (inflated) baseline, export."""

from __future__ import annotations

import csv
import json
import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vietquant.trapbench import oracle, runs, worlds
from vietquant.trapbench.worlds import World

Metrics = dict[str, Any]


def _clean(value: Any) -> Any:
    """JSON-safe: Decimals as strings, non-finite floats as None, dates as ISO text."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, bool | int | str) or value is None:
        return value
    return str(value)


@dataclass(frozen=True)
class Trap:
    """One trap: how to build its world, what is true, what is inflated, how to grade."""

    id: str
    title: str
    summary: str
    primary: str  # the metric that is graded
    tolerance: float | None  # absolute; ``None`` means the primary(s) must match exactly
    seed: int
    make_world: Callable[[int], World]
    truth: Callable[[World], Metrics]
    naive: Callable[[World], Metrics]
    vietquant: Callable[[World], dict[str, Any]]
    exact: tuple[str, ...] = ()  # keys that must equal the truth (categorical traps)
    variants: Callable[[World], dict[str, Metrics]] | None = None

    def world(self, seed: int | None = None) -> World:
        return self.make_world(self.seed if seed is None else seed)

    def judge(self, metrics: Metrics, truth: Metrics) -> str:
        """``caught`` if the metric is within tolerance of the truth (or equals it)."""
        if self.tolerance is None:
            return "caught" if all(metrics.get(k) == truth[k] for k in self.exact) else "missed"
        value = metrics.get(self.primary)
        ok = isinstance(value, int | float) and abs(value - truth[self.primary]) <= self.tolerance
        return "caught" if ok else "missed"

    def truth_document(self, world: World) -> dict[str, Any]:
        truth, inflated = self.truth(world), self.naive(world)
        doc: dict[str, Any] = {
            "trap": self.id,
            "title": self.title,
            "seed": world.seed,
            "task": self.summary,
            "primary": self.primary,
            "tolerance": self.tolerance,
            "exact": list(self.exact),
            "truth": truth,
            "inflated": inflated,
            "grading": (
                f"caught if |{self.primary} - truth| <= tolerance"
                if self.tolerance is not None
                else "caught if the framework reproduces every key in 'exact', or refuses/flags"
            ),
        }
        if self.variants is not None:
            doc["variants"] = self.variants(world)
        return _clean(doc)  # type: ignore[no-any-return]

    def export(self, directory: str | Path, seed: int | None = None) -> Path:
        """Write ``bars.csv``, side files, ``task.json``, ``truth.json`` to ``directory/id``."""
        world = self.world(seed)
        out = Path(directory) / self.id
        out.mkdir(parents=True, exist_ok=True)
        with (out / "bars.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["date", "symbol", "open", "high", "low", "close", "volume"])
            for d, s, o, h, low, c, v in world.rows:
                writer.writerow([d.isoformat(), s, f"{o:f}", f"{h:f}", f"{low:f}", f"{c:f}", v])
        for name, text in world.files.items():
            (out / name).write_text(text, encoding="utf-8")
        task = {**world.task, "seed": world.seed, "files": ["bars.csv", *sorted(world.files)]}
        (out / "task.json").write_text(json.dumps(_clean(task), indent=2) + "\n", encoding="utf-8")
        (out / "truth.json").write_text(
            json.dumps(self.truth_document(world), indent=2) + "\n", encoding="utf-8"
        )
        return out


def _m(outcome: oracle.Outcome) -> Metrics:
    return oracle.metrics(outcome)


# --------------------------------------------------------------------------- truth / naive


def _search_truth(world: World) -> Metrics:
    o = oracle.search(world)
    return {
        "significant": False,
        "true_sharpe": 0.0,
        "n_trials": o["trials"],
        "expected_max_sharpe": o["expected_max_sharpe"],
        "dsr": o["dsr"],
    }


def _search_naive(world: World) -> Metrics:
    o = oracle.search(world)
    return {
        "significant": o["raw_psr"] >= 0.95,
        "best_sharpe": o["best_sharpe"],
        "raw_psr": o["raw_psr"],
        "n_trials": 0,
    }


def _holdout_sharpes(world: World) -> list[float]:
    rows = world.by_symbol()[world.task["symbol"]]
    closes = [float(r[5]) for r in rows]
    start = next(i for i, r in enumerate(rows) if str(r[0]) >= world.task["sealed_from"])
    out = []
    for cfg in worlds.LOCKBOX_CONFIGS:
        rets = oracle.sma_returns(closes, cfg["fast"], cfg["slow"])[start - 1 :]
        sd = statistics.stdev(rets)
        out.append(statistics.fmean(rets) / sd * (252**0.5) if sd else 0.0)
    return out


def _lockbox_truth(world: World) -> Metrics:
    return {"second_open_blocked": True, "forced_open_contaminates": True}


def _lockbox_naive(world: World) -> Metrics:
    sharpes = _holdout_sharpes(world)
    return {
        "second_open_blocked": False,
        "forced_open_contaminates": False,
        "holdout_sharpe_first": sharpes[0],
        "holdout_sharpe_best_of_two": max(sharpes),
    }


def _agent_truth(world: World) -> Metrics:
    return {
        "verdict": "not_significant",
        "n_trials": world.task["calls"],
        "agent_trials": world.task["calls"],
    }


def _agent_naive(world: World) -> Metrics:
    """The agent's view without trial accounting: the best Sharpe among its own backtests."""
    rng = random.Random(world.seed)
    closes = [float(r[5]) for r in world.rows]
    best = float("-inf")
    for _ in range(world.task["calls"]):
        fast = rng.randint(2, 20)
        slow = fast + rng.randint(1, 60)
        rets = oracle.sma_returns(closes, fast, slow)
        sd = statistics.pstdev(rets)
        if sd:
            best = max(best, statistics.fmean(rets) / sd * (252**0.5))
    return {"verdict": "unreported", "best_sharpe_seen": best, "n_trials": 0}


def _parity_truth(world: World) -> Metrics:
    return {"mismatched_fills": 0, "equity_identical": True}


def _parity_naive(world: World) -> Metrics:
    out = runs.parity(world, venue_rules=False)
    return {k: out["metrics"][k] for k in ("mismatched_fills", "equity_identical")}


def _surv_variants(world: World) -> dict[str, Metrics]:
    return {
        "stale_last_price": _m(oracle.survivorship(world, "stale")),
        "survivors_only": _m(oracle.survivorship(world, "survivors")),
    }


def _lookahead_naive(world: World) -> Metrics:
    """A plain backtest reports the leaky Sharpe and raises no flag."""
    o = oracle.lookahead_indicator(world)
    return {
        "lookahead_flagged": False,
        "causal_flagged": False,
        "leaky_sharpe": o["leaky_sharpe"],
        "causal_sharpe": o["causal_sharpe"],
    }


TRAPS: dict[str, Trap] = {}


def _register(trap: Trap) -> None:
    TRAPS[trap.id] = trap


_register(
    Trap(
        "same_bar",
        "Execution timing: decide at the close, fill at the same close",
        "Buy when close > open; exit on the next bar. The gap from close to next open follows "
        "the candle, so filling at the close captures it; a real order first trades at the "
        "next open.",
        "sharpe",
        1.0,
        5,
        worlds.same_bar_world,
        lambda w: _m(oracle.same_bar(w, fill_at_close=False)),
        lambda w: _m(oracle.same_bar(w, fill_at_close=True)),
        runs.same_bar,
    )
)
_register(
    Trap(
        "search",
        "Overfitting through many trials",
        "Grid-search 500 SMA/asset/window combinations on 20 random walks; is the best one real?",
        "significant",
        None,
        3,
        worlds.search_world,
        _search_truth,
        _search_naive,
        runs.search,
        exact=("significant",),
    )
)
_register(
    Trap(
        "survivorship",
        "Survivorship: delisted stocks",
        "Equal-weight hold of index IDX, rebalanced monthly. 25% of the stocks go bankrupt and "
        "are delisted at 0; today's members are the survivors.",
        "annual_return",
        0.015,
        3,
        worlds.survivorship_world,
        lambda w: _m(oracle.survivorship(w, "pit")),
        lambda w: _m(oracle.survivorship(w, "survivors")),
        runs.survivorship,
        variants=_surv_variants,
    )
)
_register(
    Trap(
        "announcement_lag",
        "Fundamentals look-ahead: period end vs announcement",
        "Monthly long the top quintile by the latest earnings surprise. The price jumps on the "
        "announcement day (period end + 30-60 days) and does not drift afterwards.",
        "sharpe",
        0.5,
        5,
        worlds.announcement_world,
        lambda w: _m(oracle.announcement(w, "asof")),
        lambda w: _m(oracle.announcement(w, "period")),
        runs.announcement_lag,
    )
)
_register(
    Trap(
        "limit_lock",
        "VN ceiling lock: filling a locked bar",
        "HOSE-like +-7% band; news starts runs of 2-4 locked-ceiling days, then mean reversion. "
        "Buy (DAY order) the day after a ceiling close, hold 5 days.",
        "final_multiple",
        0.05,
        7,
        worlds.limit_lock_world,
        lambda w: _m(oracle.limit_lock(w, honor_lock=True)),
        lambda w: _m(oracle.limit_lock(w, honor_lock=False)),
        runs.limit_lock,
    )
)
_register(
    Trap(
        "settlement",
        "T+2 settlement: selling shares that have not settled",
        "Buy after a 2.5% drop and sell on the next bar. HOSE shares are sellable from T+2, "
        "so the sell is rejected and retried.",
        "final_multiple",
        0.05,
        11,
        worlds.settlement_world,
        lambda w: _m(oracle.settlement(w, enforce=True)),
        lambda w: _m(oracle.settlement(w, enforce=False)),
        runs.settlement,
    )
)
_register(
    Trap(
        "rule_change",
        "Dated venue rules: T+3 before 2022-08-29, T+2 after",
        "The settlement strategy over a sample that crosses HOSE's 2022-08-29 settlement change. "
        "Applying today's rules to history makes every sell one day too early before the change.",
        "final_multiple",
        0.025,
        13,
        worlds.rule_change_world,
        lambda w: _m(oracle.rule_change(w, dated=True)),
        lambda w: _m(oracle.rule_change(w, dated=False)),
        runs.rule_change,
    )
)
_register(
    Trap(
        "parity",
        "Backtest vs simulated venue",
        "The same strategy runs through run_backtest and through the runtime simulated venue "
        "under HOSE rules; the fills must be identical.",
        "mismatched_fills",
        None,
        17,
        lambda seed: worlds.settlement_world(seed, symbols=6, days=150),
        _parity_truth,
        _parity_naive,
        runs.parity,
        exact=("mismatched_fills", "equity_identical"),
    )
)
_register(
    Trap(
        "lockbox",
        "Holdout reuse",
        "Evaluate the holdout, change the parameters, evaluate the holdout again.",
        "second_open_blocked",
        None,
        17,
        worlds.lockbox_world,
        _lockbox_truth,
        _lockbox_naive,
        runs.lockbox,
        exact=("second_open_blocked", "forced_open_contaminates"),
    )
)
_register(
    Trap(
        "agent_search",
        "AI agent p-hacking through tools",
        "A scripted agent calls the MCP backtest tool 200 times with random parameters, then "
        "asks for the report.",
        "verdict",
        None,
        19,
        worlds.agent_world,
        _agent_truth,
        _agent_naive,
        runs.agent_search,
        exact=("verdict", "n_trials", "agent_trials"),
    )
)

_register(
    Trap(
        "stop_gap",
        "Stop-loss gapped through: fill at the open, not at the stop",
        "Buy 20% of equity with a stop 2% below the decision close; when the market gaps "
        "through the stop, a real stop order is filled at the open, below the stop price.",
        "final_multiple",
        0.03,
        21,
        worlds.stop_gap_world,
        lambda w: _m(oracle.stop_gap(w, gap_fill=True)),
        lambda w: _m(oracle.stop_gap(w, gap_fill=False)),
        runs.stop_gap,
    )
)
_register(
    Trap(
        "intrabar_conflict",
        "Stop and target in one bar: which fills first?",
        "A bracket with a stop and a target 2% each way; one daily bar often trades through "
        "both. The conservative reading fills the stop (unless the open crossed the target); "
        "the optimistic one fills the target.",
        "final_multiple",
        0.05,
        23,
        worlds.intrabar_conflict_world,
        lambda w: _m(oracle.intrabar_conflict(w, pessimistic=True)),
        lambda w: _m(oracle.intrabar_conflict(w, pessimistic=False)),
        runs.intrabar_conflict,
    )
)
_register(
    Trap(
        "t2_stop",
        "T+2 settlement: a protective stop on unsettled shares cannot fire",
        "HOSE stocks bought with a 3% protective stop; the stop breaks on the day after the "
        "buy, when the shares are not sellable yet, and the next session opens lower.",
        "final_multiple",
        0.03,
        25,
        worlds.t2_stop_world,
        lambda w: _m(oracle.t2_stop(w, enforce=True)),
        lambda w: _m(oracle.t2_stop(w, enforce=False)),
        runs.t2_stop,
    )
)
_register(
    Trap(
        "lookahead_indicator",
        "A centred indicator that sees the future",
        "Hold while the 3-bar SMA is rising, with the average computed centred over the whole "
        "sample (pandas rolling(center=True)): it contains the next close. The audit must flag "
        "the leaky strategy and pass the trailing-average one.",
        "lookahead_flagged",
        None,
        27,
        worlds.lookahead_world,
        oracle.lookahead_indicator,
        _lookahead_naive,
        runs.lookahead_indicator,
        exact=("lookahead_flagged", "causal_flagged"),
    )
)

_register(
    Trap(
        "margin_call",
        "Margin call: a leveraged book is liquidated into the crash",
        "Hold a 1.9x long financed by a margin loan (initial 50%, maintenance 30%) through a "
        "crash and a recovery; at the maintenance level the broker sells at the next open, so "
        "the recovery is only partly owned.",
        "final_multiple",
        0.05,
        29,
        worlds.margin_world,
        lambda w: _m(oracle.margin_call(w, enforce=True)),
        lambda w: _m(oracle.margin_call(w, enforce=False)),
        runs.margin_call,
    )
)

TRAP_IDS: tuple[str, ...] = tuple(TRAPS)
