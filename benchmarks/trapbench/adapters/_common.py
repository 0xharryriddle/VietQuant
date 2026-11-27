"""Shared helpers for the external adapters.  Pure pandas/numpy: no vietquant import.

Every adapter exposes ``FRAMEWORK`` (distribution name) and ``run(trap_id, trap) -> record`` where
``trap`` is a :class:`TrapDir`.  The record is
``{framework, version, trap, verdict, primary, metric, truth, inflated, tolerance, mode, remarks,
metrics}``.
"""

from __future__ import annotations

import json
import math
import re
from importlib.metadata import version as _version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class TrapDir:
    """One exported trap directory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.task: dict[str, Any] = json.loads((self.path / "task.json").read_text())
        self.truth_doc: dict[str, Any] = json.loads((self.path / "truth.json").read_text())
        self.bars = pd.read_csv(self.path / "bars.csv", parse_dates=["date"], dtype={"symbol": str})

    def wide(self, field: str) -> pd.DataFrame:
        return self.bars.pivot(index="date", columns="symbol", values=field).sort_index()

    @property
    def initial_cash(self) -> float:
        return float(self.task.get("initial_cash", 100_000))

    def symbols_in(self, name: str) -> list[str]:
        return (self.path / name).read_text().split()


def framework_version(dist: str) -> str:
    return _version(dist)


def performance(equity: Any, ppy: int = 252) -> dict[str, float]:
    e = np.asarray(equity, dtype=float)
    e = e[~np.isnan(e)]
    rets = e[1:] / e[:-1] - 1.0
    sd = rets.std(ddof=1)
    multiple = e[-1] / e[0]
    return {
        "final_multiple": float(multiple),
        "annual_return": float(multiple ** (ppy / len(rets)) - 1.0) if multiple > 0 else -1.0,
        "sharpe": float(rets.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0,
    }


def record(
    framework: str,
    trap_id: str,
    trap: TrapDir | None,
    *,
    mode: str,
    remarks: list[str],
    metrics: dict[str, Any] | None = None,
    verdict: str | None = None,
    dist: str | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    """Build a record; without an explicit ``verdict`` grade numerically against the truth."""
    doc = trap.truth_doc if trap else {}
    primary = doc.get("primary")
    tol = doc.get("tolerance")
    metric = None if metrics is None else metrics.get(primary)
    truth = doc.get("truth", {}).get(primary)
    if verdict is None:
        if metrics is None:
            verdict = "n/a"
        elif tol is not None and isinstance(metric, int | float):
            verdict = "caught" if abs(metric - truth) <= tol else "missed"
        else:
            raise ValueError("categorical traps need an explicit verdict")
    return {
        "framework": framework,
        "version": version or framework_version(dist or framework),
        "trap": trap_id,
        "verdict": verdict,
        "primary": primary,
        "metric": metric,
        "truth": truth,
        "inflated": doc.get("inflated", {}).get(primary),
        "tolerance": tol,
        "mode": mode,
        "remarks": remarks,
        "metrics": metrics,
    }


def not_applicable(
    framework: str,
    trap_id: str,
    trap: TrapDir,
    reason: str,
    *,
    dist: str | None = None,
    mode: str = "documented",
    verdict: str = "n/a",
    version: str | None = None,
) -> dict[str, Any]:
    return record(
        framework,
        trap_id,
        trap,
        mode=mode,
        remarks=[reason],
        verdict=verdict,
        dist=dist,
        version=version,
    )


# --------------------------------------------------------------------------- VN band + signals


def vn_tick(price: float) -> float:
    return 10.0 if price < 10_000 else 50.0 if price < 50_000 else 100.0


def vn_ceiling(ref: float, pct: float = 0.07) -> float:
    up = ref * (1 + pct)
    tick = vn_tick(up)
    return math.floor(round(up / tick, 9)) * tick


def event_signal(trap: TrapDir, kind: str) -> pd.DataFrame:
    """Decision flags at each close: ``drop`` (fell 2.5%+) or ``ceiling`` (at the ceiling)."""
    close = trap.wide("close")
    prev = close.shift(1)
    if kind == "drop":
        return (close <= prev * 0.975).fillna(False)
    ceiling = prev.apply(lambda col: col.map(lambda v: vn_ceiling(v) if v == v else np.nan))
    return (close >= ceiling).fillna(False)


def event_orders(signal: pd.DataFrame, exit_age: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Entry/exit order flags for the *open* of each bar, no venue rules (everything fills).

    A decision at the close of bar ``i-1`` trades at the open of bar ``i``: flat and signal ->
    buy; held ``exit_age`` bars after the fill bar -> sell (the sell is decided at that close).
    """
    flags = signal.to_numpy()
    n, k = flags.shape
    entries = np.zeros((n, k), dtype=bool)
    exits = np.zeros((n, k), dtype=bool)
    for j in range(k):
        fill = None
        for i in range(1, n):
            if fill is None:
                if flags[i - 1, j]:
                    entries[i, j], fill = True, i
            elif (i - 1) - fill >= exit_age:
                exits[i, j], fill = True, None
                if flags[i - 1, j]:  # flat again at this open only after the sell: no re-entry
                    pass
    return (
        pd.DataFrame(entries, index=signal.index, columns=signal.columns),
        pd.DataFrame(exits, index=signal.index, columns=signal.columns),
    )


def month_starts(index: pd.DatetimeIndex) -> pd.Series:
    month = index.to_period("M")
    return pd.Series(month != pd.Series(month).shift(1).to_numpy(), index=index)


# --------------------------------------------------------------------------- realism traps


def tick_fn(trap: TrapDir):
    """Tick size by price: the HOSE ladder for VND tasks, the fixed ``tick_size`` otherwise."""
    if trap.task.get("currency") == "VND":
        return vn_tick
    fixed = float(trap.task.get("tick_size", 0.01))
    return lambda _price: fixed


def bracket_levels(trap: TrapDir, close: float) -> tuple[float, float | None]:
    """``(stop, target)`` of the task's bracket for a long decided at ``close`` (decimal-exact:
    the stop is rounded down and the target up to the tick, as the oracle does)."""
    from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

    tick, px = tick_fn(trap), Decimal(repr(round(close, 6)))
    stop_pct = Decimal(trap.task["stop_pct"])

    def snap(raw: Decimal, rounding: str) -> float:
        t = Decimal(repr(tick(float(raw))))
        return float((raw / t).to_integral_value(rounding=rounding) * t)

    stop = snap(px * (1 - stop_pct), ROUND_FLOOR)
    if trap.task["target_pct"] is None:
        return stop, None
    return stop, snap(px * (1 + Decimal(trap.task["target_pct"])), ROUND_CEILING)


def bracket_qty(trap: TrapDir, equity: float, close: float) -> int:
    lot = int(trap.task["lot_size"])
    return math.floor(equity * float(trap.task["weight"]) / close / lot) * lot


def sma_rising(close: pd.Series, window: int, centred: bool) -> np.ndarray:
    """``sma[t] > sma[t-1]``; ``centred`` is pandas' ``rolling(window, center=True)`` over the
    whole sample (it contains the next close), otherwise the trailing average."""
    sma = close.rolling(window, center=centred).mean()
    return (sma > sma.shift(1)).fillna(False).to_numpy()


def lookahead_record(
    framework: str,
    trap: TrapDir,
    leaky_sharpe: float,
    causal_sharpe: float,
    caught_warnings: list[str],
    remarks: list[str],
    *,
    dist: str,
) -> dict[str, Any]:
    """A leaky run through a framework: ``caught`` only if it warned about look-ahead."""
    flagged = any(
        re.search(r"look-?\s?ahead", w.replace("lookahead_indicator", ""), re.I)
        for w in caught_warnings
    )
    metrics = {
        "lookahead_flagged": flagged,
        "leaky_sharpe": leaky_sharpe,
        "causal_sharpe": causal_sharpe,
        "warnings_raised": len(caught_warnings),
    }
    return record(
        framework,
        "lookahead_indicator",
        trap,
        mode="measured",
        remarks=[_lookahead_text(leaky_sharpe, causal_sharpe, flagged), *remarks],
        metrics=metrics,
        verdict="caught" if flagged else "missed",
        dist=dist,
    )


def _lookahead_text(leaky: float, causal: float, flagged: bool) -> str:
    verb = "raised a look-ahead warning" if flagged else "raised no look-ahead warning"
    return (
        f"The centred-indicator strategy runs to a Sharpe of {leaky:.2f} (the trailing-average "
        f"variant: {causal:.2f}); the framework {verb} and has no look-ahead audit of its own."
    )
