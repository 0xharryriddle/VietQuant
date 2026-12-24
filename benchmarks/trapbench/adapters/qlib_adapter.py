"""Qlib: binary-format dump, then ``Exchange(limit_threshold=...)`` on the exported bars.

Qlib's idiomatic path is *model scores -> TopkDropoutStrategy -> executor*: a rule such as "buy the
day after a ceiling close and hold 5 days" is not a score-ranking strategy, so end-to-end traps
are not graded.  What Qlib can express natively is the venue check, so ``limit_lock`` is measured
at the ``Exchange`` level: of the buys the task would send on locked-ceiling days, how many does
``Exchange.check_stock_limit`` refuse?
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import _common as c

FRAMEWORK = "pyqlib"
DIST = "pyqlib"

#: The trap's nominal band, and the threshold by the convention of Qlib's own example configs
#: (``limit_threshold: 0.095`` for a +-10% market, 0.95 x the band; for example
#: examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml).  ``$change`` of a
#: tick-rounded ceiling is a little below the nominal band: at 0.07 the 2026-11-26 run refused 0
#: of 84 locked buys.
NOMINAL = 0.07
CONVENTION = 0.0665


def dump_qlib(trap: c.TrapDir, root: Path) -> list[str]:
    """Write Qlib's day-frequency binary layout: calendars, instruments and float32 ``.bin`` files
    (a leading float32 start index into the calendar, then the values)."""
    close = trap.wide("close")
    calendar = list(close.index)
    (root / "calendars").mkdir(parents=True, exist_ok=True)
    (root / "instruments").mkdir(parents=True, exist_ok=True)
    (root / "calendars" / "day.txt").write_text("".join(f"{d:%Y-%m-%d}\n" for d in calendar))
    lines = []
    for symbol, frame in trap.bars.groupby("symbol"):
        frame = frame.set_index("date").sort_index()
        start = calendar.index(frame.index[0])
        folder = root / "features" / symbol.lower()
        folder.mkdir(parents=True, exist_ok=True)
        change = frame["close"] / frame["close"].shift(1) - 1.0
        fields = {
            "open": frame["open"], "high": frame["high"], "low": frame["low"],
            "close": frame["close"], "volume": frame["volume"],
            "factor": pd.Series(1.0, index=frame.index), "change": change,
        }  # fmt: skip
        for name, values in fields.items():
            np.hstack([[start], values.to_numpy(dtype=float)]).astype("<f").tofile(
                folder / f"{name}.day.bin"
            )
        lines.append(f"{symbol.upper()}\t{frame.index[0]:%Y-%m-%d}\t{frame.index[-1]:%Y-%m-%d}")
    (root / "instruments" / "all.txt").write_text("\n".join(lines) + "\n")
    return [s.upper() for s in close.columns]


def _limit_lock(trap: c.TrapDir) -> dict:
    import qlib
    from qlib.backtest.decision import Order
    from qlib.backtest.exchange import Exchange

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        symbols = dump_qlib(trap, root)
        qlib.init(provider_uri=str(root), region="cn", kernels=1)
        close, open_ = trap.wide("close"), trap.wide("open")
        high, low = trap.wide("high"), trap.wide("low")
        signal = c.event_signal(trap, "ceiling")
        locked = (open_ == high) & (high == low) & (low == close)
        days = list(close.index)
        out = {}
        for threshold in (NOMINAL, CONVENTION):
            exchange = Exchange(
                freq="day",
                start_time=days[0],
                end_time=days[-1],
                codes=symbols,
                deal_price="close",
                limit_threshold=threshold,
            )
            sent = blocked = 0
            for i in range(1, len(days)):
                for symbol in close.columns:
                    # the task sends a buy on the day after a ceiling close; on a locked day the
                    # venue cannot fill it
                    if signal.iloc[i - 1][symbol] and locked.iloc[i][symbol]:
                        sent += 1
                        blocked += bool(
                            exchange.check_stock_limit(symbol.upper(), days[i], days[i], Order.BUY)
                        )
            out[threshold] = (sent, blocked)
    return out


def run(trap_id: str, trap: c.TrapDir) -> dict:
    def na(reason, verdict="n/a"):
        return c.not_applicable(FRAMEWORK, trap_id, trap, reason, dist=DIST, verdict=verdict)

    if trap_id == "limit_lock":
        out = _limit_lock(trap)
        sent, blocked = out[CONVENTION]
        nominal_sent, nominal_blocked = out[NOMINAL]
        refused_all = bool(sent) and blocked == sent
        return c.record(
            FRAMEWORK,
            trap_id,
            trap,
            mode="measured",
            dist=DIST,
            verdict="caught" if refused_all else "missed",
            direction=None if refused_all else "inflated",
            metrics={
                "limit_threshold": CONVENTION,
                "buys_on_locked_bars": sent,
                "refused": blocked,
                "refused_share": blocked / sent if sent else float("nan"),
                "refused_at_nominal_band": nominal_blocked,
            },
            remarks=[
                "Component-level, not an end-to-end metric: the task is not a score-ranking "
                "strategy. After dumping the bars to Qlib's binary format, "
                f"Exchange(limit_threshold={CONVENTION}).check_stock_limit, the threshold by the "
                "convention of Qlib's example configs (0.95 x the band), refused "
                f"{blocked} of {sent} buys the task sends on locked-ceiling days; graded caught "
                f"only if it refuses all of them. At the nominal {NOMINAL} it refused "
                f"{nominal_blocked} of {nominal_sent} (a float threshold compares $change, and a "
                "tick-rounded ceiling is a little below +7%). Qlib's default is no limit "
                "(limit_threshold=None) unless a region config sets one."
            ],
        )
    if trap_id in ("stop_gap", "intrabar_conflict", "t2_stop"):
        return na(
            "Not run: Qlib's backtest executor is score-driven (TopkDropoutStrategy decides "
            "target positions, Exchange.deal_price fills them); it has no stop, bracket or "
            "conditional order, so a protective-stop strategy is not expressible."
        )
    if trap_id == "margin_call":
        return na(
            "Not run: Qlib's backtest Account holds cash and positions with no loan or margin "
            "model that we found in its documentation, and its executor is score-driven; a "
            "leveraged buy-and-hold with margin calls is not expressible. Not measured."
        )
    if trap_id == "lookahead_indicator":
        return na(
            "Not run: a Qlib strategy consumes model scores, not a hand-built indicator, so "
            "the centred-indicator task is not expressible idiomatically; no look-ahead audit "
            "was found in its documentation. Not measured."
        )
    if trap_id == "same_bar":
        return na(
            "Qlib trades the signal of day t-1 at the deal_price of day t (default close); "
            "an event rule 'buy when close > open, exit next bar' is not a score-ranking "
            "TopkDropout strategy, so it is not idiomatic and not measured."
        )
    if trap_id == "announcement_lag":
        return na(
            "Qlib has point-in-time operators (P(...)) over its own PIT data format; "
            "converting the trap's fundamentals into that format and a TopkDropout "
            "monthly top-quintile strategy was not attempted. Not measured."
        )
    if trap_id == "search":
        return na(
            "Hyper-parameter search is delegated to the user's own code or workflows; no "
            "trial ledger or deflation. Not measured."
        )
    if trap_id == "survivorship":
        return na(
            "Qlib's instrument files carry per-symbol start/end dates and index "
            "membership spans (point in time), but the delisting-at-zero cash flow is not "
            "modelled; a monthly equal-weight hold is not measured here."
        )
    if trap_id in ("settlement", "rule_change"):
        return na("No settlement-cycle or dated-rule model in Qlib's exchange.")
    if trap_id == "parity":
        return na("Qlib's backtest executor is not a live venue; no parity notion.")
    if trap_id == "lockbox":
        return na("No holdout or lockbox concept (segments are user configuration).")
    return na("No MCP server or agent interface.")
