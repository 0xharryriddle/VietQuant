"""Time VietQuant on the shared speed workloads; run with the repo environment.

    uv run --locked --no-sync python benchmarks/speed/bench_vietquant.py

Writes ``results/raw-<date>-vietquant.json``.  ``bench_external.py`` merges it with the other
frameworks into ``results/<date>.json`` and ``results/<date>.md``.  This module also holds the
timing helpers shared by both scripts; it imports only the standard library at module level so
the external environment can import it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

FAST, SLOW = 10, 50
SIZE = 100  # fixed shares per symbol while the fast SMA is above the slow SMA
INITIAL_CASH = 100_000_000  # large enough that cash never constrains a fixed-size position
WARMUPS, RUNS = 1, 5

#: workload key -> (dataset file stem, symbols, bars per symbol)
EVENT_WORKLOADS = {
    "event_1x10000": ("single_10000", 1, 10_000),
    "event_50x2520": ("multi_50x2520", 50, 2_520),
}
SWEEP_DATASET = "sweep_5000"
SWEEP_BARS = 5_000
SWEEP_FAST = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50)
SWEEP_SLOW = (60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 175, 200)  # 120 pairs
SWEEP_INITIAL_CASH = 1_000_000.0


def read_csv(stem: str) -> dict[str, dict[str, list]]:
    """``{symbol: {"ts": [...], "open": [...], ...}}`` as plain floats; no framework involved."""
    out: dict[str, dict[str, list]] = {}
    with (DATA / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        for sym, ts, o, h, low, c, v in reader:
            cols = out.setdefault(
                sym, {k: [] for k in ("ts", "open", "high", "low", "close", "volume")}
            )
            cols["ts"].append(ts)
            for key, value in zip(
                ("open", "high", "low", "close", "volume"), (o, h, low, c, v), strict=True
            ):
                cols[key].append(float(value))
    return out


def time_runs(fn: Callable[[], Any]) -> tuple[dict[str, Any], Any]:
    """One warm-up, then five timed runs; returns the timing summary and the last result."""
    for _ in range(WARMUPS):
        fn()
    runs, result = [], None
    for _ in range(RUNS):
        start = time.perf_counter()
        result = fn()
        runs.append(time.perf_counter() - start)
    return {
        "runs_seconds": runs,
        "best_of_3_seconds": min(runs[:3]),
        "median_of_5_seconds": statistics.median(runs),
    }, result


def machine_info() -> dict[str, Any]:
    """The machine and the state that changes the numbers, taken before the first timed run:
    code version (``+g<sha>[.dirty]`` in a git checkout), native core, collector settings."""
    from vietquant.fast.speedbench import machine_info as package_info

    info = package_info()
    return {
        "cpu": info["cpu"],
        "cores": info["cpu_count"],
        "os": info["platform"],
        "load_average_start": info["load_average"],
        "code_version": info["code_version"],
        "native": info["native"],
        "gc": info["gc"],
    }


def bench_event(label: str) -> dict[str, Any]:
    from decimal import Decimal

    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.strategy import Context, SmaCrossover, Strategy
    from vietquant.core.domain import Instrument, Side
    from vietquant.data.bars import MarketData, load_bars_csv

    stem, n_symbols, periods = EVENT_WORKLOADS[label]

    class FixedSizeSma(Strategy):
        """Long ``SIZE`` shares while SMA(FAST) > SMA(SLOW), else flat; same rule as the others.

        Keeps running sums of the last FAST and SLOW closes (exact ``Decimal`` arithmetic) and
        updates them in O(1) per bar through ``ctx.view``: what a user who cares about speed would
        write.  backtesting.py precomputes both averages with pandas; the other frameworks keep
        their own rolling indicators."""

        name = "fixed_size_sma"

        def on_start(self, ctx: Context) -> None:
            self._long: set[str] = set()
            self._sums: dict[str, list] = {}

        def on_bar(self, ctx: Context) -> None:
            for symbol in ctx.symbols:
                closes, hi = ctx.view(symbol)
                if hi < SLOW:
                    continue
                state = self._sums.get(symbol)
                if state is None:
                    state = self._sums[symbol] = [
                        hi,
                        sum(closes[hi - FAST : hi]),
                        sum(closes[hi - SLOW : hi]),
                    ]
                else:
                    for i in range(state[0], hi):
                        state[1] += closes[i] - closes[i - FAST]
                        state[2] += closes[i] - closes[i - SLOW]
                    state[0] = hi
                want = state[1] / FAST > state[2] / SLOW
                if want == (symbol in self._long):
                    continue
                ctx.order_target_quantity(symbol, Decimal(SIZE if want else 0))
                (self._long.add if want else self._long.discard)(symbol)

    class HistorySma(Strategy):
        """The same rule recomputed from ``ctx.history`` on every bar (timing only)."""

        name = "history_sma"

        def on_start(self, ctx: Context) -> None:
            self._long: set[str] = set()

        def on_bar(self, ctx: Context) -> None:
            for symbol in ctx.symbols:
                closes = ctx.history(symbol, SLOW)
                if len(closes) < SLOW:
                    continue
                want = sum(closes[-FAST:]) / FAST > sum(closes) / SLOW
                if want == (symbol in self._long):
                    continue
                ctx.order_target_quantity(symbol, Decimal(SIZE if want else 0))
                (self._long.add if want else self._long.discard)(symbol)

    start = time.perf_counter()
    with (DATA / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        bars = load_bars_csv(stream)
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    data = MarketData.from_bars(bars)
    convert_seconds = time.perf_counter() - start
    instruments = {s: Instrument(s) for s in data.symbols}
    config = BacktestConfig(initial_cash=Decimal(INITIAL_CASH))

    def run() -> Any:
        return run_backtest(data, instruments, FixedSizeSma(), config)

    timing, result = time_runs(run)
    buys = sum(1 for f in result.fills if f.side is Side.BUY)
    sells = len(result.fills) - buys
    row = {
        "framework": "VietQuant",
        "workload": label,
        "variant": "run_backtest, custom fixed-size SMA strategy (matches the others)",
        "bars": n_symbols * periods,
        "load_seconds": load_seconds,
        "convert_seconds": convert_seconds,
        **timing,
        "entries": buys,
        "exits": sells,
        "final_equity": float(result.equity[-1]),
        "notes": result.warnings and list(result.warnings) or [],
    }
    # Built-in strategy, timing only: it sizes by 95% of equity / n symbols, so its trades and
    # equity are not comparable with the fixed-size rows.
    builtin_timing, builtin = time_runs(
        lambda: run_backtest(data, instruments, SmaCrossover(FAST, SLOW, gross=0.95), config)
    )
    extra = {
        "framework": "VietQuant (built-in SmaCrossover)",
        "workload": label,
        "variant": "run_backtest, built-in SmaCrossover: 95% of equity sizing, timing only",
        "bars": n_symbols * periods,
        **builtin_timing,
        "entries": sum(1 for f in builtin.fills if f.side is Side.BUY),
        "exits": sum(1 for f in builtin.fills if f.side is Side.SELL),
        "final_equity": float(builtin.equity[-1]),
        "cross_check": "excluded: different position sizing",
    }
    hist_timing, hist = time_runs(lambda: run_backtest(data, instruments, HistorySma(), config))
    history_row = {
        "framework": "VietQuant (ctx.history each bar)",
        "workload": label,
        "variant": "run_backtest, same fixed-size rule recomputed from ctx.history, timing only",
        "bars": n_symbols * periods,
        **hist_timing,
        "entries": sum(1 for f in hist.fills if f.side is Side.BUY),
        "exits": sum(1 for f in hist.fills if f.side is Side.SELL),
        "final_equity": float(hist.equity[-1]),
        "cross_check": "excluded: same trades as the main row, timing only",
    }
    return {"rows": [row, extra, history_row]}


def bench_sweep() -> dict[str, Any]:
    from vietquant.data.bars import MarketData, load_bars_csv
    from vietquant.fast import sweep
    from vietquant.fast.panel import as_panel

    pairs = [(f, s) for f in SWEEP_FAST for s in SWEEP_SLOW]
    start = time.perf_counter()
    with (DATA / f"{SWEEP_DATASET}.csv").open(encoding="utf-8", newline="") as stream:
        bars = load_bars_csv(stream)
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    panel = as_panel(MarketData.from_bars(bars))
    convert_seconds = time.perf_counter() - start
    grid = [{"fast": f, "slow": s} for f, s in pairs]

    def run() -> Any:
        panel._cache.clear()  # include the rolling means in the timed region
        return sweep(
            panel,
            "sma_crossover",
            grid,
            fixed={"gross": 1.0},
            initial_cash=SWEEP_INITIAL_CASH,
        )

    timing, result = time_runs(run)
    finals = [float(x) for x in result.table["final_equity"]]
    from vietquant.fast.signals import sma_crossover

    entries = []
    for f, s in pairs:  # untimed: entry orders that can still fill (not on the last bar)
        weights = sma_crossover(panel, f, s, gross=1.0)[:-1]
        entries.append(int((weights > 0).sum()))
    return {
        "rows": [
            {
                "framework": "VietQuant",
                "workload": "sweep_120x5000",
                "variant": "vietquant.fast.sweep, signal sma_crossover, gross=1.0",
                "bars": len(pairs) * SWEEP_BARS,
                "parameter_sets": len(pairs),
                "load_seconds": load_seconds,
                "convert_seconds": convert_seconds,
                **timing,
                "final_equity_by_pair": {
                    f"{f}/{s}": e for (f, s), e in zip(pairs, finals, strict=False)
                },
                "entries_by_pair": {
                    f"{f}/{s}": n for (f, s), n in zip(pairs, entries, strict=False)
                },
            }
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    args = parser.parse_args()
    import vietquant

    machine = machine_info()
    rows: list[dict[str, Any]] = []
    for label in EVENT_WORKLOADS:
        rows += bench_event(label)["rows"]
        print(f"done {label}", file=sys.stderr)
    rows += bench_sweep()["rows"]
    machine["load_average_end"] = os.getloadavg()
    report = {
        "machine": machine,
        "python": platform.python_version(),
        "versions": {"vietquant": getattr(vietquant, "__version__", "unknown")},
        "rows": rows,
    }
    try:
        import numpy

        report["versions"]["numpy"] = numpy.__version__
    except ModuleNotFoundError:
        pass
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"raw-{args.date}-vietquant.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
