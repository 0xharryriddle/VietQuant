"""Time VietQuant's stop / bracket / sweep paths; run with the repository environment.

    uv run --locked --no-sync python benchmarks/speed/bench_stops_vietquant.py

Writes ``results/stops-raw-<date>-vietquant.json``; ``bench_stops_external.py`` merges it with the
other frameworks.  Scenarios (see the README):

* ``fs_*``   -- ``fast.from_signals`` with stops (one run), 1 x 5,000 and 50 x 2,520 bars;
* ``sweep_*`` -- a stop-loss x take-profit grid: ``fast.from_signals`` with a stop axis and
  ``fast.sweep`` (workers=1 and workers=N);
* ``event_*`` -- the event engine with ``ctx.bracket`` entries, 1 x 10,000 and 50 x 2,520 bars.

The signals are computed once by ``stops_common`` outside every timed region.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import numpy as np
import stops_common as c
from bench_vietquant import DATA, EVENT_WORKLOADS, RESULTS, machine_info, time_runs

ENGINE = "numpy"  # the engine of the from_signals rows (--engine)
FS_SHAPES = {"1x5000": c.DATASET, "50x2520": "multi_50x2520"}
FS_CASES = {  # label -> (StopSpec kwargs, use signal exits)
    "sl+tp": ({"sl": c.SL, "tp": c.TP}, True),
    "sl+tp, stops only": ({"sl": c.SL, "tp": c.TP}, False),
    "tsl+tp": ({"tsl": c.TSL, "tp": c.TP}, True),
}


def _panel(data: dict[str, np.ndarray]) -> Any:
    from vietquant.fast import Panel

    return Panel.from_arrays(data["open"], data["close"], high=data["high"], low=data["low"])


def _records(result: Any) -> dict[str, list]:
    t = result.trades
    return {
        "set": [int(v) for v in t.set],
        "symbol": [int(v) for v in t.symbol],
        "entry_idx": [int(v) for v in t.entry_idx],
        "exit_idx": [int(v) for v in t.exit_idx],
        "entry_price": [float(v) for v in t.entry_price],
        "exit_price": [float(v) for v in t.exit_price],
        "reason": [int(v) for v in t.reason],
    }


def bench_from_signals() -> list[dict[str, Any]]:
    from vietquant.fast import StopSpec, from_signals

    rows = []
    for shape, stem in FS_SHAPES.items():
        data = c.load(stem)
        entries, exits = c.signals(data["close"])
        panel = _panel(data)
        bars = data["close"].size
        for case, (stop_kwargs, use_exits) in FS_CASES.items():
            stops = StopSpec(**stop_kwargs)

            def run(
                panel: Any = panel,
                entries: Any = entries,
                exits: Any = exits if use_exits else None,
                stops: Any = stops,
            ) -> Any:
                return from_signals(
                    panel,
                    entries,
                    exits,
                    size=c.SIZE,
                    size_type="amount",
                    stops=stops,
                    init_cash=c.CASH,
                    engine=ENGINE,
                )

            cold = None
            if ENGINE != "numpy" and not rows:  # first call of the process: JIT compilation
                start = time.perf_counter()
                run()
                cold = time.perf_counter() - start
            timing, result = time_runs(run)
            rows.append(
                {
                    "framework": "VietQuant",
                    "engine": ENGINE,
                    "workload": f"fs_{shape}",
                    "case": case,
                    "variant": f"fast.from_signals(engine={ENGINE!r}, amount sizes, StopSpec)",
                    **({"cold_first_call_seconds": cold} if cold is not None else {}),
                    "bars": bars,
                    **timing,
                    "n_trades": len(result.trades),
                    "pnl": float(result.equity[0, -1]) - c.CASH,
                    "trades": _records(result),
                }
            )
            print(f"done fs {shape} {case}", file=sys.stderr)
    return rows


SWEEP_VARIANTS = (  # label, workers, engine
    ("workers=1", 1, None),
    ("workers=4 (process)", 4, "process"),
    ("workers=10 (process)", 10, "process"),
    ("workers=4 (thread)", 4, "thread"),
    ("workers=4 (auto)", 4, None),
)


def bench_sweep() -> list[dict[str, Any]]:
    from vietquant.fast import StopSpec, from_signals, sweep

    rows = []
    for name, stem, (sl_grid, tp_grid) in c.SWEEPS:
        data = c.load(stem)
        entries, exits = c.signals(data["close"])
        panel = _panel(data)
        sl = np.repeat(sl_grid, len(tp_grid))
        tp = np.tile(tp_grid, len(sl_grid))
        sets = len(sl)
        bars = sets * data["close"].size

        def run_fs(
            panel: Any = panel,
            entries: Any = entries,
            exits: Any = exits,
            sl: Any = sl,
            tp: Any = tp,
        ) -> Any:
            return from_signals(
                panel,
                entries,
                exits,
                size=c.SIZE,
                size_type="amount",
                stops=StopSpec(sl=sl, tp=tp),
                init_cash=c.CASH,
                engine=ENGINE,
                keep_weights=False,
            )

        timing, result = time_runs(run_fs)
        # untimed: the same grid without signal exits, for an exact comparison with vectorbt
        stops_only = from_signals(
            panel,
            entries,
            None,
            size=c.SIZE,
            size_type="amount",
            stops=StopSpec(sl=sl, tp=tp),
            init_cash=c.CASH,
            engine=ENGINE,
            keep_weights=False,
        )
        rows.append(
            {
                "framework": "VietQuant",
                "engine": ENGINE,
                "workload": name,
                "case": "from_signals, stop axis (fixed 100 shares)",
                "variant": "one from_signals call with StopSpec(sl=[P], tp=[P])",
                "bars": bars,
                "parameter_sets": sets,
                **timing,
                "n_trades_by_set": [int(v) for v in result.metrics()["n_trades"]],
                "pnl_by_set": [float(v) for v in result.equity[:, -1] - c.CASH],
                "pnl_by_set_stops_only": [float(v) for v in stops_only.equity[:, -1] - c.CASH],
            }
        )
        print(f"done {name} from_signals", file=sys.stderr)
        grid = {"sl": list(sl_grid), "tp": list(tp_grid)}
        for label, workers, engine in SWEEP_VARIANTS:

            def run_sweep(
                panel: Any = panel, grid: Any = grid, workers: int = workers, engine: Any = engine
            ) -> Any:
                panel._cache.clear()
                return sweep(
                    panel,
                    "sma_crossover",
                    grid,
                    fixed={"fast": c.FAST, "slow": c.SLOW, "gross": 1.0},
                    workers=workers,
                    engine=engine,
                    sim_engine=ENGINE,
                )

            timing, res = time_runs(run_sweep)
            rows.append(
                {
                    "framework": "VietQuant",
                    "workload": name,
                    "case": f"sweep, {label}",
                    "variant": "fast.sweep('sma_crossover', {sl, tp}) gross=1.0 (equity sizing)",
                    "bars": bars,
                    "parameter_sets": sets,
                    **timing,
                    "final_equity_first_last": [
                        float(res.table["final_equity"][0]),
                        float(res.table["final_equity"][-1]),
                    ],
                    "cross_check": "timing only: sizes by equity, the other rows by 100 shares",
                }
            )
            print(f"done {name} sweep {label}", file=sys.stderr)
    return rows


def bracket_strategy(entries: Any, names: list[str], stop_d: list, target_d: list) -> Any:
    """Strategy class: long 100 shares on each SMA up-cross while flat, with a stop and a target."""
    from vietquant.backtest.strategy import Context, Strategy

    class BracketSma(Strategy):
        name = "bracket_sma"

        def on_start(self, ctx: Context) -> None:
            self.i = -1

        def on_bar(self, ctx: Context) -> None:
            self.i += 1
            for j in entries[self.i].nonzero()[0]:
                symbol = names[j]
                if ctx.portfolio.position(symbol).quantity == 0:
                    ctx.bracket(
                        symbol,
                        Decimal(c.SIZE),
                        stop=stop_d[self.i][j],
                        target=target_d[self.i][j],
                    )

    return BracketSma


def bench_event() -> list[dict[str, Any]]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.core.domain import Instrument, Side
    from vietquant.data.bars import MarketData, load_bars_csv

    rows = []
    for label, (stem, n_symbols, periods) in EVENT_WORKLOADS.items():
        arrays = c.load(stem)
        entries, _ = c.signals(arrays["close"])
        stop_level, target_level = c.levels(arrays["close"])
        with (DATA / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
            bars = load_bars_csv(stream)
        data = MarketData.from_bars(bars)
        names = list(data.symbols)
        column = {name: j for j, name in enumerate(names)}
        stop_d = [[Decimal(f"{v:.2f}") for v in row] for row in stop_level]
        target_d = [[Decimal(f"{v:.2f}") for v in row] for row in target_level]
        instruments = {s: Instrument(s) for s in data.symbols}
        config = BacktestConfig(initial_cash=Decimal(int(c.CASH)))

        strategy = bracket_strategy(entries, names, stop_d, target_d)

        def run(
            strategy: Any = strategy,
            data: Any = data,
            instruments: Any = instruments,
            config: Any = config,
        ) -> Any:
            return run_backtest(data, instruments, strategy(), config)

        timing, result = time_runs(run)
        stamp = {ts: i for i, ts in enumerate(result.timestamps)}
        fills = sorted(
            (
                column[f.symbol],
                stamp[f.ts_ns],
                float(f.quantity if f.side is Side.BUY else -f.quantity),
                float(f.price),
            )
            for f in result.fills
        )
        rows.append(
            {
                "framework": "VietQuant",
                "workload": label,
                "case": "bracket (stop + target)",
                "variant": "run_backtest, ctx.bracket(stop=, target=), market entry",
                "bars": n_symbols * periods,
                **timing,
                "entries": sum(1 for f in fills if f[2] > 0),
                "exits": sum(1 for f in fills if f[2] < 0),
                "final_equity": float(result.equity[-1]),
                "fills": fills,
                "warnings": list(result.warnings),
            }
        )
        print(f"done event {label}", file=sys.stderr)
    return rows


def compare_with_numpy(rows: list[dict[str, Any]], path: Any) -> None:
    """Add ``matches_numpy`` to each from_signals row: same trades / PnL as the NumPy engine."""
    ref = {
        (r["workload"], r["case"]): r
        for r in json.loads(path.read_text(encoding="utf-8"))["rows"]
        if r["framework"] == "VietQuant"
    }
    for r in rows:
        other = ref.get((r["workload"], r["case"]))
        if other is None or "trades" not in r and "pnl_by_set" not in r:
            continue
        if "trades" in r:
            same = (
                r["trades"] == other["trades"]
                or all(
                    r["trades"][k] == other["trades"][k] for k in r["trades"] if k != "exit_price"
                )
                and np.allclose(r["trades"]["exit_price"], other["trades"]["exit_price"], atol=1e-9)
            )
            r["matches_numpy"] = {
                "same_trades": bool(same),
                "pnl_abs_difference": abs(r["pnl"] - other["pnl"]),
            }
        else:
            r["matches_numpy"] = {
                "same_trade_counts": r["n_trades_by_set"] == other["n_trades_by_set"],
                "max_pnl_abs_difference": float(
                    np.max(np.abs(np.array(r["pnl_by_set"]) - np.array(other["pnl_by_set"])))
                ),
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    parser.add_argument("--only", action="append", choices=("fs", "sweep", "event"))
    parser.add_argument(
        "--engine",
        default="numpy",
        choices=("numpy", "numba", "auto"),
        help="fast.from_signals engine (numba needs the numba package)",
    )
    parser.add_argument(
        "--sweep-workers",
        help="comma list of N[:engine] sweep variants, e.g. 1,4:process,8:auto,4:thread "
        "(replaces the default workers variants)",
    )
    args = parser.parse_args()
    global ENGINE, SWEEP_VARIANTS
    ENGINE = args.engine
    if args.sweep_workers:
        variants = []
        for item in args.sweep_workers.split(","):
            count, _, kind = item.partition(":")
            engine = None if kind in ("", "auto") else kind
            variants.append((f"workers={count} ({kind or 'auto'})", int(count), engine))
        SWEEP_VARIANTS = tuple(variants)
    load_start = os.getloadavg()
    import vietquant

    chosen = set(args.only or ("fs", "sweep", "event"))
    rows: list[dict[str, Any]] = []
    if "fs" in chosen:
        rows += bench_from_signals()
    if "sweep" in chosen:
        rows += bench_sweep()
    if "event" in chosen:
        rows += bench_event()
    numpy_raw = RESULTS / f"stops-raw-{args.date}-vietquant.json"
    if ENGINE != "numpy" and numpy_raw.exists():
        compare_with_numpy(rows, numpy_raw)
    report = {
        "machine": machine_info(),
        "python": platform.python_version(),
        "versions": {
            "vietquant": getattr(vietquant, "__version__", "unknown"),
            "numpy": np.__version__,
        },
        "engine": ENGINE,
        "command": " ".join([os.path.basename(sys.executable), *sys.argv]),
        "rows": rows,
    }
    report["machine"]["load_average_start"] = load_start
    report["machine"]["load_average_end"] = os.getloadavg()
    RESULTS.mkdir(exist_ok=True)
    suffix = "" if ENGINE == "numpy" else f"-{ENGINE}"
    path = RESULTS / f"stops-raw-{args.date}-vietquant{suffix}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path} ({time.strftime('%X')})", file=sys.stderr)


if __name__ == "__main__":
    main()
