"""Time vectorbt, backtrader and backtesting.py on the stop / bracket workloads and cross-check.

    EXT=/path/to/external-env/bin/python         # vectorbt, backtrader, backtesting, pandas, numpy
    $EXT benchmarks/speed/bench_stops_external.py --date YYYY-MM-DD

Needs ``results/stops-raw-<date>-vietquant.json`` from ``bench_stops_vietquant.py`` (same date).
Writes ``results/stops-<date>.json`` and ``.md``.  The signals and the stop/target levels come from
``stops_common`` (computed once, outside every timed region), so each framework trades the same
entries; parity with VietQuant is checked on trades, exit bars and PnL (see the README).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import sys
import time
import warnings
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import stops_common as c  # noqa: E402
from bench_stops_vietquant import FS_CASES, FS_SHAPES  # noqa: E402
from bench_vietquant import EVENT_WORKLOADS, RESULTS, read_csv, time_runs  # noqa: E402

PNL_TOLERANCE = 0.01  # currency units on 1e9 of capital: float rounding only


def frame_set(stem: str) -> tuple[dict[str, Any], float]:
    """Wide OHLC DataFrames (columns = symbols) and the build time."""
    import pandas as pd

    start = time.perf_counter()
    cols = read_csv(stem)
    first = next(iter(cols.values()))
    index = pd.DatetimeIndex(pd.to_datetime(first["ts"], utc=True).tz_localize(None))
    out = {
        k: pd.DataFrame({sym: v[k] for sym, v in cols.items()}, index=index)
        for k in ("open", "high", "low", "close")
    }
    return out, time.perf_counter() - start


# --------------------------------------------------------------------------------- vectorbt
def _vbt_records(pf: Any) -> dict[str, np.ndarray]:
    r = pf.trades.records
    return {
        "symbol": r["col"].astype(int),
        "entry_idx": r["entry_idx"].astype(int),
        "exit_idx": r["exit_idx"].astype(int),
        "exit_price": r["exit_price"].astype(float),
    }


def compare_trades(
    vq: dict[str, list], other: dict[str, np.ndarray], vq_pnl: float, pnl: float
) -> dict:
    """Trade-level parity of vectorbt against the fast engine (fixed size, so PnL is additive).

    ``reconciled`` is the PnL difference left after adding up ``size * (exit price difference)``
    over trades that exited on the same bars: it is the float rounding of the two engines."""
    key = lambda s, e, x: (int(s), int(e), int(x))  # noqa: E731
    mine = {
        key(s, e, x): p
        for s, e, x, p in zip(
            vq["symbol"], vq["entry_idx"], vq["exit_idx"], vq["exit_price"], strict=True
        )
    }
    theirs = {
        key(s, e, x): p
        for s, e, x, p in zip(
            other["symbol"], other["entry_idx"], other["exit_idx"], other["exit_price"], strict=True
        )
    }
    same_bars = mine.keys() & theirs.keys()
    price_diff = [k for k in same_bars if abs(mine[k] - theirs[k]) > 1e-6]
    explained = sum(c.SIZE * (theirs[k] - mine[k]) for k in same_bars)
    signal_reason = {  # fast-engine exit reason of the trades whose price differs
        int(r) for k, r in ((k, _reason(vq, k)) for k in price_diff)
    }
    return {
        "trades": [len(mine), len(theirs)],
        "same_entry_and_exit_bar": len(same_bars),
        "different_exit_bar": len(mine) - len(same_bars),
        "same_bars_different_exit_price": len(price_diff),
        "fast_reason_of_price_diffs": sorted(signal_reason),
        "pnl_difference": pnl - vq_pnl,
        "pnl_difference_unexplained": (pnl - vq_pnl) - explained
        if len(mine) == len(same_bars)
        else None,
    }


def _reason(vq: dict[str, list], k: tuple[int, int, int]) -> int:
    for s, e, x, r in zip(vq["symbol"], vq["entry_idx"], vq["exit_idx"], vq["reason"], strict=True):
        if (s, e, x) == k:
            return r
    raise KeyError(k)


def bench_vectorbt_fs(vq_rows: list[dict]) -> list[dict]:
    import pandas as pd
    import vectorbt as vbt

    rows = []
    cold = None
    for shape, stem in FS_SHAPES.items():
        frames, convert = frame_set(stem)
        arrays = c.load(stem)
        entries, exits = c.signals(arrays["close"])
        cols = frames["close"].columns
        ent = pd.DataFrame(c.shift(entries), index=frames["close"].index, columns=cols)
        ext = pd.DataFrame(c.shift(exits), index=frames["close"].index, columns=cols)
        for case, (stop_kwargs, use_exits) in FS_CASES.items():
            if "tsl" in stop_kwargs:
                stops = {
                    "sl_stop": stop_kwargs["tsl"],
                    "sl_trail": True,
                    "tp_stop": stop_kwargs["tp"],
                }
            else:
                stops = {"sl_stop": stop_kwargs["sl"], "tp_stop": stop_kwargs["tp"]}

            def run(
                ent: Any = ent,
                ext: Any = ext,
                frames: Any = frames,
                stops: Any = stops,
                use_exits: bool = use_exits,
            ) -> Any:
                return vbt.Portfolio.from_signals(
                    frames["close"],
                    entries=ent,
                    exits=ext if use_exits else None,
                    open=frames["open"],
                    high=frames["high"],
                    low=frames["low"],
                    price=frames["open"],
                    size=c.SIZE,
                    size_type="amount",
                    init_cash=c.CASH,
                    fees=0.0,
                    slippage=0.0,
                    freq="D",
                    stop_entry_price="fillprice",
                    **stops,
                )

            if cold is None:
                start = time.perf_counter()
                run()
                cold = time.perf_counter() - start
            timing, pf = time_runs(run)
            ref = next(r for r in vq_rows if r["workload"] == f"fs_{shape}" and r["case"] == case)
            pnl = float((pf.final_value() - c.CASH).sum())
            rows.append(
                {
                    "framework": "vectorbt",
                    "workload": f"fs_{shape}",
                    "case": case,
                    "variant": "Portfolio.from_signals(open, high, low, price=open, "
                    "size=100 amount, "
                    + ", ".join(f"{k}={v}" for k, v in stops.items())
                    + ", stop_entry_price='fillprice')",
                    "bars": arrays["close"].size,
                    "convert_seconds": convert,
                    **timing,
                    "n_trades": int(pf.trades.count().sum()),
                    "pnl": pnl,
                    "parity": compare_trades(ref["trades"], _vbt_records(pf), ref["pnl"], pnl),
                }
            )
            print(f"done vectorbt fs {shape} {case}", file=sys.stderr)
    rows[0]["cold_first_call_seconds"] = cold  # numba compilation of the first call in the process
    return rows


def bench_vectorbt_sweep(vq_rows: list[dict]) -> list[dict]:
    import pandas as pd
    import vectorbt as vbt

    rows = []
    for name, stem, (sl_grid, tp_grid) in c.SWEEPS:
        frames, convert = frame_set(stem)
        arrays = c.load(stem)
        entries, exits = c.signals(arrays["close"])
        ent0, ext0 = c.shift(entries), c.shift(exits)
        n_sym = entries.shape[1]
        sl = np.repeat(sl_grid, len(tp_grid))
        tp = np.tile(tp_grid, len(sl_grid))
        sets = len(sl)
        symbols = list(frames["close"].columns)
        index = pd.MultiIndex.from_arrays(
            [np.repeat(sl, n_sym), np.repeat(tp, n_sym), np.tile(symbols, sets)],
            names=["sl", "tp", "symbol"],
        )
        tile_start = time.perf_counter()
        wide = {
            k: pd.DataFrame(
                np.tile(frames[k].values, (1, sets)), index=frames[k].index, columns=index
            )
            for k in ("open", "high", "low", "close")
        }
        tiling_seconds = time.perf_counter() - tile_start
        # price frames repeated per set (a vectorbt grid is one column per set and symbol)

        def run(
            use_exits: bool = True,
            ent0: Any = ent0,
            ext0: Any = ext0,
            wide: Any = wide,
            index: Any = index,
            sl: Any = sl,
            tp: Any = tp,
            n_sym: int = n_sym,
            sets: int = sets,
        ) -> Any:
            # entries/exits are tiled to one column per (set, symbol) inside the timed run
            ent = pd.DataFrame(np.tile(ent0, (1, sets)), index=wide["close"].index, columns=index)
            ext = pd.DataFrame(np.tile(ext0, (1, sets)), index=wide["close"].index, columns=index)
            return vbt.Portfolio.from_signals(
                wide["close"],
                entries=ent,
                exits=ext if use_exits else None,
                open=wide["open"],
                high=wide["high"],
                low=wide["low"],
                price=wide["open"],
                size=c.SIZE,
                size_type="amount",
                init_cash=c.CASH,
                fees=0.0,
                slippage=0.0,
                freq="D",
                stop_entry_price="fillprice",
                sl_stop=np.repeat(sl, n_sym),
                tp_stop=np.repeat(tp, n_sym),
            )

        timing, pf = time_runs(run)
        ref = next(
            r for r in vq_rows if r["workload"] == name and r["case"].startswith("from_signals")
        )

        def per_set(values: Any, sets: int = sets, n_sym: int = n_sym) -> np.ndarray:
            return np.asarray(values, dtype=float).reshape(sets, n_sym).sum(axis=1)

        n_trades = per_set(pf.trades.count().values).astype(int)
        diff = np.abs(per_set((pf.final_value() - c.CASH).values) - np.array(ref["pnl_by_set"]))
        pf_stops = run(use_exits=False)  # untimed: exact comparison without signal exits
        diff_stops = np.abs(
            per_set((pf_stops.final_value() - c.CASH).values)
            - np.array(ref["pnl_by_set_stops_only"])
        )
        rows.append(
            {
                "framework": "vectorbt",
                "workload": name,
                "case": "Portfolio.from_signals, sl_stop/tp_stop columns",
                "variant": "price and signal frames tiled to one column per (set, symbol); "
                "tiling of the signals is inside the timed run, the price frames are not",
                "bars": sets * arrays["close"].size,
                "parameter_sets": sets,
                "convert_seconds": convert,
                "price_tiling_seconds_not_timed": tiling_seconds,
                **timing,
                "parity": {
                    "sets": sets,
                    "trade_counts_equal_sets": int(
                        np.sum(n_trades == np.array(ref["n_trades_by_set"]))
                    ),
                    "pnl_equal_sets_within_0.01": int(np.sum(diff <= PNL_TOLERANCE)),
                    "max_abs_pnl_difference": float(diff.max()),
                    "stops_only_pnl_equal_sets_within_0.01": int(
                        np.sum(diff_stops <= PNL_TOLERANCE)
                    ),
                    "stops_only_max_abs_pnl_difference": float(diff_stops.max()),
                },
            }
        )
        print(f"done vectorbt {name}", file=sys.stderr)
    return rows


# --------------------------------------------------------------------------------- event helpers
def fill_diff(vq_fills: list, fills: list) -> dict[str, Any]:
    """Compare fill lists ``(symbol index, bar index, signed quantity, price)``."""
    mine = {(f[0], f[1], f[2]): f[3] for f in vq_fills}
    theirs = {(f[0], f[1], f[2]): f[3] for f in fills}
    common = mine.keys() & theirs.keys()
    only_mine, only_theirs = mine.keys() - theirs.keys(), theirs.keys() - mine.keys()
    # a fill the other framework made one bar earlier (backtesting.py can stop out on the entry bar)
    earlier = sum(1 for (j, i, q) in only_mine if (j, i - 1, q) in only_theirs)
    return {
        "fills": [len(vq_fills), len(fills)],
        "identical_fills": sum(1 for k in common if abs(mine[k] - theirs[k]) < 1e-6),
        "only_in_vietquant": len(only_mine),
        "only_in_other": len(only_theirs),
        "only_in_vietquant_but_one_bar_earlier_in_other": earlier,
    }


def _event_ref(vq_rows: list[dict], label: str) -> dict:
    return next(r for r in vq_rows if r["workload"] == label and r["case"].startswith("bracket"))


# --------------------------------------------------------------------------------- backtrader
def bench_backtrader(label: str, vq_rows: list[dict]) -> dict[str, Any]:
    import backtrader as bt

    stem, n, periods = EVENT_WORKLOADS[label]
    frames, convert = frame_set(stem)
    arrays = c.load(stem)
    entries, _ = c.signals(arrays["close"])
    stop_level, target_level = c.levels(arrays["close"])
    names = list(frames["close"].columns)

    class BracketSma(bt.Strategy):
        def __init__(self) -> None:
            self.fills: list = []
            self.index_of = {id(d): j for j, d in enumerate(self.datas)}

        def next(self) -> None:
            for j, d in enumerate(self.datas):
                i = len(d) - 1
                if entries[i, j] and self.getposition(d).size == 0:
                    self.buy_bracket(
                        data=d,
                        size=c.SIZE,
                        exectype=bt.Order.Market,
                        stopprice=float(stop_level[i, j]),
                        limitprice=float(target_level[i, j]),
                    )

        def notify_order(self, order: Any) -> None:
            if order.status == order.Completed:
                j = self.index_of[id(order.data)]
                signed = order.executed.size
                self.fills.append(
                    (j, len(order.data) - 1, float(signed), float(order.executed.price))
                )

    def run() -> Any:
        cerebro = bt.Cerebro(stdstats=False)
        cerebro.broker.setcash(c.CASH)
        cerebro.broker.setcommission(commission=0.0)
        for sym in names:
            df = frame_for(frames, sym)
            cerebro.adddata(bt.feeds.PandasData(dataname=df), name=sym)
        cerebro.addstrategy(BracketSma)
        strat = cerebro.run()[0]
        return sorted(strat.fills), cerebro.broker.getvalue()

    timing, (fills, equity) = time_runs(run)
    ref = _event_ref(vq_rows, label)
    return {
        "framework": "backtrader",
        "workload": label,
        "case": "bracket (stop + target)",
        "variant": "Cerebro.buy_bracket(Market entry, stopprice, limitprice); default broker",
        "bars": n * periods,
        "convert_seconds": convert,
        **timing,
        "entries": sum(1 for f in fills if f[2] > 0),
        "exits": sum(1 for f in fills if f[2] < 0),
        "final_equity": float(equity),
        "parity": {
            **fill_diff(ref["fills"], fills),
            "equity_difference": float(equity) - ref["final_equity"],
        },
    }


def frame_for(frames: dict[str, Any], symbol: str) -> Any:
    import pandas as pd

    return pd.DataFrame({k: frames[k][symbol] for k in ("open", "high", "low", "close")}).assign(
        volume=1_000_000.0
    )


# --------------------------------------------------------------------------------- backtesting.py
def bench_backtesting(label: str, vq_rows: list[dict]) -> dict[str, Any]:
    from backtesting import Backtest, Strategy

    stem, n, periods = EVENT_WORKLOADS[label]
    frames, convert = frame_set(stem)
    arrays = c.load(stem)
    entries, _ = c.signals(arrays["close"])
    stop_level, target_level = c.levels(arrays["close"])
    names = list(frames["close"].columns)
    dfs = [frame_for(frames, sym).rename(columns=str.capitalize) for sym in names]

    def make(j: int) -> Any:
        class BracketSma(Strategy):
            def init(self) -> None:
                pass

            def next(self) -> None:
                i = len(self.data) - 1
                if entries[i, j] and not self.position:
                    self.buy(size=c.SIZE, sl=float(stop_level[i, j]), tp=float(target_level[i, j]))

        return BracketSma

    strategies = [make(j) for j in range(len(names))]

    def run() -> Any:
        fills: list = []
        equity = 0.0
        for j, (df, strategy) in enumerate(zip(dfs, strategies, strict=True)):
            bt = Backtest(
                df,
                strategy,
                cash=c.CASH,
                commission=0.0,
                trade_on_close=False,
                exclusive_orders=False,
                finalize_trades=False,
            )
            with contextlib.redirect_stderr(io.StringIO()):
                stats = bt.run()
            for t in stats["_trades"].itertuples():
                fills.append((j, int(t.EntryBar), float(t.Size), float(t.EntryPrice)))
                fills.append((j, int(t.ExitBar), -float(t.Size), float(t.ExitPrice)))
            for t in stats["_strategy"].trades:  # still open at the end (not finalised)
                fills.append((j, int(t.entry_bar), float(t.size), float(t.entry_price)))
            equity += float(stats["Equity Final [$]"]) - c.CASH
        return sorted(fills), c.CASH + equity

    timing, (fills, equity) = time_runs(run)
    ref = _event_ref(vq_rows, label)
    return {
        "framework": "backtesting.py",
        "workload": label,
        "case": "bracket (stop + target)",
        "variant": "Backtest.run, buy(size, sl, tp), trade_on_close=False"
        + ("" if n == 1 else f"; {n} independent single-asset runs, PnL summed"),
        "bars": n * periods,
        "convert_seconds": convert,
        **timing,
        "entries": sum(1 for f in fills if f[2] > 0),
        "exits": sum(1 for f in fills if f[2] < 0),
        "final_equity": float(equity),
        "parity": {
            **fill_diff(ref["fills"], fills),
            "equity_difference": float(equity) - ref["final_equity"],
        },
    }


# --------------------------------------------------------------------------------- report
def _fmt(x: float) -> str:
    return f"{x:.4f}" if x < 10 else f"{x:.2f}"


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Stop / bracket speed comparison, {report['date']}",
        "",
        f"Machine: {report['machine']['cpu']}, {report['machine']['cores']} cores, "
        f"{report['machine']['os']}.",
        f"VietQuant: Python {report['python']}; external environment: "
        f"Python {report['python_external_env']}.",
        "Versions: " + ", ".join(f"{k} {v}" for k, v in report["versions"].items()) + ".",
        "Load average at start / end: "
        f"{[round(x, 2) for x in report['machine']['load_average_start']]} / "
        f"{[round(x, 2) for x in report['machine']['load_average_end']]}.",
        "",
        "| workload | case | framework | best of 3 (s) | median of 5 (s) | x VietQuant | parity |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in report["rows"]:
        parity = r.get("parity") or r.get("cross_check", "reference")
        text = json.dumps(parity) if isinstance(parity, dict) else parity
        lines.append(
            f"| {r['workload']} | {r['case']} | {r['framework']} | "
            f"{_fmt(r['best_of_3_seconds'])} | {_fmt(r['median_of_5_seconds'])} | "
            f"{r.get('ratio', '')} | {text} |"
        )
    return "\n".join(lines) + "\n"


def add_ratios(rows: list[dict]) -> None:
    """``ratio`` = this row's best time over the VietQuant row of the same scenario."""
    for r in rows:
        if r["workload"].startswith("fs_") or r["workload"].startswith("event_"):
            ref = next(
                (
                    v
                    for v in rows
                    if v["framework"] == "VietQuant"
                    and v["workload"] == r["workload"]
                    and v["case"] == r["case"]
                ),
                None,
            )
        else:
            ref = next(
                (
                    v
                    for v in rows
                    if v["framework"] == "VietQuant"
                    and v["workload"] == r["workload"]
                    and v["case"].startswith("from_signals")
                ),
                None,
            )
        r["ratio"] = (
            None if ref is None else round(r["best_of_3_seconds"] / ref["best_of_3_seconds"], 2)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    parser.add_argument(
        "--only", action="append", choices=("vbt-fs", "vbt-sweep", "backtrader", "backtesting")
    )
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    load_start = os.getloadavg()
    warnings.filterwarnings("ignore")
    vq = json.loads((RESULTS / f"stops-raw-{args.date}-vietquant.json").read_text(encoding="utf-8"))
    vq_rows = vq["rows"]
    chosen = set(args.only or ("vbt-fs", "vbt-sweep", "backtrader", "backtesting"))
    ext: list[dict] = []
    if "vbt-fs" in chosen:
        ext += bench_vectorbt_fs(vq_rows)
    if "vbt-sweep" in chosen:
        ext += bench_vectorbt_sweep(vq_rows)
    for label in EVENT_WORKLOADS:
        if "backtrader" in chosen:
            ext.append(bench_backtrader(label, vq_rows))
            print(f"done backtrader {label}", file=sys.stderr)
        if "backtesting" in chosen:
            ext.append(bench_backtesting(label, vq_rows))
            print(f"done backtesting {label}", file=sys.stderr)
    rows = vq_rows + ext
    add_ratios(rows)
    versions = dict(vq["versions"])
    for package in ("vectorbt", "backtrader", "backtesting", "numba", "pandas"):
        versions[package] = metadata.version(package)
    report = {
        "date": args.date,
        "command": vq.get("command"),
        "command_external": " ".join([os.path.basename(sys.executable), *sys.argv]),
        "machine": {**vq["machine"], "load_average_end": os.getloadavg()},
        "python": vq["python"],
        "python_external_env": platform.python_version(),
        "versions": versions,
        "protocol": {
            "warmups": 1,
            "timed_runs": 5,
            "headline": "best of the first 3 timed runs; median of 5",
        },
        "rows": rows,
    }
    report["machine"]["load_average_start"] = list(vq["machine"]["load_average_start"])
    report["machine"]["load_average_start_external"] = list(load_start)
    if args.dry:
        print(to_markdown(report))
        return
    (RESULTS / f"stops-{args.date}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS / f"stops-{args.date}.md").write_text(to_markdown(report), encoding="utf-8")
    print(f"wrote {RESULTS / f'stops-{args.date}'}.json and .md", file=sys.stderr)


if __name__ == "__main__":
    main()
