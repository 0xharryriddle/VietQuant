"""Time (and optionally profile) the bar engine on the stops event workloads.

    uv run --locked --no-sync python benchmarks/speed/profile_event.py            # best of 3
    uv run --locked --no-sync python benchmarks/speed/profile_event.py --profile  # cProfile top 30

The workloads are the ``event_1x10000`` and ``event_50x2520`` bracket cases of
``bench_stops_vietquant.py`` (same data, same strategy), without the report plumbing.
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time
from decimal import Decimal
from pathlib import Path

import stops_common as c
from bench_stops_vietquant import bracket_strategy
from bench_vietquant import DATA, EVENT_WORKLOADS

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.core.domain import Instrument
from vietquant.data.bars import MarketData, load_bars_csv


def build(label: str):
    stem, _, _ = EVENT_WORKLOADS[label]
    arrays = c.load(stem)
    entries, _ = c.signals(arrays["close"])
    stop_level, target_level = c.levels(arrays["close"])
    with (Path(DATA) / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        bars = load_bars_csv(stream)
    data = MarketData.from_bars(bars)
    names = list(data.symbols)
    stop_d = [[Decimal(f"{v:.2f}") for v in row] for row in stop_level]
    target_d = [[Decimal(f"{v:.2f}") for v in row] for row in target_level]
    instruments = {s: Instrument(s) for s in data.symbols}
    config = BacktestConfig(initial_cash=Decimal(int(c.CASH)))
    strategy = bracket_strategy(entries, names, stop_d, target_d)
    return lambda: run_backtest(data, instruments, strategy(), config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--only", choices=list(EVENT_WORKLOADS))
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    for label in EVENT_WORKLOADS:
        if args.only and label != args.only:
            continue
        run = build(label)
        run()  # warm-up
        if args.profile:
            prof = cProfile.Profile()
            prof.enable()
            run()
            prof.disable()
            print(f"== {label}")
            pstats.Stats(prof).sort_stats("tottime").print_stats(30)
            continue
        times = []
        for _ in range(args.runs):
            t = time.perf_counter()
            result = run()
            times.append(time.perf_counter() - t)
        runs = [round(x, 4) for x in times]
        print(f"{label}: best {min(times):.4f}s  runs {runs}  fills {len(result.fills)}")


if __name__ == "__main__":
    main()
