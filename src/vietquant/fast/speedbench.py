"""Benchmark suite behind ``vietquant bench`` and ``tools/bench/run.py``.

Every benchmark is deterministic (fixed seeds), times only the measured call (data generation
is outside the clock), runs it once untimed to warm up and reports the best of ``repeats``
timed runs; both engines get the same number of runs at every size.  Numbers are comparable
between runs on one machine, not across machines, so the report records what changes them: the
code version, whether the native core was loaded, the load average and the collector settings.
The report is plain JSON-ready data plus a Markdown rendering; numbers are whatever this
machine measured.  A benchmark whose dependency is missing is reported as skipped with the
reason, never faked.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

SUITES = ("event", "fast", "sweep", "book", "rl", "runtime")
_SYMBOL_COUNTS = {"full": (1, 10, 50, 100, 500), "quick": (1, 10, 50)}
_WARMUP = 1


def machine_info() -> dict[str, Any]:
    """Facts that change the numbers: CPU, cores, Python, numpy, the code version, the native
    core, the load average now and the garbage collector settings."""
    from vietquant import _native
    from vietquant.experiments.registry import code_version

    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        try:
            cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import numpy

        numpy_version: str | None = numpy.__version__
    except ModuleNotFoundError:
        numpy_version = None
    try:
        core = _native.load()
        native = f"vietquant_core {core.VERSION}, protocol {core.PROTOCOL}"
    except ImportError as exc:
        native = f"not loaded: {exc}"
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "numpy": numpy_version,
        "code_version": code_version(),
        "native": native,
        "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "gc": {
            "enabled": gc.isenabled(),
            "threshold": list(gc.get_threshold()),
            "freeze_in_event_runs": os.environ.get("VIETQUANT_GC_FREEZE") != "0",
        },
    }


def _best(fn: Callable[[], Any], repeats: int) -> tuple[float, Any]:
    """Smallest wall time of ``repeats`` calls after ``_WARMUP`` untimed ones, and the last
    return value."""
    for _ in range(_WARMUP):
        fn()
    best, value = float("inf"), None
    for _ in range(repeats):
        start = time.perf_counter()
        value = fn()
        best = min(best, time.perf_counter() - start)
    return best, value


def _row(name: str, work: float, unit: str, seconds: float, **extra: Any) -> dict[str, Any]:
    return {
        "name": name,
        "unit": unit,
        "work": work,
        "seconds": seconds,
        "rate": work / seconds if seconds > 0 else None,
        **extra,
    }


def _skip(name: str, reason: str) -> dict[str, Any]:
    return {"name": name, "skipped": reason}


# --------------------------------------------------------------------------- engines


#: ``synthetic_universe`` bars fall on calendar days whose year is 252 bars by construction.
_SYNTHETIC_PPY = 252


def _universe(n: int, periods: int, seed: int = 5) -> Any:
    from vietquant.data.bars import MarketData, synthetic_universe

    symbols = [f"S{i:03d}" for i in range(n)]
    instruments, bars = synthetic_universe(
        symbols, start=datetime(2019, 1, 1, tzinfo=UTC), periods=periods, seed=seed
    )
    return instruments, MarketData.from_bars(bars)


def _periods(n: int, quick: bool) -> int:
    return max(100, min(500, 60_000 // n)) if not quick else max(60, min(120, 6_000 // n))


_SMA = {"fast": 10, "slow": 30}
_COST_BPS, _SLIP_BPS = 5, 3


def bench_event(quick: bool, repeats: int) -> list[dict[str, Any]]:
    """Event engine bars/sec (one bar = one symbol-timestamp) with sma_crossover and costs."""
    from decimal import Decimal

    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage
    from vietquant.backtest.strategy import SmaCrossover

    rows = []
    for n in _SYMBOL_COUNTS["quick" if quick else "full"]:
        periods = _periods(n, quick)
        instruments, data = _universe(n, periods)
        config = BacktestConfig(
            cost=BpsCommission(Decimal(_COST_BPS)), slippage=FixedBpsSlippage(Decimal(_SLIP_BPS))
        )
        seconds, result = _best(
            lambda data=data, instruments=instruments, config=config: run_backtest(
                data, instruments, SmaCrossover(_SMA["fast"], _SMA["slow"]), config
            ),
            repeats,
        )
        rows.append(
            _row(
                f"event engine, {n} symbols",
                n * periods,
                "bars/s",
                seconds,
                symbols=n,
                periods=periods,
                fills=len(result.fills),
            )
        )
    return rows


def bench_fast(quick: bool, repeats: int) -> list[dict[str, Any]]:
    """Vectorised engine on the same universes (signal + simulate, panel conversion apart)."""
    from vietquant.fast import Panel, backtest, sma_crossover

    rows = []
    event = {r["symbols"]: r for r in bench_event_cache(quick, repeats)}
    for n in _SYMBOL_COUNTS["quick" if quick else "full"]:
        periods = _periods(n, quick)
        _, data = _universe(n, periods)
        convert, panel = _best(lambda data=data: Panel.from_market_data(data), 1)

        def run(panel: Any = panel) -> Any:
            panel._cache.clear()
            return backtest(
                panel,
                sma_crossover(panel, **_SMA),
                costs_bps=_COST_BPS,
                slippage_bps=_SLIP_BPS,
                periods_per_year=_SYNTHETIC_PPY,
            )

        seconds, _ = _best(run, repeats)
        speedup = event[n]["seconds"] / seconds if n in event else None
        rows.append(
            _row(
                f"fast engine, {n} symbols",
                n * periods,
                "bars/s",
                seconds,
                symbols=n,
                periods=periods,
                panel_conversion_seconds=convert,
                speedup_vs_event=speedup,
            )
        )
    return rows


_EVENT_CACHE: dict[bool, list[dict[str, Any]]] = {}


def bench_event_cache(quick: bool, repeats: int) -> list[dict[str, Any]]:
    """Event-engine rows, computed once per process so ``fast`` can report a speedup."""
    if quick not in _EVENT_CACHE:
        _EVENT_CACHE[quick] = bench_event(quick, repeats)
    return _EVENT_CACHE[quick]


def bench_sweep(quick: bool, repeats: int) -> list[dict[str, Any]]:
    """Parameter sets/sec on 10 symbols x 1260 bars: generic path and batched z-score path."""
    from vietquant.fast import sweep

    _, data = _universe(10, 1260, seed=3)
    from vietquant.fast import Panel

    panel = Panel.from_market_data(data)
    n_sets = 200 if quick else 1000
    fasts = list(range(5, 45)) if not quick else list(range(5, 25))
    slows = [50 + 2 * i for i in range(n_sets // len(fasts))]
    sma_grid = {"fast": fasts, "slow": slows}
    z_grid = {
        "window": list(range(10, 51, 5)) if not quick else [10, 20, 30, 40, 50],
        "entry": [1.0 + 0.1 * i for i in range(14 if not quick else 10)],
        "exit": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7][: 8 if not quick else 4],
    }
    rows = []
    seconds, result = _best(
        lambda: sweep(
            panel,
            "sma_crossover",
            sma_grid,
            costs_bps=_COST_BPS,
            periods_per_year=_SYNTHETIC_PPY,
        ),
        repeats,
    )
    rows.append(_row("sweep sma_crossover (window grid)", len(result.sets), "sets/s", seconds))
    seconds, result = _best(
        lambda: sweep(
            panel,
            "zscore_reversion",
            z_grid,
            batched=True,
            costs_bps=_COST_BPS,
            periods_per_year=_SYNTHETIC_PPY,
        ),
        repeats,
    )
    rows.append(_row("sweep zscore_reversion (batched)", len(result.sets), "sets/s", seconds))
    return rows


# --------------------------------------------------------------------------- components


def bench_book(quick: bool, repeats: int) -> list[dict[str, Any]]:
    """Matching engine: limit/market orders and cancels through ``OrderBook.submit_ticks``."""
    from vietquant.core.domain import Instrument
    from vietquant.market.book import OrderBook

    total = 50_000 if quick else 300_000
    rng = random.Random(11)
    ops: list[tuple[int, int, bool, int | None, int]] = []  # (kind 0 submit/1 cancel, id, ...)
    live: list[int] = []
    next_id, mid = 1, 10_000
    for _ in range(total):
        draw = rng.random()
        if draw < 0.25 and live:
            ops.append((1, live.pop(rng.randrange(len(live))), True, None, 0))
            continue
        buy = rng.random() < 0.5
        lots = rng.randint(1, 20)
        if draw < 0.35:
            price = None
        else:
            offset = rng.randint(-3, 12)
            price = mid - offset if buy else mid + offset
        ops.append((0, next_id, buy, price, lots))
        live.append(next_id)
        next_id += 1

    def run() -> tuple[int, int, int]:
        book = OrderBook(Instrument("BENCH"))
        submits = fills = 0
        for kind, order_id, buy, price, lots in ops:
            if kind:
                book.cancel_ticks(order_id)
            else:
                outcome = book.submit_ticks(order_id, buy, price, lots)
                submits += 1
                fills += len(outcome.fills)
        return submits, fills, len(book)

    seconds, (submits, fills, resting) = _best(run, repeats)
    return [
        _row(
            "order book (limit+market+cancel mix)",
            len(ops),
            "ops/s",
            seconds,
            submits=submits,
            cancels=len(ops) - submits,
            fills=fills,
            resting_at_end=resting,
            orders_per_second=submits / seconds,
        )
    ]


def bench_rl(quick: bool, repeats: int) -> list[dict[str, Any]]:
    """Environment steps/sec with uniformly random actions (construction excluded, resets in)."""
    from vietquant.rl import make
    from vietquant.rl.spaces import Discrete

    steps = 2_000 if quick else 10_000
    rows = []
    for env_id in ("vietquant/Trading-v0", "vietquant/Portfolio-v0"):
        env = make(env_id)

        def run(env: Any = env) -> int:
            rng = random.Random(0)
            space = env.action_space
            env.reset(seed=0)
            done = 0
            for _ in range(steps):
                if isinstance(space, Discrete):
                    action: Any = rng.randrange(space.n)
                else:
                    action = [
                        rng.uniform(max(lo, -1.0), min(hi, 1.0))
                        for lo, hi in zip(space.low, space.high, strict=True)
                    ]
                _, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    done += 1
                    env.reset()
            return done

        seconds, episodes = _best(run, repeats)
        rows.append(_row(f"rl env {env_id}", steps, "steps/s", seconds, episodes=episodes))
    return rows


def bench_runtime(quick: bool, repeats: int) -> list[dict[str, Any]]:
    """Runtime event codec and, when a bus module exists, bus publish->handler throughput."""
    try:
        events = importlib.import_module("vietquant.runtime.events")
    except ModuleNotFoundError:
        return [_skip("runtime", "vietquant.runtime is not installed")]
    from decimal import Decimal

    count = 20_000 if quick else 100_000
    trade = events.TradeTick(
        ts_event=1,
        ts_init=2,
        instrument="BINANCE:BTCUSDT",
        price=Decimal("67000.10"),
        size=Decimal("0.25"),
    )

    def codec() -> int:
        n = 0
        for _ in range(count):
            n += len(
                json.dumps(
                    events.event_from_dict(json.loads(json.dumps(trade.to_dict()))).to_dict()
                )
            )
        return n

    seconds, _ = _best(codec, repeats)
    rows = [_row("runtime event JSON round trip", count, "events/s", seconds)]
    rows.append(_bus_row(events, count, repeats))
    return rows


def _bus_row(events: Any, count: int, repeats: int) -> dict[str, Any]:
    """``Bus.publish`` of a trade with two subscribers (type-wide and instrument-specific)."""
    from decimal import Decimal

    try:
        bus_module = importlib.import_module("vietquant.runtime.bus")
    except ModuleNotFoundError:
        return _skip("runtime bus", "vietquant.runtime.bus does not exist")
    trade = events.TradeTick(
        ts_event=1,
        ts_init=2,
        instrument="BINANCE:BTCUSDT",
        price=Decimal("1"),
        size=Decimal("1"),
    )

    def run() -> int:
        bus = bus_module.Bus()
        seen = [0]

        def handler(_: Any) -> None:
            seen[0] += 1

        bus.subscribe(events.TradeTick, handler)
        bus.subscribe(events.TradeTick, handler, instrument=trade.instrument)
        for _ in range(count):
            bus.publish(trade)
        return seen[0]

    seconds, delivered = _best(run, repeats)
    return _row(
        "runtime bus publish (2 subscribers)",
        count,
        "events/s",
        seconds,
        deliveries=delivered,
        deliveries_per_second=delivered / seconds,
    )


# --------------------------------------------------------------------------- driver

_RUNNERS: dict[str, Callable[[bool, int], list[dict[str, Any]]]] = {
    "event": bench_event_cache,
    "fast": bench_fast,
    "sweep": bench_sweep,
    "book": bench_book,
    "rl": bench_rl,
    "runtime": bench_runtime,
}
_NEEDS_NUMPY = {"fast", "sweep"}


def run_suite(
    *, quick: bool = False, only: list[str] | None = None, repeats: int | None = None
) -> dict[str, Any]:
    """Run the selected suites and return the JSON-ready report."""
    chosen = list(only) if only else list(SUITES)
    unknown = sorted(set(chosen) - set(SUITES))
    if unknown:
        raise ValueError(f"unknown benchmark suite(s): {', '.join(unknown)}; choose from {SUITES}")
    repeats = repeats if repeats is not None else (1 if quick else 3)
    if repeats < 1:
        raise ValueError("repeats must be positive")
    _EVENT_CACHE.clear()
    machine = machine_info()
    results: list[dict[str, Any]] = []
    for suite in chosen:
        started = time.perf_counter()
        try:
            rows = _RUNNERS[suite](quick, repeats)
        except ModuleNotFoundError as exc:
            if suite not in _NEEDS_NUMPY and exc.name != "numpy":
                raise
            rows = [_skip(suite, str(exc))]
        for row in rows:
            row["suite"] = suite
        results.append({"suite": suite, "wall_seconds": time.perf_counter() - started})
        results.extend(rows)
    machine["load_average_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "mode": "quick" if quick else "full",
        "repeats": repeats,
        "warmup": _WARMUP,
        "machine": machine,
        "results": [r for r in results if "name" in r],
        "suite_seconds": {r["suite"]: r["wall_seconds"] for r in results if "wall_seconds" in r},
    }


def to_markdown(report: dict[str, Any]) -> str:
    """Render the report as Markdown tables."""
    machine = report["machine"]
    load = [machine["load_average"], machine.get("load_average_end")]
    shown = [", ".join(f"{x:.2f}" for x in one) for one in load if one]
    lines = [
        f"# VietQuant benchmarks ({report['mode']}, best of {report['repeats']} after "
        f"{report['warmup']} warm-up)",
        "",
        f"Created {report['created']} on {machine['cpu']} ({machine['cpu_count']} logical CPUs), "
        f"{machine['platform']}, Python {machine['python']}, numpy {machine['numpy']}.",
        f"Code {machine['code_version']}; native core: {machine['native']}; load average "
        f"{' -> '.join(shown) or 'unknown'} (start -> end); collector "
        f"{'frozen during event runs' if machine['gc']['freeze_in_event_runs'] else 'untouched'}.",
        "",
        "| benchmark | work | seconds | rate | notes |",
        "|---|---:|---:|---:|---|",
    ]
    for row in report["results"]:
        if "skipped" in row:
            lines.append(f"| {row['name']} | - | - | skipped | {row['skipped']} |")
            continue
        notes = []
        if row.get("speedup_vs_event"):
            notes.append(f"{row['speedup_vs_event']:.0f}x event engine")
        if "fills" in row and "periods" in row:
            notes.append(f"{row['periods']} bars/symbol, {row['fills']} fills")
        if "orders_per_second" in row:
            notes.append(f"{row['orders_per_second']:,.0f} orders/s, {row['fills']} fills")
        if "episodes" in row:
            notes.append(f"{row['episodes']} episodes")
        lines.append(
            f"| {row['name']} | {row['work']:,.0f} {row['unit'].split('/')[0]} | "
            f"{row['seconds']:.3f} | {row['rate']:,.0f} {row['unit']} | {'; '.join(notes)} |"
        )
    return "\n".join(lines) + "\n"
