"""Benchmark the quoting hot path: Python reference vs the Rust core on one seeded tape.

    python tools/bench_hotpath.py [--seconds 600] [--snapshot-ms 1] [--seed 1] [--rust] [--json]

For each backend it reports events/s over the whole tape (best of ``--repeats``) and the latency
of one event (``on_depth`` / ``on_trade``) as p50 / p99 / max, measured with ``perf_counter_ns``
around each call; the cost of the timer itself is reported and *not* subtracted.  The native
per-event numbers include the Python-to-Rust call (the cost a Python caller sees).  With
``--rust`` the same tape is written to a temporary file and timed inside Rust by the
``hotpath_bench`` example (``cargo run --release``; needs a Rust toolchain), which has no Python
call in it.  Build the extension first:
``maturin develop --release -m rust/vietquant-core/Cargo.toml``.
Numbers depend on the machine.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

from vietquant.hft import hotpath as hp
from vietquant.hft.data import synthetic_events
from vietquant.hft.events import DEPTH, SNAPSHOT, TRADE

CONFIG = hp.HotPathConfig(order_lots=3, max_inventory=12)
ROOT = Path(__file__).resolve().parent.parent


def percentile(sorted_ns: list[int], q: float) -> int:
    return sorted_ns[int((len(sorted_ns) - 1) * q)]


def best_batch(make: Any, run: Any, repeats: int) -> tuple[float, int]:
    """Seconds of the fastest of ``repeats`` runs on a fresh object, and the intent count."""
    best = float("inf")
    intents = 0
    for _ in range(repeats):
        hot = make()
        start = time.perf_counter()
        intents = len(run(hot))
        best = min(best, time.perf_counter() - start)
    return best, intents


def per_event(make: Any, events: list[Any]) -> dict[str, int]:
    """Latency of single ``on_depth`` / ``on_trade`` calls."""
    hot = make()
    calls = []
    for ev in events:
        if ev.local_ts < 0:
            continue
        if ev.kind in (DEPTH, SNAPSHOT):
            calls.append((hot.on_depth, (ev.local_ts, ev.side, ev.price, ev.qty)))
        elif ev.kind == TRADE:
            calls.append((hot.on_trade, (ev.local_ts, ev.side, ev.price, ev.qty)))
    clock = time.perf_counter_ns
    lat: list[int] = []
    push = lat.append
    for fn, args in calls:
        t0 = clock()
        fn(*args)
        push(clock() - t0)
    lat.sort()
    return {
        "p50_ns": percentile(lat, 0.5),
        "p99_ns": percentile(lat, 0.99),
        "max_ns": lat[-1],
    }


def timer_cost(n: int) -> int:
    clock = time.perf_counter_ns
    lat: list[int] = []
    for _ in range(n):
        t0 = clock()
        lat.append(clock() - t0)
    lat.sort()
    return percentile(lat, 0.5)


def rust_example(events: list[Any], cfg: hp.HotPathConfig, repeats: int) -> dict[str, Any]:
    args = []
    for f in fields(cfg):
        value = getattr(cfg, f.name)
        args.append(f"{f.name}={','.join(map(str, value)) if isinstance(value, tuple) else value}")
    with tempfile.TemporaryDirectory() as tmp:
        tape = Path(tmp) / "tape.bin"
        tape.write_bytes(hp.pack_events(events))
        cmd = [
            "cargo",
            "run",
            "--quiet",
            "--release",
            "--example",
            "hotpath_bench",
            "--manifest-path",
            str(ROOT / "rust" / "vietquant-core" / "Cargo.toml"),
            "--",
            str(tape),
            *args,
            f"repeats={repeats}",
        ]
        done = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(done.stdout.strip().splitlines()[-1])  # type: ignore[no-any-return]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, default=600.0, help="tape length (simulated seconds)")
    ap.add_argument("--snapshot-ms", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--rust", action="store_true", help="also time the core inside Rust")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    ns = ap.parse_args(argv)

    _, tape = synthetic_events(
        seed=ns.seed, duration_s=ns.seconds, snapshot_interval_ms=ns.snapshot_ms
    )
    events = list(tape)
    packed = hp.pack_events(events)
    results: dict[str, Any] = {
        "machine": f"{platform.machine()} {platform.system()} {platform.python_version()}",
        "events": len(events),
        "seconds": ns.seconds,
        "timer_p50_ns": timer_cost(100_000),
        "backends": {},
    }
    backends: dict[str, dict[str, Any]] = results["backends"]

    py_seconds, py_intents = best_batch(
        lambda: hp.PyHotPath(CONFIG), lambda h: h.process(events), ns.repeats
    )
    backends["python"] = {
        "intents": py_intents,
        "events_per_s": len(events) / py_seconds,
        **per_event(lambda: hp.PyHotPath(CONFIG), events),
    }
    if hp.native_available():
        make = lambda: hp.NativeHotPath(CONFIG)  # noqa: E731
        seconds, intents = best_batch(make, lambda h: h.process(events), ns.repeats)
        backends["native"] = {
            "intents": intents,
            "events_per_s": len(events) / seconds,
            **per_event(make, events),
        }
        seconds_p, intents_p = best_batch(make, lambda h: h.process_packed(packed), ns.repeats)
        backends["native (packed tape)"] = {
            "intents": intents_p,
            "events_per_s": len(events) / seconds_p,
        }
        if not (py_intents == intents == intents_p):
            print("intent counts differ between backends", file=sys.stderr)
            return 1
    if ns.rust:
        rust = rust_example(events, CONFIG, ns.repeats)
        if rust["intents"] != py_intents:
            print("intent count of the Rust example differs", file=sys.stderr)
            return 1
        backends["rust (no Python call)"] = rust

    if ns.json:
        print(json.dumps(results, indent=2))
        return 0
    print(f"{results['machine']}, {len(events)} events ({ns.seconds:g} s tape, seed {ns.seed})")
    print(f"timer overhead per measured call: p50 {results['timer_p50_ns']} ns (not subtracted)")
    print(f"{'backend':<24}{'events/s':>13}{'p50 ns':>9}{'p99 ns':>9}{'max ns':>11}{'intents':>9}")
    for name, row in backends.items():
        cells = [f"{row.get(k, '')}" for k in ("p50_ns", "p99_ns", "max_ns")]
        print(
            f"{name:<24}{row['events_per_s']:>13,.0f}"
            f"{cells[0]:>9}{cells[1]:>9}{cells[2]:>11}{row['intents']:>9}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
