"""Benchmark the optional Rust core against the pure-Python book and auction.

    PYTHONPATH=<dir with vietquant_core> python tools/bench/native_bench.py [--ops N] [--orders N]

Same seeded workload on both backends; prints ops/sec and the speedup.  Numbers depend on the
machine.  Build the extension first (``nat.BUILD_COMMAND``, see ``vietquant._native``).
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from collections.abc import Callable

from vietquant import _native as nat


def make_ops(n: int, seed: int = 7) -> list[tuple]:
    """Limit orders both sides around a mid, ~7% markets, ~15% IOC/FOK, ~20% cancels."""
    rng = random.Random(seed)
    ops: list[tuple] = []
    live: list[int] = []
    next_id = 1
    for _ in range(n):
        r = rng.random()
        if r < 0.2 and live:
            ops.append(nat.cancel_op(live.pop(rng.randrange(len(live)))))
            continue
        price = None if rng.random() < 0.07 else 1000 + rng.randint(-30, 30)
        tif = rng.choices([nat.GTC, nat.IOC, nat.FOK], [85, 8, 7])[0]
        ops.append(nat.submit_op(next_id, rng.random() < 0.5, price, rng.randint(1, 50), tif))
        live.append(next_id)
        next_id += 1
    return ops


def make_auction(n: int, seed: int = 11) -> tuple[list, list]:
    rng = random.Random(seed)

    def side(first: int) -> list:
        return [
            (
                first + i,
                rng.randint(1, 100),
                None if rng.random() < 0.05 else 1000 + rng.randint(-60, 60),
            )
            for i in range(n // 2)
        ]

    return side(1), side(10**7)


def best_of(fn: Callable[[], object], repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ops", type=int, default=200_000)
    parser.add_argument("--orders", type=int, default=10_000, help="orders in the uncross books")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if not nat.available():
        print(f"native core unavailable; build it with: {nat.BUILD_COMMAND}", file=sys.stderr)
        return 2

    ops = make_ops(args.ops)
    n = len(ops)

    def per_call(book_factory: Callable[[], object]) -> Callable[[], None]:
        def run() -> None:
            book = book_factory()
            submit, cancel, modify = book.submit, book.cancel, book.modify  # type: ignore[attr-defined]
            for op in ops:
                if op[0] == nat.SUBMIT:
                    submit(*op[1:])
                elif op[0] == nat.CANCEL:
                    cancel(op[1])
                else:
                    modify(op[1], op[2])

        return run

    def batch(backend: str) -> Callable[[], None]:
        return lambda: nat.make_book(backend).apply_batch(ops)

    def raw_python() -> None:
        """Baseline without the adapter: the Python book's own integer API."""
        from decimal import Decimal

        from vietquant.core.domain import Instrument, TimeInForce
        from vietquant.market.book import OrderBook

        book = OrderBook(Instrument("RAW", tick_size=Decimal(1), lot_size=Decimal(1)))
        tifs = (TimeInForce.GTC, TimeInForce.DAY, TimeInForce.IOC, TimeInForce.FOK)
        for op in ops:
            if op[0] == nat.SUBMIT:
                book.submit_ticks(op[1], op[2], op[3], op[4], tifs[op[5]], op[6])
            elif op[0] == nat.CANCEL:
                book.cancel_ticks(op[1])

    rows: list[tuple[str, float, float, str]] = []
    py_call = best_of(per_call(nat.PythonBook), args.repeats)
    rs_call = best_of(per_call(lambda: nat.make_book("native")), args.repeats)
    py_batch = best_of(batch("python"), args.repeats)
    rs_batch = best_of(batch("native"), args.repeats)
    py_raw = best_of(raw_python, args.repeats)
    rows.append((f"book per-call ({n} ops)", n / py_call, n / rs_call, "ops/s"))
    rows.append(("  vs raw OrderBook.submit_ticks", n / py_raw, n / rs_call, "ops/s"))
    rows.append((f"book apply_batch ({n} ops)", n / py_batch, n / rs_batch, "ops/s"))

    bids, asks = make_auction(args.orders)
    py_u = best_of(lambda: nat.uncross(bids, asks, 1000, tick=1, backend="python"), args.repeats)
    rs_u = best_of(lambda: nat.uncross(bids, asks, 1000, tick=1, backend="native"), args.repeats)
    assert nat.uncross(bids, asks, 1000, tick=1, backend="python") == nat.uncross(
        bids, asks, 1000, tick=1, backend="native"
    ), "parity failure"
    rows.append((f"uncross ({args.orders} orders)", 1 / py_u, 1 / rs_u, "calls/s"))

    print(f"{'workload':<32}{'python':>14}{'native':>14}{'speedup':>10}  unit")
    for name, py, rs, unit in rows:
        print(f"{name:<32}{py:>14,.1f}{rs:>14,.1f}{rs / py:>9.1f}x  {unit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
