"""Throughput benchmark of ``vietquant.hft`` (and, if importable, hftbacktest on the same tape).

    uv run --locked --no-sync python benchmarks/hft/bench.py [--duration-s 120] [--repeat 3]
    uv run --no-sync --with hftbacktest python benchmarks/hft/bench.py     # adds hftbacktest rows

Tapes are seeded (``--seed``), so every run replays identical events.  Each scenario is timed
``--repeat`` times and the best wall time is reported.  "tape events/s" is ``len(tape) / seconds``:
events of the tape consumed per second (each event is processed once per clock it is delivered on,
so the engines do about twice that many book updates).  The strategy is the same requoting
market maker in both engines (post at the touch, replace when the touch moves, +-3 lots), driven
from Python every ``--step-ms``.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from decimal import Decimal

from vietquant.hft import (
    ConstantLatency,
    HftAsset,
    HftBacktest,
    L3FifoQueue,
    ProbQueue,
    RiskAverseQueue,
)
from vietquant.hft import events as ev
from vietquant.hft.data import l3_events_from_ops, synthetic_events, synthetic_l3_ops
from vietquant.market.flow import FlowParams

TICK = 0.01
STEP_NS = 10_000_000
LATENCY = (1_000_000, 1_000_000)


def best_time(fn, repeat: int) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


class VqApi:
    def __init__(self, tape, asset, queue, exchange, native=False):
        self.bt = HftBacktest(
            tape,
            asset,
            queue=queue,
            exchange=exchange,
            latency=ConstantLatency(*LATENCY),
            native=native,
        )
        self.cancelled: set[int] = set()

    def elapse(self, ns):
        return self.bt.elapse(ns)

    def best(self):
        d = self.bt.depth
        return (d.best_bid_tick, d.best_ask_tick) if d.has_bid and d.has_ask else (None, None)

    def position(self):
        return self.bt.position

    def active(self, oid):
        o = self.bt.orders.get(oid)
        return o is not None and o.status.active and oid not in self.cancelled

    def price(self, oid):
        return self.bt.orders[oid].price

    def cancel(self, oid):
        self.bt.cancel(oid)
        self.cancelled.add(oid)

    def submit(self, side, oid, price, qty):
        (self.bt.submit_buy_ticks if side > 0 else self.bt.submit_sell_ticks)(oid, price, qty)

    def fills(self):
        return len(self.bt.fills)


def strategy(api, step_ns, max_position=3):
    live: dict[int, int] = {}
    next_id = 1
    while api.elapse(step_ns):
        bid, ask = api.best()
        if bid is None:
            continue
        pos = api.position()
        for side, price, allowed in (
            (1, bid, pos + 1 <= max_position),
            (-1, ask, pos - 1 >= -max_position),
        ):
            oid = live.get(side)
            if oid is not None and api.active(oid):
                if api.price(oid) == price and allowed:
                    continue
                if oid not in api.cancelled:
                    api.cancel(oid)
            if allowed:
                live[side] = next_id
                api.submit(side, next_id, price, 1)
                next_id += 1


def feed_only_vq(tape, asset, native=False):
    bt = HftBacktest(tape, asset, native=native)
    while bt.elapse(1_000_000_000):
        pass


def hbt_array(tape):
    import numpy as np
    from hftbacktest import (
        BUY_EVENT,
        DEPTH_EVENT,
        EXCH_EVENT,
        LOCAL_EVENT,
        SELL_EVENT,
        TRADE_EVENT,
        event_dtype,
    )

    arr = np.zeros(len(tape), dtype=event_dtype)
    for i, e in enumerate(tape):
        kind = TRADE_EVENT if e.kind == ev.TRADE else DEPTH_EVENT
        flags = BUY_EVENT if e.side > 0 else SELL_EVENT
        arr[i] = (
            kind | EXCH_EVENT | LOCAL_EVENT | flags,
            e.exch_ts,
            e.local_ts,
            round(e.price * TICK, 2),
            float(e.qty),
            0,
            0,
            0,
        )
    return arr


def hbt_new(arr, queue_fn, exchange):
    from hftbacktest import BacktestAsset, HashMapMarketDepthBacktest

    a = BacktestAsset().data(arr).linear_asset(1.0).constant_order_latency(*LATENCY)
    a = queue_fn(a)
    a = a.partial_fill_exchange() if exchange == "partial" else a.no_partial_fill_exchange()
    a = a.tick_size(TICK).lot_size(1.0).last_trades_capacity(1000)
    return HashMapMarketDepthBacktest([a])


class HbApi:
    def __init__(self, hbt, shrink=0.0):
        import hftbacktest as hb

        self.shrink = shrink  # see the note on PartialFillExchange in the README

        self.hb = hb
        self.h = hbt
        self.cancelled: set[int] = set()
        self.sent: list[int] = []

    def elapse(self, ns):
        return self.h.elapse(ns) == 0

    def best(self):
        d = self.h.depth(0)
        if d.best_bid_tick > 0 and d.best_ask_tick < 10**9:
            return int(d.best_bid_tick), int(d.best_ask_tick)
        return None, None

    def position(self):
        return int(round(self.h.position(0)))

    def active(self, oid):
        o = self.h.orders(0).get(oid)
        return o is not None and o.status in (0, 1, 5) and oid not in self.cancelled

    def price(self, oid):
        return int(self.h.orders(0).get(oid).price_tick)

    def cancel(self, oid):
        self.h.cancel(0, oid, False)
        self.cancelled.add(oid)

    def submit(self, side, oid, price, qty):
        send = self.h.submit_buy_order if side > 0 else self.h.submit_sell_order
        send(0, oid, price * TICK, float(qty) - self.shrink, self.hb.GTC, self.hb.LIMIT, False)
        self.sent.append(oid)

    def fills(self):
        return sum(
            1
            for oid in self.sent
            if (o := self.h.orders(0).get(oid)) is not None and o.exec_qty > 0
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration-s", type=float, default=120.0)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--step-ms", type=int, default=10)
    ap.add_argument("--l3-ops", type=int, default=200_000)
    args = ap.parse_args()
    step_ns = args.step_ms * 1_000_000

    try:
        import hftbacktest

        hb_version = hftbacktest.__version__
    except ModuleNotFoundError:
        hftbacktest = None
        hb_version = None
    print(
        f"python {platform.python_version()} ({platform.python_implementation()}), "
        f"{platform.platform()}, {platform.machine()}, processor={platform.processor() or '?'}"
    )
    print(
        f"vietquant.hft seed={args.seed} duration_s={args.duration_s} repeat={args.repeat} "
        f"step_ms={args.step_ms}; hftbacktest={hb_version or 'not importable'}"
    )

    flow = FlowParams(limit_rate=400.0, market_rate=200.0, cancel_rate=4.0, hawkes_excitation=6.0)
    asset, tape = synthetic_events(
        seed=args.seed,
        duration_s=args.duration_s,
        params=flow,
        snapshot_interval_ms=1,
        feed_latency_ns=0,
    )
    n = len(tape)
    print(f"L2 tape: {n} events ({sum(1 for e in tape if e.kind == ev.TRADE)} trades)\n")
    rows: list[tuple[str, int, float, str]] = []

    def add(name, events, seconds, note=""):
        rows.append((name, events, seconds, note))

    from vietquant import _native

    have_native = _native.hft_available()
    modes = [("python", False)] + ([("native", True)] if have_native else [])
    if not have_native:
        print("(vietquant_core not built: native rows skipped)")
    for mode, flag in modes:
        add(
            f"vietquant feed only (no orders), {mode}",
            n,
            best_time(lambda flag=flag: feed_only_vq(tape, asset, flag), args.repeat),
        )

    scenarios = (
        ("vietquant market maker, RiskAverse + NoPartial", RiskAverseQueue, "no_partial"),
        (
            "vietquant market maker, Prob power(2) + Partial",
            lambda: ProbQueue.power(2.0),
            "partial",
        ),
    )
    for name, queue, exchange in scenarios:
        for mode, flag in modes:
            state = {}

            def run(queue=queue, exchange=exchange, state=state, flag=flag):
                api = VqApi(tape, asset, queue(), exchange, flag)
                strategy(api, step_ns)
                state["fills"] = api.fills()

            add(
                f"{name}, {mode}",
                n,
                best_time(run, args.repeat),
                f"{state['fills']} fills",
            )

    ops = synthetic_l3_ops(args.seed, args.l3_ops)
    l3_asset = HftAsset(tick_size=Decimal(1))
    l3 = l3_events_from_ops(ops, l3_asset)

    def run_l3():
        bt = HftBacktest(l3, l3_asset, queue=L3FifoQueue())
        while bt.elapse(1_000_000_000):
            pass

    add(
        "vietquant L3 feed replay (L3FifoQueue, no orders)", len(l3), best_time(run_l3, args.repeat)
    )

    try:
        from vietquant.hft.accel import precompute_fills, sweep_market_maker

        grid_s = best_time(
            lambda: precompute_fills(tape, asset, interval_ns=100_000_000), args.repeat
        )
        grid = precompute_fills(tape, asset, interval_ns=100_000_000)
        sweep_s = best_time(lambda: sweep_market_maker(grid, list(range(50)) * 20), args.repeat)
        add("vietquant accel.precompute_fills (100 ms windows)", n, grid_s)
        rows.append(
            (
                f"vietquant accel.sweep_market_maker (1000 sets x {len(grid.ts)} windows)",
                0,
                sweep_s,
                "",
            )
        )
    except ModuleNotFoundError:
        print("(numpy missing: accel rows skipped)")

    if hftbacktest is not None:
        arr = hbt_array(tape)
        hbt_models = (
            (
                "hftbacktest risk_adverse + no_partial",
                lambda a: a.risk_adverse_queue_model(),
                "no_partial",
            ),
            (
                "hftbacktest power_prob(2) + partial",
                lambda a: a.power_prob_queue_model(2.0),
                "partial",
            ),
        )

        def hb_feed():
            h = hbt_new(arr, hbt_models[0][1], "no_partial")
            while h.elapse(1_000_000_000) == 0:
                pass

        hb_feed()  # warm up
        add("hftbacktest feed only (no orders)", n, best_time(hb_feed, args.repeat))
        for name, qf, exchange in hbt_models:
            state = {}

            def run(qf=qf, exchange=exchange, state=state):
                api = HbApi(hbt_new(arr, qf, exchange), 1e-9 if exchange == "partial" else 0.0)
                strategy(api, step_ns)
                state["fills"] = api.fills()

            add(
                name + " (same strategy, Python-driven)",
                n,
                best_time(run, args.repeat),
                f"{state['fills']} filled orders",
            )

    width = max(len(r[0]) for r in rows)
    print(f"{'scenario':<{width}}  {'seconds':>8}  {'tape events/s':>14}  note")
    for name, events, seconds, note in rows:
        rate = f"{events / seconds:,.0f}" if events else "-"
        print(f"{name:<{width}}  {seconds:8.3f}  {rate:>14}  {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
