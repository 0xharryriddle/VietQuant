"""Cross-venue market making on two recordings: quote one venue, take the fair value from another.

Runs :class:`vietquant.hft.strategies.CrossVenueMaker` and, as a control, the reference-blind
:class:`~vietquant.hft.strategies.MarketMaker` over a grid of half spreads, queue models and
latency scenarios, and prints gross and fee-adjusted results with a block t statistic.

    python examples/hft/cross_venue_grid.py \\
        --traded rec/hl --instrument HYPERLIQUID:BTC --tick 1 --lot 0.00001 \\
        --ref rec/bn --ref-instrument BINANCE_USDM:BTCUSDT --ref-tick 0.1 --ref-lot 0.001 \\
        --split first --out first.json
    python examples/hft/cross_venue_grid.py ... --split second --select-from first.json

``--split first|second`` keeps the first or second half of the traded tape (exchange clock), so
a setting can be chosen on one half and judged on the other: with ``--select-from`` the second
run marks, per scenario, the half spread whose *first-half* net result under the risk-averse queue
was best, and that row is the out-of-sample answer.  Every fill is a post-only maker fill, so the
maker fee is applied afterwards: ``net = gross - turnover * fee_bps / 1e4``.  ``t`` is the mean
over the standard error of the net result of consecutive ``--block-min`` blocks.

Scenarios (the clocks of a recording made far from both venues are re-stamped with
:func:`vietquant.hft.events.with_feed_latency` for the "near" ones; that assumes the two
venues' exchange clocks agree):

* ``recorded``: local clocks as recorded, order latency ``--order-ms`` each way;
* ``near_ref5``: traded feed 5 ms and reference feed 5 ms after their exchange stamps, orders
  5 ms each way;
* ``near_ref50``: as above with the reference 50 ms late (the reference venue is far away).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from vietquant.hft import data as hd
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.engine import HftBacktest
from vietquant.hft.events import with_feed_latency
from vietquant.hft.latency import ConstantLatency
from vietquant.hft.reference import clip, load_ref_jsonl
from vietquant.hft.strategies import CrossVenueMaker, MarketMaker

MS = 1_000_000
QUEUES = {
    "risk_averse": "risk_averse",
    "prob_power2": {"model": "prob", "fn": "power", "n": 2},
    "front": "front",
}


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--traded", type=Path, required=True, help="recorder directory, quoted venue")
    p.add_argument("--instrument", required=True)
    p.add_argument("--tick", required=True)
    p.add_argument("--lot", required=True)
    p.add_argument("--ref", type=Path, required=True, help="recorder directory of the reference")
    p.add_argument("--ref-instrument", required=True)
    p.add_argument("--ref-tick", required=True)
    p.add_argument("--ref-lot", default="1")
    p.add_argument("--split", choices=("all", "first", "second"), default="all")
    p.add_argument("--half-spreads", default="0.5,1,2,3", help="bps, comma-separated")
    p.add_argument("--scenarios", default="recorded,near_ref5,near_ref50")
    p.add_argument("--order-ms", type=float, default=200.0, help="order latency of 'recorded'")
    p.add_argument("--notional", type=float, default=1000.0, help="quote size in quote currency")
    p.add_argument("--fee-bps", type=float, default=1.5, help="maker fee for the net column")
    p.add_argument("--rebate-bps", type=float, default=-0.3, help="a second maker fee column")
    p.add_argument("--requote-ticks", type=int, default=1, help="CrossVenueMaker.requote_ticks")
    p.add_argument("--block-min", type=float, default=10.0)
    p.add_argument("--no-control", action="store_true", help="skip the reference-blind maker")
    p.add_argument("--select-from", type=Path, help="first-half JSON to choose settings from")
    p.add_argument("--out", type=Path, help="write every row as JSON")
    return p.parse_args()


def half(events: list, split: str) -> list:
    if split == "all":
        return events
    lo, hi = events[0].exch_ts, events[-1].exch_ts
    cut = lo + (hi - lo) // 2
    return [e for e in events if (e.exch_ts < cut) == (split == "first")]


def block_t(result, asset: HftAsset, fee_bps: float, block_ns: int) -> tuple[float, int]:
    """t statistic of the net result per block (equity change minus that block's maker fees)."""
    tlm = float(asset.tick_size * asset.lot_size * asset.multiplier)
    samples = result.samples
    if len(samples) < 2:
        return math.nan, 0
    start = samples[0][0]
    blocks: dict[int, float] = {}
    prev = float(result.equity[0])
    for (ts, *_), eq in zip(samples[1:], result.equity[1:], strict=True):
        k = (ts - start) // block_ns
        blocks[k] = blocks.get(k, 0.0) + float(eq) - prev
        prev = float(eq)
    for f in result.fills:
        k = max(0, (f.exch_ts - start) // block_ns)
        blocks[k] = blocks.get(k, 0.0) - f.price * f.qty * tlm * fee_bps * 1e-4
    vals = list(blocks.values())
    n = len(vals)
    if n < 2:
        return math.nan, n
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    return (mean / (sd / math.sqrt(n)) if sd > 0 else math.nan), n


def main() -> None:
    a = parse()
    t0 = time.time()
    asset = HftAsset(symbol=a.instrument, tick_size=Decimal(a.tick), lot_size=Decimal(a.lot))
    ref_asset = HftAsset(
        symbol=a.ref_instrument, tick_size=Decimal(a.ref_tick), lot_size=Decimal(a.ref_lot)
    )
    tape = hd.load_jsonl(a.traded, asset, instrument=a.instrument)
    tape.sort(key=lambda e: e.exch_ts)
    tape = half(tape, a.split)
    funding = hd.funding_from_runtime(
        _read(a.traded), a.instrument.split(":")[0].lower(), instrument=a.instrument
    )
    lo, hi = tape[0].exch_ts, tape[-1].exch_ts
    funding = replace(funding, points=tuple(p for p in funding.points if lo <= p.ts <= hi))
    ref = load_ref_jsonl(a.ref, ref_asset, instrument=a.ref_instrument)
    probe = HftBacktest(tape, asset, queue="front", native=False)
    probe.elapse(5_000 * MS)
    mid = float(probe.depth.mid_price)
    qty = max(1, round(a.notional / (mid * float(a.lot))))
    span = (tape[-1].exch_ts - tape[0].exch_ts) / 1e9
    print(
        f"{a.instrument} ({a.split}): {len(tape)} events over {span:.0f} s, reference "
        f"{a.ref_instrument}: {len(ref)} events, quote {qty} lots (~{a.notional:g}), "
        f"funding points {len(funding.points)}, loaded in {time.time() - t0:.0f} s"
    )
    scenarios = {
        "recorded": (None, None, int(a.order_ms * MS)),
        "near_ref5": (5 * MS, 5 * MS, 5 * MS),
        "near_ref50": (5 * MS, 50 * MS, 5 * MS),
    }
    chosen: dict[tuple[str, str], float] = {}
    if a.select_from is not None:
        for scen, hs in _choose(json.loads(a.select_from.read_text()), a.fee_bps).items():
            chosen[scen] = hs
    rows = []
    hdr = (
        f"{'scenario':<12}{'queue':<12}{'hs':>5} {'strategy':<9}{'fills':>6}{'orders/s':>9}"
        f"{'turnover':>11}"
        f"{'gross':>9}{'g bps':>7}{'net':>9}{'t':>6}{'net reb':>9}"
    )
    print(hdr)
    for scen in a.scenarios.split(","):
        hl_ns, ref_ns, order_ns = scenarios[scen]
        s_tape = tape if hl_ns is None else with_feed_latency(tape, hl_ns)
        s_ref = ref if ref_ns is None else with_feed_latency(ref, ref_ns)
        s_ref = clip(s_ref, 0, max(e.local_ts for e in s_tape))
        for qname, queue in QUEUES.items():
            for hs in (float(x) for x in a.half_spreads.split(",")):
                for name in ("cross",) if a.no_control else ("cross", "naive"):
                    bt = HftBacktest(
                        s_tape,
                        asset,
                        latency=ConstantLatency(order_ns, order_ns),
                        queue=queue,
                        exchange="partial",
                        fees=FeeModel(maker_bps=Decimal(0), taker_bps=Decimal(0)),
                        record_interval_ns=1_000 * MS,
                        funding=funding if funding.points else None,
                        refs={"ref": (ref_asset, s_ref)} if name == "cross" else None,
                    )
                    if name == "cross":
                        strat = CrossVenueMaker(
                            ref="ref", half_spread_bps=hs, qty_lots=qty, max_position=5 * qty,
                            skew_bps=hs, requote_ticks=a.requote_ticks,
                        )  # fmt: skip
                    else:
                        ticks = max(0.5, hs * 1e-4 * mid / float(a.tick))
                        strat = MarketMaker(
                            half_spread_ticks=ticks, qty_lots=qty, max_position=5 * qty,
                            interval_ns=100 * MS, skew_ticks_per_lot=ticks / (5 * qty),
                        )  # fmt: skip
                    strat(bt)
                    res = bt.finish()
                    st = res.stats
                    gross, turnover = float(st["pnl"]), float(st["traded_value"])
                    net = gross - turnover * a.fee_bps * 1e-4
                    t, nblocks = block_t(res, asset, a.fee_bps, int(a.block_min * 60e9))
                    pick = chosen.get(scen) == hs and qname == "risk_averse" and name == "cross"
                    row = {
                        "instrument": a.instrument, "split": a.split, "scenario": scen,
                        "queue": qname, "half_spread_bps": hs, "strategy": name,
                        "fills": st["num_fills"], "taker_fills": st["taker_fills"],
                        "orders": st["orders_submitted"],
                        "cancels": st["orders_by_status"].get("canceled", 0),
                        "turnover": turnover, "gross": gross, "net": net,
                        "net_rebate": gross - turnover * a.rebate_bps * 1e-4,
                        "funding": float(st["funding_pnl"]), "t": t, "blocks": nblocks,
                        "max_pos_lots": st["max_abs_position_lots"], "qty": qty,
                        "span_s": span, "selected": pick,
                    }  # fmt: skip
                    rows.append(row)
                    gb = gross / turnover * 1e4 if turnover else 0.0
                    print(
                        f"{scen:<12}{qname:<12}{hs:>5g} {name:<9}{st['num_fills']:>6}"
                        f"{st['orders_submitted'] / span:>9.2f}"
                        f"{turnover:>11.0f}{gross:>9.2f}{gb:>7.2f}{net:>9.2f}{t:>6.1f}"
                        f"{row['net_rebate']:>9.2f}{'  <- chosen in-sample' if pick else ''}",
                        flush=True,
                    )
    if a.out is not None:
        a.out.write_text(json.dumps(rows, indent=1))


def _choose(rows: list[dict], fee_bps: float) -> dict[str, float]:
    """Per scenario, the half spread with the best first-half net under the risk-averse queue."""
    best: dict[str, tuple[float, float]] = {}
    for r in rows:
        if r["strategy"] != "cross" or r["queue"] != "risk_averse":
            continue
        net = r["gross"] - r["turnover"] * fee_bps * 1e-4
        if r["scenario"] not in best or net > best[r["scenario"]][0]:
            best[r["scenario"]] = (net, r["half_spread_bps"])
    return {k: v[1] for k, v in best.items()}


def _read(path: Path):
    from vietquant.runtime.replay import read_jsonl

    files = sorted([*path.rglob("funding__*.jsonl"), *path.rglob("funding__*.jsonl.gz")])
    for f in files:
        yield from read_jsonl(f)


if __name__ == "__main__":
    main()
