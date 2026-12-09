"""Verify a recorded ``cross_venue_maker`` paper session three ways.

1. **Audit.**  :func:`vietquant.runtime.audit.audit_recording` checks every order, fill,
   position and account event of the recording against the invariants listed there (lifecycle,
   fills inside limits and backed by a market event at their venue time, maker liquidity, fees
   equal to the venue's schedule, positions equal to the sum of fills and inside the risk limit,
   order rate, reference age, cash).
2. **Replay.**  The recorded market data (books, trades, quotes) is replayed through the same
   node config in ``backtest`` mode: same strategies, venue models and risk limits, with the
   simulated clock instead of the wall clock.  The replay is recorded and audited as well, and its
   orders, fills and P&L are set against the paper session's.
3. **Tick simulator.**  :class:`vietquant.hft.strategies.CrossVenueMaker` runs on the same
   recording in :class:`~vietquant.hft.engine.HftBacktest` with the matching parameters and the
   risk-averse queue, the setup of ``examples/hft/cross_venue_grid.py``.

    python examples/live/verify_paper_session.py examples/live/paper_cross_venue_maker.json \\
        --recording runs/recordings/paper_cross_venue --out verify.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.hft import data as hd
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.engine import HftBacktest
from vietquant.hft.latency import ConstantLatency
from vietquant.hft.reference import ref_from_runtime
from vietquant.hft.strategies import CrossVenueMaker
from vietquant.runtime.audit import audit_recording
from vietquant.runtime.node import TradingNode
from vietquant.runtime.replay import merge_events

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_cross_venue import provider_rules  # noqa: E402

MARKET_KINDS = ("book", "book_delta", "quote", "trade")


def market_files(recording: Path) -> list[Path]:
    return sorted(
        p
        for p in recording.rglob("*.jsonl*")
        if p.name.split("__", 1)[0] in MARKET_KINDS and "__" in p.name
    )


def instrument_files(recording: Path, instrument: str, kinds: tuple[str, ...]) -> list[Path]:
    tag = instrument.replace(":", "_")
    return sorted(
        p
        for p in recording.rglob("*.jsonl*")
        if "__" in p.name
        and p.name.split("__", 1)[0] in kinds
        and p.name.split("__", 1)[1].split(".")[0] == tag
    )


def audit(
    paths: list[Path], config: dict[str, Any], rules: dict, fill_window_s: float
) -> dict[str, Any]:
    strategies = config["strategies"]
    risk = config.get("risk", {})
    report = audit_recording(
        paths,
        rules=rules,
        initial_cash=Decimal(config.get("account", {}).get("initial_cash", "100000")),
        max_position={k: Decimal(v) for k, v in risk.get("max_position_by_instrument", {}).items()},
        max_orders_per_second=risk.get("max_orders_per_second"),
        expect_maker=True,
        references={s["params"]["instrument"]: s["params"]["reference"] for s in strategies},
        max_ref_age_s=5.0,
        fill_window_s=fill_window_s,
    )
    print(report.format_text(), flush=True)
    return report.to_dict()


def replay(config: dict[str, Any], recording: Path, rules: dict, out_dir: Path) -> dict:
    cfg = json.loads(json.dumps(config))
    cfg["mode"] = "backtest"
    cfg["venue"] = {**cfg["venue"], "type": "sim"}
    cfg.pop("feeds", None)
    cfg["replay"] = {"files": [str(p) for p in market_files(recording)]}
    cfg["record"] = {"dir": str(out_dir), "gzip": True, "kinds": ["order", "fill", "position",
                                                                   "account", "log"]}  # fmt: skip
    cfg["run"] = {"cancel_on_shutdown": True}
    node = TradingNode(cfg, rules=rules)
    result = node.run()
    summary = result.summary()
    return {k: summary[k] for k in ("events", "orders", "order_states", "fills", "fees")}


def tick_sim(config: dict[str, Any], recording: Path, rules: dict) -> dict[str, Any]:
    venue = config["venue"]
    latency = venue.get("latency", {})
    entry = int(latency.get("entry_ns", venue.get("latency_ns", 0)))
    response = int(latency.get("response_ns", venue.get("response_latency_ns", 0)))
    out: dict[str, Any] = {}
    for entry_cfg in config["strategies"]:
        p = entry_cfg["params"]
        traded, ref = p["instrument"], p["reference"]
        r, rr = rules[traded], rules[ref]
        traded_files = instrument_files(recording, traded, ("book", "book_delta", "trade"))
        ref_files = instrument_files(recording, ref, ("quote",))
        asset = HftAsset(symbol=traded, tick_size=tick_at(r, traded_files), lot_size=r.lot_size)
        ref_asset = HftAsset(symbol=ref, tick_size=tick_at(rr, ref_files), lot_size=rr.lot_size)
        tape = hd.events_from_runtime(merge_events(*traded_files), asset, instrument=traded)
        ref_events = ref_from_runtime(merge_events(*ref_files), ref_asset, instrument=ref)
        bt = HftBacktest(
            tape,
            asset,
            latency=ConstantLatency(entry, response),
            queue=venue.get("queue", "risk_averse"),
            exchange="partial",
            fees=FeeModel(
                maker_bps=r.fees.maker_bps or Decimal(0), taker_bps=r.fees.commission_bps
            ),
            record_interval_ns=1_000_000_000,
            refs={"ref": (ref_asset, ref_events)},
        )
        qty = int(Decimal(p["quote_size"]) / r.lot_size)
        hs = float(p.get("half_spread_bps", 2))
        CrossVenueMaker(
            ref="ref",
            half_spread_bps=hs,
            qty_lots=qty,
            max_position=int(Decimal(p["max_position"]) / r.lot_size),
            skew_bps=float(p.get("skew_bps", hs)),
            requote_ticks=int(p.get("requote_ticks", 1)),
        )(bt)
        st = bt.finish().stats
        out[traded] = {
            "events": len(tape),
            "orders": st["orders_submitted"],
            "fills": st["num_fills"],
            "taker_fills": st["taker_fills"],
            "turnover": float(st["traded_value"]),
            "fees": float(st["fees"]),
            "net_pnl": float(st["pnl"]),
        }
        print(f"tick simulator {traded}: {out[traded]}", flush=True)
    return out


def tick_at(rules, files: list[Path]) -> Decimal:  # noqa: ANN001
    """The tick simulator needs one flat tick: the ladder's tick at the first recorded price."""
    for event in merge_events(*files):
        price = getattr(event, "price", None) or getattr(event, "bid", None)
        if price is None and getattr(event, "bids", None):
            price = event.bids[0].price
        if price is not None:
            return rules.ticks.tick(price)
    raise SystemExit(f"no prices in {files}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--fill-window",
        type=float,
        default=0.25,
        help="seconds between a market event and the paper venue's fill stamp (audit only)",
    )
    parser.add_argument("--skip", default="", help="comma list of audit,replay,tick to skip")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    skip = set(filter(None, args.skip.split(",")))
    instruments = sorted({n for s in config["strategies"] for n in s.get("instruments", [])})
    rules = provider_rules(instruments)
    report: dict[str, Any] = {}
    t0 = time.time()
    if "audit" not in skip:
        print("== audit of the paper session", flush=True)
        report["paper_audit"] = audit([args.recording], config, rules, args.fill_window)
    if "replay" not in skip:
        print("== replay of the recorded market data in backtest mode", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "replay"
            report["replay"] = replay(config, args.recording, rules, out_dir)
            print(report["replay"], flush=True)
            files = [*market_files(args.recording), out_dir]
            report["replay_audit"] = audit(files, config, rules, 0.0)
    if "tick" not in skip:
        print("== tick simulator on the same recording", flush=True)
        report["tick_simulator"] = tick_sim(config, args.recording, rules)
    report["elapsed_s"] = round(time.time() - t0, 1)
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
