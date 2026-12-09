"""Paper-trade ``cross_venue_maker`` with the venues' own rules (tick, lot, maker/taker fees).

A JSON node config names a market profile, not provider rules, so this script reads each
traded instrument's rules from the keyless public API (Hyperliquid ``meta``, Binance USD-M
``exchangeInfo``), builds the node with them and runs it on the live feeds.  Fills are
simulated by the paper venue; nothing is sent to an exchange.  With ``--out`` the run summary
(orders, fills, P&L, every strategy's counters) is written as JSON.

    python examples/live/paper_cross_venue.py examples/live/paper_cross_venue_maker.json \\
        --duration 120 --record-dir /tmp/xv-paper --out /tmp/xv-paper/summary.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from vietquant.adapters.binance_usdm import BinanceUsdmData
from vietquant.adapters.hyperliquid import HyperliquidData
from vietquant.markets.base import MarketRules
from vietquant.runtime.events import split_instrument
from vietquant.runtime.node import TradingNode


def provider_rules(instruments: list[str]) -> dict[str, MarketRules]:
    """Rules of each ``HYPERLIQUID:*`` and ``BINANCE_USDM:*`` instrument from the public API."""
    sources: dict[str, Any] = {}
    out: dict[str, MarketRules] = {}
    for instrument in instruments:
        venue, symbol = split_instrument(instrument)
        if venue not in sources:
            if venue == "HYPERLIQUID":
                sources[venue] = HyperliquidData()
            elif venue == "BINANCE_USDM":
                sources[venue] = BinanceUsdmData()
            else:
                raise SystemExit(f"no provider rules for venue {venue!r}")
        out[instrument] = sources[venue].rules(symbol)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--duration", type=float, help="seconds (overrides run.duration_s)")
    parser.add_argument("--record-dir", type=Path, help="overrides record.dir")
    parser.add_argument("--out", type=Path, help="write the run summary here as JSON")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.duration is not None:
        config["run"] = {**config.get("run", {}), "duration_s": args.duration}
    if args.record_dir is not None:
        config["record"] = {**config.get("record", {}), "dir": str(args.record_dir.resolve())}
    instruments = sorted(
        {name for entry in config["strategies"] for name in entry.get("instruments", [])}
    )
    rules = provider_rules(instruments)
    node = TradingNode(config, rules=rules, base_dir=args.config.parent)
    result = asyncio.run(node.run_live())
    summary = result.summary()
    summary["rules"] = {
        name: {
            "tick_steps": [[str(bound), str(tick)] for bound, tick in r.ticks.steps],
            "lot": str(r.lot_size),
            "taker_bps": str(r.fees.commission_bps),
            "maker_bps": str(r.fees.maker_bps),
        }
        for name, r in rules.items()
    }
    summary["strategies"] = {
        s.id: {
            key: getattr(s, key)
            for key in ("quotes_sent", "replaced", "stale_pulls", "fills", "rejected")
            if hasattr(s, key)
        }
        for s in node.runtime.strategies
    }
    text = json.dumps(summary, indent=2, default=str)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
