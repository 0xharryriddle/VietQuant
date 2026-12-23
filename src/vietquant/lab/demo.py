"""The bundled demo dashboards."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.lab.book import run_book
from vietquant.lab.dataset import dataset_payload
from vietquant.lab.run import run_backtest_config
from vietquant.market.payload import book_payload
from vietquant.market.spec import book_spec
from vietquant.viz.provenance import attach_data_provenance

# --------------------------------------------------------------------------- demo suite


DEMO_BACKTESTS: dict[str, dict[str, Any]] = {
    "momentum": {
        "title": "Cross-sectional momentum · synthetic equities",
        "data": {
            "synthetic": {
                "symbols": [f"EQ{i:02d}" for i in range(1, 13)],
                "periods": 1260,
                "seed": 7,
                "start": "2019-01-02T00:00:00Z",
            }
        },
        "strategy": {
            "name": "xs_momentum",
            "params": {"lookback": 126, "skip": 21, "top": 3, "rebalance_every": 21},
        },
        "account": {"initial_cash": "1000000"},
        "costs": {"commission_bps": "3", "sell_tax_bps": "10"},
        "slippage": {"model": "sqrt_impact", "coefficient": "0.1"},
        "execution": {"max_participation": "0.05"},
        "analysis": {"factor": {"type": "momentum", "lookback": 126, "skip": 21, "horizon": 21}},
        "sweep": {
            "x": {"param": "lookback", "values": [42, 63, 126, 189, 252]},
            "y": {"param": "top", "values": [2, 3, 4, 6]},
            "metric": "sharpe",
        },
    },
    "trend": {
        "title": "SMA crossover trend · synthetic equities",
        "data": {
            "synthetic": {"symbols": ["IDX", "TECH", "BANK", "ENERGY"], "periods": 1260, "seed": 11}
        },
        "strategy": {"name": "sma_crossover", "params": {"fast": 20, "slow": 100}},
        "costs": {"commission_bps": "5"},
        "slippage": {"model": "fixed_bps", "bps": "2"},
        "benchmark": "IDX",
        "analysis": {"factor": {"type": "momentum", "lookback": 60, "skip": 5, "horizon": 10}},
        "sweep": {
            "x": {"param": "fast", "values": [5, 10, 20, 40]},
            "y": {"param": "slow", "values": [60, 100, 150, 200]},
            "metric": "sharpe",
        },
    },
}

DEMO_BOOK: dict[str, Any] = {
    "title": "Synthetic perpetual · Hawkes order flow + Avellaneda–Stoikov maker",
    "instrument": {"symbol": "SIM-PERP", "asset_class": "perpetual", "tick_size": "0.01"},
    "duration_s": 180,
    "seed": 42,
    "snapshot_interval_ms": 100,
    "depth": 25,
    "agent": {"type": "avellaneda_stoikov"},
}


def demo_dataset_payload() -> dict[str, Any]:
    """A synthetic universe with deliberate flaws (gaps, zero volume, a spike, a stale run)."""
    from vietquant.data.inspect import inspect_bars

    seed = 21
    _, bars = synthetic_universe(
        ["VNA", "VNB", "VNC", "VND", "VNE"],
        start=datetime(2021, 1, 4, tzinfo=UTC),
        periods=520,
        seed=seed,
    )
    by_symbol: dict[str, list[Any]] = {}
    for bar in sorted(bars, key=lambda b: (b.symbol, b.ts_ns)):
        by_symbol.setdefault(bar.symbol, []).append(bar)
    by_symbol["VNB"] = by_symbol["VNB"][:200] + by_symbol["VNB"][215:400] + by_symbol["VNB"][405:]
    for index in (100, 230):
        by_symbol["VNC"][index] = replace(by_symbol["VNC"][index], volume=Decimal(0))
    spike = by_symbol["VND"][300]
    by_symbol["VND"][300] = replace(
        spike, close=spike.close * Decimal("1.6"), high=spike.high * Decimal("1.6")
    )
    for index in range(60, 72):
        flat = by_symbol["VNE"][index - 1].close
        by_symbol["VNE"][index] = replace(
            by_symbol["VNE"][index], open=flat, high=flat, low=flat, close=flat
        )
    data = MarketData.from_bars([bar for series in by_symbol.values() for bar in series])
    title = "Data quality · synthetic universe with flaws"
    payload = dataset_payload(inspect_bars(data), data, title=title)
    return attach_data_provenance(payload, {"source": "synthetic", "seed": seed})


def run_demo(out_dir: Path) -> list[dict[str, str]]:
    """Write the demo dashboards and an index page; return the index entries."""
    from vietquant.viz import render_index, write_dashboard

    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for slug, config in DEMO_BACKTESTS.items():
        run = run_backtest_config(config)
        path = write_dashboard(run.payload, out_dir / f"backtest-{slug}.html")
        entries.append(
            {
                "title": run.payload["title"],
                "href": path.name,
                "kind": "backtest",
                "description": run.payload["subtitle"],
            }
        )
    spec = book_spec(DEMO_BOOK)
    payload = book_payload(spec, run_book(spec))
    attach_data_provenance(payload, {"source": "synthetic", "seed": spec.seed})
    path = write_dashboard(payload, out_dir / "orderbook.html")
    entries.append(
        {
            "title": payload["title"],
            "href": path.name,
            "kind": "orderbook",
            "description": payload["subtitle"],
        }
    )
    data_payload = demo_dataset_payload()
    path = write_dashboard(data_payload, out_dir / "dataset.html")
    entries.append(
        {
            "title": data_payload["title"],
            "href": path.name,
            "kind": "dataset",
            "description": data_payload["subtitle"],
        }
    )
    (out_dir / "index.html").write_text(
        render_index(entries, title="VietQuant Lab"), encoding="utf-8"
    )
    return entries
