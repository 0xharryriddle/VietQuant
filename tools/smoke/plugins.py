"""Installed example plugin distribution: discovery and use through the installed CLI.

Needs ``examples/plugin_package`` installed next to the vietquant wheel.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED = {
    "strategy": "donchian_breakout",
    "data source": "random_walk",
    "cost model": "tiered_commission",
    "slippage model": "half_spread",
    "market maker": "inventory_skew",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"plugins smoke: {message}")


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    cli = Path(sys.executable).with_name("vietquant")
    return subprocess.run([str(cli), *args], capture_output=True, text=True, timeout=300)


def main() -> None:
    listing = _cli("plugins", "--json")
    _require(listing.returncode == 0, f"plugins exited {listing.returncode}: {listing.stderr}")
    rows = json.loads(listing.stdout)
    by_kind = {row["kind"]: row for row in rows if row["source"] == "vietquant-example-plugins"}
    _require(set(by_kind) == set(EXPECTED), f"unexpected plugin kinds {sorted(by_kind)}")
    for kind, name in EXPECTED.items():
        row = by_kind[kind]
        _require(row["name"] == name and row["status"] == "ok", f"{kind} {name} not ok: {row}")
    _require(all(row["status"] == "ok" for row in rows), "a plugin reported an error")

    backtest = {
        "title": "plugin smoke",
        "data": {
            "source": {
                "name": "random_walk",
                "params": {"symbols": ["AAA", "BBB"], "periods": 200, "seed": 3},
            }
        },
        "strategy": {"name": "donchian_breakout", "params": {"entry": 20, "exit": 10}},
        "costs": {
            "model": "tiered_commission",
            "params": {"small_bps": "10", "large_bps": "5", "threshold": "50000"},
        },
        "slippage": {"model": "half_spread", "params": {"spread_bps": "8"}},
    }
    book = {
        "duration_s": 5,
        "seed": 3,
        "depth": 5,
        "agent": {"type": "inventory_skew", "params": {"half_spread_ticks": 2}},
    }
    with tempfile.TemporaryDirectory() as scratch:
        backtest_path = Path(scratch) / "backtest.json"
        book_path = Path(scratch) / "book.json"
        backtest_path.write_text(json.dumps(backtest), encoding="utf-8")
        book_path.write_text(json.dumps(book), encoding="utf-8")

        run = _cli("lab", "backtest", str(backtest_path))
        _require(run.returncode == 0 and not run.stderr, f"backtest failed: {run.stderr}")
        summary = json.loads(run.stdout)
        _require(summary["performance"]["periods"] == 199, "plugin backtest period count")

        made = _cli("lab", "book", str(book_path))
        _require(made.returncode == 0 and not made.stderr, f"book failed: {made.stderr}")
        metrics = {metric["key"]: metric["value"] for metric in json.loads(made.stdout)["metrics"]}
        _require(metrics.get("trades", 0) > 0, "plugin market maker book produced no trades")

        broken = dict(backtest, strategy={"name": "donchian_breakout", "params": {"entry": 3}})
        backtest_path.write_text(json.dumps(broken), encoding="utf-8")
        refused = _cli("lab", "backtest", str(backtest_path))
        _require(refused.returncode == 2 and not refused.stdout, "invalid plugin params accepted")
    print("Wheel example plugins: discovery, backtest and order-book agent: OK")


if __name__ == "__main__":
    main()
