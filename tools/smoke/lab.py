"""Exercise the installed lab layer from a clean wheel, outside the source tree.

Run with the clean-install interpreter in isolated mode (``python -I``) and the project
root as the only argument; every import must resolve to the installed wheel.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

LAB_MODULES = (
    "vietquant.analytics",
    "vietquant.backtest.engine",
    "vietquant.backtest.execution",
    "vietquant.backtest.portfolio",
    "vietquant.backtest.strategy",
    "vietquant.cli.lab",
    "vietquant.core.domain",
    "vietquant.data.bars",
    "vietquant.lab",
    "vietquant.app.server",
    "vietquant.market.book",
    "vietquant.market.flow",
    "vietquant.market.micro",
    "vietquant.plugins",
    "vietquant.rl.market_making",
    "vietquant.viz.dashboard",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"lab wheel smoke: {message}")


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    cli = Path(sys.executable).with_name("vietquant")
    return subprocess.run([str(cli), *args], capture_output=True, text=True, timeout=300)


def main() -> None:
    root = Path(sys.argv[1])
    prefix = Path(sys.prefix).resolve()
    for name in LAB_MODULES:
        module = importlib.import_module(name)
        _require(Path(module.__file__).resolve().is_relative_to(prefix), f"{name} not installed")
    from vietquant.viz import dashboard

    for asset in ("dashboard.js", "dashboard.css"):
        _require((Path(dashboard.__file__).parent / "assets" / asset).is_file(), f"{asset} missing")

    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        demo = _cli("lab", "demo", "--out", str(out / "demo"))
        _require(demo.returncode == 0 and not demo.stderr, f"demo failed: {demo.stderr}")
        pages = sorted(path.name for path in (out / "demo").glob("*.html"))
        expected = [
            "backtest-momentum.html",
            "backtest-trend.html",
            "dataset.html",
            "index.html",
            "orderbook.html",
        ]
        _require(pages == expected, f"unexpected demo pages {pages}")
        for page in pages:
            html = (out / "demo" / page).read_text(encoding="utf-8")
            _require("<script src=" not in html and "https://" not in html, f"{page} not offline")

        csv_run = _cli("lab", "backtest", str(root / "examples/lab/backtest_csv.json"))
        _require(csv_run.returncode == 0, f"csv backtest failed: {csv_run.stderr}")
        summary = json.loads(csv_run.stdout)
        _require(summary["performance"]["periods"] == 503, "csv backtest period count")

        refused = _cli("lab", "backtest", str(root / "examples/lab/orderbook.json"))
        _require(refused.returncode == 2 and not refused.stdout, "invalid config accepted")

    from vietquant.localtool.dispatch import invoke_local_tool

    book = invoke_local_tool(
        {"method": "lab_orderbook", "params": {"duration_s": 5, "seed": 3, "depth": 5}}
    )
    trades = next(m["value"] for m in book["metrics"] if m["key"] == "trades")
    _require(trades > 0, "tool order book produced no trades")

    from vietquant.app import AppServer
    from vietquant.market.spec import book_spec

    with tempfile.TemporaryDirectory() as workspace:
        server = AppServer(
            port=0,
            workspace=Path(workspace),
            live=(book_spec({"duration_s": 5}), 1000.0),
            max_frames=3,
        ).start()
        try:
            with urllib.request.urlopen(server.url + "api/live", timeout=30) as response:
                events = response.read().decode().strip().split("\n\n")
            with urllib.request.urlopen(server.url + "live", timeout=30) as response:
                _require(b"api/live" in response.read(), "live page")
        finally:
            server.shutdown()
    _require(len(events) == 4 and events[0].startswith("event: meta"), "live stream framing")
    print("Wheel lab: demo dashboards, CSV backtest, refusal, tool and live stream: OK")


if __name__ == "__main__":
    main()
