"""Data-kit surface that must work from a clean wheel with no optional extra installed.

Run with the clean-install interpreter in isolated mode (``python -I``) and the project
root as the only argument.  Covers ``vietquant data inspect`` on CSV (exit codes), the
stdlib ``vietquant.features`` toolkit on synthetic bars, the SVG and notebook helpers, and
``vietquant regime study`` on the example config.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

DIRTY_KINDS = {"duplicate", "invalid_ohlc", "zero_volume", "gap"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"kit stdlib smoke: {message}")


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    cli = Path(sys.executable).with_name("vietquant")
    return subprocess.run([str(cli), *args], capture_output=True, text=True, timeout=300)


class _Tags(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: object) -> None:
        self.tags.append(tag)


def _inspect_cli(root: Path) -> None:
    data = root / "examples/data"
    clean = _cli("data", "inspect", str(data / "bars_clean.csv"), "--json")
    _require(clean.returncode == 0, f"clean bars exit {clean.returncode}: {clean.stderr}")
    _require(json.loads(clean.stdout)["summary"]["ok"] is True, "clean bars not ok")

    dirty = _cli("data", "inspect", str(data / "bars_dirty.csv"), "--json")
    _require(dirty.returncode == 1, f"dirty bars exit {dirty.returncode}: {dirty.stderr}")
    counts = json.loads(dirty.stdout)["summary"]["issues"]
    found = {kind for kind, count in counts.items() if count}
    _require(found == DIRTY_KINDS, f"dirty bars issue kinds {sorted(found)}")

    text = _cli("data", "inspect", str(data / "bars_dirty.csv"))
    _require(text.returncode == 1 and "issues:" in text.stdout, "text report or exit code")

    missing = _cli("data", "inspect", str(data / "no_such_file.csv"))
    _require(missing.returncode == 2 and not missing.stdout, "unreadable input must exit 2")


def _features() -> None:
    from vietquant import (
        MarketData,
        compute_features,
        factor_report,
        synthetic_universe,
        train_test_split_time,
    )

    symbols = [f"EQ{i:02d}" for i in range(8)]
    _, bars = synthetic_universe(
        symbols, start=datetime(2020, 1, 1, tzinfo=UTC), periods=300, seed=5
    )
    data = MarketData.from_bars(bars)
    panel = compute_features(
        data, ["momentum:20:5", "rsi:14", "realized_volatility:21"], horizons=(5,)
    )
    _require(len(panel) == 8 * 300, f"panel rows {len(panel)}")
    for column in (
        "symbol",
        "ts",
        "momentum_20_5",
        "rsi_14",
        "realized_volatility_21",
        "fwd_ret_5",
    ):
        _require(column in panel, f"panel column {column} missing")
    report = factor_report(panel, "momentum_20_5", horizons=(5,), quantiles=3)
    _require(len(report.ic_summary) == 1, "factor report IC summary")
    train, test = train_test_split_time(panel, test_size=0.25, gap=5)
    _require(
        max(train["ts"]) < min(test["ts"]) and len(train) and len(test), "time split not ordered"
    )


def _svg_and_notebook(root: Path) -> None:
    from vietquant import lab
    from vietquant.viz import svg
    from vietquant.viz.notebook import show

    chart = svg.line_chart({"a": [1.0, 2.0, 1.5, 3.0]}, title='Q&A "<test>"')
    ET.fromstring(chart.svg)
    _require("&lt;test&gt;" in chart.svg, "svg title not escaped")
    ET.fromstring(svg.histogram([0.1, 0.4, 0.2, 0.9, 0.5], bins=4).svg)

    config_dir = root / "examples/lab"
    config = json.loads((config_dir / "backtest_csv.json").read_text(encoding="utf-8"))
    run = lab.run_backtest_config(config, base_dir=config_dir)
    page = svg.tearsheet(run)
    parser = _Tags()
    parser.feed(page)
    _require(parser.tags.count("svg") >= 2 and "script" not in parser.tags, "tearsheet shape")
    for block in re.findall(r"<svg\b.*?</svg>", page, flags=re.DOTALL):
        ET.fromstring(block)

    view = show(run.payload, height=400)
    _require(view._repr_html_().startswith("<iframe srcdoc="), "notebook iframe")
    _require('sandbox="allow-scripts"' in view._repr_html_(), "notebook sandbox")


def _regime_study(root: Path) -> None:
    study = _cli("regime", "study", str(root / "examples/lab/regime_study.json"), "--json")
    _require(study.returncode == 0, f"regime study exit {study.returncode}: {study.stderr}")
    summary = json.loads(study.stdout)
    _require(summary["acf"]["look_ahead"] is False, "causal ACF flagged as look-ahead")
    _require(summary["hmm"]["look_ahead"] is False, "filtered HMM flagged as look-ahead")
    regimes = summary["regimes"]
    _require(
        regimes["n_switches"] < regimes["n_switches_single_threshold"],
        "hysteresis must switch less than a single threshold",
    )


def _rl(root: Path) -> None:
    for env_id in ("Trading", "Portfolio", "Execution", "MarketMaking"):
        check = _cli("rl", "check", f"vietquant/{env_id}-v0")
        _require(check.returncode == 0, f"rl check {env_id}: {check.stderr}")
    run = _cli("rl", "run", str(root / "examples/lab/rl_portfolio.json"), "--json")
    _require(run.returncode == 0, f"rl run exit {run.returncode}: {run.stderr}")
    summary = json.loads(run.stdout)
    _require(summary["env"]["id"] == "vietquant/Portfolio-v0", "rl summary environment")
    _require(summary["test"]["reference"] in summary["test"]["policies"], "rl reference policy")
    _require("gymnasium" not in sys.modules and "numpy" not in sys.modules, "optional import")


def main() -> None:
    root = Path(sys.argv[1])
    _inspect_cli(root)
    _features()
    _svg_and_notebook(root)
    _regime_study(root)
    _rl(root)
    print(
        "Wheel data kit (stdlib): CSV inspect exit codes, features, SVG, notebook, "
        "regime study and RL environments: OK"
    )


if __name__ == "__main__":
    main()
