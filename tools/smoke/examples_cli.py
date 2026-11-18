"""Installed CLI over the bundled synthetic example files."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]

expected = {
    "backtest": ("synthetic_backtest.json", lambda report: report["economic_pnl"] == "-36"),
    "simulate": (
        "synthetic_scenario.json",
        lambda report: (
            report["cash"] == "799" and report["accounting"]["economic_pnl_after_fees"] == "9"
        ),
    ),
    "stream-replay": ("synthetic_stream.json", lambda report: report["events"][2]["value"] is None),
    "stream-episode": (
        "synthetic_stream_episode.json",
        lambda report: (
            report["trusted_sequences"] == [1, 2]
            and report["halt"]["state"] == "sequence_gap"
            and report["episode"]["steps"][-1]["info"]["economic_pnl"] == "1"
        ),
    ),
    "episode": (
        "synthetic_episode.json",
        lambda report: report["steps"][-1]["info"]["economic_pnl"] == "18",
    ),
    "folds": ("synthetic_folds.json", lambda report: len(report["folds"][0]["purged"]) == 1),
}
cost_report = json.loads(
    subprocess.run(
        [
            str(cli),
            "sensitivity",
            str(root / "examples/synthetic_backtest.json"),
            "--cost",
            "1:0",
            "--cost",
            "1:0.5",
            "--cost",
            "2:0.5",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if [Decimal(case["economic_pnl"]) for case in cost_report["cases"]] != [
    Decimal("-36"),
    Decimal("-38"),
    Decimal("-40"),
]:
    raise SystemExit("wheel cost sensitivity results mismatch")
duplicate_cost = subprocess.run(
    [
        str(cli),
        "sensitivity",
        str(root / "examples/synthetic_backtest.json"),
        "--cost",
        "1:0",
        "--cost",
        "1.0:0.0",
    ],
    capture_output=True,
    text=True,
)
if duplicate_cost.returncode != 2 or duplicate_cost.stdout:
    raise SystemExit("wheel cost sensitivity accepted duplicate cases")
for command, (name, predicate) in expected.items():
    run = subprocess.run(
        [str(cli), command, str(root / "examples" / name)],
        capture_output=True,
        text=True,
        check=True,
    )
    if not predicate(json.loads(run.stdout)):
        raise SystemExit(f"wheel {command} CLI produced incorrect output")
