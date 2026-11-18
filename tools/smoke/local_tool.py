"""Installed local tool versus research CLI parity and example adapter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]
research = subprocess.run(
    [
        str(cli),
        "research",
        str(root / "examples/synthetic_temporal.csv"),
        *common,
        "--at",
        "2025-01-06T00:00:00Z",
        "--at",
        "2025-01-08T00:00:00Z",
        "--test-size",
        "1",
    ],
    capture_output=True,
    text=True,
    check=True,
)
research_report = json.loads(research.stdout)

request = {
    "method": "research",
    "params": {
        "series": {"kind": "series", "namespace": "synthetic", "name": "CPI", "version": "v1"},
        "csv": (root / "examples/synthetic_temporal.csv").read_text(encoding="utf-8"),
        "decisions": ["2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"],
        "test_size": 1,
    },
}
tool = subprocess.run(
    [str(cli), "tool"], input=json.dumps(request), capture_output=True, text=True, check=True
)
expected_report = dict(research_report)
expected_report.pop("input")
if json.loads(tool.stdout) != {"ok": True, "result": expected_report}:
    raise SystemExit("wheel tool research and research CLI do not match")
denied = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "submit_order", "params": {}}),
    capture_output=True,
    text=True,
)
if denied.returncode != 2 or json.loads(denied.stdout).get("ok") is not False:
    raise SystemExit("wheel local tool did not refuse unsupported live operation")
external = subprocess.run(
    [sys.executable, "-I", str(root / "examples/custom_temporal_adapter.py")],
    capture_output=True,
    text=True,
    check=True,
)
if json.loads(external.stdout)["test"][0]["observations"][0]["value"] != "100":
    raise SystemExit("wheel external adapter example failed")
print("Wheel local tool parity, refusal and external adapter example: OK")
