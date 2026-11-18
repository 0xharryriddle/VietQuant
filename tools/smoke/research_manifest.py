"""Installed research CLI, content-pinned manifest and tool parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]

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
if (
    research_report["train"][0]["observations"][-1]["revision"] != "r1"
    or research_report["test"][0]["observations"][-1]["revision"] != "r2"
):
    raise SystemExit("wheel research CLI failed decision-time revision control")
manifest_file = root / "examples/synthetic_research_manifest.json"
manifest = json.loads(manifest_file.read_text())
csv_path = root / "examples/synthetic_temporal.csv"
manifest_command = [str(cli), "research-run", str(manifest_file), str(csv_path)]
report = json.loads(
    subprocess.run(manifest_command, capture_output=True, text=True, check=True).stdout
)
if (
    report["train"][0]["observations"][-1]["revision"] != "r1"
    or report["test"][0]["observations"][-1]["revision"] != "r2"
):
    raise SystemExit("wheel manifest did not reconstruct expected revisions")
resolved = Path("resolved-research-manifest.json")
resolved.write_text(json.dumps(report["run_request"]))
repeat = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(resolved), str(csv_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
tool_request = {
    "method": "research_from_manifest",
    "params": {"manifest": manifest, "csv": csv_path.read_text()},
}
tool = subprocess.run(
    [str(cli), "tool"], input=json.dumps(tool_request), capture_output=True, text=True, check=True
)
changed = Path("manifest-changed-input.csv")
changed.write_bytes(csv_path.read_bytes() + b"\n")
denied = subprocess.run(
    [str(cli), "research-run", str(manifest_file), str(changed)], capture_output=True, text=True
)
if (
    report != repeat
    or json.loads(tool.stdout) != {"ok": True, "result": report}
    or denied.returncode != 2
    or denied.stdout
):
    raise SystemExit("wheel research manifest parity, rerun or mismatch rejection failed")
print("Wheel content-pinned research manifest: OK")
