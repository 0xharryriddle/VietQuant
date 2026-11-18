"""Installed quality-policy admission and denial."""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from vietquant import QualityPolicyError, ResourceRef, load_temporal_csv, research_run

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]

database = Path("quality-policy-smoke.sqlite")
subprocess.run(
    [str(cli), "store-init", str(database), "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
first = json.loads(
    subprocess.run(
        [
            str(cli),
            "store-put",
            str(database),
            str(root / "examples/synthetic_temporal.csv"),
            *common,
            "--retain-local",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
quality_policy = root / "examples/synthetic_quality_policy.json"
research_opts = [
    "--at",
    "2025-01-06T00:00:00Z",
    "--at",
    "2025-01-08T00:00:00Z",
    "--test-size",
    "1",
    "--quality-policy",
    str(quality_policy),
]
accepted = json.loads(
    subprocess.run(
        [
            str(cli),
            "research",
            str(root / "examples/synthetic_temporal.csv"),
            *common,
            *research_opts,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
accepted_stored = json.loads(
    subprocess.run(
        [str(cli), "store-research", str(database), first["snapshot_id"], *research_opts],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
quality_bad = Path("quality-outlier.csv")
quality_bad.write_text(
    (root / "examples/synthetic_temporal.csv").read_text().replace(",103.25\n", ",999\n")
)
denied = subprocess.run(
    [str(cli), "research", str(quality_bad), *common, *research_opts],
    capture_output=True,
    text=True,
)
denied_put = subprocess.run(
    [
        str(cli),
        "store-put",
        str(database),
        str(quality_bad),
        *common,
        "--retain-local",
        "--quality-policy",
        str(quality_policy),
    ],
    capture_output=True,
    text=True,
)
diagnostic = subprocess.run(
    [str(cli), "quality", str(quality_bad), *common, "--quality-policy", str(quality_policy)],
    capture_output=True,
    text=True,
)

with sqlite3.connect(database) as connection:
    count_after_denial = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
if (
    accepted["quality_policy"]["status"] != "accepted"
    or accepted_stored["quality_policy"] != accepted["quality_policy"]
    or denied.returncode != 2
    or denied.stdout
    or denied_put.returncode != 2
    or denied_put.stdout
    or count_after_denial != 1
    or diagnostic.returncode != 2
    or json.loads(diagnostic.stdout)["failed_checks"] != ["out_of_range"]
):
    raise SystemExit("wheel quality policy admission/denial failed")
clock_policy = Path("clock-policy.json")
clock_policy.write_text(json.dumps({"reject_on": ["availability_order", "early_ingestion"]}))
clock_bad = Path("clock-bad.csv")
clock_text = (root / "examples/synthetic_temporal.csv").read_text()
clock_changed = clock_text.replace("2025-01-07T11:00:00Z", "2025-01-07T09:00:00Z")
if clock_text == clock_changed:
    raise SystemExit("wheel clock negative-control fixture did not change")
clock_bad.write_text(clock_changed)
clock_good = subprocess.run(
    [
        str(cli),
        "quality",
        str(root / "examples/synthetic_temporal.csv"),
        *common,
        "--quality-policy",
        str(clock_policy),
    ],
    capture_output=True,
    text=True,
    check=True,
)
clock_diagnostic = subprocess.run(
    [str(cli), "quality", str(clock_bad), *common, "--quality-policy", str(clock_policy)],
    capture_output=True,
    text=True,
)
clock_result = json.loads(clock_diagnostic.stdout)
clock_request = {
    "method": "quality_policy",
    "params": {
        "series": {"kind": "series", "namespace": "synthetic", "name": "CPI", "version": "v1"},
        "csv": clock_changed,
        "policy": json.loads(clock_policy.read_text()),
    },
}
clock_tool = subprocess.run(
    [str(cli), "tool"], input=json.dumps(clock_request), capture_output=True, text=True, check=True
)
clock_put = subprocess.run(
    [
        str(cli),
        "store-put",
        str(database),
        str(clock_bad),
        *common,
        "--retain-local",
        "--quality-policy",
        str(clock_policy),
    ],
    capture_output=True,
    text=True,
)
clock_result.pop("input")
with sqlite3.connect(database) as connection:
    clock_count = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
if (
    json.loads(clock_good.stdout)["status"] != "accepted"
    or clock_diagnostic.returncode != 2
    or clock_result["failed_checks"] != ["early_ingestion"]
    or clock_result["violation_counts"] != {"availability_order": 0, "early_ingestion": 1}
    or json.loads(clock_tool.stdout) != {"ok": True, "result": clock_result}
    or clock_put.returncode != 2
    or clock_put.stdout
    or clock_count != count_after_denial
):
    raise SystemExit("wheel clock ordering policy admission/denial failed")
print("Wheel optional clock ordering policy: OK")
delay_policy = Path("delay-policy.json")
delay_config = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": 3_600_000_000}
delay_policy.write_text(json.dumps(delay_config))
delay_text = clock_text.replace("2025-01-07T11:00:00Z", "2025-01-07T11:00:00.000001Z")
if delay_text == clock_text:
    raise SystemExit("wheel ingestion delay negative-control fixture did not change")
delay_bad = Path("delay-bad.csv")
delay_bad.write_text(delay_text)
delay_good = subprocess.run(
    [
        str(cli),
        "quality",
        str(root / "examples/synthetic_temporal.csv"),
        *common,
        "--quality-policy",
        str(delay_policy),
    ],
    capture_output=True,
    text=True,
    check=True,
)
delay_result = subprocess.run(
    [str(cli), "quality", str(delay_bad), *common, "--quality-policy", str(delay_policy)],
    capture_output=True,
    text=True,
)
delay_tool_request = {
    "method": "quality_policy",
    "params": {
        "series": {"kind": "series", "namespace": "synthetic", "name": "CPI", "version": "v1"},
        "csv": delay_text,
        "policy": delay_config,
    },
}
delay_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps(delay_tool_request),
    capture_output=True,
    text=True,
    check=True,
)
delay_put = subprocess.run(
    [
        str(cli),
        "store-put",
        str(database),
        str(delay_bad),
        *common,
        "--retain-local",
        "--quality-policy",
        str(delay_policy),
    ],
    capture_output=True,
    text=True,
)
delay_report = json.loads(delay_result.stdout)
delay_report.pop("input")
with sqlite3.connect(database) as connection:
    delay_count = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
if (
    json.loads(delay_good.stdout)["status"] != "accepted"
    or delay_result.returncode != 2
    or delay_report["failed_checks"] != ["ingestion_delay"]
    or delay_report["quality"]["ingestion_delay"]["violations"]
    != [{"row": 3, "delay_us": 3_600_000_001}]
    or json.loads(delay_tool.stdout) != {"ok": True, "result": delay_report}
    or delay_put.returncode != 2
    or delay_put.stdout
    or delay_count != clock_count
):
    raise SystemExit("wheel ingestion delay policy admission/denial failed")

delay_series = ResourceRef("series", "synthetic", "CPI", "v1")
delay_rows = load_temporal_csv(io.StringIO(clock_text), delay_series)
snapshot_policy = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": 0}


def change_policy_during_rows():
    snapshot_policy["max_ingestion_delay_us"] = 3_600_000_000
    yield from delay_rows


try:
    research_run(
        change_policy_during_rows(),
        delay_series,
        [
            datetime.fromisoformat("2025-01-06T00:00:00+00:00"),
            datetime.fromisoformat("2025-01-08T00:00:00+00:00"),
        ],
        test_size=1,
        quality_policy=snapshot_policy,
    )
except QualityPolicyError as exc:
    if exc.assessment["policy"]["max_ingestion_delay_us"] != 0:
        raise SystemExit("wheel research policy changed during records iteration") from None
else:
    raise SystemExit("wheel research policy changed during records iteration")
print("Wheel optional ingestion delay policy: OK")
