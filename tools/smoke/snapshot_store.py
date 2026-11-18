"""Installed snapshot store, batch, backfill and group research."""

from __future__ import annotations

import base64
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from vietquant import ResourceRef, encode_temporal_snapshot, store_temporal_batch

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]
manifest = json.loads((root / "examples/synthetic_research_manifest.json").read_text())
research_report = json.loads(
    subprocess.run(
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
    ).stdout
)
database = Path("snapshot-smoke.sqlite")
no_consent = subprocess.run([str(cli), "store-init", str(database)], capture_output=True, text=True)
if no_consent.returncode != 2 or database.exists():
    raise SystemExit("wheel store-init must refuse without explicit local retention")
subprocess.run(
    [str(cli), "store-init", str(database), "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
put_args = [
    str(cli),
    "store-put",
    str(database),
    str(root / "examples/synthetic_temporal.csv"),
    *common,
    "--retain-local",
]
first = json.loads(subprocess.run(put_args, capture_output=True, text=True, check=True).stdout)
second = json.loads(subprocess.run(put_args, capture_output=True, text=True, check=True).stdout)
if not first["created"] or second["created"] or first["snapshot_id"] != second["snapshot_id"]:
    raise SystemExit("wheel snapshot import did not replay idempotently")
stored = subprocess.run(
    [
        str(cli),
        "store-research",
        str(database),
        first["snapshot_id"],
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
stored_report = json.loads(stored.stdout)
if (
    stored_report["series"] != research_report["series"]
    or stored_report["test"] != research_report["test"]
):
    raise SystemExit("wheel stored snapshot research differs from CSV research")

snapshot_manifest = dict(manifest)
snapshot_manifest["input"] = {"kind": "temporal_snapshot", "sha256": first["snapshot_id"]}
snapshot_path = Path("snapshot-manifest.json")
snapshot_path.write_text(json.dumps(snapshot_manifest))
db_before = database.read_bytes()
snapshot_run = json.loads(
    subprocess.run(
        [str(cli), "store-research-run", str(database), str(snapshot_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
with sqlite3.connect(f"file:{database.absolute()}?mode=ro", uri=True) as connection:
    payload = connection.execute(
        "SELECT payload FROM snapshots WHERE digest = ?", (first["snapshot_id"],)
    ).fetchone()[0]
snapshot_request = {
    "method": "research_from_manifest",
    "params": {
        "manifest": snapshot_manifest,
        "snapshot_base64": base64.b64encode(payload).decode("ascii"),
    },
}
snapshot_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps(snapshot_request),
    capture_output=True,
    text=True,
    check=True,
)
snapshot_path.write_text(json.dumps(snapshot_run["run_request"]))
snapshot_repeat = json.loads(
    subprocess.run(
        [str(cli), "store-research-run", str(database), str(snapshot_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
snapshot_manifest["series"] = {**snapshot_manifest["series"], "name": "mismatch"}
snapshot_path.write_text(json.dumps(snapshot_manifest))
snapshot_denied = subprocess.run(
    [str(cli), "store-research-run", str(database), str(snapshot_path)],
    capture_output=True,
    text=True,
)
if (
    snapshot_run["train"] != research_report["train"]
    or snapshot_run["test"] != research_report["test"]
    or snapshot_run != snapshot_repeat
    or json.loads(snapshot_tool.stdout) != {"ok": True, "result": snapshot_run}
    or snapshot_denied.returncode != 2
    or snapshot_denied.stdout
    or database.read_bytes() != db_before
):
    raise SystemExit("wheel snapshot manifest replay, mismatch or read-only control failed")
print("Wheel snapshot-bound research manifest: OK")
batch_db = Path("batch-smoke.sqlite")
subprocess.run(
    [str(cli), "store-init", str(batch_db), "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
batch_first = root / "examples/synthetic_temporal.csv"
batch_second = Path("batch-second.csv")
batch_second.write_bytes(batch_first.read_bytes().replace(b"103.25", b"104.25"))
batch_invalid = Path("batch-invalid.csv")
batch_invalid.write_bytes(batch_first.read_bytes().replace(b"103.25", b"invalid"))
batch_cmd = [str(cli), "store-put-batch", str(batch_db)]
before_batch = batch_db.read_bytes()
batch_denied = subprocess.run(
    [*batch_cmd, str(batch_first), str(batch_invalid), *common, "--retain-local"],
    capture_output=True,
    text=True,
)
if batch_denied.returncode != 2 or batch_denied.stdout or batch_db.read_bytes() != before_batch:
    raise SystemExit("wheel snapshot batch changed store after invalid input")
batch_args = [
    *batch_cmd,
    str(batch_first),
    str(batch_second),
    str(batch_first),
    *common,
    "--retain-local",
]
batch = json.loads(subprocess.run(batch_args, capture_output=True, text=True, check=True).stdout)[
    "items"
]
batch_repeat = json.loads(
    subprocess.run(batch_args, capture_output=True, text=True, check=True).stdout
)["items"]
with sqlite3.connect(f"file:{batch_db.absolute()}?mode=ro", uri=True) as connection:
    batch_count = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
if (
    [item["created"] for item in batch] != [True, True, False]
    or any(item["created"] for item in batch_repeat)
    or batch_count != 2
    or batch[0]["snapshot_id"] != batch[2]["snapshot_id"]
    or batch[0]["snapshot_id"] == batch[1]["snapshot_id"]
):
    raise SystemExit("wheel snapshot batch insertion or retry failed")

series = ResourceRef("series", "synthetic", "CPI", "v1")
raw = batch_first.read_bytes()
for bad_policy in (
    {"reject_on": ("empty",)},
    {"reject_on": ["missing_period"], "expected_periods": ("2024-12",)},
):
    for operation in (
        lambda policy=bad_policy: encode_temporal_snapshot(raw, series, {}, quality_policy=policy),
        lambda policy=bad_policy: store_temporal_batch(
            batch_db, [raw], series, {}, retain_local=True, quality_policy=policy
        ),
    ):
        try:
            operation()
        except ValueError:
            pass
        else:
            raise SystemExit("wheel snapshot batch or single unexpectedly accepted invalid policy")
with sqlite3.connect(f"file:{batch_db.absolute()}?mode=ro", uri=True) as connection:
    if connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] != 2:
        raise SystemExit("wheel invalid-policy batch changed store")
print("Wheel atomic snapshot batch: OK")
backfill_db = Path("backfill-smoke.sqlite")
subprocess.run(
    [str(cli), "store-init", str(backfill_db), "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
backfill_manifest = root / "examples/synthetic_backfill_manifest.json"
backfill_inputs = [
    root / "examples/synthetic_temporal.csv",
    root / "examples/synthetic_temporal_backfill.csv",
]
backfill_cmd = [
    str(cli),
    "store-backfill",
    str(backfill_db),
    str(backfill_manifest),
    *(str(p) for p in backfill_inputs),
]
backfill_before = backfill_db.read_bytes()
initial = json.loads(
    subprocess.run([*backfill_cmd, "--inspect"], capture_output=True, text=True, check=True).stdout
)
if initial["next_index"] != 0 or initial["complete"] or backfill_db.read_bytes() != backfill_before:
    raise SystemExit("wheel backfill inspect is not read-only")
backfill_first = json.loads(
    subprocess.run(
        [*backfill_cmd, "--retain-local"], capture_output=True, text=True, check=True
    ).stdout
)
backfill_second = json.loads(
    subprocess.run(
        [*backfill_cmd, "--retain-local"], capture_output=True, text=True, check=True
    ).stdout
)
backfill_repeat = json.loads(
    subprocess.run(
        [*backfill_cmd, "--retain-local"], capture_output=True, text=True, check=True
    ).stdout
)
bad_backfill = subprocess.run(
    [
        str(cli),
        "store-backfill",
        str(backfill_db),
        str(backfill_manifest),
        str(backfill_inputs[1]),
        str(backfill_inputs[0]),
        "--retain-local",
    ],
    capture_output=True,
    text=True,
)
if (
    backfill_first["next_index"] != 1
    or backfill_first["complete"]
    or [item["created_this_call"] for item in backfill_first["items"]] != [True, False]
    or not backfill_second["complete"]
    or backfill_second["next_index"] != 2
    or [item["created_this_call"] for item in backfill_second["items"]] != [False, True]
    or not backfill_repeat["complete"]
    or any(item["created_this_call"] for item in backfill_repeat["items"])
    or bad_backfill.returncode != 2
    or bad_backfill.stdout
):
    raise SystemExit("wheel backfill resume, retry or digest refusal failed")
with sqlite3.connect(f"file:{backfill_db.absolute()}?mode=ro", uri=True) as connection:
    if connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] != 2:
        raise SystemExit("wheel backfill snapshot count mismatch")
print("Wheel resumable snapshot backfill: OK")
group_file = root / "examples/synthetic_group_research_manifest.json"
group_before = backfill_db.read_bytes()
group = json.loads(
    subprocess.run(
        [str(cli), "store-research-run", str(backfill_db), str(group_file)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
group_manifest = json.loads(group_file.read_text())
with sqlite3.connect(f"file:{backfill_db.absolute()}?mode=ro", uri=True) as connection:
    group_payloads = [
        connection.execute("SELECT payload FROM snapshots WHERE digest = ?", (digest,)).fetchone()[
            0
        ]
        for digest in group_manifest["input"]["sha256s"]
    ]
group_request = {
    "method": "research_from_manifest",
    "params": {
        "manifest": group_manifest,
        "snapshots_base64": [base64.b64encode(item).decode("ascii") for item in group_payloads],
    },
}
group_tool = json.loads(
    subprocess.run(
        [str(cli), "tool"],
        input=json.dumps(group_request),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
resolved_group = Path("resolved-group.json")
resolved_group.write_text(json.dumps(group["run_request"]))
group_repeat = json.loads(
    subprocess.run(
        [str(cli), "store-research-run", str(backfill_db), str(resolved_group)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
group_bad = dict(group_manifest)
group_bad["input"] = {
    "kind": "temporal_snapshot_group",
    "sha256s": [group_manifest["input"]["sha256s"][0]] * 2,
}
invalid_group = Path("invalid-group.json")
invalid_group.write_text(json.dumps(group_bad))
group_denied = subprocess.run(
    [str(cli), "store-research-run", str(backfill_db), str(invalid_group)],
    capture_output=True,
    text=True,
)
if (
    group["train"][0]["observations"][-1]["revision"] != "r1"
    or group["train"][1]["observations"][-1]["revision"] != "r2"
    or group["test"][0]["observations"][-1]["period"] != "2025-01"
    or group_tool != {"ok": True, "result": group}
    or group_repeat != group
    or group_denied.returncode != 2
    or group_denied.stdout
    or backfill_db.read_bytes() != group_before
):
    raise SystemExit("wheel snapshot group research replay or refusal failed")
print("Wheel snapshot group research: OK")
