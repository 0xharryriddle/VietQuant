"""Installed causal rolling normalisation and label-purge research."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]

causal_manifest = root / "examples/synthetic_causal_manifest.json"
causal_csv = root / "examples/synthetic_temporal_prices.csv"
causal = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(causal_manifest), str(causal_csv)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
causal_request = {"method": "research", "params": {**json.loads(causal_manifest.read_text())}}
causal_request["params"].pop("schema")
causal_request["params"].pop("input")
causal_request["params"]["csv"] = causal_csv.read_text()
causal_tool = subprocess.run(
    [str(cli), "tool"], input=json.dumps(causal_request), capture_output=True, text=True, check=True
)
causal_values = causal["causal_normalization"]["values"]
causal_resolved = Path("resolved-causal.json")
causal_resolved.write_text(json.dumps(causal["run_request"]))
causal_again = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(causal_resolved), str(causal_csv)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
conflict = json.loads(causal_manifest.read_text())
conflict["normalize_mean"] = True
causal_bad = Path("causal-conflict.json")
causal_bad.write_text(json.dumps(conflict))
causal_denied = subprocess.run(
    [str(cli), "research-run", str(causal_bad), str(causal_csv)], capture_output=True, text=True
)
if (
    causal_values["train"][0]["reason"] != "insufficient_history"
    or Decimal(causal_values["validation"][0]["value"]) != 3
    or Decimal(causal_values["gap"][0]["value"]) != Decimal("-4.2")
    or causal_values["validation"][0]["fit_end"] >= causal_values["validation"][0]["decision_at"]
    or json.loads(causal_tool.stdout)["result"]["causal_normalization"]
    != causal["causal_normalization"]
    or causal_again != causal
    or causal_denied.returncode != 2
    or causal_denied.stdout
):
    raise SystemExit("wheel causal rolling research failed")
causal_options = [
    "--test-size",
    "2",
    "--gap",
    "1",
    "--validation-size",
    "1",
    "--validation-gap",
    "1",
    "--unit",
    "synthetic index",
]
for instant in causal_request["params"]["decisions"]:
    causal_options.extend(["--at", instant])
causal_db = Path("causal-direct-snapshot.sqlite")
subprocess.run(
    [str(cli), "store-init", str(causal_db), "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
causal_put = subprocess.run(
    [str(cli), "store-put", str(causal_db), str(causal_csv), *common, "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
causal_id = json.loads(causal_put.stdout)["snapshot_id"]
causal_db_before = causal_db.read_bytes()
for direct in (
    [str(cli), "research", str(causal_csv), *common, *causal_options],
    [str(cli), "store-research", str(causal_db), causal_id, *causal_options],
):
    direct_result = subprocess.run(
        [*direct, "--causal-window", "2"], capture_output=True, text=True, check=True
    )
    direct_report = json.loads(direct_result.stdout)
    direct_report.pop("input")
    refused = subprocess.run(
        [*direct, "--causal-window", "2", "--normalize-mean"], capture_output=True, text=True
    )
    if (
        direct_result.stderr
        or direct_report != json.loads(causal_tool.stdout)["result"]
        or refused.returncode != 2
        or refused.stdout
        or causal_db.read_bytes() != causal_db_before
    ):
        raise SystemExit("wheel direct causal CLI parity or refusal failed")
print("Wheel causal rolling research: OK")
purge = dict(causal_request["params"])
purge.pop("causal_window")
purge.pop("validation_size")
purge.pop("validation_gap")
purge["normalize_mean"] = True
purge["label_ends"] = list(purge["decisions"])
purge["label_ends"][1] = purge["decisions"][5]
purge["label_ends"][3] = purge["decisions"][6]
purge_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "research", "params": purge}),
    capture_output=True,
    text=True,
    check=True,
)
purge_expected = json.loads(purge_tool.stdout)["result"]
if (
    [row["decision_at"] for row in purge_expected["purged"]]
    != ["2025-01-02T10:00:00+00:00", "2025-01-04T10:00:00+00:00"]
    or Decimal(purge_expected["normalization"]["mean"]) != 101
    or Decimal(purge_expected["normalization"]["standard_deviation"]) != 1
):
    raise SystemExit("wheel label purge failed inclusive boundary or train-only fit")
purge_options = ["--test-size", "2", "--gap", "1", "--unit", "synthetic index", "--normalize-mean"]
for instant in purge["decisions"]:
    purge_options.extend(["--at", instant])
for instant in purge["label_ends"]:
    purge_options.extend(["--label-end", instant])
for direct in (
    [str(cli), "research", str(causal_csv), *common, *purge_options],
    [str(cli), "store-research", str(causal_db), causal_id, *purge_options],
):
    actual = subprocess.run(direct, capture_output=True, text=True, check=True)
    report = json.loads(actual.stdout)
    report.pop("input")
    denied = subprocess.run(direct[:-2], capture_output=True, text=True)
    if (
        actual.stderr
        or report != purge_expected
        or denied.returncode != 2
        or denied.stdout
        or causal_db.read_bytes() != causal_db_before
    ):
        raise SystemExit("wheel direct label purge parity or refusal failed")
purge_manifest = json.loads(causal_manifest.read_text())
purge_manifest.pop("causal_window")
purge_manifest.pop("validation_size")
purge_manifest.pop("validation_gap")
purge_manifest["normalize_mean"] = True
purge_manifest["label_ends"] = purge["label_ends"]
purge_file = Path("purge-research.json")
purge_file.write_text(json.dumps(purge_manifest))
purge_run = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(purge_file), str(causal_csv)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
purge_file.write_text(json.dumps(purge_run["run_request"]))
purge_replay = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(purge_file), str(causal_csv)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if (
    purge_run != purge_replay
    or purge_run["train"] != purge_expected["train"]
    or len(purge_run["run_request"]["decisions"]) != len(purge["decisions"])
):
    raise SystemExit("wheel label purge manifest replay lost decisions")
validation = dict(purge, test_size=1, gap=0, validation_size=2, validation_gap=1)
validation["label_ends"] = list(validation["decisions"])
validation["label_ends"][1] = validation["decisions"][4]
validation["label_ends"][3] = validation["decisions"][6]
validation["label_ends"][4] = validation["decisions"][6]
validation_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "research", "params": validation}),
    capture_output=True,
    text=True,
    check=True,
)
validation_report = json.loads(validation_tool.stdout)["result"]
if (
    [row["decision_at"] for row in validation_report["purged"]] != ["2025-01-02T10:00:00+00:00"]
    or [row["decision_at"] for row in validation_report["purged_validation"]]
    != ["2025-01-05T10:00:00+00:00"]
    or len(validation_report["validation"]) != 1
    or Decimal(validation_report["normalization"]["mean"]) != 101
    or Decimal(validation_report["normalization"]["standard_deviation"]) != 1
):
    raise SystemExit("wheel validation label purge failed inclusive boundaries or fit")
validation_options = [
    "--test-size",
    "1",
    "--validation-size",
    "2",
    "--validation-gap",
    "1",
    "--unit",
    "synthetic index",
    "--normalize-mean",
]
for instant in validation["decisions"]:
    validation_options.extend(["--at", instant])
for instant in validation["label_ends"]:
    validation_options.extend(["--label-end", instant])
for direct in (
    [str(cli), "research", str(causal_csv), *common, *validation_options],
    [str(cli), "store-research", str(causal_db), causal_id, *validation_options],
):
    result = subprocess.run(direct, capture_output=True, text=True, check=True)
    parsed = json.loads(result.stdout)
    parsed.pop("input")
    if result.stderr or parsed != validation_report or causal_db.read_bytes() != causal_db_before:
        raise SystemExit("wheel validation label purge direct CLI parity failed")
validation_manifest = dict(
    purge_manifest,
    test_size=1,
    gap=0,
    validation_size=2,
    validation_gap=1,
    label_ends=validation["label_ends"],
)
purge_file.write_text(json.dumps(validation_manifest))
validation_run = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(purge_file), str(causal_csv)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
purge_file.write_text(json.dumps(validation_run["run_request"]))
validation_replay = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(purge_file), str(causal_csv)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if (
    validation_run != validation_replay
    or validation_run["purged_validation"] != validation_report["purged_validation"]
    or len(validation_run["run_request"]["decisions"]) != len(validation["decisions"])
):
    raise SystemExit("wheel validation label purge replay failed")
combined = dict(validation, normalize_mean=False, causal_window=2)
combined_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "research", "params": combined}),
    capture_output=True,
    text=True,
    check=True,
)
combined_report = json.loads(combined_tool.stdout)["result"]
causal_only = dict(combined)
causal_only.pop("label_ends")
causal_only_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "research", "params": causal_only}),
    capture_output=True,
    text=True,
    check=True,
)
causal_only_report = json.loads(causal_only_tool.stdout)["result"]
for partition, scores in causal_only_report["causal_normalization"]["values"].items():
    kept = {row["decision_at"] for row in combined_report[partition]}
    expected_scores = [row for row in scores if row["decision_at"] in kept]
    if combined_report["causal_normalization"]["values"][partition] != expected_scores:
        raise SystemExit("wheel causal purge changed original rolling history")
if (
    combined_report["causal_normalization"]["values"]["train"][-1]["fit_end"]
    != "2025-01-02T10:00:00+00:00"
    or combined_report["causal_normalization"]["values"]["validation"][-1]["fit_end"]
    != "2025-01-05T10:00:00+00:00"
):
    raise SystemExit("wheel causal purge did not retain purged feature history")
combined_options = [x for x in validation_options if x != "--normalize-mean"] + [
    "--causal-window",
    "2",
]
for direct in (
    [str(cli), "research", str(causal_csv), *common, *combined_options],
    [str(cli), "store-research", str(causal_db), causal_id, *combined_options],
):
    result = subprocess.run(direct, capture_output=True, text=True, check=True)
    parsed = json.loads(result.stdout)
    parsed.pop("input")
    if result.stderr or parsed != combined_report or causal_db.read_bytes() != causal_db_before:
        raise SystemExit("wheel causal label purge CLI parity failed")
combined_manifest = dict(validation_manifest, normalize_mean=False, causal_window=2)
purge_file.write_text(json.dumps(combined_manifest))
combined_run = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(purge_file), str(causal_csv)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
purge_file.write_text(json.dumps(combined_run["run_request"]))
combined_replay = json.loads(
    subprocess.run(
        [str(cli), "research-run", str(purge_file), str(causal_csv)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if (
    combined_run != combined_replay
    or combined_run["causal_normalization"] != combined_report["causal_normalization"]
):
    raise SystemExit("wheel causal label purge replay failed")
conflicting = dict(combined_manifest, normalize_mean=True)
purge_file.write_text(json.dumps(conflicting))
denied_manifest = subprocess.run(
    [str(cli), "research-run", str(purge_file), str(causal_csv)], capture_output=True, text=True
)
conflicting_tool = dict(combined, normalize_mean=True)
denied_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "research", "params": conflicting_tool}),
    capture_output=True,
    text=True,
)
if (
    denied_manifest.returncode != 2
    or denied_manifest.stdout
    or "causal_window cannot be combined with normalize_mean" not in denied_manifest.stderr
    or denied_tool.returncode != 2
    or denied_tool.stderr
    or json.loads(denied_tool.stdout)
    != {"ok": False, "error": {"code": "unsupported_research_options"}}
):
    raise SystemExit("wheel causal label purge conflict diagnosis failed")
print("Wheel label purge research: OK")
