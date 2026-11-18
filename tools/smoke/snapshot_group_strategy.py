"""Installed snapshot-group backtest, selection and walk-forward."""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

from vietquant import ResourceRef, encode_temporal_snapshot

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
price_common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]

database = Path("group-strategy-smoke.sqlite")
subprocess.run(
    [str(cli), "store-init", str(database), "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
selection_fixture = root / "examples/synthetic_selection_prices.csv"
selection_times = [
    value for day in range(1, 16) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")
]
account_options = [
    "--initial-cash",
    "1000",
    "--currency",
    "SYNTH",
    "--instrument",
    "example:asset",
    "--quantity",
    "2",
    "--fee",
    "1",
]
selection_options = [
    *selection_times,
    "--candidate",
    "1:2",
    "--candidate",
    "1:3",
    "--candidate",
    "2:3",
    "--test-size",
    "7",
    "--gap",
    "1",
    *account_options,
]
walk_candidate_options = [
    "--candidate",
    "1:2",
    "--candidate",
    "1:3",
    "--train-size",
    "5",
    "--test-size",
    "5",
    "--holdout-size",
    "5",
    *account_options,
]
stored_selection_id = json.loads(
    subprocess.run(
        [
            str(cli),
            "store-put",
            str(database),
            str(selection_fixture),
            *price_common,
            "--retain-local",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)["snapshot_id"]

# Use two separately retained synthetic snapshots through each installed CLI.
selection_header, *selection_rows = selection_fixture.read_text().splitlines(keepends=True)
group_ids = []
group_payloads = []
for index, rows in enumerate((selection_rows[:7], selection_rows[7:]), start=1):
    part = Path(f"synthetic-strategy-part-{index}.csv")
    part.write_text(selection_header + "".join(rows), encoding="utf-8")
    group_payloads.append(
        encode_temporal_snapshot(
            part.read_bytes(), ResourceRef("series", "synthetic", "CPI", "v1"), {}
        )[0]
    )
    result = subprocess.run(
        [str(cli), "store-put", str(database), str(part), *price_common, "--retain-local"],
        capture_output=True,
        text=True,
        check=True,
    )
    group_ids.append(json.loads(result.stdout)["snapshot_id"])
group_walk_options = [*selection_times, *walk_candidate_options]
group_strategy_options = [
    *selection_times,
    "--initial-cash",
    "1000",
    "--currency",
    "SYNTH",
    "--instrument",
    "example:asset",
    "--quantity",
    "2",
    "--fee",
    "1",
    "--fast-window",
    "1",
    "--slow-window",
    "3",
]
for command, options, fields in (
    ("store-backtest", group_strategy_options, ("steps", "economic_pnl")),
    ("store-select", selection_options, ("selection", "test")),
    ("store-walk-forward", group_walk_options, ("folds", "final_holdout")),
):
    reference = json.loads(
        subprocess.run(
            [str(cli), command, str(database), stored_selection_id, *options],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    grouped = json.loads(
        subprocess.run(
            [
                str(cli),
                command,
                str(database),
                group_ids[0],
                "--also-snapshot",
                group_ids[1],
                *options,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    refused = subprocess.run(
        [str(cli), command, str(database), group_ids[0], "--also-snapshot", group_ids[0], *options],
        capture_output=True,
        text=True,
    )
    if (
        grouped["input"]["snapshot_ids"] != group_ids
        or any(grouped[field] != reference[field] for field in fields)
        or refused.returncode != 2
        or refused.stdout
    ):
        raise SystemExit(f"wheel grouped {command} parity or duplicate refusal failed")
print("Wheel grouped snapshot backtest, selection and walk-forward: OK")

account = {
    "initial_cash": "1000",
    "currency": "SYNTH",
    "instrument": "example:asset",
    "quantity": "2",
    "fee": "1",
}
base_group = {
    "snapshot_ids": group_ids,
    "snapshots_base64": [base64.b64encode(item).decode("ascii") for item in group_payloads],
    "decisions": [f"2025-01-{day:02d}T10:00:00Z" for day in range(1, 16)],
    **account,
}
for method, command, options, extra in (
    (
        "backtest_snapshot_group",
        "store-backtest",
        group_strategy_options,
        {"fast_window": 1, "slow_window": 3},
    ),
    (
        "select_snapshot_group",
        "store-select",
        selection_options,
        {
            "candidates": [
                {"fast_window": 1, "slow_window": 2},
                {"fast_window": 1, "slow_window": 3},
                {"fast_window": 2, "slow_window": 3},
            ],
            "test_size": 7,
            "gap": 1,
        },
    ),
    (
        "walk_forward_snapshot_group",
        "store-walk-forward",
        group_walk_options,
        {
            "candidates": [
                {"fast_window": 1, "slow_window": 2},
                {"fast_window": 1, "slow_window": 3},
            ],
            "train_size": 5,
            "test_size": 5,
            "holdout_size": 5,
        },
    ),
):
    params = {**base_group, **extra}
    request = {"method": method, "params": params}
    stored = json.loads(
        subprocess.run(
            [
                str(cli),
                command,
                str(database),
                group_ids[0],
                "--also-snapshot",
                group_ids[1],
                *options,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    before = database.read_bytes()
    run = subprocess.run(
        [str(cli), "tool"], input=json.dumps(request), capture_output=True, text=True, check=True
    )
    result = json.loads(run.stdout)
    bad = {"method": method, "params": {**params, "snapshot_ids": ["0" * 64, group_ids[1]]}}
    denied = subprocess.run(
        [str(cli), "tool"], input=json.dumps(bad), capture_output=True, text=True
    )
    if not result.get("ok") or result["result"]["input"]["snapshot_ids"] != group_ids:
        raise SystemExit(f"wheel {method} failed provenance check")
    expected_warning = (
        "snapshot digests identify supplied bytes, not verified source, rights or clocks"
    )
    if result["result"]["warnings"].pop() != expected_warning:
        raise SystemExit(f"wheel {method} missing digest warning")
    result["result"]["input"]["source"] = stored["input"]["source"]
    if (
        result["result"] != stored
        or denied.returncode != 2
        or json.loads(denied.stdout)
        != {"ok": False, "error": {"code": "invalid_or_unsupported_request"}}
        or database.read_bytes() != before
    ):
        raise SystemExit(f"wheel {method} parity, refusal or non-mutation failed")
print("Wheel JSON snapshot-group strategies: OK")
