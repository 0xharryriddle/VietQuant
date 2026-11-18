"""Installed temporal backtest, selection, walk-forward and profile parity."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from vietquant.sim.quote_backtest import moving_average_backtest

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
database = Path("temporal-backtest-smoke.sqlite")
subprocess.run(
    [str(cli), "store-init", str(database), "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
price_fixture = root / "examples/synthetic_temporal_prices.csv"
price_common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]
decision_args = [value for day in range(1, 8) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")]
strategy_args = [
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
direct = json.loads(
    subprocess.run(
        [
            str(cli),
            "backtest-csv",
            str(price_fixture),
            *price_common,
            *decision_args,
            *strategy_args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
price_snapshot = json.loads(
    subprocess.run(
        [str(cli), "store-put", str(database), str(price_fixture), *price_common, "--retain-local"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
replayed = json.loads(
    subprocess.run(
        [
            str(cli),
            "store-backtest",
            str(database),
            price_snapshot["snapshot_id"],
            *decision_args,
            *strategy_args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if direct["economic_pnl"] != "-36" or direct["steps"] != replayed["steps"]:
    raise SystemExit("wheel CSV and stored temporal backtest differ")
if direct["input"]["tape_selection"] != "caller_supplied_decision_times_only":
    raise SystemExit("wheel temporal backtest failed to describe sampled tape")
selection_fixture = root / "examples/synthetic_selection_prices.csv"
selection_times = [
    value for day in range(1, 16) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")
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
selection = json.loads(
    subprocess.run(
        [str(cli), "select-csv", str(selection_fixture), *price_common, *selection_options],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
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
stored_selection = json.loads(
    subprocess.run(
        [str(cli), "store-select", str(database), stored_selection_id, *selection_options],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
json_selection = json.loads(
    subprocess.run(
        [str(cli), "select-backtest", str(root / "examples/synthetic_selection.json")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if (
    selection["selection"]["selected_candidate"] != 0
    or selection["test"]["economic_pnl"] != "19"
    or selection["selection"] != stored_selection["selection"]
    or selection["test"] != stored_selection["test"]
    or selection["selection"] != json_selection["selection"]
):
    raise SystemExit("wheel selection or temporal CSV/snapshot parity failed")
walk_fixture = root / "examples/synthetic_walk_forward.json"
walk_request = json.loads(walk_fixture.read_text())
walk = json.loads(
    subprocess.run(
        [str(cli), "walk-forward", str(walk_fixture)], capture_output=True, text=True, check=True
    ).stdout
)
walk_csv = Path("synthetic-walk-prices.csv")
with walk_csv.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["period", "revision", "effective_at", "available_at", "ingested_at", "value"])
    for quote in walk_request["scenario"]["quotes"]:
        writer.writerow(
            [
                quote["at"],
                "r1",
                quote["effective_at"],
                quote["available_at"],
                quote["ingested_at"],
                quote["price"],
            ]
        )
walk_times = [
    value for quote in walk_request["scenario"]["quotes"] for value in ("--at", quote["at"])
]
walk_options = [
    *walk_times,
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
walk_direct = json.loads(
    subprocess.run(
        [str(cli), "walk-forward-csv", str(walk_csv), *price_common, *walk_options],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
walk_id = json.loads(
    subprocess.run(
        [str(cli), "store-put", str(database), str(walk_csv), *price_common, "--retain-local"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)["snapshot_id"]
walk_stored = json.loads(
    subprocess.run(
        [str(cli), "store-walk-forward", str(database), walk_id, *walk_options],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if (
    [fold["test"]["economic_pnl"] for fold in walk["folds"]] != ["19", "7"]
    or walk["final_holdout"]["test"]["economic_pnl"] != "7"
    or walk_direct["folds"] != walk_stored["folds"]
    or walk_direct["final_holdout"] != walk_stored["final_holdout"]
):
    raise SystemExit("wheel walk-forward or temporal CSV/snapshot parity failed")

edge = json.loads((root / "examples/synthetic_backtest.json").read_text())
edge.update(fast_window=2, slow_window=4, initial_cash="1000", quantity="1", fee="0")
edge["quotes"] = edge["quotes"][:6]
for quote, price in zip(
    edge["quotes"],
    ["1000000000000E12", "1E-10", "1000000000000E12", "3E-10", "100", "200"],
    strict=True,
):
    quote["price"] = price
edge_report = moving_average_backtest(edge)
if (
    edge_report["steps"][3]["generated_decision"]["target"] != "long"
    or edge_report["economic_pnl"] != "100"
):
    raise SystemExit("wheel moving-average precision control failed")
slipped = json.loads(
    subprocess.run(
        [
            str(cli),
            "backtest-csv",
            str(price_fixture),
            *price_common,
            *decision_args,
            *strategy_args,
            "--slippage",
            "0.5",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
slipped_stored = json.loads(
    subprocess.run(
        [
            str(cli),
            "store-backtest",
            str(database),
            price_snapshot["snapshot_id"],
            *decision_args,
            *strategy_args,
            "--slippage",
            "0.5",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if (
    slipped["steps"] != slipped_stored["steps"]
    or Decimal(slipped["economic_pnl"]) != Decimal("-38")
    or Decimal(slipped["total_slippage_cost"]) != Decimal("2")
    or Decimal(slipped["baseline_buy_and_hold"]["economic_pnl"]) != Decimal("-20")
):
    raise SystemExit("wheel slippage accounting or CSV/snapshot parity failed")
bad_slippage = subprocess.run(
    [
        str(cli),
        "backtest-csv",
        str(price_fixture),
        *price_common,
        *decision_args,
        *strategy_args,
        "--slippage=-1",
    ],
    capture_output=True,
    text=True,
)
if bad_slippage.returncode != 2 or bad_slippage.stdout:
    raise SystemExit("wheel backtest accepted negative slippage")
if direct["input"]["selected_revisions"][2]["revision"] != "r1":
    raise SystemExit("wheel temporal backtest selected a future revision")
quality = json.loads(
    subprocess.run(
        [
            str(cli),
            "quality",
            str(price_fixture),
            *price_common,
            "--min-value",
            "90",
            "--max-value",
            "106",
            "--expect-period",
            "2025-01-01",
            "--expect-period",
            "2025-01-08",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if quality["value_range"]["violation_count"] != 2 or quality["period_coverage"][
    "missing_periods"
] != ["2025-01-08"]:
    raise SystemExit("wheel caller-selected quality range count mismatch")
normal_args = [*decision_args[:8], "--test-size", "1", "--gap", "1", "--normalize-mean"]
normal_direct = json.loads(
    subprocess.run(
        [str(cli), "research", str(price_fixture), *price_common, *normal_args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
normal_stored = json.loads(
    subprocess.run(
        [str(cli), "store-research", str(database), price_snapshot["snapshot_id"], *normal_args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
norm = normal_direct["normalization"]
if (
    norm != normal_stored["normalization"]
    or norm["mean"] != "100.5"
    or norm["standard_deviation"] != "0.5"
):
    raise SystemExit("wheel train-only normalizer did not fit or replay correctly")
validation_args = [
    *decision_args,
    "--test-size",
    "2",
    "--gap",
    "1",
    "--validation-size",
    "1",
    "--validation-gap",
    "1",
    "--normalize-mean",
]
validation = json.loads(
    subprocess.run(
        [str(cli), "research", str(price_fixture), *price_common, *validation_args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
validation_stored = json.loads(
    subprocess.run(
        [
            str(cli),
            "store-research",
            str(database),
            price_snapshot["snapshot_id"],
            *validation_args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if (
    [len(validation[k]) for k in ("train", "validation_gap", "validation", "gap", "test")]
    != [2, 1, 1, 1, 2]
    or validation["normalization"] != validation_stored["normalization"]
    or validation["normalization"]["mean"] != "100.5"
):
    raise SystemExit("wheel validation split or train-only normalization mismatch")
profile_args = ["--profile", str(root / "examples/synthetic_profile.json")]
profile_direct = json.loads(
    subprocess.run(
        [
            str(cli),
            "backtest-csv",
            str(price_fixture),
            *price_common,
            *decision_args,
            *strategy_args,
            *profile_args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
profile_snapshot = json.loads(
    subprocess.run(
        [
            str(cli),
            "store-backtest",
            str(database),
            price_snapshot["snapshot_id"],
            *decision_args,
            *strategy_args,
            *profile_args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if profile_direct["steps"] != profile_snapshot["steps"] or profile_direct["economic_pnl"] != "-36":
    raise SystemExit("wheel profile CSV and snapshot paths differ")
refusing_profile = json.loads((root / "examples/synthetic_profile.json").read_text())
refusing_profile["tick_size"] = "5"
constraint_path = Path("refusing-profile.json")
constraint_path.write_text(json.dumps(refusing_profile), encoding="utf-8")
profile_refused = json.loads(
    subprocess.run(
        [
            str(cli),
            "backtest-csv",
            str(price_fixture),
            *price_common,
            *decision_args,
            *strategy_args,
            "--profile",
            str(constraint_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if profile_refused["steps"][3]["refusal"] != "profile_constraint":
    raise SystemExit("wheel temporal backtest did not refuse an off-tick fill")
