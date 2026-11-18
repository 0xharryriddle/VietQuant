"""Exercise snapshot-group strategies through their actual local tool surfaces."""

from __future__ import annotations

import base64
import copy
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from vietquant import ResourceRef, encode_temporal_snapshot, invoke_local_tool
from vietquant.data.store import create_store, put_snapshot

ROOT = Path(__file__).resolve().parents[1]
SERIES = ResourceRef("series", "synthetic", "CPI", "v1")
METHODS = ("backtest_snapshot_group", "select_snapshot_group", "walk_forward_snapshot_group")


def _envelope(raw: bytes, series: ResourceRef = SERIES, mapping: dict | None = None) -> bytes:
    return encode_temporal_snapshot(raw, series, {} if mapping is None else mapping)[0]


def _request(method: str, payloads: list[bytes]) -> dict:
    params = {
        "snapshot_ids": [sha256(payload).hexdigest() for payload in payloads],
        "snapshots_base64": [base64.b64encode(payload).decode("ascii") for payload in payloads],
        "decisions": [f"2025-01-{day:02d}T10:00:00Z" for day in range(1, 16)],
        "initial_cash": "1000",
        "currency": "SYNTH",
        "instrument": "example:asset",
        "quantity": "2",
        "fee": "1",
        "slippage": "0.5",
    }
    if method == "backtest_snapshot_group":
        params.update(fast_window=1, slow_window=3)
    else:
        params.update(
            candidates=[{"fast_window": 1, "slow_window": 2}, {"fast_window": 1, "slow_window": 3}],
            test_size=7,
            gap=1,
        )
        if method == "walk_forward_snapshot_group":
            params.update(train_size=5, test_size=5, holdout_size=5, gap=0)
    return {"method": method, "params": params}


@pytest.fixture
def group() -> tuple[list[bytes], str, list[str]]:
    header, *rows = (
        (ROOT / "examples/synthetic_selection_prices.csv").read_text().splitlines(keepends=True)
    )
    return (
        [_envelope((header + "".join(part)).encode()) for part in (rows[:7], rows[7:])],
        header,
        rows,
    )


@pytest.mark.parametrize("method", METHODS)
def test_group_tool_matches_stored_cli_and_rejects_bad_digest(
    tmp_path: Path, group: tuple[list[bytes], str, list[str]], method: str
) -> None:
    payloads, _, _ = group
    request = _request(method, payloads)
    frozen = copy.deepcopy(request)
    database = tmp_path / "store.sqlite"
    create_store(database, retain_local=True)
    ids = [
        put_snapshot(database, payload, retain_local=True)["snapshot_id"] for payload in payloads
    ]
    before = database.read_bytes()
    params = request["params"]
    times = [value for stamp in params["decisions"] for value in ("--at", stamp)]
    account = [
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
        "--slippage",
        "0.5",
    ]
    if method == "backtest_snapshot_group":
        command, options = "store-backtest", ["--fast-window", "1", "--slow-window", "3"]
    elif method == "select_snapshot_group":
        command, options = (
            "store-select",
            ["--candidate", "1:2", "--candidate", "1:3", "--test-size", "7", "--gap", "1"],
        )
    else:
        command, options = (
            "store-walk-forward",
            [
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
            ],
        )
    stored = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            command,
            str(database),
            ids[0],
            "--also-snapshot",
            ids[1],
            *times,
            *account,
            *options,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    expected = json.loads(stored.stdout)
    actual = invoke_local_tool(request)
    assert actual["input"]["snapshot_ids"] == ids
    assert actual["input"]["source"] == "caller-supplied temporal snapshot group"
    assert actual["warnings"].pop() == (
        "snapshot digests identify supplied bytes, not verified source, rights or clocks"
    )
    actual["input"]["source"] = expected["input"]["source"]
    assert actual == expected and request == frozen
    tool = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps(request),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(tool.stdout)
    assert result["ok"] is True and result["result"]["input"]["snapshot_ids"] == ids
    result["result"]["warnings"].pop()
    result["result"]["input"]["source"] = expected["input"]["source"]
    assert result["result"] == expected
    reordered = copy.deepcopy(request)
    for key in ("snapshot_ids", "snapshots_base64"):
        reordered["params"][key].reverse()
    reordered_result = invoke_local_tool(reordered)
    assert reordered_result["input"]["snapshot_ids"] == ids[::-1]
    for key in (
        ("steps", "economic_pnl")
        if method.startswith("backtest")
        else ("selection", "test")
        if method.startswith("select")
        else ("folds", "final_holdout")
    ):
        assert reordered_result[key] == actual[key]
    bad = copy.deepcopy(request)
    bad["params"]["snapshot_ids"][0] = "0" * 64
    with pytest.raises(ValueError, match="digest mismatch"):
        invoke_local_tool(bad)
    refused = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps(bad),
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 2 and json.loads(refused.stdout) == {
        "ok": False,
        "error": {"code": "invalid_or_unsupported_request"},
    }
    assert database.read_bytes() == before and request == frozen


@pytest.mark.parametrize("method", METHODS)
def test_group_tool_full_input_future_conflict_and_late_mutation(group, method: str) -> None:
    payloads, header, rows = group
    request = _request(method, payloads)
    original = invoke_local_tool(request)
    changed_row = rows[-1].replace(",114\n", ",200\n")
    assert changed_row != rows[-1]
    changed = _envelope((header + "".join([*rows[7:-1], changed_row])).encode())
    after = invoke_local_tool(_request(method, [payloads[0], changed]))
    if method.startswith("backtest"):
        assert after["steps"][:-1] == original["steps"][:-1]
        assert after["final_mark"] == "200" and original["final_mark"] == "114"
    elif method.startswith("select"):
        assert after["selection"] == original["selection"]
        assert after["test"]["economic_pnl"] != original["test"]["economic_pnl"]
    else:
        assert after["folds"] == original["folds"]
        assert after["final_holdout"]["selection"] == original["final_holdout"]["selection"]
        assert (
            after["final_holdout"]["test"]["economic_pnl"]
            != original["final_holdout"]["test"]["economic_pnl"]
        )
    future = rows[-1].replace("2025-01-15", "2025-01-20")
    first = _envelope((header + "".join(rows[:7]) + future).encode())
    second = _envelope((header + "".join(rows[7:]) + future.replace(",114\n", ",115\n")).encode())
    with pytest.raises(ValueError, match="duplicate revisions or availability"):
        invoke_local_tool(_request(method, [first, second]))


@pytest.mark.parametrize("method", METHODS)
def test_group_tool_ignores_late_revision_but_preserves_provenance(group, method: str) -> None:
    payloads, header, rows = group
    late = (
        rows[2]
        .replace(",r1,", ",r2,")
        .replace(
            "2025-01-03T10:00:00Z,2025-01-03T10:00:00Z,104",
            "2025-01-16T10:00:00Z,2025-01-16T10:00:00Z,999",
        )
    )
    assert late != rows[2]
    first = invoke_local_tool(_request(method, [*payloads, _envelope((header + late).encode())]))
    second = invoke_local_tool(
        _request(
            method, [*payloads, _envelope((header + late.replace(",999\n", ",888\n")).encode())]
        )
    )
    assert first["input"]["selected_revisions"][2]["revision"] == "r1"
    assert first["input"]["snapshot_ids"] != second["input"]["snapshot_ids"]
    first["input"].pop("snapshot_ids")
    second["input"].pop("snapshot_ids")
    assert first == second


@pytest.mark.parametrize(
    "case",
    [
        "count",
        "duplicate",
        "uppercase",
        "mismatch",
        "bad_base64",
        "noncanonical_base64",
        "noncanonical_envelope",
        "series",
        "mapping",
        "future_tie",
        "extra_field",
        "wrong_options",
    ],
)
def test_group_tool_refuses_malformed_or_ambiguous_input(group, case: str) -> None:
    payloads, header, rows = group
    if case == "series":
        payloads[1] = _envelope(
            (header + "".join(rows[7:])).encode(), ResourceRef("series", "synthetic", "OTHER", "v1")
        )
    elif case == "mapping":
        raw = (header + "".join(rows[7:])).replace("available_at", "published_at").encode()
        payloads[1] = _envelope(raw, mapping={"available_at": "published_at"})
    elif case == "future_tie":
        future = rows[-1].replace("2025-01-15", "2025-01-20")
        payloads = [
            _envelope((header + "".join(rows[:7]) + future).encode()),
            _envelope((header + "".join(rows[7:]) + future.replace(",r1,", ",r9,")).encode()),
        ]
    elif case == "noncanonical_envelope":
        payloads[1] += b" "
    request = _request("select_snapshot_group", payloads)
    p = request["params"]
    if case == "count":
        p["snapshots_base64"].pop()
    elif case == "duplicate":
        p["snapshot_ids"][1] = p["snapshot_ids"][0]
    elif case == "uppercase":
        p["snapshot_ids"][0] = p["snapshot_ids"][0].upper()
    elif case == "mismatch":
        p["snapshot_ids"].reverse()
    elif case == "bad_base64":
        p["snapshots_base64"][0] = "!"
    elif case == "noncanonical_base64":
        p["snapshots_base64"][0] = "YR=="
    elif case == "extra_field":
        p["csv"] = "unexpected"
    elif case == "wrong_options":
        p["fast_window"] = 1
    original = copy.deepcopy(request)
    with pytest.raises(ValueError):
        invoke_local_tool(request)
    assert request == original


def test_group_tool_enforces_base64_transport_bound(group) -> None:
    payloads, _, _ = group
    request = _request("backtest_snapshot_group", payloads)
    request["params"]["snapshots_base64"][0] = "A" * (16 * 1024 * 1024 + 4)
    with pytest.raises(ValueError, match="base64 exceeds the tool limit"):
        invoke_local_tool(request)


@pytest.mark.parametrize("method", METHODS)
def test_documented_synthetic_generator_runs_through_tool(tmp_path: Path, method: str) -> None:
    generated = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/synthetic_snapshot_group_request.py"),
            "--method",
            method,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    request = json.loads(generated.stdout)
    assert request["method"] == method
    completed = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        cwd=tmp_path,
        input=generated.stdout,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(completed.stdout)
    assert result["ok"] and len(result["result"]["input"]["snapshot_ids"]) == 2
    assert result["result"] == invoke_local_tool(request)
