"""Causal rolling research, atomic snapshot batches and resumable backfill."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from research_simulation_support import ARGS, DECISIONS, HEADER, ROOT, SERIES

from vietquant import (
    encode_temporal_snapshot,
    invoke_local_tool,
    load_temporal_csv,
    research_from_manifest,
    research_run,
    store_temporal_backfill,
    store_temporal_batch,
    walk_forward_folds,
)
from vietquant.data.store import StoreError, create_store, get_snapshot, put_snapshot, put_snapshots


def test_local_tool_parity_and_refuses_unavailable_actions(tmp_path: Path) -> None:
    csv = (ROOT / "examples/synthetic_temporal.csv").read_text()
    request = {
        "method": "research",
        "params": {
            "series": SERIES.to_dict(),
            "csv": csv,
            "decisions": ["2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"],
            "test_size": 1,
        },
    }
    rows = load_temporal_csv(io.StringIO(csv), SERIES)
    assert invoke_local_tool(request) == research_run(
        rows, SERIES, [DECISIONS[0], DECISIONS[2]], test_size=1
    )
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps(request),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == {"ok": True, "result": invoke_local_tool(request)}
    refused = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps({"method": "submit_order", "params": {}}),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 2
    assert json.loads(refused.stdout) == {
        "ok": False,
        "error": {"code": "invalid_or_unsupported_request"},
    }


def test_walk_forward_purges_inclusive_horizon_and_rejects_empty_train() -> None:
    days = [datetime(2025, 1, day, tzinfo=UTC) for day in range(1, 7)]
    ends = list(days)
    ends[1] = days[3]
    result = walk_forward_folds(days, ends, train_size=3, test_size=1)
    assert result["folds"][0]["train"] == [days[0].isoformat(), days[2].isoformat()]
    assert result["folds"][0]["purged"] == [days[1].isoformat()]
    assert result["folds"][0]["test"] == [days[3].isoformat()]
    with pytest.raises(ValueError, match="no training"):
        walk_forward_folds(days, [days[-1]] * len(days), train_size=3, test_size=1)


def test_causal_rolling_research_manifest_tool_and_snapshot(tmp_path: Path) -> None:
    from copy import deepcopy
    from hashlib import sha256

    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    manifest_file = ROOT / "examples/synthetic_causal_manifest.json"
    raw = fixture.read_bytes()
    manifest = json.loads(manifest_file.read_text())
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]

    def evaluate(data: bytes, **options) -> dict:
        rows = load_temporal_csv(io.StringIO(data.decode()), SERIES)
        return research_run(
            rows,
            SERIES,
            times,
            test_size=2,
            gap=1,
            validation_size=1,
            validation_gap=1,
            causal_window=2,
            **options,
        )

    report = evaluate(raw)
    causal = report["causal_normalization"]
    assert causal["window"] == 2
    assert [item["reason"] for item in causal["values"]["train"]] == [
        "insufficient_history",
        "insufficient_history",
    ]
    for name in ("validation_gap", "validation"):
        row = causal["values"][name][0]
        assert Decimal(row["value"]) == 3
        assert row["fit_end"] < row["decision_at"]
    assert Decimal(causal["values"]["gap"][0]["value"]) == Decimal("-4.2")
    assert Decimal(causal["values"]["gap"][0]["mean"]) == Decimal("102.5")
    assert Decimal(causal["values"]["gap"][0]["standard_deviation"]) == Decimal("0.5")
    assert causal["values"]["test"][0]["fit_end"] == times[4].isoformat()
    assert causal["values"]["test"][1]["fit_end"] == times[5].isoformat()
    assert "normalization" not in report

    changed_future = evaluate(raw.replace(b",999\n", b",9999\n"))
    for name in ("train", "validation_gap", "validation", "gap"):
        assert changed_future["causal_normalization"]["values"][name] == causal["values"][name]
    assert changed_future["causal_normalization"]["values"]["test"] != causal["values"]["test"]
    changed_current = evaluate(raw.replace(b",106\n", b",206\n"))
    before = causal["values"]["validation"][0]
    after = changed_current["causal_normalization"]["values"]["validation"][0]
    assert (after["mean"], after["standard_deviation"], after["fit_end"]) == (
        before["mean"],
        before["standard_deviation"],
        before["fit_end"],
    )
    assert after["value"] != before["value"]
    zero = evaluate(raw.replace(b",102\n", b",100\n"))
    assert zero["causal_normalization"]["values"]["validation_gap"][0]["reason"] == "zero_variance"
    assert zero["causal_normalization"]["values"]["validation_gap"][0]["value"] is None

    sparse = b"\n".join(raw.splitlines()[:1] + raw.splitlines()[3:6]) + b"\n"
    missing = evaluate(sparse)["causal_normalization"]["values"]
    assert missing["validation_gap"][0]["reason"] == "history_mean_unavailable"
    assert missing["validation"][0]["reason"] == "history_mean_unavailable"
    assert missing["gap"][0]["value"] is not None
    with pytest.raises(ValueError, match="cannot be combined"):
        evaluate(raw, normalize_mean=True)
    rows = load_temporal_csv(io.StringIO(raw.decode()), SERIES)
    for bad in (True, 1, 100, 2.0):
        with pytest.raises(ValueError, match="causal_window"):
            research_run(rows, SERIES, times, test_size=1, causal_window=bad)
    with pytest.raises(ValueError, match="needs at least one"):
        research_run(rows, SERIES, times[:2], test_size=1, causal_window=2)
    close = (
        HEADER
        + "a,r1,2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,1\n"
        + "b,r1,2025-01-02T00:00:00Z,2025-01-02T00:00:00Z,2025-01-02T00:00:00Z,"
        + "1.000000000000000000000000000000001\n"
        + "c,r1,2025-01-03T00:00:00Z,2025-01-03T00:00:00Z,2025-01-03T00:00:00Z,2\n"
    )
    close_rows = load_temporal_csv(io.StringIO(close), SERIES)
    rounded = research_run(close_rows, SERIES, times[:3], test_size=1, causal_window=2)
    assert rounded["causal_normalization"]["values"]["test"][0]["reason"] == "zero_variance"
    assert any(
        "distinct underlying means may round equal" in warning for warning in rounded["warnings"]
    )

    pinned = research_from_manifest(manifest, raw)
    assert pinned["causal_normalization"] == causal
    assert pinned["run_request"]["causal_window"] == 2
    assert research_from_manifest(pinned["run_request"], raw) == pinned
    request = {
        "method": "research",
        "params": {
            "series": SERIES.to_dict(),
            "csv": raw.decode(),
            "decisions": [value.isoformat() for value in times],
            "test_size": 2,
            "gap": 1,
            "validation_size": 1,
            "validation_gap": 1,
            "causal_window": 2,
        },
    }
    assert invoke_local_tool(request)["causal_normalization"] == causal
    for value in (None, True):
        invalid_request = deepcopy(request)
        invalid_request["params"]["causal_window"] = value
        with pytest.raises(ValueError, match="causal_window"):
            invoke_local_tool(invalid_request)
        invalid_manifest = {**manifest, "causal_window": value}
        with pytest.raises(ValueError, match="causal_window"):
            research_from_manifest(invalid_manifest, raw)
    command = [sys.executable, "-m", "vietquant"]
    cli = subprocess.run(
        [*command, "research-run", str(manifest_file), str(fixture)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(cli.stdout) == pinned
    tool = subprocess.run(
        [*command, "tool"],
        input=json.dumps(request),
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(tool.stdout)["result"]["causal_normalization"] == causal

    database = tmp_path / "causal.sqlite"
    create_store(database, retain_local=True)
    payload, _ = encode_temporal_snapshot(raw, SERIES, {})
    snapshot = put_snapshot(database, payload, retain_local=True)["snapshot_id"]
    snap_manifest = deepcopy(manifest)
    snap_manifest["input"] = {"kind": "temporal_snapshot", "sha256": snapshot}
    snap = research_from_manifest(snap_manifest, payload)
    assert snap["causal_normalization"] == causal
    assert research_from_manifest(snap["run_request"], payload) == snap
    path = tmp_path / "causal-snapshot.json"
    path.write_text(json.dumps(snap_manifest))
    stored = subprocess.run(
        [*command, "store-research-run", str(database), str(path)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(stored.stdout) == snap
    changed_manifest = deepcopy(manifest)
    changed_manifest["input"]["sha256"] = sha256(raw + b"\n").hexdigest()
    with pytest.raises(ValueError, match="digest mismatch"):
        research_from_manifest(changed_manifest, raw)


@pytest.mark.parametrize("source", ["csv", "snapshot"])
def test_direct_causal_research_cli_parity_and_refusal(source: str, tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    raw = fixture.read_bytes()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    options = {"test_size": 2, "gap": 1, "validation_size": 1, "validation_gap": 1}
    rows = load_temporal_csv(io.StringIO(raw.decode()), SERIES)
    expected = research_run(rows, SERIES, times, causal_window=2, **options)
    request = {
        "method": "research",
        "params": {
            "series": SERIES.to_dict(),
            "csv": raw.decode(),
            "decisions": [instant.isoformat() for instant in times],
            "causal_window": 2,
            **options,
        },
    }
    assert invoke_local_tool(request) == expected
    prefix = [sys.executable, "-m", "vietquant"]
    if source == "csv":
        command = [*prefix, "research", str(fixture), *ARGS]
        before = None
    else:
        database = tmp_path / "causal-cli.sqlite"
        create_store(database, retain_local=True)
        payload, _ = encode_temporal_snapshot(raw, SERIES, {})
        snapshot_id = put_snapshot(database, payload, retain_local=True)["snapshot_id"]
        before = database.read_bytes()
        command = [*prefix, "store-research", str(database), snapshot_id]
    for instant in times:
        command.extend(["--at", instant.isoformat()])
    command.extend(
        ["--test-size", "2", "--gap", "1", "--validation-size", "1", "--validation-gap", "1"]
    )

    def call(*extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*command, *extra], cwd=tmp_path, text=True, capture_output=True, timeout=15
        )

    report = call("--causal-window", "2")
    assert report.returncode == 0 and report.stderr == ""
    actual = json.loads(report.stdout)
    assert actual.pop("input")["source"].startswith("caller-supplied local")
    assert actual == expected
    assert Decimal(actual["causal_normalization"]["values"]["gap"][0]["value"]) == Decimal("-4.2")
    changed_raw = raw.replace(b",999\n", b",9999\n")
    assert changed_raw != raw
    changed_command = [*command]
    if source == "csv":
        changed_path = tmp_path / "changed.csv"
        changed_path.write_bytes(changed_raw)
        changed_command[4] = str(changed_path)
    else:
        changed_payload, _ = encode_temporal_snapshot(changed_raw, SERIES, {})
        changed_id = put_snapshot(database, changed_payload, retain_local=True)["snapshot_id"]
        changed_command[5] = changed_id
        before = database.read_bytes()
    changed = subprocess.run(
        [*changed_command, "--causal-window", "2"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert changed.returncode == 0 and changed.stderr == ""
    altered = json.loads(changed.stdout)["causal_normalization"]["values"]
    original = actual["causal_normalization"]["values"]
    for partition in ("train", "validation_gap", "validation", "gap"):
        assert altered[partition] == original[partition]
    assert altered["test"] != original["test"]
    default = call()
    assert default.returncode == 0 and default.stderr == ""
    default_report = json.loads(default.stdout)
    default_report.pop("input")
    assert default_report == research_run(rows, SERIES, times, **options)
    for extra in (
        ("--causal-window", "1"),
        ("--causal-window", "100"),
        ("--causal-window", "7"),
        ("--causal-window", "2", "--normalize-mean"),
    ):
        refused = call(*extra)
        assert refused.returncode == 2 and refused.stdout == "" and "error" in refused.stderr
    assert fixture.read_bytes() == raw
    if source == "snapshot":
        assert database.read_bytes() == before


def test_train_only_normalization_public_paths_and_zero_variance(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    text = fixture.read_text()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 5)]

    def evaluate(raw: str) -> dict:
        rows = load_temporal_csv(io.StringIO(raw), SERIES)
        return research_run(rows, SERIES, times, test_size=1, gap=1, normalize_mean=True)

    result = evaluate(text)
    normal = result["normalization"]
    assert Decimal(normal["mean"]) == Decimal("100.5")
    assert Decimal(normal["standard_deviation"]) == Decimal("0.5")
    assert [Decimal(item["value"]) for item in normal["values"]["train"]] == [-1, 1]
    assert Decimal(normal["values"]["gap"][0]["value"]) == 3
    assert Decimal(normal["values"]["test"][0]["value"]) == 5
    changed = text.replace(",104\n", ",204\n").replace(",106\n", ",206\n")
    future = evaluate(changed)["normalization"]
    assert (future["mean"], future["standard_deviation"], future["values"]["train"]) == (
        normal["mean"],
        normal["standard_deviation"],
        normal["values"]["train"],
    )
    assert Decimal(future["values"]["test"][0]["value"]) == 105
    with pytest.raises(ValueError, match="nonzero finite variance"):
        evaluate(text.replace(",102\n", ",100\n"))

    request = {
        "method": "research",
        "params": {
            "series": SERIES.to_dict(),
            "csv": text,
            "decisions": [time.isoformat() for time in times],
            "test_size": 1,
            "gap": 1,
            "normalize_mean": True,
        },
    }
    assert invoke_local_tool(request)["normalization"] == normal
    options = [value for time in times for value in ("--at", time.isoformat())]
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "research",
            str(fixture),
            *ARGS,
            *options,
            "--test-size",
            "1",
            "--gap",
            "1",
            "--normalize-mean",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout)["normalization"] == normal
    database = tmp_path / "normalized.sqlite"
    command = [sys.executable, "-m", "vietquant"]
    subprocess.run(
        [*command, "store-init", str(database), "--retain-local"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    stored = subprocess.run(
        [*command, "store-put", str(database), str(fixture), *ARGS, "--retain-local"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    snapshot_id = json.loads(stored.stdout)["snapshot_id"]
    snapshot = subprocess.run(
        [
            *command,
            "store-research",
            str(database),
            snapshot_id,
            *options,
            "--test-size",
            "1",
            "--gap",
            "1",
            "--normalize-mean",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(snapshot.stdout)["normalization"] == normal

    all_times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    rows = load_temporal_csv(io.StringIO(text), SERIES)
    split = research_run(
        rows,
        SERIES,
        all_times,
        test_size=2,
        gap=1,
        validation_size=1,
        validation_gap=1,
        normalize_mean=True,
    )
    assert [
        len(split[key]) for key in ("train", "validation_gap", "validation", "gap", "test")
    ] == [2, 1, 1, 1, 2]
    assert split["validation"][0]["decision_at"] == all_times[3].isoformat()
    assert split["normalization"]["mean"] == "100.5"
    assert Decimal(split["normalization"]["values"]["validation"][0]["value"]) == 5
    mutated = load_temporal_csv(io.StringIO(text.replace(",106\n", ",206\n")), SERIES)
    changed_split = research_run(
        mutated,
        SERIES,
        all_times,
        test_size=2,
        gap=1,
        validation_size=1,
        validation_gap=1,
        normalize_mean=True,
    )
    assert changed_split["normalization"]["mean"] == split["normalization"]["mean"]
    assert (
        changed_split["normalization"]["values"]["train"]
        == split["normalization"]["values"]["train"]
    )
    assert (
        changed_split["normalization"]["values"]["validation"]
        != split["normalization"]["values"]["validation"]
    )
    with pytest.raises(ValueError, match="requires a validation"):
        research_run(rows, SERIES, all_times, test_size=1, validation_gap=1)
    with pytest.raises(ValueError, match="at least one train"):
        research_run(
            rows, SERIES, all_times, test_size=2, gap=1, validation_size=3, validation_gap=1
        )

    validation_args = [value for time in all_times for value in ("--at", time.isoformat())]
    validation_args += [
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
    direct = subprocess.run(
        [*command, "research", str(fixture), *ARGS, *validation_args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    stored_validation = subprocess.run(
        [*command, "store-research", str(database), snapshot_id, *validation_args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(direct.stdout)["normalization"] == split["normalization"]
    assert json.loads(stored_validation.stdout)["normalization"] == split["normalization"]
    request["params"].update(
        decisions=[time.isoformat() for time in all_times],
        test_size=2,
        validation_size=1,
        validation_gap=1,
    )
    assert invoke_local_tool(request)["normalization"] == split["normalization"]


def test_opt_in_snapshot_idempotence_and_corruption_refusal(tmp_path: Path) -> None:
    path = tmp_path / "store.db"
    payload = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    with pytest.raises(StoreError):
        create_store(path)
    assert not path.exists()
    create_store(path, retain_local=True)
    assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(StoreError):
        put_snapshot(path, payload)
    first = put_snapshot(path, payload, retain_local=True)
    repeated = put_snapshot(path, payload, retain_local=True)
    assert first["created"] is True and repeated["created"] is False
    assert first["snapshot_id"] == repeated["snapshot_id"]
    assert get_snapshot(path, first["snapshot_id"]) == payload
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE snapshots SET payload = ?", (b"corrupt",))
    with pytest.raises(StoreError, match="integrity"):
        get_snapshot(path, first["snapshot_id"])


def test_atomic_snapshot_batch_cli_library_and_rollback(tmp_path: Path) -> None:
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    revised = raw.replace(b"103.25", b"104.25")
    path = tmp_path / "batch.sqlite"
    create_store(path, retain_local=True)
    first_path, second_path = tmp_path / "a.csv", tmp_path / "b.csv"
    first_path.write_bytes(raw)
    second_path.write_bytes(revised)
    command = [sys.executable, "-m", "vietquant", "store-put-batch", str(path)]

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*command, *args], cwd=tmp_path, text=True, capture_output=True)

    before = path.read_bytes()
    denied = run(str(first_path), str(second_path), *ARGS)
    assert denied.returncode == 2 and not denied.stdout and path.read_bytes() == before
    invalid = tmp_path / "invalid.csv"
    invalid.write_bytes(revised.replace(b"104.25", b"not-a-number"))
    denied = run(str(first_path), str(invalid), *ARGS, "--retain-local")
    assert denied.returncode == 2 and not denied.stdout and path.read_bytes() == before
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(
        json.dumps({"reject_on": ["out_of_range"], "minimum": "0", "maximum": "104"})
    )
    denied = run(
        str(first_path),
        str(second_path),
        *ARGS,
        "--retain-local",
        "--quality-policy",
        str(policy_file),
    )
    assert denied.returncode == 2 and not denied.stdout and path.read_bytes() == before

    accepted = run(str(first_path), str(second_path), str(first_path), *ARGS, "--retain-local")
    assert accepted.returncode == 0, accepted.stderr
    items = json.loads(accepted.stdout)["items"]
    assert [item["created"] for item in items] == [True, True, False]
    assert items[0]["snapshot_id"] == items[2]["snapshot_id"] != items[1]["snapshot_id"]
    assert (
        get_snapshot(path, items[0]["snapshot_id"]) == encode_temporal_snapshot(raw, SERIES, {})[0]
    )
    assert (
        get_snapshot(path, items[1]["snapshot_id"])
        == encode_temporal_snapshot(revised, SERIES, {})[0]
    )
    repeated = store_temporal_batch(path, [raw, revised], SERIES, {}, retain_local=True)
    assert [item["created"] for item in repeated] == [False, False]
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 2

    third = raw.replace(b"103.25", b"105.25")
    fourth = raw.replace(b"103.25", b"106.25")
    third_path, fourth_path = tmp_path / "c.csv", tmp_path / "d.csv"
    third_path.write_bytes(third)
    fourth_path.write_bytes(fourth)
    fourth_digest = sha256(encode_temporal_snapshot(fourth, SERIES, {})[0]).hexdigest()
    third_digest = sha256(encode_temporal_snapshot(third, SERIES, {})[0]).hexdigest()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER abort_batch BEFORE INSERT ON snapshots "
            f"WHEN NEW.digest = '{fourth_digest}' "
            "BEGIN SELECT RAISE(ABORT, 'injected batch failure'); END"
        )
    aborted = run(str(third_path), str(fourth_path), *ARGS, "--retain-local")
    assert aborted.returncode == 2 and not aborted.stdout
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 2
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM snapshots WHERE digest = ?", (third_digest,)
            ).fetchone()[0]
            == 0
        )
        connection.execute("DROP TRIGGER abort_batch")

    first_new = b"first-new"
    second_new = b"force-abort"
    abort_digest = sha256(second_new).hexdigest()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER abort_batch BEFORE INSERT ON snapshots "
            f"WHEN NEW.digest = '{abort_digest}' "
            "BEGIN SELECT RAISE(ABORT, 'injected batch failure'); END"
        )
    with pytest.raises(StoreError, match="unable to access"):
        put_snapshots(path, [first_new, second_new], retain_local=True)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 2
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM snapshots WHERE digest = ?", (sha256(first_new).hexdigest(),)
            ).fetchone()[0]
            == 0
        )
        connection.execute("DROP TRIGGER abort_batch")
    assert [
        item["created"] for item in put_snapshots(path, [first_new, second_new], retain_local=True)
    ] == [True, True]

    missing = tmp_path / "missing.sqlite"
    with pytest.raises(StoreError):
        store_temporal_batch(missing, [raw], SERIES, {}, retain_local=True)
    assert not missing.exists()
    with pytest.raises(StoreError):
        put_snapshots(path, [b"x"], retain_local=False)
    for invalid_batch in ([], [b""], [b"x"] * 17, [b"x", None]):
        with pytest.raises(StoreError):
            put_snapshots(path, invalid_batch, retain_local=True)
    oversized = b"x" * (16 * 1024 * 1024)
    with pytest.raises(StoreError, match="32 MiB"):
        put_snapshots(path, [oversized, oversized, oversized], retain_local=True)


def test_snapshot_batch_does_not_coerce_invalid_quality_policies(tmp_path: Path) -> None:
    path = tmp_path / "policy.sqlite"
    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    create_store(path, retain_local=True)
    invalid_policies = (
        {"reject_on": ("empty",)},
        {"reject_on": ["missing_period"], "expected_periods": ("2024-12",)},
    )
    for policy in invalid_policies:
        with pytest.raises(ValueError):
            encode_temporal_snapshot(raw, SERIES, {}, quality_policy=policy)
        with pytest.raises(ValueError):
            store_temporal_batch(path, [raw], SERIES, {}, retain_local=True, quality_policy=policy)
        with sqlite3.connect(path) as connection:
            assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 0
    result = store_temporal_batch(
        path, [raw], SERIES, {}, retain_local=True, quality_policy={"reject_on": ["empty"]}
    )
    assert result[0]["created"] is True


def test_snapshot_batch_uses_one_policy_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vietquant.data import temporal_store

    path = tmp_path / "policy-copy.sqlite"
    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    revised = raw.replace(b"103.25", b"104.25")
    create_store(path, retain_local=True)
    policy = {"reject_on": ["empty"]}
    calls = []
    original_encode = temporal_store.encode_temporal_snapshot

    def mutate_after_first(*args, **kwargs):
        result = original_encode(*args, **kwargs)
        calls.append(True)
        if len(calls) == 1:
            policy["reject_on"].append("unsupported")
        return result

    monkeypatch.setattr(temporal_store, "encode_temporal_snapshot", mutate_after_first)
    items = store_temporal_batch(
        path, [raw, revised], SERIES, {}, retain_local=True, quality_policy=policy
    )
    assert len(calls) == 2
    assert [item["created"] for item in items] == [True, True]
    assert policy["reject_on"] == ["empty", "unsupported"]


def test_snapshot_batch_concurrent_retry_and_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import concurrent.futures
    import threading

    from vietquant.data import store as snapshot_store

    path = tmp_path / "concurrent.sqlite"
    create_store(path, retain_local=True)
    barrier = threading.Barrier(2)

    def writer() -> list[dict[str, object]]:
        barrier.wait(timeout=5)
        return put_snapshots(path, [b"one", b"two", b"one"], retain_local=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: writer(), range(2)))
    assert sorted(sum(bool(item["created"]) for item in batch) for batch in results) == [0, 2]
    assert [item["snapshot_id"] for item in results[0]] == [
        item["snapshot_id"] for item in results[1]
    ]
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 2
    monkeypatch.setattr(snapshot_store, "_MAX_SNAPSHOTS", 3)
    with pytest.raises(StoreError, match="capacity"):
        put_snapshots(path, [b"three", b"four"], retain_local=True)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 2
    assert put_snapshots(path, [b"one", b"three"], retain_local=True)[1]["created"] is True
    assert put_snapshots(path, [b"one", b"three"], retain_local=True)[1]["created"] is False


@pytest.mark.skipif(os.name != "posix", reason="process failpoints use POSIX pipes and SIGKILL")
@pytest.mark.parametrize("stage", ["during_insert", "after_commit"])
def test_snapshot_batch_process_death_and_retry(tmp_path: Path, stage: str) -> None:
    import select
    import signal
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    revised = raw.replace(b"103.25", b"104.25")
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    first.write_bytes(raw)
    second.write_bytes(revised)
    database = tmp_path / "crash.sqlite"
    create_store(database, retain_local=True)
    prior = put_snapshot(database, b"prior", retain_local=True)["snapshot_id"]
    expected = [encode_temporal_snapshot(data, SERIES, {})[0] for data in (raw, revised)]
    ids = [sha256(payload).hexdigest() for payload in expected]

    if stage == "during_insert":
        with sqlite3.connect(database) as connection:
            connection.execute(
                "CREATE TRIGGER pause_first AFTER INSERT ON snapshots "
                f"WHEN NEW.digest = '{ids[0]}' BEGIN SELECT test_pause(); END"
            )

    worker = r"""
import os, sys, time
from contextlib import contextmanager
import vietquant
from vietquant.data import store as snapshot_store
from vietquant.data import temporal_store

stage, database, first, second = sys.argv[1:]
def pause():
    os.write(1, b"READY\n")
    time.sleep(60)
    return 0

if stage == "during_insert":
    original_open = snapshot_store._open
    @contextmanager
    def hooked_open(path, *, writable):
        with original_open(path, writable=writable) as connection:
            connection.create_function("test_pause", 0, pause)
            yield connection
    snapshot_store._open = hooked_open
else:
    original_put = temporal_store.put_snapshots
    def hooked_put(*args, **kwargs):
        result = original_put(*args, **kwargs)
        pause()
        return result
    temporal_store.put_snapshots = hooked_put

raise SystemExit(vietquant.main([
    "store-put-batch", database, first, second, "--retain-local", "--kind", "series",
    "--namespace", "synthetic", "--name", "CPI", "--version", "v1",
]))
"""
    process = subprocess.Popen(
        [sys.executable, "-c", worker, stage, str(database), str(first), str(second)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], 15)
        assert ready and process.stdout.readline() == "READY\n", "worker did not reach failpoint"
        process.kill()
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == -signal.SIGKILL, stderr
        assert not stdout
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=15)

    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        stored = {row[0] for row in connection.execute("SELECT digest FROM snapshots")}
        assert stored == ({prior} if stage == "during_insert" else {prior, *ids})
        if stage == "during_insert":
            connection.execute("DROP TRIGGER pause_first")

    retry = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "store-put-batch",
            str(database),
            str(first),
            str(second),
            *ARGS,
            "--retain-local",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    items = json.loads(retry.stdout)["items"]
    assert [item["snapshot_id"] for item in items] == ids
    assert [item["created"] for item in items] == [stage == "during_insert"] * 2
    assert get_snapshot(database, prior) == b"prior"
    assert [get_snapshot(database, digest) for digest in ids] == expected


def test_resumable_temporal_backfill_library_and_cli(tmp_path: Path) -> None:
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    inputs = [raw.replace(b"103.25", value) for value in (b"103.25", b"104.25", b"105.25")]
    manifest = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": SERIES.to_dict(),
        "inputs": [sha256(item).hexdigest() for item in inputs],
        "batch_size": 2,
        "quality_policy": {"reject_on": ["empty"]},
    }
    database = tmp_path / "backfill.sqlite"
    create_store(database, retain_local=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    paths = [tmp_path / f"{index}.csv" for index in range(len(inputs))]
    for path, raw_input in zip(paths, inputs, strict=True):
        path.write_bytes(raw_input)

    command = [
        sys.executable,
        "-m",
        "vietquant",
        "store-backfill",
        str(database),
        str(manifest_path),
        *(str(path) for path in paths),
    ]
    before = database.read_bytes()
    denied = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert denied.returncode == 2 and not denied.stdout and database.read_bytes() == before
    first = subprocess.run(
        [*command, "--retain-local"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    first_report = json.loads(first.stdout)
    assert first_report["next_index"] == 2 and not first_report["complete"]
    assert [item["created_this_call"] for item in first_report["items"]] == [True, True, False]
    assert [item["stored"] for item in first_report["items"]] == [True, True, False]
    stored_before = database.read_bytes()
    inspected = subprocess.run(
        [*command, "--inspect"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    report = json.loads(inspected.stdout)
    assert report["next_index"] == 2 and database.read_bytes() == stored_before
    assert not any(item["created_this_call"] for item in report["items"])
    assert report["manifest_id"] == first_report["manifest_id"]
    assert (
        store_temporal_backfill(
            database, first_report["resolved_manifest"], inputs, inspect_only=True
        )
        == report
    )
    changed = {**manifest, "batch_size": 1}
    changed_report = store_temporal_backfill(database, changed, inputs, inspect_only=True)
    assert changed_report["manifest_id"] != report["manifest_id"]
    assert changed_report["next_index"] == report["next_index"]
    assert [item["snapshot_id"] for item in changed_report["items"]] == [
        item["snapshot_id"] for item in report["items"]
    ]
    # The manifest pins every input, including a not-yet-imported file.
    paths[2].write_bytes(inputs[2] + b"\n")
    denied = subprocess.run(
        [*command, "--retain-local"], cwd=tmp_path, capture_output=True, text=True
    )
    assert denied.returncode == 2 and not denied.stdout and database.read_bytes() == stored_before
    paths[2].write_bytes(inputs[2])

    second = subprocess.run(
        [*command, "--retain-local"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    completed = json.loads(second.stdout)
    assert completed["complete"] and completed["next_index"] == 3
    assert [item["created_this_call"] for item in completed["items"]] == [False, False, True]
    assert [get_snapshot(database, item["snapshot_id"]) for item in completed["items"]] == [
        encode_temporal_snapshot(raw_input, SERIES, {})[0] for raw_input in inputs
    ]
    repeated = store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert repeated["complete"] and not any(item["created_this_call"] for item in repeated["items"])
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 3


def test_backfill_rejects_bad_inputs_and_rolls_back_chunk(tmp_path: Path) -> None:
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    inputs = [raw.replace(b"103.25", value) for value in (b"103.25", b"104.25", b"105.25")]
    manifest = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": SERIES.to_dict(),
        "inputs": [sha256(item).hexdigest() for item in inputs],
        "batch_size": 2,
    }
    database = tmp_path / "backfill.sqlite"
    create_store(database, retain_local=True)
    original = database.read_bytes()
    invalid_manifests = [
        {**manifest, "inputs": [*manifest["inputs"][:2], "0" * 64]},
        {**manifest, "inputs": [manifest["inputs"][0]] * 3},
        {**manifest, "batch_size": True},
        {**manifest, "quality_policy": {"reject_on": ("empty",)}},
        {**manifest, "unexpected": 1},
        {
            **manifest,
            "quality_policy": {"reject_on": ["out_of_range"], "minimum": "0", "maximum": "104"},
        },
    ]
    for invalid in invalid_manifests:
        with pytest.raises(ValueError):
            store_temporal_backfill(database, invalid, inputs, retain_local=True)
        assert database.read_bytes() == original
    with pytest.raises(ValueError):
        store_temporal_backfill(database, manifest, inputs[:-1], retain_local=True)
    with pytest.raises(StoreError):
        store_temporal_backfill(database, manifest, inputs)
    assert database.read_bytes() == original

    second_digest = sha256(encode_temporal_snapshot(inputs[1], SERIES, {})[0]).hexdigest()
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TRIGGER abort_backfill BEFORE INSERT ON snapshots "
            f"WHEN NEW.digest = '{second_digest}' "
            "BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )
    with pytest.raises(StoreError):
        store_temporal_backfill(database, manifest, inputs, retain_local=True)
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 0
        connection.execute("DROP TRIGGER abort_backfill")
    imported = store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert imported["next_index"] == 2
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE snapshots SET payload = ? WHERE digest = ?",
            (b"corrupt", imported["items"][0]["snapshot_id"]),
        )
    with pytest.raises(StoreError):
        store_temporal_backfill(database, manifest, inputs, retain_local=True)
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 2


def test_backfill_reuses_existing_snapshots_and_respects_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hashlib import sha256

    from vietquant.data import store as snapshot_store

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    inputs = [raw.replace(b"103.25", value) for value in (b"103.25", b"104.25", b"105.25")]
    manifest = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": SERIES.to_dict(),
        "inputs": [sha256(item).hexdigest() for item in inputs],
        "batch_size": 1,
    }
    database = tmp_path / "capacity.sqlite"
    create_store(database, retain_local=True)
    preexisting = encode_temporal_snapshot(inputs[2], SERIES, {})[0]
    prior = put_snapshot(database, preexisting, retain_local=True)["snapshot_id"]
    monkeypatch.setattr(snapshot_store, "_MAX_SNAPSHOTS", 2)
    initial = store_temporal_backfill(database, manifest, inputs, inspect_only=True)
    assert [item["stored"] for item in initial["items"]] == [False, False, True]
    first = store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert first["next_index"] == 1 and not first["complete"]
    assert [item["created_this_call"] for item in first["items"]] == [True, False, False]
    with pytest.raises(StoreError, match="capacity"):
        store_temporal_backfill(database, manifest, inputs, retain_local=True)
    after = store_temporal_backfill(database, manifest, inputs, inspect_only=True)
    assert [item["stored"] for item in after["items"]] == [True, False, True]
    assert get_snapshot(database, prior) == preexisting
    monkeypatch.setattr(snapshot_store, "_MAX_SNAPSHOTS", 3)
    final = store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert final["complete"] and final["next_index"] == 3
    assert [item["created_this_call"] for item in final["items"]] == [False, True, False]
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 3


def test_backfill_concurrent_calls_do_not_duplicate_snapshots(tmp_path: Path) -> None:
    import concurrent.futures
    import threading
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    inputs = [raw.replace(b"103.25", value) for value in (b"103.25", b"104.25", b"105.25")]
    manifest = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": SERIES.to_dict(),
        "inputs": [sha256(item).hexdigest() for item in inputs],
        "batch_size": 2,
    }
    database = tmp_path / "concurrent-backfill.sqlite"
    create_store(database, retain_local=True)
    barrier = threading.Barrier(2)

    def writer() -> dict:
        barrier.wait(timeout=5)
        return store_temporal_backfill(database, manifest, inputs, retain_local=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(lambda _: writer(), range(2)))
    final = store_temporal_backfill(database, manifest, inputs, retain_local=True)
    reports.append(final)
    assert final["complete"]
    assert sum(item["created_this_call"] for report in reports for item in report["items"]) == 3
    assert len({report["manifest_id"] for report in reports}) == 1
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == 3


@pytest.mark.skipif(os.name != "posix", reason="process failpoints use POSIX pipes and SIGKILL")
@pytest.mark.parametrize("stage", ["during_insert", "after_commit"])
def test_backfill_restarts_after_process_death(tmp_path: Path, stage: str) -> None:
    import select
    import signal
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    inputs = [raw, raw.replace(b"103.25", b"104.25")]
    manifest = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": SERIES.to_dict(),
        "inputs": [sha256(item).hexdigest() for item in inputs],
        "batch_size": 1,
    }
    database = tmp_path / "backfill.sqlite"
    create_store(database, retain_local=True)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    files = [tmp_path / "first.csv", tmp_path / "second.csv"]
    for file, contents in zip(files, inputs, strict=True):
        file.write_bytes(contents)
    first_id = sha256(encode_temporal_snapshot(inputs[0], SERIES, {})[0]).hexdigest()
    if stage == "during_insert":
        with sqlite3.connect(database) as connection:
            connection.execute(
                "CREATE TRIGGER backfill_pause AFTER INSERT ON snapshots "
                f"WHEN NEW.digest = '{first_id}' BEGIN SELECT test_pause(); END"
            )
    worker = r"""
import os, sys, time
from contextlib import contextmanager
import vietquant
from vietquant.data import store as snapshot_store
from vietquant.data import temporal_store
stage, database, manifest, first, second = sys.argv[1:]
def pause():
    os.write(1, b"READY\n")
    time.sleep(60)
    return 0
if stage == "during_insert":
    original = snapshot_store._open
    @contextmanager
    def hooked(path, *, writable):
        with original(path, writable=writable) as connection:
            connection.create_function("test_pause", 0, pause)
            yield connection
    snapshot_store._open = hooked
else:
    original = temporal_store.put_snapshots
    def hooked(*args, **kwargs):
        result = original(*args, **kwargs)
        pause()
        return result
    temporal_store.put_snapshots = hooked
raise SystemExit(vietquant.main([
    "store-backfill", database, manifest, first, second, "--retain-local"
]))
"""
    process = subprocess.Popen(
        [sys.executable, "-c", worker, stage, str(database), str(path), *(str(p) for p in files)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        ready, _, _ = select.select([process.stdout], [], [], 15)
        assert ready and process.stdout.readline() == "READY\n"
        process.kill()
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == -signal.SIGKILL, stderr
        assert not stdout
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=15)
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        stored = {row[0] for row in connection.execute("SELECT digest FROM snapshots")}
        assert stored == (set() if stage == "during_insert" else {first_id})
        if stage == "during_insert":
            connection.execute("DROP TRIGGER backfill_pause")

    command = [
        sys.executable,
        "-m",
        "vietquant",
        "store-backfill",
        str(database),
        str(path),
        *(str(p) for p in files),
    ]
    status = json.loads(
        subprocess.run(
            [*command, "--inspect"], cwd=tmp_path, capture_output=True, text=True, check=True
        ).stdout
    )
    assert status["next_index"] == (0 if stage == "during_insert" else 1)
    first = json.loads(
        subprocess.run(
            [*command, "--retain-local"], cwd=tmp_path, capture_output=True, text=True, check=True
        ).stdout
    )
    if stage == "during_insert":
        assert first["next_index"] == 1 and not first["complete"]
        final = json.loads(
            subprocess.run(
                [*command, "--retain-local"],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
    else:
        final = first
    assert final["complete"] and final["next_index"] == 2
    assert [get_snapshot(database, item["snapshot_id"]) for item in final["items"]] == [
        encode_temporal_snapshot(raw_input, SERIES, {})[0] for raw_input in inputs
    ]


def test_snapshot_cli_binds_identity_and_replays_research(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "vietquant"]
    database = tmp_path / "snapshots.db"

    def run(*args):
        return subprocess.run(
            [*command, *map(str, args)], cwd=tmp_path, capture_output=True, text=True, check=False
        )

    denied = run("store-init", database)
    assert denied.returncode == 2 and not database.exists()
    assert run("store-init", database, "--retain-local").returncode == 0
    fixture = ROOT / "examples/synthetic_temporal.csv"
    denied = run("store-put", database, fixture, *ARGS)
    assert denied.returncode == 2
    first = run("store-put", database, fixture, *ARGS, "--retain-local")
    assert first.returncode == 0, first.stderr
    snapshot = json.loads(first.stdout)
    repeated = json.loads(run("store-put", database, fixture, *ARGS, "--retain-local").stdout)
    assert snapshot["created"] is True and repeated["created"] is False
    assert snapshot["snapshot_id"] == repeated["snapshot_id"]
    changed = json.loads(
        run(
            "store-put",
            database,
            fixture,
            "--kind",
            "series",
            "--namespace",
            "synthetic",
            "--name",
            "OTHER",
            "--version",
            "v1",
            "--retain-local",
        ).stdout
    )
    assert changed["snapshot_id"] != snapshot["snapshot_id"]
    replay = run(
        "store-research",
        database,
        snapshot["snapshot_id"],
        "--at",
        "2025-01-06T00:00:00Z",
        "--at",
        "2025-01-08T00:00:00Z",
        "--test-size",
        "1",
    )
    assert replay.returncode == 0, replay.stderr
    report = json.loads(replay.stdout)
    assert report["series"] == SERIES.to_dict()
    assert report["train"][0]["observations"][-1]["revision"] == "r1"
    assert report["test"][0]["observations"][-1]["revision"] == "r2"
