"""Content-pinned research manifests and grouped snapshot replays."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from research_simulation_support import ARGS, DECISIONS, HEADER, R1, R2, ROOT, SERIES

from vietquant import (
    QualityPolicyError,
    ResourceRef,
    encode_temporal_snapshot,
    invoke_local_tool,
    load_temporal_csv,
    research_from_manifest,
    research_run,
    store_temporal_backfill,
    temporal_quality,
)
from vietquant.data.store import StoreError, create_store, get_snapshot, put_snapshot
from vietquant.sim.stream import (
    simulate_scenario,
)


def test_content_pinned_research_manifest_library_cli_and_tool(tmp_path: Path) -> None:
    from copy import deepcopy

    fixture = ROOT / "examples/synthetic_temporal.csv"
    manifest_file = ROOT / "examples/synthetic_research_manifest.json"
    manifest = json.loads(manifest_file.read_text())
    raw = fixture.read_bytes()
    first = research_from_manifest(manifest, raw)
    assert first["train"][0]["observations"][-1]["revision"] == "r1"
    assert first["test"][0]["observations"][-1]["revision"] == "r2"
    assert first["summaries"]["train"][0]["mean"] == "99.75"
    assert first["summaries"]["test"][0]["mean"] == "101.375"
    assert research_from_manifest(first["run_request"], raw) == first
    assert research_from_manifest(manifest, raw) == first
    with pytest.raises(ValueError, match="digest mismatch"):
        research_from_manifest(manifest, raw.replace(b"103.25", b"999.00"))
    for broken in (
        {**manifest, "unknown": True},
        {**manifest, "schema": "vietquant.research-run.v2"},
        {**manifest, "input": {"kind": "temporal_csv", "sha256": "A" * 64}},
        {**manifest, "quality_policy": None},
        {**manifest, "series": {**manifest["series"], "name": "\ud800"}},
        {**manifest, "series": {**manifest["series"], "name": "é" * 11_000}},
    ):
        with pytest.raises(ValueError):
            research_from_manifest(broken, raw)
    policy_request = deepcopy(manifest)
    policy_request["quality_policy"] = {"reject_on": ["late_ingestion"]}
    with pytest.raises(QualityPolicyError):
        research_from_manifest(policy_request, raw)
    policy_request["quality_policy"] = {"reject_on": ["duplicate_revision"]}
    accepted = research_from_manifest(policy_request, raw)
    assert accepted["quality_policy"]["status"] == "accepted"
    assert research_from_manifest(accepted["run_request"], raw) == accepted
    request = {
        "method": "research_from_manifest",
        "params": {"manifest": manifest, "csv": raw.decode()},
    }
    assert invoke_local_tool(request) == first
    assert (
        "research_from_manifest"
        in invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    )
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "research-run", str(manifest_file), str(fixture)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == first
    tool_cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps(request),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(tool_cli.stdout) == {"ok": True, "result": first}
    bad_csv = tmp_path / "changed.csv"
    bad_csv.write_bytes(raw + b"\n")
    refused = subprocess.run(
        [sys.executable, "-m", "vietquant", "research-run", str(manifest_file), str(bad_csv)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 2 and refused.stdout == ""
    request["params"]["csv"] += "\n"
    tool_refused = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps(request),
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert tool_refused.returncode == 2 and json.loads(tool_refused.stdout)["ok"] is False
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(
        '{"schema":"vietquant.research-run.v1","schema":"vietquant.research-run.v1"}'
    )
    refused = subprocess.run(
        [sys.executable, "-m", "vietquant", "research-run", str(duplicate), str(fixture)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 2 and refused.stdout == ""

    import hashlib

    prices = (ROOT / "examples/synthetic_temporal_prices.csv").read_bytes()
    extended = deepcopy(manifest)
    extended["input"]["sha256"] = hashlib.sha256(prices).hexdigest()
    extended["decisions"] = [f"2025-01-{day:02d}T10:00:00Z" for day in range(1, 8)]
    extended.update({"validation_size": 1, "validation_gap": 1, "gap": 1, "normalize_mean": True})
    full = research_from_manifest(extended, prices)
    assert [
        len(full.get(name, [])) for name in ("train", "validation_gap", "validation", "gap", "test")
    ] == [3, 1, 1, 1, 1]
    assert research_from_manifest(full["run_request"], prices) == full
    mapped = raw.replace(b"available_at", b"published_at", 1)
    renamed = deepcopy(manifest)
    renamed["input"]["sha256"] = hashlib.sha256(mapped).hexdigest()
    renamed["columns"] = {"available_at": "published_at"}
    mapped_report = research_from_manifest(renamed, mapped)
    assert mapped_report["train"] == first["train"] and mapped_report["test"] == first["test"]
    assert research_from_manifest(mapped_report["run_request"], mapped) == mapped_report


def test_snapshot_research_manifest_replays_and_refuses_mismatches(tmp_path: Path) -> None:
    import base64
    from copy import deepcopy
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    payload, _ = encode_temporal_snapshot(raw, SERIES, {})
    database = tmp_path / "snapshots.sqlite"
    create_store(database, retain_local=True)
    snapshot = put_snapshot(database, payload, retain_local=True)["snapshot_id"]
    assert snapshot == sha256(payload).hexdigest()
    manifest = json.loads((ROOT / "examples/synthetic_research_manifest.json").read_text())
    manifest["input"] = {"kind": "temporal_snapshot", "sha256": snapshot}
    manifest["quality_policy"] = {"reject_on": ["duplicate_revision"]}
    report = research_from_manifest(manifest, payload)
    assert report["run_request"]["input"] == manifest["input"]
    assert report["series"] == SERIES.to_dict()
    assert report["train"][0]["observations"][-1]["revision"] == "r1"
    assert report["test"][0]["observations"][-1]["revision"] == "r2"
    assert report["quality_policy"]["status"] == "accepted"
    assert research_from_manifest(report["run_request"], payload) == report
    wire = base64.b64encode(payload).decode("ascii")
    csv_manifest = deepcopy(manifest)
    csv_manifest["input"] = {"kind": "temporal_csv", "sha256": sha256(raw).hexdigest()}
    csv_report = research_from_manifest(csv_manifest, raw)
    assert report["train"] == csv_report["train"] and report["test"] == csv_report["test"]

    request = {
        "method": "research_from_manifest",
        "params": {
            "manifest": manifest,
            "snapshot_base64": base64.b64encode(payload).decode("ascii"),
        },
    }
    assert invoke_local_tool(request) == report
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    cli = [sys.executable, "-m", "vietquant"]

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*cli, *args], cwd=tmp_path, text=True, capture_output=True)

    before = database.read_bytes()
    direct = run("store-research-run", str(database), str(manifest_path))
    assert direct.returncode == 0, direct.stderr
    assert json.loads(direct.stdout) == report
    assert database.read_bytes() == before
    tool = subprocess.run(
        [*cli, "tool"], input=json.dumps(request), cwd=tmp_path, text=True, capture_output=True
    )
    assert tool.returncode == 0 and json.loads(tool.stdout) == {"ok": True, "result": report}
    resolved_path = tmp_path / "resolved.json"
    resolved_path.write_text(json.dumps(report["run_request"]))
    replay = run("store-research-run", str(database), str(resolved_path))
    assert replay.returncode == 0 and json.loads(replay.stdout) == report
    wrong_cli = run(
        "research-run", str(manifest_path), str(ROOT / "examples/synthetic_temporal.csv")
    )
    assert wrong_cli.returncode == 2 and not wrong_cli.stdout
    csv_manifest_path = tmp_path / "csv-manifest.json"
    csv_manifest_path.write_text(json.dumps(csv_manifest))
    wrong_store = run("store-research-run", str(database), str(csv_manifest_path))
    assert wrong_store.returncode == 2 and not wrong_store.stdout

    mapped = raw.replace(b"available_at", b"published_at", 1)
    mapped_payload, _ = encode_temporal_snapshot(mapped, SERIES, {"available_at": "published_at"})
    mapped_manifest = deepcopy(manifest)
    mapped_manifest["input"]["sha256"] = sha256(mapped_payload).hexdigest()
    mapped_report = research_from_manifest(mapped_manifest, mapped_payload)
    assert mapped_report["run_request"]["columns"]["available_at"] == "published_at"
    assert research_from_manifest(mapped_report["run_request"], mapped_payload) == mapped_report
    mapped_manifest["columns"] = {"available_at": "published_at"}
    assert research_from_manifest(mapped_manifest, mapped_payload) == mapped_report
    mapped_manifest["columns"] = {}
    with pytest.raises(ValueError, match="snapshot mapping"):
        research_from_manifest(mapped_manifest, mapped_payload)

    for changed in (
        {**manifest, "series": {**manifest["series"], "name": "OTHER"}},
        {**manifest, "columns": {"available_at": "published_at"}},
        {**manifest, "input": {"kind": "temporal_snapshot", "sha256": "0" * 64}},
        {**manifest, "input": {"kind": "temporal_snapshot", "sha256": snapshot, "extra": 1}},
    ):
        with pytest.raises(ValueError):
            research_from_manifest(changed, payload)
        manifest_path.write_text(json.dumps(changed))
        denied = run("store-research-run", str(database), str(manifest_path))
        assert denied.returncode == 2 and not denied.stdout
    assert database.read_bytes() == before
    manifest_path.write_text(json.dumps(manifest))
    missing = tmp_path / "missing.sqlite"
    denied = run("store-research-run", str(missing), str(manifest_path))
    assert denied.returncode == 2 and not denied.stdout and not missing.exists()
    with pytest.raises(ValueError):
        research_from_manifest(manifest, payload + b" ")
    noncanonical = payload + b" "
    noncanonical_request = deepcopy(manifest)
    noncanonical_request["input"]["sha256"] = sha256(noncanonical).hexdigest()
    with pytest.raises(ValueError, match="noncanonical"):
        research_from_manifest(noncanonical_request, noncanonical)
    no_snapshot = deepcopy(request)
    no_snapshot["params"]["manifest"] = csv_manifest
    with pytest.raises(ValueError):
        invoke_local_tool(no_snapshot)
    for malformed in ("!", wire + "="):
        bad_request = deepcopy(request)
        bad_request["params"]["snapshot_base64"] = malformed
        with pytest.raises(ValueError):
            invoke_local_tool(bad_request)
        invalid_tool = subprocess.run(
            [*cli, "tool"],
            input=json.dumps(bad_request),
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )
        assert invalid_tool.returncode == 2 and json.loads(invalid_tool.stdout)["ok"] is False
    refused_policy = deepcopy(manifest)
    refused_policy["quality_policy"] = {"reject_on": ["late_ingestion"]}
    with pytest.raises(QualityPolicyError):
        research_from_manifest(refused_policy, payload)
    manifest_path.write_text(json.dumps(refused_policy))
    rejected = run("store-research-run", str(database), str(manifest_path))
    assert rejected.returncode == 2 and not rejected.stdout and database.read_bytes() == before
    manifest_path.write_text(json.dumps(manifest))

    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE snapshots SET payload = ? WHERE digest = ?", (b"corrupt", snapshot)
        )
    corrupted = database.read_bytes()
    denied = run("store-research-run", str(database), str(manifest_path))
    assert denied.returncode == 2 and not denied.stdout and database.read_bytes() == corrupted


def test_snapshot_group_research_replays_across_backfill_cli_and_tool(tmp_path: Path) -> None:
    import base64
    from hashlib import sha256

    inputs = [(HEADER + R1).encode(), (HEADER + R2).encode()]
    database = tmp_path / "group.sqlite"
    create_store(database, retain_local=True)
    backfill = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": SERIES.to_dict(),
        "inputs": [sha256(raw).hexdigest() for raw in inputs],
        "batch_size": 1,
    }
    partial = store_temporal_backfill(database, backfill, inputs, retain_local=True)
    assert not partial["complete"]
    finished = store_temporal_backfill(database, backfill, inputs, retain_local=True)
    assert finished["complete"]
    payloads = [get_snapshot(database, item["snapshot_id"]) for item in finished["items"]]
    request = json.loads((ROOT / "examples/synthetic_research_manifest.json").read_text())
    request["input"] = {
        "kind": "temporal_snapshot_group",
        "sha256s": [item["snapshot_id"] for item in finished["items"]],
    }
    request["decisions"] = [f"2025-01-0{day}T00:00:00Z" for day in (6, 7, 8)]
    request["quality_policy"] = {"reject_on": ["empty"]}
    result = research_from_manifest(request, payloads)
    assert [step["observations"][0]["revision"] for step in result["train"]] == ["r1", "r1"]
    assert result["test"][0]["observations"][0]["revision"] == "r2"
    assert result["quality"]["row_count"] == 2
    assert result["quality_policy"]["status"] == "accepted"
    assert research_from_manifest(result["run_request"], payloads) == result
    causal = research_from_manifest({**request, "causal_window": 2}, payloads)
    assert causal["causal_normalization"]["values"]["test"][0]["reason"] == "zero_variance"
    tool_request = {
        "method": "research_from_manifest",
        "params": {
            "manifest": request,
            "snapshots_base64": [base64.b64encode(payload).decode("ascii") for payload in payloads],
        },
    }
    assert invoke_local_tool(tool_request) == result
    manifest_path = tmp_path / "research.json"
    manifest_path.write_text(json.dumps(request), encoding="utf-8")
    before = database.read_bytes()
    cli = [sys.executable, "-m", "vietquant"]
    run = subprocess.run(
        [*cli, "store-research-run", str(database), str(manifest_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout) == result and database.read_bytes() == before
    tool = subprocess.run(
        [*cli, "tool"],
        input=json.dumps(tool_request),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(tool.stdout) == {"ok": True, "result": result}
    manifest_path.write_text(json.dumps(result["run_request"]), encoding="utf-8")
    replay = subprocess.run(
        [*cli, "store-research-run", str(database), str(manifest_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(replay.stdout) == result and database.read_bytes() == before

    changed = encode_temporal_snapshot(
        (HEADER + R2.replace(",103\n", ",999\n")).encode(), SERIES, {}
    )[0]
    modified = {
        **request,
        "input": {
            "kind": "temporal_snapshot_group",
            "sha256s": [request["input"]["sha256s"][0], sha256(changed).hexdigest()],
        },
    }
    future = research_from_manifest(modified, [payloads[0], changed])
    assert future["train"] == result["train"]
    assert future["summaries"]["train"] == result["summaries"]["train"]
    assert future["test"][0]["observations"][0]["value"] == "999"
    reordered = {
        **request,
        "input": {
            "kind": "temporal_snapshot_group",
            "sha256s": list(reversed(request["input"]["sha256s"])),
        },
    }
    reversed_report = research_from_manifest(reordered, list(reversed(payloads)))
    assert reversed_report["train"] == result["train"]
    assert reversed_report["test"] == result["test"]
    assert reversed_report["input"]["sha256s"] != result["input"]["sha256s"]


def test_snapshot_group_rejects_conflicts_and_preserves_store(tmp_path: Path) -> None:
    import base64

    raw = [(HEADER + R1).encode(), (HEADER + R2).encode()]
    payloads = [encode_temporal_snapshot(item, SERIES, {})[0] for item in raw]
    database = tmp_path / "group.sqlite"
    create_store(database, retain_local=True)
    ids = [put_snapshot(database, item, retain_local=True)["snapshot_id"] for item in payloads]
    request = json.loads((ROOT / "examples/synthetic_research_manifest.json").read_text())
    request["input"] = {"kind": "temporal_snapshot_group", "sha256s": ids}
    cli = [sys.executable, "-m", "vietquant"]
    path = tmp_path / "manifest.json"

    def denied(candidate, supplied):
        before = database.read_bytes()
        with pytest.raises(ValueError):
            research_from_manifest(candidate, supplied)
        path.write_text(json.dumps(candidate), encoding="utf-8")
        run = subprocess.run(
            [*cli, "store-research-run", str(database), str(path)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert run.returncode == 2 and not run.stdout and database.read_bytes() == before

    for bad_input in (
        {"kind": "temporal_snapshot_group", "sha256s": [ids[0], ids[0]]},
        {"kind": "temporal_snapshot_group", "sha256s": [ids[0], "0" * 64]},
        {"kind": "temporal_snapshot_group", "sha256s": [ids[0], ids[1].upper()]},
        {"kind": "temporal_snapshot_group", "sha256s": [ids[0]]},
        {"kind": "temporal_snapshot_group", "sha256s": ids, "extra": 1},
    ):
        denied({**request, "input": bad_input}, payloads)
    denied({**request, "series": {**request["series"], "name": "OTHER"}}, payloads)
    denied({**request, "columns": {"available_at": "other"}}, payloads)

    variants = [
        encode_temporal_snapshot((HEADER + R1 + R2).encode(), SERIES, {})[0],
        encode_temporal_snapshot(
            (HEADER + R1.replace("2025-01-05", "2025-01-06")).encode(), SERIES, {}
        )[0],
        encode_temporal_snapshot((HEADER + R1.replace(",r1,", ",r9,")).encode(), SERIES, {})[0],
        encode_temporal_snapshot(raw[1], ResourceRef("series", "synthetic", "OTHER", "v1"), {})[0],
        encode_temporal_snapshot(
            raw[1].replace(b"available_at", b"published_at"),
            SERIES,
            {"available_at": "published_at"},
        )[0],
        payloads[1] + b" ",
    ]
    for item in variants:
        extra_id = put_snapshot(database, item, retain_local=True)["snapshot_id"]
        candidate = {
            **request,
            "input": {"kind": "temporal_snapshot_group", "sha256s": [ids[0], extra_id]},
        }
        denied(candidate, [payloads[0], item])
    with pytest.raises(ValueError):
        research_from_manifest(request, list(reversed(payloads)))
    with pytest.raises(QualityPolicyError):
        research_from_manifest(
            {
                **request,
                "quality_policy": {"reject_on": ["out_of_range"], "minimum": "0", "maximum": "101"},
            },
            payloads,
        )
    policy_request = {
        **request,
        "quality_policy": {"reject_on": ["out_of_range"], "minimum": "0", "maximum": "101"},
    }
    denied(policy_request, payloads)
    tool_request = {
        "method": "research_from_manifest",
        "params": {
            "manifest": request,
            "snapshots_base64": [base64.b64encode(payloads[0]).decode("ascii"), "!"],
        },
    }
    with pytest.raises(ValueError):
        invoke_local_tool(tool_request)
    tool = subprocess.run(
        [*cli, "tool"], input=json.dumps(tool_request), cwd=tmp_path, capture_output=True, text=True
    )
    assert tool.returncode == 2 and json.loads(tool.stdout)["ok"] is False
    missing = tmp_path / "missing.sqlite"
    path.write_text(json.dumps(request), encoding="utf-8")
    assert (
        subprocess.run(
            [*cli, "store-research-run", str(missing), str(path)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        ).returncode
        == 2
    )
    assert not missing.exists()
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE snapshots SET payload = ? WHERE digest = ?", (b"bad", ids[1]))
    before = database.read_bytes()
    run = subprocess.run(
        [*cli, "store-research-run", str(database), str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2 and not run.stdout and database.read_bytes() == before


def test_snapshot_group_store_reads_one_consistent_sqlite_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from vietquant.data import store as snapshot_store

    database = tmp_path / "consistent.sqlite"
    create_store(database, retain_local=True)
    payloads = [b"first", b"second"]
    ids = [
        put_snapshot(database, payload, retain_local=True)["snapshot_id"] for payload in payloads
    ]
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    original_open = snapshot_store._open
    reads = []
    changed = []

    @contextmanager
    def hooked_open(path, *, writable):
        with original_open(path, writable=writable) as connection:

            def trace(statement):
                if statement.startswith("SELECT length(payload) FROM snapshots"):
                    reads.append(statement)
                    if len(reads) == 2:
                        with sqlite3.connect(database) as writer:
                            writer.execute(
                                "UPDATE snapshots SET payload = ? WHERE digest = ?",
                                (b"bad", ids[1]),
                            )
                        changed.append(True)

            connection.set_trace_callback(trace)
            yield connection

    monkeypatch.setattr(snapshot_store, "_open", hooked_open)
    assert snapshot_store.get_snapshots(database, ids) == payloads
    assert len(reads) == 2 and changed == [True]
    with pytest.raises(StoreError, match="integrity"):
        get_snapshot(database, ids[1])


def test_snapshot_group_store_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vietquant.data import store as snapshot_store

    database = tmp_path / "bounded.sqlite"
    create_store(database, retain_local=True)
    ids = [
        put_snapshot(database, payload, retain_local=True)["snapshot_id"]
        for payload in (b"one", b"two")
    ]
    assert snapshot_store.get_snapshots(database, ids) == [b"one", b"two"]
    for invalid in ([], [ids[0]], ids * 9, [ids[0], ids[0]], [ids[0], "A" * 64]):
        with pytest.raises(StoreError):
            snapshot_store.get_snapshots(database, invalid)
    monkeypatch.setattr(snapshot_store, "_MAX_BATCH_BYTES", 5)
    with pytest.raises(StoreError, match="32 MiB"):
        snapshot_store.get_snapshots(database, ids)
    assert get_snapshot(database, ids[0]) == b"one"


def test_grouped_snapshot_backtest_selection_and_walk_forward(tmp_path: Path) -> None:
    prices = (ROOT / "examples/synthetic_selection_prices.csv").read_text(encoding="utf-8")
    header, *data_rows = prices.splitlines(keepends=True)
    raw_parts = [
        (header + "".join(data_rows[:7])).encode(),
        (header + "".join(data_rows[7:])).encode(),
    ]
    database = tmp_path / "group-backtest.sqlite"
    create_store(database, retain_local=True)
    payloads = [encode_temporal_snapshot(raw, SERIES, {})[0] for raw in raw_parts]
    ids = [
        put_snapshot(database, payload, retain_local=True)["snapshot_id"] for payload in payloads
    ]
    full_id = put_snapshot(
        database, encode_temporal_snapshot(prices.encode(), SERIES, {})[0], retain_local=True
    )["snapshot_id"]
    subparts = [
        (header + "".join(data_rows[:3])).encode(),
        (header + "".join(data_rows[3:7])).encode(),
    ]
    subids = [
        put_snapshot(database, encode_temporal_snapshot(part, SERIES, {})[0], retain_local=True)[
            "snapshot_id"
        ]
        for part in subparts
    ]
    cli = [sys.executable, "-m", "vietquant"]
    times = [value for day in range(1, 16) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")]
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
    modes = [
        ("store-backtest", times + account + ["--fast-window", "1", "--slow-window", "3"]),
        (
            "store-select",
            times
            + account
            + ["--candidate", "1:2", "--candidate", "1:3", "--test-size", "7", "--gap", "1"],
        ),
        (
            "store-walk-forward",
            times
            + account
            + [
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
        ),
    ]
    before = database.read_bytes()
    for mode, options in modes:
        single = subprocess.run(
            [*cli, mode, str(database), ids[0], *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert single.returncode == 2 and not single.stdout and database.read_bytes() == before
        reference = subprocess.run(
            [*cli, mode, str(database), full_id, *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        grouped = subprocess.run(
            [*cli, mode, str(database), ids[0], "--also-snapshot", ids[1], *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        expected, actual = json.loads(reference.stdout), json.loads(grouped.stdout)
        assert actual["input"]["snapshot_ids"] == ids
        assert actual["input"]["selected_revisions"] == expected["input"]["selected_revisions"]
        for key in (
            ("steps", "economic_pnl", "baseline_buy_and_hold")
            if mode == "store-backtest"
            else ("selection", "test")
            if mode == "store-select"
            else ("folds", "final_holdout")
        ):
            assert actual[key] == expected[key]
        reordered_ids = [ids[1], *subids]
        reordered = subprocess.run(
            [
                *cli,
                mode,
                str(database),
                reordered_ids[0],
                "--also-snapshot",
                reordered_ids[1],
                "--also-snapshot",
                reordered_ids[2],
                *options,
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        reordered_report = json.loads(reordered.stdout)
        assert reordered_report["input"]["snapshot_ids"] == reordered_ids
        assert (
            reordered_report["input"]["selected_revisions"]
            == expected["input"]["selected_revisions"]
        )
        for key in (
            ("steps", "economic_pnl")
            if mode == "store-backtest"
            else ("selection", "test")
            if mode == "store-select"
            else ("folds", "final_holdout")
        ):
            assert reordered_report[key] == expected[key]
        assert any("including future rows" in warning for warning in actual["warnings"])
        retry = subprocess.run(
            [*cli, mode, str(database), ids[0], "--also-snapshot", ids[1], *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(retry.stdout) == actual
    assert database.read_bytes() == before

    changed_raw = raw_parts[1].replace(b",114\n", b",200\n")
    changed_id = put_snapshot(
        database, encode_temporal_snapshot(changed_raw, SERIES, {})[0], retain_local=True
    )["snapshot_id"]
    original = json.loads(
        subprocess.run(
            [*cli, modes[0][0], str(database), ids[0], "--also-snapshot", ids[1], *modes[0][1]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    changed = json.loads(
        subprocess.run(
            [*cli, modes[0][0], str(database), ids[0], "--also-snapshot", changed_id, *modes[0][1]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    # The final supplied quote is mark-only: it changes the last reward/equity,
    # not the preceding decision, order or quote.
    assert changed["steps"][:-1] == original["steps"][:-1]
    assert changed["steps"][-1]["generated_decision"] == original["steps"][-1]["generated_decision"]
    assert changed["steps"][-1]["quote"] == original["steps"][-1]["quote"] == "112"
    assert changed["final_mark"] == "200" and original["final_mark"] == "114"
    baseline_selection = json.loads(
        subprocess.run(
            [*cli, modes[1][0], str(database), ids[0], "--also-snapshot", ids[1], *modes[1][1]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    changed_selection = json.loads(
        subprocess.run(
            [*cli, modes[1][0], str(database), ids[0], "--also-snapshot", changed_id, *modes[1][1]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert changed_selection["selection"] == baseline_selection["selection"]
    assert changed_selection["test"]["economic_pnl"] != baseline_selection["test"]["economic_pnl"]
    baseline_walk = json.loads(
        subprocess.run(
            [*cli, modes[2][0], str(database), ids[0], "--also-snapshot", ids[1], *modes[2][1]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    changed_walk = json.loads(
        subprocess.run(
            [*cli, modes[2][0], str(database), ids[0], "--also-snapshot", changed_id, *modes[2][1]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert changed_walk["folds"] == baseline_walk["folds"]
    assert changed_walk["final_holdout"]["selection"] == baseline_walk["final_holdout"]["selection"]
    assert (
        changed_walk["final_holdout"]["test"]["economic_pnl"]
        != baseline_walk["final_holdout"]["test"]["economic_pnl"]
    )


def test_grouped_snapshot_backtest_keeps_originally_visible_revision(tmp_path: Path) -> None:
    raw = (ROOT / "examples/synthetic_temporal_prices.csv").read_text(encoding="utf-8")
    header, *rows = raw.splitlines(keepends=True)
    parts = [(header + "".join(rows[:-1])).encode(), (header + rows[-1]).encode()]
    database = tmp_path / "group-revisions.sqlite"
    create_store(database, retain_local=True)
    ids = [
        put_snapshot(database, encode_temporal_snapshot(part, SERIES, {})[0], retain_local=True)[
            "snapshot_id"
        ]
        for part in parts
    ]
    full = put_snapshot(
        database, encode_temporal_snapshot(raw.encode(), SERIES, {})[0], retain_local=True
    )["snapshot_id"]
    command = [sys.executable, "-m", "vietquant", "store-backtest", str(database)]
    options = [value for day in range(1, 8) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")]
    options += [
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
    grouped = json.loads(
        subprocess.run(
            [*command, ids[0], "--also-snapshot", ids[1], *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    single = json.loads(
        subprocess.run(
            [*command, full, *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert grouped["input"]["selected_revisions"][2]["revision"] == "r1"
    assert grouped["input"]["selected_revisions"] == single["input"]["selected_revisions"]
    assert grouped["steps"] == single["steps"]
    changed = parts[1].replace(b",999\n", b",123\n")
    assert changed != parts[1]
    changed_id = put_snapshot(
        database, encode_temporal_snapshot(changed, SERIES, {})[0], retain_local=True
    )["snapshot_id"]
    revised = json.loads(
        subprocess.run(
            [*command, ids[0], "--also-snapshot", changed_id, *options],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert revised["input"]["selected_revisions"] == grouped["input"]["selected_revisions"]
    assert revised["steps"] == grouped["steps"]


def test_grouped_snapshot_strategy_refuses_conflicts_without_store_changes(tmp_path: Path) -> None:
    prices = (ROOT / "examples/synthetic_selection_prices.csv").read_text(encoding="utf-8")
    header, *data_rows = prices.splitlines(keepends=True)
    first_raw = (header + "".join(data_rows[:7])).encode()
    second_raw = (header + "".join(data_rows[7:])).encode()
    database = tmp_path / "group-refusal.sqlite"
    create_store(database, retain_local=True)
    first = encode_temporal_snapshot(first_raw, SERIES, {})[0]
    second = encode_temporal_snapshot(second_raw, SERIES, {})[0]
    first_id = put_snapshot(database, first, retain_local=True)["snapshot_id"]
    second_id = put_snapshot(database, second, retain_local=True)["snapshot_id"]
    conflicting = encode_temporal_snapshot(
        second_raw + data_rows[0].replace(",100\n", ",101\n").encode(), SERIES, {}
    )[0]
    same_availability = encode_temporal_snapshot(
        second_raw + data_rows[0].replace(",r1,", ",r9,").encode(), SERIES, {}
    )[0]
    future_row = data_rows[-1].replace("2025-01-15", "2025-01-20")
    future_first = encode_temporal_snapshot(first_raw + future_row.encode(), SERIES, {})[0]
    future_second = encode_temporal_snapshot(
        second_raw + future_row.replace(",114\n", ",115\n").encode(), SERIES, {}
    )[0]
    wrong_series = encode_temporal_snapshot(
        second_raw, ResourceRef("series", "synthetic", "OTHER", "v1"), {}
    )[0]
    wrong_mapping = encode_temporal_snapshot(
        second_raw.replace(b"available_at", b"published_at"),
        SERIES,
        {"available_at": "published_at"},
    )[0]
    invalid_envelopes = [conflicting, same_availability, wrong_series, wrong_mapping, second + b" "]
    extra_ids = [
        put_snapshot(database, payload, retain_local=True)["snapshot_id"]
        for payload in invalid_envelopes
    ]
    future_ids = [
        put_snapshot(database, payload, retain_local=True)["snapshot_id"]
        for payload in (future_first, future_second)
    ]
    options = [value for day in range(1, 16) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")]
    options += [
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
    cli = [sys.executable, "-m", "vietquant"]
    modes = [
        ("store-backtest", ["--fast-window", "1", "--slow-window", "3"]),
        ("store-select", ["--candidate", "1:2", "--test-size", "7", "--gap", "1"]),
        (
            "store-walk-forward",
            ["--candidate", "1:2", "--train-size", "5", "--test-size", "5", "--holdout-size", "5"],
        ),
    ]
    before = database.read_bytes()
    for mode, extra in modes:
        cases = [
            (first_id, first_id, "unique"),
            (first_id, "0" * 64, "not found"),
            (first_id, extra_ids[0], "duplicate revisions or availability"),
            (first_id, extra_ids[1], "duplicate revisions or availability"),
            (first_id, extra_ids[2], "series mismatch"),
            (first_id, extra_ids[3], "mapping mismatch"),
            (first_id, extra_ids[4], "noncanonical"),
            (*future_ids, "duplicate revisions or availability"),
        ]
        for leading, other, expected_error in cases:
            run = subprocess.run(
                [*cli, mode, str(database), leading, "--also-snapshot", other, *options, *extra],
                cwd=tmp_path,
                capture_output=True,
                text=True,
            )
            assert run.returncode == 2 and not run.stdout and database.read_bytes() == before
            assert expected_error in run.stderr
        too_many = subprocess.run(
            [
                *cli,
                mode,
                str(database),
                first_id,
                *[value for _ in range(16) for value in ("--also-snapshot", second_id)],
                *options,
                *extra,
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert too_many.returncode == 2 and not too_many.stdout and database.read_bytes() == before
        assert "2 to 16" in too_many.stderr
        absent_database = tmp_path / "missing.sqlite"
        missing = subprocess.run(
            [
                *cli,
                mode,
                str(absent_database),
                first_id,
                "--also-snapshot",
                second_id,
                *options,
                *extra,
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert missing.returncode == 2 and not missing.stdout and not absent_database.exists()
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE snapshots SET payload = ? WHERE digest = ?", (b"corrupt", second_id)
        )
    corrupted = database.read_bytes()
    for mode, extra in modes:
        run = subprocess.run(
            [*cli, mode, str(database), first_id, "--also-snapshot", second_id, *options, *extra],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert run.returncode == 2 and not run.stdout and database.read_bytes() == corrupted
        assert "integrity" in run.stderr


def test_unpaired_surrogates_rejected_by_library_and_cli(tmp_path: Path) -> None:

    scenario = json.loads((ROOT / "examples/synthetic_scenario.json").read_text())
    scenario["instrument"] = "x\ud800"
    with pytest.raises(ValueError):
        simulate_scenario(scenario)
    with pytest.raises(ValueError):
        invoke_local_tool({"method": "simulate", "params": scenario})
    with pytest.raises(ValueError):
        ResourceRef("series", "synthetic", "x\udfff", "v1")

    env = {**os.environ, "PYTHONIOENCODING": "utf-8:strict"}
    scenario_file = tmp_path / "scenario.json"
    scenario_file.write_text(json.dumps(scenario))
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(scenario_file)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )
    assert cli.returncode == 2 and not cli.stdout and "Traceback" not in cli.stderr

    csv_text = (ROOT / "examples/synthetic_temporal.csv").read_text()
    requests = [
        {"method": "simulate", "params": scenario},
        {
            "method": "research",
            "params": {
                "series": SERIES.to_dict(),
                "csv": csv_text,
                "decisions": ["2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"],
                "test_size": 1,
                "hypothesis": "x\ud800",
            },
        },
        {
            "method": "quality_policy",
            "params": {
                "series": SERIES.to_dict(),
                "csv": csv_text,
                "policy": {"reject_on": ["missing_period"], "expected_periods": ["x\udfff"]},
            },
        },
    ]
    for request in requests:
        with pytest.raises(ValueError):
            invoke_local_tool(request)
        tool = subprocess.run(
            [sys.executable, "-m", "vietquant", "tool"],
            input=json.dumps(request),
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
        )
        assert tool.returncode == 2 and json.loads(tool.stdout)["ok"] is False
        assert "Traceback" not in tool.stderr

    rows = load_temporal_csv(io.StringIO(csv_text), SERIES)
    with pytest.raises(ValueError):
        research_run(rows, SERIES, [DECISIONS[0], DECISIONS[2]], test_size=1, hypothesis="x\ud800")
    with pytest.raises(ValueError):
        temporal_quality(rows, expected_periods=["x\udfff"])
    with pytest.raises(ValueError):
        load_temporal_csv(io.StringIO(csv_text), SERIES, columns={"value": "x\ud800"})
    invalid_policy = tmp_path / "invalid-policy.json"
    invalid_policy.write_text(json.dumps(requests[-1]["params"]["policy"]))
    quality = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "quality",
            str(ROOT / "examples/synthetic_temporal.csv"),
            *ARGS,
            "--quality-policy",
            str(invalid_policy),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )
    assert quality.returncode == 2 and not quality.stdout and "Traceback" not in quality.stderr

    scenario["instrument"] = "Thị trường 📈"
    scenario_file.write_text(json.dumps(scenario, ensure_ascii=True))
    good = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(scenario_file)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(good.stdout)["instrument"] == "Thị trường 📈"
    ascii_env = {**env, "PYTHONIOENCODING": "ascii:strict"}
    encoded = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(scenario_file)],
        cwd=tmp_path,
        env=ascii_env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(encoded.stdout)["instrument"] == "Thị trường 📈"
