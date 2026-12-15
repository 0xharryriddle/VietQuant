"""Label-horizon purging across the research and validation paths."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from research_simulation_support import ARGS, ROOT, SERIES

from vietquant import (
    encode_temporal_snapshot,
    invoke_local_tool,
    load_temporal_csv,
    research_from_manifest,
    research_run,
)
from vietquant.data.store import create_store, put_snapshot


def test_research_purges_inclusive_label_horizons_before_normalization() -> None:
    from datetime import timedelta, timezone

    raw = (ROOT / "examples/synthetic_temporal_prices.csv").read_text()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    ends = list(times)
    ends[1], ends[3] = times[5], times[6]

    def run(text: str, horizons: object = ends, **options: object) -> dict:
        rows = load_temporal_csv(io.StringIO(text), SERIES)
        return research_run(rows, SERIES, times, test_size=2, gap=1, label_ends=horizons, **options)

    legacy = research_run(
        load_temporal_csv(io.StringIO(raw), SERIES),
        SERIES,
        times,
        test_size=2,
        gap=1,
        normalize_mean=True,
    )
    assert Decimal(legacy["normalization"]["mean"]) == Decimal("101.5")
    report = run(raw, normalize_mean=True)
    expected_train = [times[0].isoformat(), times[2].isoformat()]
    assert [row["decision_at"] for row in report["train"]] == expected_train
    assert [row["decision_at"] for row in report["purged"]] == [
        times[1].isoformat(),
        times[3].isoformat(),
    ]
    assert [row["decision_at"] for row in report["gap"]] == [times[4].isoformat()]
    assert [row["decision_at"] for row in report["test"]] == [
        times[5].isoformat(),
        times[6].isoformat(),
    ]
    assert [Decimal(row["mean"]) for row in report["summaries"]["train"]] == [100, 102]
    assert Decimal(report["normalization"]["mean"]) == 101
    assert Decimal(report["normalization"]["standard_deviation"]) == 1
    assert [Decimal(row["value"]) for row in report["normalization"]["values"]["train"]] == [
        -1,
        1,
    ]
    assert report["manifest"]["label_end_inclusive"] is True
    offset = timezone(timedelta(hours=7))
    shifted = [end.astimezone(offset) for end in ends]
    assert run(raw, shifted, normalize_mean=True) == report

    changed = raw.replace(",106\n", ",206\n").replace(",999\n", ",9999\n")
    assert changed != raw
    mutated = run(changed, normalize_mean=True)
    assert mutated["train"] == report["train"]
    assert mutated["purged"] != report["purged"]
    assert mutated["normalization"]["mean"] == report["normalization"]["mean"]
    assert (
        mutated["normalization"]["standard_deviation"]
        == report["normalization"]["standard_deviation"]
    )
    assert mutated["normalization"]["values"]["train"] == report["normalization"]["values"]["train"]
    assert mutated["normalization"]["values"]["test"] != report["normalization"]["values"]["test"]

    for bad in (
        ends[:-1],
        [*ends, times[-1]],
        [*ends[:1], times[1] - timedelta(seconds=1), *ends[2:]],
        [*ends[:2], datetime(2025, 1, 3), *ends[3:]],
        [*ends[:2], "not-a-datetime", *ends[3:]],
        [times[-1]] * len(times),
    ):
        with pytest.raises((TypeError, ValueError)):
            run(raw, bad)
    with pytest.raises(ValueError, match="cannot be combined"):
        run(raw, ends, causal_window=2, normalize_mean=True)
    one_train = [times[0], *([times[-1]] * 6)]
    assert len(run(raw, one_train)["train"]) == 1
    with pytest.raises(ValueError, match="at least two train"):
        run(raw, one_train, normalize_mean=True)
    equal_train_means = raw.replace(",102\n", ",100\n").replace(",104\n", ",100\n")
    with pytest.raises(ValueError, match="nonzero finite variance"):
        run(equal_train_means, normalize_mean=True)


def test_label_purge_manifest_tool_and_snapshot_group_replay(tmp_path: Path) -> None:
    import base64
    from copy import deepcopy
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal_prices.csv").read_bytes()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    ends = list(times)
    ends[1], ends[3] = times[5], times[6]
    decisions = [time.isoformat() for time in times]
    label_ends = [time.isoformat() for time in ends]
    manifest = {
        "schema": "vietquant.research-run.v1",
        "input": {"kind": "temporal_csv", "sha256": sha256(raw).hexdigest()},
        "series": SERIES.to_dict(),
        "decisions": decisions,
        "test_size": 2,
        "gap": 1,
        "normalize_mean": True,
        "label_ends": label_ends,
    }
    expected = research_run(
        load_temporal_csv(io.StringIO(raw.decode()), SERIES),
        SERIES,
        times,
        test_size=2,
        gap=1,
        normalize_mean=True,
        label_ends=ends,
    )
    report = research_from_manifest(manifest, raw)
    for key in ("train", "purged", "test", "normalization"):
        assert report[key] == expected[key]
    assert report["run_request"]["decisions"] == decisions
    assert report["run_request"]["label_ends"] == label_ends
    assert research_from_manifest(report["run_request"], raw) == report
    params = {key: value for key, value in manifest.items() if key not in {"schema", "input"}}
    params["csv"] = raw.decode()
    assert invoke_local_tool({"method": "research", "params": params}) == expected
    manifest_tool = {
        "method": "research_from_manifest",
        "params": {"manifest": manifest, "csv": raw.decode()},
    }
    assert invoke_local_tool(manifest_tool) == report
    for bad in (None, [], label_ends[:-1], [*label_ends[:-1], "2025-01-07T10:00:00.1234569Z"]):
        with pytest.raises(ValueError):
            research_from_manifest({**manifest, "label_ends": bad}, raw)
        with pytest.raises(ValueError):
            invoke_local_tool({"method": "research", "params": {**params, "label_ends": bad}})
    with pytest.raises(ValueError, match="digest mismatch"):
        research_from_manifest(manifest, raw + b"\n")

    lines = raw.splitlines(keepends=True)
    chunks = [lines[0] + b"".join(lines[1:5]), lines[0] + b"".join(lines[5:])]
    payloads = [encode_temporal_snapshot(chunk, SERIES, {})[0] for chunk in chunks]
    database = tmp_path / "purge-group.sqlite"
    create_store(database, retain_local=True)
    ids = [
        put_snapshot(database, payload, retain_local=True)["snapshot_id"] for payload in payloads
    ]
    group_request = deepcopy(manifest)
    group_request["input"] = {"kind": "temporal_snapshot_group", "sha256s": ids}
    group = research_from_manifest(group_request, payloads)
    assert group["normalization"] == expected["normalization"]
    assert group["train"] == expected["train"] and group["purged"] == expected["purged"]
    assert research_from_manifest(group["run_request"], payloads) == group
    tool = {
        "method": "research_from_manifest",
        "params": {
            "manifest": group_request,
            "snapshots_base64": [base64.b64encode(payload).decode("ascii") for payload in payloads],
        },
    }
    assert invoke_local_tool(tool) == group
    path = tmp_path / "group.json"
    path.write_text(json.dumps(group["run_request"]), encoding="utf-8")
    before = database.read_bytes()
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "store-research-run", str(database), str(path)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert cli.returncode == 0 and not cli.stderr and json.loads(cli.stdout) == group
    assert database.read_bytes() == before


@pytest.mark.parametrize("source", ["csv", "snapshot"])
def test_label_purge_direct_cli_parity_and_refusal(source: str, tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    raw = fixture.read_bytes()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    ends = list(times)
    ends[1], ends[3] = times[5], times[6]
    expected = research_run(
        load_temporal_csv(io.StringIO(raw.decode()), SERIES),
        SERIES,
        times,
        test_size=2,
        gap=1,
        normalize_mean=True,
        label_ends=ends,
    )
    prefix = [sys.executable, "-m", "vietquant"]
    if source == "csv":
        command = [*prefix, "research", str(fixture), *ARGS]
    else:
        database = tmp_path / "purge-cli.sqlite"
        create_store(database, retain_local=True)
        payload, _ = encode_temporal_snapshot(raw, SERIES, {})
        snapshot_id = put_snapshot(database, payload, retain_local=True)["snapshot_id"]
        command = [*prefix, "store-research", str(database), snapshot_id]
    options = [value for instant in times for value in ("--at", instant.isoformat())]
    options += ["--test-size", "2", "--gap", "1", "--normalize-mean"]
    options += [value for end in ends for value in ("--label-end", end.isoformat())]
    before = database.read_bytes() if source == "snapshot" else raw
    result = subprocess.run(
        [*command, *options], cwd=tmp_path, text=True, capture_output=True, timeout=15
    )
    assert result.returncode == 0 and not result.stderr
    actual = json.loads(result.stdout)
    actual.pop("input")
    assert actual == expected
    for extra in (options[:-2], [*options, "--causal-window", "2"]):
        denied = subprocess.run(
            [*command, *extra], cwd=tmp_path, text=True, capture_output=True, timeout=15
        )
        assert denied.returncode == 2 and not denied.stdout and "error" in denied.stderr
    assert (database.read_bytes() if source == "snapshot" else fixture.read_bytes()) == before


def test_label_purge_conflict_is_explicit_and_sanitized_across_surfaces(tmp_path: Path) -> None:
    from hashlib import sha256

    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    raw = fixture.read_bytes()
    decisions = [f"2025-01-{day:02}T10:00:00Z" for day in range(1, 8)]
    ends = decisions.copy()
    ends[1], ends[3] = decisions[5], decisions[6]
    options = {"causal_window": 2, "normalize_mean": True}
    manifest = {
        "schema": "vietquant.research-run.v1",
        "input": {"kind": "temporal_csv", "sha256": sha256(raw).hexdigest()},
        "series": SERIES.to_dict(),
        "decisions": decisions,
        "test_size": 2,
        "gap": 1,
        "label_ends": ends,
        "hypothesis": "not-for-error-output-canary",
        **options,
    }
    database = tmp_path / "conflict.sqlite"
    create_store(database, retain_local=True)
    payload, _ = encode_temporal_snapshot(raw, SERIES, {})
    snapshot_id = put_snapshot(database, payload, retain_local=True)["snapshot_id"]
    snapshot_manifest = {
        **manifest,
        "input": {"kind": "temporal_snapshot", "sha256": snapshot_id},
    }
    csv_path, snapshot_path = tmp_path / "csv.json", tmp_path / "snapshot.json"
    csv_path.write_text(json.dumps(manifest), encoding="utf-8")
    snapshot_path.write_text(json.dumps(snapshot_manifest), encoding="utf-8")
    before = database.read_bytes()
    prefix = [sys.executable, "-m", "vietquant"]
    args = [value for instant in decisions for value in ("--at", instant)]
    args += ["--test-size", "2", "--gap", "1"]
    args += [value for instant in ends for value in ("--label-end", instant)]
    args += ["--causal-window", "2", "--normalize-mean"]
    commands = [
        ["research", str(fixture), *ARGS, *args],
        ["store-research", str(database), snapshot_id, *args],
        ["research-run", str(csv_path), str(fixture)],
        ["store-research-run", str(database), str(snapshot_path)],
    ]
    diagnostic = "causal_window cannot be combined with normalize_mean"
    for command in commands:
        run = subprocess.run(
            [*prefix, *command], cwd=tmp_path, capture_output=True, text=True, timeout=15
        )
        assert run.returncode == 2 and run.stdout == ""
        assert diagnostic in run.stderr
        assert "not-for-error-output-canary" not in run.stderr
    params = {key: value for key, value in manifest.items() if key not in {"schema", "input"}}
    params["csv"] = raw.decode()
    for request in (
        {"method": "research", "params": params},
        {"method": "research_from_manifest", "params": {"manifest": manifest, "csv": raw.decode()}},
    ):
        direct = subprocess.run(
            [*prefix, "tool"],
            cwd=tmp_path,
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert direct.returncode == 2 and direct.stderr == ""
        assert json.loads(direct.stdout) == {
            "ok": False,
            "error": {"code": "unsupported_research_options"},
        }
        session = subprocess.run(
            [*prefix, "tool-session", "--allow", request["method"], "--max-attempts", "1"],
            cwd=tmp_path,
            input=json.dumps(request) + "\n",
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert session.returncode == 0 and session.stderr == ""
        assert json.loads(session.stdout) == {
            "ok": False,
            "error": {"code": "unsupported_research_options"},
            "remaining": 0,
        }
        assert "not-for-error-output-canary" not in direct.stdout + session.stdout
    assert database.read_bytes() == before


def test_validation_label_purge_boundaries_and_train_only_fit() -> None:
    from datetime import timedelta, timezone

    raw = (ROOT / "examples/synthetic_temporal_prices.csv").read_text()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 10)]
    ends = list(times)
    ends[1] = times[4]
    ends[3] = times[7]  # A gap label is not part of train or validation.
    ends[4] = times[7]
    ends[5] = times[7] - timedelta(microseconds=1)
    options = {"test_size": 2, "gap": 1, "validation_size": 2, "validation_gap": 1}

    def run(horizons: object, text: str = raw, **extra: object) -> dict:
        rows = load_temporal_csv(io.StringIO(text), SERIES)
        return research_run(rows, SERIES, times, label_ends=horizons, **options, **extra)

    result = run(ends, normalize_mean=True)
    for key, indices in {
        "train": [0, 2],
        "purged": [1],
        "validation_gap": [3],
        "validation": [5],
        "purged_validation": [4],
        "gap": [6],
        "test": [7, 8],
    }.items():
        assert [row["decision_at"] for row in result[key]] == [
            times[i].isoformat() for i in indices
        ]
    assert [Decimal(row["mean"]) for row in result["summaries"]["train"]] == [100, 102]
    assert Decimal(result["normalization"]["mean"]) == 101
    assert Decimal(result["normalization"]["standard_deviation"]) == 1
    assert result["manifest"]["label_end_inclusive"] is True
    assert result["manifest"]["label_ends"] == [end.isoformat() for end in ends]
    shifted = [end.astimezone(timezone(timedelta(hours=7))) for end in ends]
    assert run(shifted, normalize_mean=True) == result

    boundaries = ((1, times[4], "purged"), (4, times[7], "purged_validation"))
    for index, boundary, partition in boundaries:
        for delta in (-1, 0, 1):
            changed = ends.copy()
            changed[index] = boundary + timedelta(microseconds=delta)
            actual = run(changed)
            is_purged = times[index].isoformat() in [
                row["decision_at"] for row in actual[partition]
            ]
            assert is_purged is (delta >= 0)

    changed = raw.replace(",91\n", ",191\n")
    assert changed != raw
    mutated = run(ends, changed, normalize_mean=True)
    assert mutated["train"] == result["train"]
    assert mutated["validation"] == result["validation"]
    assert mutated["normalization"]["mean"] == result["normalization"]["mean"]
    assert mutated["normalization"]["values"]["test"] != result["normalization"]["values"]["test"]

    for bad in (ends[:-1], [*ends, times[-1]], [*ends[:8], datetime(2025, 1, 9)]):
        with pytest.raises((TypeError, ValueError)):
            run(bad)
    no_train = ends.copy()
    no_train[:3] = [times[4]] * 3
    with pytest.raises(ValueError, match="no training"):
        run(no_train)
    no_validation = ends.copy()
    no_validation[4:6] = [times[7]] * 2
    with pytest.raises(ValueError, match="no training"):
        run(no_validation)
    one_train = ends.copy()
    one_train[2] = times[4]
    assert len(run(one_train)["train"]) == 1
    with pytest.raises(ValueError, match="at least two train"):
        run(one_train, normalize_mean=True)
    equal_train = raw.replace(",102\n", ",100\n").replace(",104\n", ",100\n")
    with pytest.raises(ValueError, match="nonzero finite variance"):
        run(ends, equal_train, normalize_mean=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        run(ends, causal_window=2, normalize_mean=True)

    no_gaps = research_run(
        load_temporal_csv(io.StringIO(raw), SERIES),
        SERIES,
        times,
        test_size=2,
        validation_size=2,
        label_ends=times,
    )
    assert not no_gaps["purged"] and not no_gaps["purged_validation"]
    assert len(no_gaps["train"]) == 5 and len(no_gaps["validation"]) == 2


def test_validation_label_purge_public_paths_and_replay(tmp_path: Path) -> None:
    import base64
    from datetime import timedelta
    from hashlib import sha256

    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    raw = fixture.read_bytes()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 10)]
    ends = list(times)
    ends[1], ends[4] = times[4], times[7]
    ends[5] = times[7] - timedelta(microseconds=1)
    decisions = [value.isoformat() for value in times]
    label_ends = [value.isoformat() for value in ends]
    options = {"test_size": 2, "gap": 1, "validation_size": 2, "validation_gap": 1}
    expected = research_run(
        load_temporal_csv(io.StringIO(raw.decode()), SERIES),
        SERIES,
        times,
        label_ends=ends,
        normalize_mean=True,
        **options,
    )
    manifest = {
        "schema": "vietquant.research-run.v1",
        "input": {"kind": "temporal_csv", "sha256": sha256(raw).hexdigest()},
        "series": SERIES.to_dict(),
        "decisions": decisions,
        "label_ends": label_ends,
        "normalize_mean": True,
        **options,
    }
    report = research_from_manifest(manifest, raw)
    for key in ("train", "purged", "validation", "purged_validation", "normalization"):
        assert report[key] == expected[key]
    assert report["run_request"]["decisions"] == decisions
    assert report["run_request"]["label_ends"] == label_ends
    assert research_from_manifest(report["run_request"], raw) == report
    params = {key: value for key, value in manifest.items() if key not in {"schema", "input"}}
    params["csv"] = raw.decode()
    request = {"method": "research", "params": params}
    assert invoke_local_tool(request) == expected
    session = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "tool-session",
            "--allow",
            "research",
            "--max-attempts",
            "1",
        ],
        cwd=tmp_path,
        input=json.dumps(request) + "\n",
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    assert json.loads(session.stdout) == {"ok": True, "result": expected, "remaining": 0}

    database = tmp_path / "validation-purge.sqlite"
    create_store(database, retain_local=True)
    payload, _ = encode_temporal_snapshot(raw, SERIES, {})
    snapshot_id = put_snapshot(database, payload, retain_local=True)["snapshot_id"]
    lines = raw.splitlines(keepends=True)
    chunks = [lines[0] + b"".join(lines[1:5]), lines[0] + b"".join(lines[5:])]
    group_payloads = [encode_temporal_snapshot(chunk, SERIES, {})[0] for chunk in chunks]
    group_ids = [
        put_snapshot(database, item, retain_local=True)["snapshot_id"] for item in group_payloads
    ]
    group_manifest = {
        **manifest,
        "input": {"kind": "temporal_snapshot_group", "sha256s": group_ids},
    }
    group = research_from_manifest(group_manifest, group_payloads)
    assert group["purged"] == expected["purged"]
    assert group["purged_validation"] == expected["purged_validation"]
    assert research_from_manifest(group["run_request"], group_payloads) == group
    group_tool = {
        "method": "research_from_manifest",
        "params": {
            "manifest": group_manifest,
            "snapshots_base64": [base64.b64encode(item).decode() for item in group_payloads],
        },
    }
    assert invoke_local_tool(group_tool) == group
    group_path = tmp_path / "group.json"
    group_path.write_text(json.dumps(group["run_request"]))
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(report["run_request"]))
    before = database.read_bytes()
    args = [
        "--test-size",
        "2",
        "--gap",
        "1",
        "--validation-size",
        "2",
        "--validation-gap",
        "1",
        "--normalize-mean",
    ]
    args += [value for instant in decisions for value in ("--at", instant)]
    args += [value for instant in label_ends for value in ("--label-end", instant)]
    prefix = [sys.executable, "-m", "vietquant"]
    for command in (
        ["research", str(fixture), *ARGS, *args],
        ["store-research", str(database), snapshot_id, *args],
    ):
        proc = subprocess.run(
            [*prefix, *command],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        direct = json.loads(proc.stdout)
        direct.pop("input")
        assert not proc.stderr and direct == expected
        denied = subprocess.run(
            [*prefix, *command[:-2]],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=15,
        )
        assert denied.returncode == 2 and not denied.stdout
    for command, wanted in (
        (["research-run", str(manifest_path), str(fixture)], report),
        (["store-research-run", str(database), str(group_path)], group),
    ):
        proc = subprocess.run(
            [*prefix, *command],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=15,
            check=True,
        )
        assert not proc.stderr and json.loads(proc.stdout) == wanted
    assert database.read_bytes() == before


@pytest.mark.parametrize("validation", [False, True])
def test_causal_label_purge_uses_original_decision_history(validation: bool) -> None:
    from datetime import timedelta, timezone

    raw = (ROOT / "examples/synthetic_temporal_prices.csv").read_text()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 10)]
    ends = list(times)
    ends[1], ends[4] = times[4 if validation else 7], times[7]
    ends[3] = times[7] if not validation else times[3]
    options = {"test_size": 2, "gap": 1}
    if validation:
        options.update(validation_size=2, validation_gap=1)

    def run(text: str, **kwargs: object) -> dict:
        rows = load_temporal_csv(io.StringIO(text), SERIES)
        return research_run(rows, SERIES, times, **options, **kwargs)

    causal = run(raw, causal_window=2)
    purge = run(raw, label_ends=ends)
    combined = run(raw, causal_window=2, label_ends=ends)
    original = causal["causal_normalization"]["values"]
    actual = combined["causal_normalization"]["values"]
    for partition, scores in original.items():
        assert combined[partition] == purge[partition]
        assert combined["summaries"][partition] == purge["summaries"][partition]
        kept = {row["decision_at"] for row in combined[partition]}
        assert actual[partition] == [row for row in scores if row["decision_at"] in kept]
    assert combined["purged"] == purge["purged"]
    if validation:
        assert combined["purged_validation"] == purge["purged_validation"]
        assert actual["train"][-1]["fit_end"] == times[1].isoformat()
        assert actual["validation"][0]["fit_end"] == times[4].isoformat()
    assert actual["test"][-1]["fit_end"] == times[-2].isoformat()
    assert any("includes decision means from purged rows" in item for item in combined["warnings"])

    # More input decisions than retained rows: warmup counts original history.
    wide = run(raw, causal_window=8, label_ends=ends)
    assert wide["causal_normalization"]["values"]["test"][-1]["fit_end"] == times[-2].isoformat()
    with pytest.raises(ValueError, match="needs at least one"):
        run(raw, causal_window=9, label_ends=ends)
    with pytest.raises(ValueError, match="cannot be combined"):
        run(raw, causal_window=2, label_ends=ends, normalize_mean=True)
    with pytest.raises(ValueError):
        run(raw, causal_window=2, label_ends=ends[:-1])

    changed = raw.replace(",91\n", ",191\n")
    assert changed != raw
    future = run(changed, causal_window=2, label_ends=ends)
    for partition in actual:
        before = [row for row in actual[partition] if row["decision_at"] < times[6].isoformat()]
        after = [
            row
            for row in future["causal_normalization"]["values"][partition]
            if row["decision_at"] < times[6].isoformat()
        ]
        assert before == after
    assert future["causal_normalization"]["values"]["test"] != actual["test"]
    equal = raw
    for value in (102, 104, 106, 90, 89, 91, 999):
        equal = equal.replace(f",{value}\n", ",100\n")
    assert (
        run(equal, causal_window=2, label_ends=ends)["causal_normalization"]["values"]["train"][-1][
            "reason"
        ]
        == "zero_variance"
    )
    sparse = "\n".join(raw.splitlines()[:1] + raw.splitlines()[3:6]) + "\n"
    sparse_only = run(sparse, causal_window=2)
    sparse_combined = run(sparse, causal_window=2, label_ends=ends)
    missing = sparse_combined["causal_normalization"]["values"]["train"][1]
    assert missing["reason"] == "history_mean_unavailable"
    assert missing == sparse_only["causal_normalization"]["values"]["train"][2]
    shifted = [end.astimezone(timezone(timedelta(hours=7))) for end in ends]
    assert (
        run(raw, causal_window=2, label_ends=shifted)["causal_normalization"]
        == combined["causal_normalization"]
    )


def test_causal_label_purge_public_surfaces_and_replay(tmp_path: Path) -> None:
    import base64
    from hashlib import sha256

    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    raw = fixture.read_bytes()
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 10)]
    ends = list(times)
    ends[1], ends[4] = times[4], times[7]
    decisions = [value.isoformat() for value in times]
    horizons = [value.isoformat() for value in ends]
    options = {
        "test_size": 2,
        "gap": 1,
        "validation_size": 2,
        "validation_gap": 1,
        "causal_window": 2,
    }
    expected = research_run(
        load_temporal_csv(io.StringIO(raw.decode()), SERIES),
        SERIES,
        times,
        label_ends=ends,
        **options,
    )
    request = {
        "method": "research",
        "params": {
            "series": SERIES.to_dict(),
            "csv": raw.decode(),
            "decisions": decisions,
            "label_ends": horizons,
            **options,
        },
    }
    assert invoke_local_tool(request) == expected
    prefix = [sys.executable, "-m", "vietquant"]
    session = subprocess.run(
        [*prefix, "tool-session", "--allow", "research", "--max-attempts", "1"],
        input=json.dumps(request) + "\n",
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert not session.stderr
    assert json.loads(session.stdout) == {"ok": True, "result": expected, "remaining": 0}

    manifest = {
        "schema": "vietquant.research-run.v1",
        "input": {"kind": "temporal_csv", "sha256": sha256(raw).hexdigest()},
        "series": SERIES.to_dict(),
        "decisions": decisions,
        "label_ends": horizons,
        **options,
    }
    pinned = research_from_manifest(manifest, raw)
    assert pinned["causal_normalization"] == expected["causal_normalization"]
    assert pinned["run_request"]["decisions"] == decisions
    assert research_from_manifest(pinned["run_request"], raw) == pinned
    database = tmp_path / "causal-purge.sqlite"
    create_store(database, retain_local=True)
    payload, _ = encode_temporal_snapshot(raw, SERIES, {})
    snapshot_id = put_snapshot(database, payload, retain_local=True)["snapshot_id"]
    lines = raw.splitlines(keepends=True)
    chunks = [lines[0] + b"".join(lines[1:5]), lines[0] + b"".join(lines[5:])]
    payloads = [encode_temporal_snapshot(chunk, SERIES, {})[0] for chunk in chunks]
    ids = [put_snapshot(database, item, retain_local=True)["snapshot_id"] for item in payloads]
    group_manifest = {**manifest, "input": {"kind": "temporal_snapshot_group", "sha256s": ids}}
    group = research_from_manifest(group_manifest, payloads)
    assert group["causal_normalization"] == expected["causal_normalization"]
    assert research_from_manifest(group["run_request"], payloads) == group
    group_request = {
        "method": "research_from_manifest",
        "params": {
            "manifest": group_manifest,
            "snapshots_base64": [base64.b64encode(x).decode() for x in payloads],
        },
    }
    assert invoke_local_tool(group_request) == group
    group_path, csv_path = tmp_path / "group.json", tmp_path / "csv.json"
    group_path.write_text(json.dumps(group["run_request"]))
    csv_path.write_text(json.dumps(pinned["run_request"]))
    before = database.read_bytes()
    args = [
        "--test-size",
        "2",
        "--gap",
        "1",
        "--validation-size",
        "2",
        "--validation-gap",
        "1",
        "--causal-window",
        "2",
    ]
    args += [value for instant in decisions for value in ("--at", instant)]
    args += [value for instant in horizons for value in ("--label-end", instant)]
    for command in (
        ["research", str(fixture), *ARGS, *args],
        ["store-research", str(database), snapshot_id, *args],
    ):
        run = subprocess.run(
            [*prefix, *command], cwd=tmp_path, text=True, capture_output=True, check=True
        )
        actual = json.loads(run.stdout)
        actual.pop("input")
        assert not run.stderr and actual == expected
        denied = subprocess.run(
            [*prefix, *command, "--normalize-mean"], cwd=tmp_path, text=True, capture_output=True
        )
        assert denied.returncode == 2 and not denied.stdout
    for command, wanted in (
        (["research-run", str(csv_path), str(fixture)], pinned),
        (["store-research-run", str(database), str(group_path)], group),
    ):
        run = subprocess.run(
            [*prefix, *command], cwd=tmp_path, text=True, capture_output=True, check=True
        )
        assert not run.stderr and json.loads(run.stdout) == wanted
    assert database.read_bytes() == before
