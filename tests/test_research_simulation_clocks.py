"""Decision-time clocks, temporal CSV quality policies and ingestion-delay checks."""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from research_simulation_support import ARGS, DECISIONS, HEADER, R1, R2, ROOT, SERIES

from vietquant import (
    CsvInputError,
    QualityPolicyError,
    ResourceRef,
    decision_research,
    encode_temporal_snapshot,
    evaluate_temporal_quality_policy,
    invoke_local_tool,
    load_temporal_csv,
    research_from_manifest,
    research_run,
    store_temporal_backfill,
    store_temporal_batch,
    temporal_quality,
    temporal_quality_checked,
)
from vietquant.core.identity import Observation, TemporalObservation
from vietquant.data.store import create_store


def test_decisions_require_all_three_clocks_and_do_not_see_future_revision() -> None:
    records = load_temporal_csv(io.StringIO(HEADER + R1 + R2), SERIES)
    result = decision_research(records, SERIES, DECISIONS, test_size=1)
    assert [step["observations"][0]["revision"] for step in result["train"]] == ["r1", "r1"]
    assert result["test"][0]["observations"][0]["revision"] == "r2"
    mutated = load_temporal_csv(io.StringIO(HEADER + R1 + R2.replace(",103\n", ",999\n")), SERIES)
    assert decision_research(mutated, SERIES, DECISIONS, test_size=1)["train"] == result["train"]
    assert result["train"][0]["observations"][0]["ingested_at"] == "2025-01-06T00:00:00+00:00"


def test_temporal_csv_mapping_quality_and_invalid_future() -> None:
    mapped = (HEADER + R1 + R1).replace("available_at", "published_at")
    records = load_temporal_csv(
        io.StringIO(mapped), SERIES, columns={"available_at": "published_at"}
    )
    quality = temporal_quality(records)
    assert quality["row_count"] == 2
    assert quality["duplicate_revision_count"] == quality["duplicate_availability_count"] == 1
    with pytest.raises(ValueError, match="duplicate visible"):
        decision_research(records, SERIES, DECISIONS, test_size=1)
    with pytest.raises(CsvInputError):
        load_temporal_csv(io.StringIO(HEADER + R1 + R2.replace(",103\n", ",bad\n")), SERIES)


def test_caller_selected_quality_range_library_and_cli(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    rows = load_temporal_csv(io.StringIO(fixture.read_text()), SERIES)
    result = temporal_quality_checked(rows, minimum="90", maximum="106")
    assert result["value_range"]["violation_count"] == 2
    assert [item["row"] for item in result["value_range"]["violations"]] == [6, 8]
    with pytest.raises(ValueError, match="minimum cannot exceed maximum"):
        temporal_quality_checked(rows, minimum="107", maximum="106")
    with pytest.raises(ValueError, match="finite Decimal"):
        temporal_quality_checked(rows, minimum="NaN", maximum="106")

    command = [sys.executable, "-m", "vietquant", "quality", str(fixture), *ARGS]
    valid = subprocess.run(
        [*command, "--min-value", "90", "--max-value", "106"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(valid.stdout)["value_range"] == result["value_range"]
    invalid = subprocess.run(
        [*command, "--min-value", "90"], cwd=tmp_path, text=True, capture_output=True
    )
    assert invalid.returncode == 2 and invalid.stdout == ""


def test_declared_period_coverage_is_explicit_and_whole_input(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    rows = load_temporal_csv(io.StringIO(fixture.read_text()), SERIES)
    expected = ["2025-01-01", "2025-01-08"]
    result = temporal_quality_checked(rows, minimum="90", maximum="106", expected_periods=expected)
    coverage = result["period_coverage"]
    assert coverage["expected_count"] == 2
    assert coverage["observed_distinct_count"] == 7
    assert coverage["missing_periods"] == ["2025-01-08"]
    assert coverage["missing_count"] == 1
    assert coverage["unexpected_count"] == 6
    assert coverage["unexpected_periods"][0] == "2025-01-02"
    assert result["value_range"]["violation_count"] == 2
    assert "period_coverage" not in temporal_quality(rows)
    assert (
        temporal_quality([], expected_periods=["expected"])["period_coverage"]["missing_count"] == 1
    )
    with pytest.raises(ValueError, match="unique"):
        temporal_quality(rows, expected_periods=["same", "same"])
    with pytest.raises(ValueError, match="at most one series"):
        other = load_temporal_csv(io.StringIO(HEADER + R1), ResourceRef("series", "s", "x", "v1"))
        temporal_quality((*rows, *other), expected_periods=expected)

    command = [sys.executable, "-m", "vietquant", "quality", str(fixture), *ARGS]
    cli = subprocess.run(
        [
            *command,
            "--min-value",
            "90",
            "--max-value",
            "106",
            "--expect-period",
            expected[0],
            "--expect-period",
            expected[1],
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout)["period_coverage"] == coverage
    invalid = subprocess.run(
        [*command, "--expect-period", expected[0], "--expect-period", expected[0]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2 and invalid.stdout == ""


def test_quality_policy_controls_csv_snapshot_research_and_tool(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_temporal.csv"
    policy_file = ROOT / "examples/synthetic_quality_policy.json"
    policy = json.loads(policy_file.read_text())
    text = fixture.read_text()
    rows = load_temporal_csv(io.StringIO(text), SERIES)
    result = evaluate_temporal_quality_policy(rows, policy)
    assert result["status"] == "accepted"
    assert all(count == 0 for count in result["violation_counts"].values())
    structural_policy = {
        "reject_on": [
            "duplicate_revision",
            "duplicate_availability",
            "late_ingestion",
            "missing_period",
            "unexpected_period",
        ],
        "expected_periods": ["2024-11", "missing"],
    }
    violations = evaluate_temporal_quality_policy((*rows, rows[0]), structural_policy)
    assert violations["violation_counts"] == {
        "duplicate_revision": 1,
        "duplicate_availability": 1,
        "late_ingestion": 4,
        "missing_period": 1,
        "unexpected_period": 1,
    }
    assert evaluate_temporal_quality_policy([], {"reject_on": ["empty"]})["status"] == "rejected"
    report = research_run(
        rows, SERIES, [DECISIONS[0], DECISIONS[2]], test_size=1, quality_policy=policy
    )
    assert report["quality_policy"]["policy"] == policy

    changed = text.replace(",103.25\n", ",999\n")
    future_rows = load_temporal_csv(io.StringIO(changed), SERIES)
    refused = evaluate_temporal_quality_policy(future_rows, policy)
    assert refused["failed_checks"] == ["out_of_range"]
    assert refused["violation_counts"]["out_of_range"] == 1
    with pytest.raises(QualityPolicyError) as error:
        research_run(
            future_rows, SERIES, [DECISIONS[0], DECISIONS[2]], test_size=1, quality_policy=policy
        )
    assert error.value.assessment["failed_checks"] == ["out_of_range"]
    assert "999" not in str(error.value)
    assert (
        research_run(future_rows, SERIES, [DECISIONS[0], DECISIONS[2]], test_size=1)["train"]
        == report["train"]
    )

    request = {
        "method": "research",
        "params": {
            "series": SERIES.to_dict(),
            "csv": text,
            "decisions": ["2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"],
            "test_size": 1,
            "quality_policy": policy,
        },
    }
    assert invoke_local_tool(request)["quality_policy"]["status"] == "accepted"
    diagnostic = {
        "method": "quality_policy",
        "params": {"series": SERIES.to_dict(), "csv": changed, "policy": policy},
    }
    assert invoke_local_tool(diagnostic)["failed_checks"] == ["out_of_range"]
    request["params"]["csv"] = changed
    with pytest.raises(QualityPolicyError):
        invoke_local_tool(request)
    request["params"]["quality_policy"] = None
    with pytest.raises(ValueError, match="quality_policy"):
        invoke_local_tool(request)

    command = [sys.executable, "-m", "vietquant"]
    args = [
        "--at",
        "2025-01-06T00:00:00Z",
        "--at",
        "2025-01-08T00:00:00Z",
        "--test-size",
        "1",
        "--quality-policy",
        str(policy_file),
    ]
    good = subprocess.run(
        [*command, "research", str(fixture), *ARGS, *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(good.stdout)["quality_policy"]["status"] == "accepted"
    bad_file = tmp_path / "future.csv"
    bad_file.write_text(changed)
    diagnostic_cli = subprocess.run(
        [*command, "quality", str(bad_file), *ARGS, "--quality-policy", str(policy_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert diagnostic_cli.returncode == 2
    assert json.loads(diagnostic_cli.stdout)["failed_checks"] == ["out_of_range"]
    bad = subprocess.run(
        [*command, "research", str(bad_file), *ARGS, *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2 and not bad.stdout

    def run(*arguments: str) -> dict:
        p = subprocess.run(
            [*command, *arguments], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return json.loads(p.stdout)

    database = str(tmp_path / "quality.sqlite")
    run("store-init", database, "--retain-local")
    with sqlite3.connect(database) as connection:
        before = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
    denied_put = subprocess.run(
        [
            *command,
            "store-put",
            database,
            str(bad_file),
            *ARGS,
            "--retain-local",
            "--quality-policy",
            str(policy_file),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert denied_put.returncode == 2 and not denied_put.stdout
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] == before == 0
    accepted_snapshot = run(
        "store-put",
        database,
        str(fixture),
        *ARGS,
        "--retain-local",
        "--quality-policy",
        str(policy_file),
    )
    accepted_stored = run("store-research", database, accepted_snapshot["snapshot_id"], *args)
    assert accepted_stored["quality_policy"]["status"] == "accepted"
    snapshot = run("store-put", database, str(bad_file), *ARGS, "--retain-local")
    stored = subprocess.run(
        [*command, "store-research", database, snapshot["snapshot_id"], *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert stored.returncode == 2 and not stored.stdout
    malformed = tmp_path / "malformed-policy.json"
    malformed.write_text('{"reject_on":["empty"],"reject_on":["empty"]}')
    duplicate_policy = subprocess.run(
        [*command, "research", str(fixture), *ARGS, *args[:-1], str(malformed)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert duplicate_policy.returncode == 2 and not duplicate_policy.stdout
    for invalid_policy in (
        {"reject_on": []},
        {"reject_on": ["out_of_range"]},
        {"reject_on": ["unknown"]},
        {"reject_on": ["missing_period"], "expected_periods": "bad"},
    ):
        with pytest.raises(ValueError):
            evaluate_temporal_quality_policy(rows, invalid_policy)


def test_opt_in_clock_order_checks_are_per_series_and_compare_utc_instants() -> None:
    other = ResourceRef("series", "synthetic", "other", "v1")

    def row(
        series: ResourceRef, revision: str, available: str, ingested: str
    ) -> TemporalObservation:
        obs = Observation(
            series, "opaque-period", revision, datetime.fromisoformat(available), Decimal(1)
        )
        return TemporalObservation(
            obs, datetime(2025, 1, 1, tzinfo=UTC), datetime.fromisoformat(ingested)
        )

    rows = (
        row(SERIES, "1", "2025-01-05T00:00:00+00:00", "2025-01-05T00:00:00+00:00"),
        row(other, "1", "2025-01-09T00:00:00+00:00", "2025-01-09T00:00:00+00:00"),
        row(SERIES, "2", "2025-01-04T00:00:00+00:00", "2025-01-03T23:59:59+00:00"),
        row(other, "2", "2025-01-10T00:00:00+00:00", "2025-01-10T00:00:00+00:00"),
        row(SERIES, "3", "2025-01-04T07:00:00+07:00", "2025-01-04T00:00:00+00:00"),
    )
    policy = {"reject_on": ["early_ingestion", "availability_order"]}
    assessment = evaluate_temporal_quality_policy(iter(rows), policy)
    assert assessment["status"] == "rejected"
    assert assessment["failed_checks"] == ["early_ingestion", "availability_order"]
    assert assessment["violation_counts"] == {"early_ingestion": 1, "availability_order": 1}
    assert assessment["quality"]["early_ingestion"]["violations"] == [{"row": 3}]
    assert assessment["quality"]["availability_order"]["violations"] == [
        {"row": 3, "previous_row": 1, "series": SERIES.to_dict()}
    ]
    assert evaluate_temporal_quality_policy(rows[:2], policy)["status"] == "accepted"
    legacy = evaluate_temporal_quality_policy(rows, {"reject_on": ["empty"]})
    assert legacy["status"] == "accepted" and legacy["quality"] == temporal_quality(rows)
    assert evaluate_temporal_quality_policy([], policy)["status"] == "accepted"


def test_ingestion_delay_policy_inclusive_microsecond_boundaries() -> None:
    from datetime import timedelta, timezone

    base = datetime(2025, 1, 1, tzinfo=UTC)
    offsets = (-1, 0, 1_999_999, 2_000_000, 2_000_001)
    rows = tuple(
        TemporalObservation(
            Observation(SERIES, "p", str(index), base, Decimal(index)),
            base,
            (base + timedelta(microseconds=offset)).astimezone(timezone(timedelta(hours=7))),
        )
        for index, offset in enumerate(offsets, start=1)
    )
    policy = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": 2_000_000}
    assessment = evaluate_temporal_quality_policy(iter(rows), policy)
    assert assessment["status"] == "rejected"
    assert assessment["failed_checks"] == ["ingestion_delay"]
    assert assessment["violation_counts"] == {"ingestion_delay": 1}
    assert assessment["quality"]["ingestion_delay"] == {
        "max_ingestion_delay_us": 2_000_000,
        "violation_count": 1,
        "violations": [{"row": 5, "delay_us": 2_000_001}],
    }
    assert assessment["policy"] == policy
    assert evaluate_temporal_quality_policy(rows[:-1], policy)["status"] == "accepted"
    zero = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": 0}
    assert evaluate_temporal_quality_policy(rows[:2], zero)["status"] == "accepted"
    assert evaluate_temporal_quality_policy(rows[:3], zero)["quality"]["ingestion_delay"][
        "violations"
    ] == [{"row": 3, "delay_us": 1_999_999}]
    both = {"reject_on": ["early_ingestion", "ingestion_delay"], "max_ingestion_delay_us": 0}
    assert evaluate_temporal_quality_policy(rows[:2], both)["failed_checks"] == ["early_ingestion"]
    assert evaluate_temporal_quality_policy([], zero)["status"] == "accepted"
    legacy = evaluate_temporal_quality_policy(rows, {"reject_on": ["late_ingestion"]})
    assert legacy["violation_counts"] == {"late_ingestion": 3}
    assert "ingestion_delay" not in legacy["quality"]

    maximum = 10**15
    large = TemporalObservation(
        Observation(SERIES, "p", "large", base, Decimal(1)),
        base,
        base + timedelta(microseconds=maximum),
    )
    limit = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": maximum}
    assert evaluate_temporal_quality_policy([large], limit)["status"] == "accepted"
    exceeded = TemporalObservation(
        large.observation, base, large.ingested_at + timedelta(microseconds=1)
    )
    assert evaluate_temporal_quality_policy([exceeded], limit)["quality"]["ingestion_delay"][
        "violations"
    ] == [{"row": 1, "delay_us": maximum + 1}]


def test_ingestion_delay_policy_validation_and_input_snapshot() -> None:
    one_hour = R1.replace("2025-01-06T00:00:00Z", "2025-01-05T01:00:00Z")
    assert one_hour != R1
    rows = load_temporal_csv(io.StringIO(HEADER + one_hour), SERIES)
    for bad in (
        {"reject_on": ["ingestion_delay"]},
        {"reject_on": ["empty"], "max_ingestion_delay_us": 0},
        *(
            {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": value}
            for value in (True, False, -1, 10**15 + 1, 0.0, "0", None)
        ),
    ):
        with pytest.raises(ValueError):
            evaluate_temporal_quality_policy(rows, bad)

    policy = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": 3_600_000_000}

    def mutating_rows():
        policy["reject_on"].clear()
        policy["max_ingestion_delay_us"] = 0
        yield from rows

    result = evaluate_temporal_quality_policy(mutating_rows(), policy)
    assert result["status"] == "accepted"
    assert result["policy"] == {
        "reject_on": ["ingestion_delay"],
        "max_ingestion_delay_us": 3_600_000_000,
    }
    assert result["quality"]["ingestion_delay"]["violation_count"] == 0


def test_research_snapshots_ingestion_delay_policy_before_consuming_records() -> None:
    from datetime import timedelta

    instant = datetime(2025, 1, 1, tzinfo=UTC)
    row = TemporalObservation(
        Observation(SERIES, "p", "r1", instant, Decimal(1)),
        instant,
        instant + timedelta(hours=1),
    )
    times = [instant + timedelta(days=2), instant + timedelta(days=3)]
    for initial_limit, changed_limit in ((0, 3_600_000_000), (3_600_000_000, 0)):
        policy = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": initial_limit}

        def mutating_rows(policy=policy, changed_limit=changed_limit):
            policy["max_ingestion_delay_us"] = changed_limit
            yield row

        if initial_limit == 0:
            with pytest.raises(QualityPolicyError) as error:
                research_run(mutating_rows(), SERIES, times, test_size=1, quality_policy=policy)
            assert error.value.assessment["policy"]["max_ingestion_delay_us"] == initial_limit
            assert error.value.assessment["failed_checks"] == ["ingestion_delay"]
        else:
            report = research_run(
                mutating_rows(), SERIES, times, test_size=1, quality_policy=policy
            )
            assert report["quality_policy"]["status"] == "accepted"
            assert report["quality_policy"]["policy"]["max_ingestion_delay_us"] == initial_limit


def test_ingestion_delay_public_paths_and_no_write(tmp_path: Path) -> None:
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    bad = raw.replace(b"2025-01-07T11:00:00Z", b"2025-01-07T11:00:00.000001Z")
    assert bad != raw
    policy = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": 3_600_000_000}
    rows = load_temporal_csv(io.StringIO(raw.decode()), SERIES)
    bad_rows = load_temporal_csv(io.StringIO(bad.decode()), SERIES)
    good = evaluate_temporal_quality_policy(rows, policy)
    denied = evaluate_temporal_quality_policy(bad_rows, policy)
    assert good["status"] == "accepted"
    assert denied["quality"]["ingestion_delay"]["violations"] == [
        {"row": 3, "delay_us": 3_600_000_001}
    ]
    times = [datetime(2025, 1, day, 12, tzinfo=UTC) for day in (5, 6)]
    original = research_run(rows, SERIES, times, test_size=1)
    mutated = research_run(bad_rows, SERIES, times, test_size=1)
    assert original["train"] == mutated["train"] and original["test"] == mutated["test"]
    with pytest.raises(QualityPolicyError, match="ingestion_delay"):
        research_run(bad_rows, SERIES, times, test_size=1, quality_policy=policy)
    request = {
        "method": "quality_policy",
        "params": {"series": SERIES.to_dict(), "csv": bad.decode(), "policy": policy},
    }
    assert invoke_local_tool(request) == denied
    session = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "tool-session",
            "--allow",
            "quality_policy",
            "--max-attempts",
            "1",
        ],
        cwd=tmp_path,
        input=json.dumps(request) + "\n",
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert not session.stderr
    assert json.loads(session.stdout) == {"ok": True, "result": denied, "remaining": 0}

    manifest = {
        "schema": "vietquant.research-run.v1",
        "input": {"kind": "temporal_csv", "sha256": sha256(raw).hexdigest()},
        "series": SERIES.to_dict(),
        "decisions": [time.isoformat() for time in times],
        "test_size": 1,
        "quality_policy": policy,
    }
    report = research_from_manifest(manifest, raw)
    assert report["quality_policy"]["policy"] == policy
    assert research_from_manifest(report["run_request"], raw) == report
    bad_manifest = {
        **manifest,
        "input": {"kind": "temporal_csv", "sha256": sha256(bad).hexdigest()},
    }
    with pytest.raises(QualityPolicyError, match="ingestion_delay"):
        research_from_manifest(bad_manifest, bad)

    database = tmp_path / "delay.sqlite"
    create_store(database, retain_local=True)
    before = database.read_bytes()
    with pytest.raises(QualityPolicyError, match="ingestion_delay"):
        encode_temporal_snapshot(bad, SERIES, {}, quality_policy=policy)
    with pytest.raises(QualityPolicyError, match="ingestion_delay"):
        store_temporal_batch(
            database, [raw, bad], SERIES, {}, retain_local=True, quality_policy=policy
        )
    backfill = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": SERIES.to_dict(),
        "inputs": [sha256(value).hexdigest() for value in (raw, bad)],
        "batch_size": 1,
        "quality_policy": policy,
    }
    with pytest.raises(QualityPolicyError, match="ingestion_delay"):
        store_temporal_backfill(database, backfill, [raw, bad], retain_local=True)
    assert database.read_bytes() == before

    bad_path, policy_path = tmp_path / "bad.csv", tmp_path / "policy.json"
    bad_path.write_bytes(bad)
    policy_path.write_text(json.dumps(policy))
    prefix = [sys.executable, "-m", "vietquant"]
    result = subprocess.run(
        [*prefix, "quality", str(bad_path), *ARGS, "--quality-policy", str(policy_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2 and not result.stderr
    diagnostic = json.loads(result.stdout)
    diagnostic.pop("input")
    assert diagnostic == denied
    research_args = [item for instant in times for item in ("--at", instant.isoformat())] + [
        "--test-size",
        "1",
        "--quality-policy",
        str(policy_path),
    ]
    refused_research = subprocess.run(
        [*prefix, "research", str(bad_path), *ARGS, *research_args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert refused_research.returncode == 2 and not refused_research.stdout
    rejected = subprocess.run(
        [
            *prefix,
            "store-put",
            str(database),
            str(bad_path),
            *ARGS,
            "--retain-local",
            "--quality-policy",
            str(policy_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert rejected.returncode == 2 and not rejected.stdout and database.read_bytes() == before
    accepted = store_temporal_batch(
        database, [raw], SERIES, {}, retain_local=True, quality_policy=policy
    )
    assert accepted[0]["created"] is True
    assert accepted[0]["quality"]["ingestion_delay"]["violation_count"] == 0
    before_read = database.read_bytes()
    stored_research = subprocess.run(
        [*prefix, "store-research", str(database), accepted[0]["snapshot_id"], *research_args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert json.loads(stored_research.stdout)["quality_policy"]["status"] == "accepted"
    assert not stored_research.stderr and database.read_bytes() == before_read

    header, *lines = bad.splitlines(keepends=True)
    parts = [header + lines[0], header + b"".join(lines[1:])]
    payloads = [encode_temporal_snapshot(part, SERIES, {})[0] for part in parts]
    group_manifest = {
        **manifest,
        "input": {
            "kind": "temporal_snapshot_group",
            "sha256s": [sha256(payload).hexdigest() for payload in payloads],
        },
    }
    with pytest.raises(QualityPolicyError, match="ingestion_delay") as group_error:
        research_from_manifest(group_manifest, payloads)
    assert group_error.value.assessment["quality"]["ingestion_delay"]["violations"] == [
        {"row": 3, "delay_us": 3_600_000_001}
    ]


def test_clock_policy_cli_tool_manifest_and_future_refusal(tmp_path: Path) -> None:
    from hashlib import sha256

    fixture = ROOT / "examples/synthetic_temporal.csv"
    text = fixture.read_text()
    changed = text.replace("2025-01-07T11:00:00Z", "2025-01-07T09:00:00Z")
    assert changed != text
    raw = changed.encode()
    rows = load_temporal_csv(io.StringIO(changed), SERIES)
    policy = {"reject_on": ["availability_order", "early_ingestion"]}
    assessment = evaluate_temporal_quality_policy(rows, policy)
    assert assessment["violation_counts"] == {"availability_order": 0, "early_ingestion": 1}
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy))
    bad = tmp_path / "future.csv"
    bad.write_text(changed)
    quality_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "quality",
            str(bad),
            *ARGS,
            "--quality-policy",
            str(policy_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert quality_cli.returncode == 2
    diagnostic = json.loads(quality_cli.stdout)
    assert diagnostic.pop("input")["source"] == "caller-supplied local CSV"
    assert diagnostic == assessment
    request = {
        "method": "quality_policy",
        "params": {"series": SERIES.to_dict(), "csv": changed, "policy": policy},
    }
    assert invoke_local_tool(request) == assessment
    tool_cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps(request),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(tool_cli.stdout) == {"ok": True, "result": assessment}
    research_args = [
        "--at",
        "2025-01-06T00:00:00Z",
        "--at",
        "2025-01-08T00:00:00Z",
        "--test-size",
        "1",
    ]
    with pytest.raises(QualityPolicyError) as exc:
        research_run(rows, SERIES, [DECISIONS[0], DECISIONS[2]], test_size=1, quality_policy=policy)
    assert exc.value.assessment["failed_checks"] == ["early_ingestion"]
    refused = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "research",
            str(bad),
            *ARGS,
            *research_args,
            "--quality-policy",
            str(policy_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 2 and refused.stdout == ""
    good_rows = load_temporal_csv(io.StringIO(text), SERIES)
    before_future_change = research_run(
        good_rows, SERIES, [DECISIONS[0], DECISIONS[2]], test_size=1
    )
    after_future_change = research_run(rows, SERIES, [DECISIONS[0], DECISIONS[2]], test_size=1)
    assert after_future_change["train"] == before_future_change["train"]
    manifest = {
        "schema": "vietquant.research-run.v1",
        "input": {"kind": "temporal_csv", "sha256": sha256(raw).hexdigest()},
        "series": SERIES.to_dict(),
        "decisions": ["2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"],
        "test_size": 1,
        "quality_policy": policy,
    }
    with pytest.raises(QualityPolicyError):
        research_from_manifest(manifest, raw)
    good_manifest = {
        **manifest,
        "input": {"kind": "temporal_csv", "sha256": sha256(text.encode()).hexdigest()},
    }
    report = research_from_manifest(good_manifest, text.encode())
    assert report["quality_policy"]["status"] == "accepted"
    assert research_from_manifest(report["run_request"], text.encode()) == report
    request = {
        "method": "research_from_manifest",
        "params": {"manifest": good_manifest, "csv": text},
    }
    assert invoke_local_tool(request) == report


def test_clock_policy_denials_leave_single_batch_and_backfill_store_unchanged(
    tmp_path: Path,
) -> None:
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    bad = raw.replace(b"2025-01-07T11:00:00Z", b"2025-01-07T09:00:00Z")
    assert raw != bad
    policy = {"reject_on": ["availability_order", "early_ingestion"]}
    database = tmp_path / "quality-store.sqlite"
    create_store(database, retain_local=True)
    before = database.read_bytes()
    with pytest.raises(QualityPolicyError, match="early_ingestion"):
        encode_temporal_snapshot(bad, SERIES, {}, quality_policy=policy)
    with pytest.raises(QualityPolicyError, match="early_ingestion"):
        store_temporal_batch(
            database, [raw, bad], SERIES, {}, retain_local=True, quality_policy=policy
        )
    manifest = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": SERIES.to_dict(),
        "inputs": [sha256(value).hexdigest() for value in (raw, bad)],
        "batch_size": 1,
        "quality_policy": policy,
    }
    with pytest.raises(QualityPolicyError, match="early_ingestion"):
        store_temporal_backfill(database, manifest, [raw, bad], retain_local=True)
    assert database.read_bytes() == before
    bad_file = tmp_path / "bad.csv"
    bad_file.write_bytes(bad)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy))
    denied = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "store-put",
            str(database),
            str(bad_file),
            *ARGS,
            "--retain-local",
            "--quality-policy",
            str(policy_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert denied.returncode == 2 and denied.stdout == "" and database.read_bytes() == before
    assert store_temporal_batch(
        database, [raw], SERIES, {}, retain_local=True, quality_policy=policy
    )[0]["created"]


def test_clock_order_policy_across_ordered_snapshot_groups(tmp_path: Path) -> None:
    import base64
    from hashlib import sha256

    raw = (ROOT / "examples/synthetic_temporal.csv").read_bytes()
    header, *lines = raw.splitlines(keepends=True)
    parts = [header + lines[0], header + b"".join(lines[1:])]
    policy = {"reject_on": ["availability_order", "early_ingestion"]}
    database = tmp_path / "split.sqlite"
    create_store(database, retain_local=True)
    assert all(
        result["created"]
        for result in store_temporal_batch(
            database, parts[::-1], SERIES, {}, retain_local=True, quality_policy=policy
        )
    )  # Each file passes independently; ordering is not checked across a batch.
    payloads = [encode_temporal_snapshot(part, SERIES, {})[0] for part in parts]
    manifest = {
        "schema": "vietquant.research-run.v1",
        "input": {
            "kind": "temporal_snapshot_group",
            "sha256s": [sha256(item).hexdigest() for item in payloads],
        },
        "series": SERIES.to_dict(),
        "decisions": ["2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"],
        "test_size": 1,
        "quality_policy": policy,
    }
    accepted = research_from_manifest(manifest, payloads)
    assert accepted["quality_policy"]["status"] == "accepted"
    assert research_from_manifest(accepted["run_request"], payloads) == accepted
    tool_request = {
        "method": "research_from_manifest",
        "params": {
            "manifest": manifest,
            "snapshots_base64": [base64.b64encode(item).decode("ascii") for item in payloads],
        },
    }
    assert invoke_local_tool(tool_request) == accepted
    manifest["input"]["sha256s"].reverse()
    tool_request["params"]["snapshots_base64"].reverse()
    with pytest.raises(QualityPolicyError) as exc:
        research_from_manifest(manifest, payloads[::-1])
    assert exc.value.assessment["failed_checks"] == ["availability_order"]
    assert exc.value.assessment["quality"]["availability_order"]["violations"] == [
        {"row": 3, "previous_row": 2, "series": SERIES.to_dict()}
    ]
    with pytest.raises(QualityPolicyError, match="availability_order"):
        invoke_local_tool(tool_request)
