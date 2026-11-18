"""Exercise the local decision-time and hypothetical-fill workflows."""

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

from vietquant import (
    CsvInputError,
    QualityPolicyError,
    ResourceRef,
    TemporalAdapterRegistry,
    backtest_temporal_observations,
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
    walk_forward_folds,
)
from vietquant.core.identity import Observation, TemporalObservation
from vietquant.data.store import StoreError, create_store, get_snapshot, put_snapshot, put_snapshots
from vietquant.sim.quote_backtest import (
    cost_sensitivity,
    moving_average_backtest,
    select_backtest,
    walk_forward_backtest,
)
from vietquant.sim.stream import (
    MarketProfile,
    QuoteTapeEnvironment,
    SimulationError,
    replay_numeric_stream,
    replay_policy_tape,
    replay_stream_episode,
    simulate_scenario,
)

ROOT = Path(__file__).resolve().parents[1]
SERIES = ResourceRef("series", "synthetic", "CPI", "v1")
ARGS = ("--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1")
HEADER = "period,revision,effective_at,available_at,ingested_at,value\n"
R1 = "2024-12,r1,2024-12-31T00:00:00Z,2025-01-05T00:00:00Z,2025-01-06T00:00:00Z,100\n"
R2 = "2024-12,r2,2024-12-31T00:00:00Z,2025-01-07T00:00:00Z,2025-01-08T00:00:00Z,103\n"
DECISIONS = [datetime(2025, 1, day, tzinfo=UTC) for day in (6, 7, 8)]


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


def test_registered_user_adapter_and_declared_profiles() -> None:
    registry = TemporalAdapterRegistry()

    def external_adapter(stream, series):
        return load_temporal_csv(stream, series, columns={"available_at": "published"})

    registry.register("user-csv", "1", external_adapter)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("user-csv", "1", external_adapter)
    with pytest.raises(ValueError, match="not registered"):
        registry.load("user-csv", "2", io.StringIO(), SERIES)
    rows = registry.load(
        "user-csv", "1", io.StringIO((HEADER + R1).replace("available_at", "published")), SERIES
    )
    assert rows[0].observation.value == Decimal("100")
    profile = {
        "name": "synthetic-sessions",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": [["2025-01-06T09:00:00Z", "2025-01-06T11:00:00Z"]],
    }
    scenario = json.loads((ROOT / "examples/synthetic_scenario.json").read_text())
    scenario["profile"] = profile
    assert simulate_scenario(scenario)["profile"]["name"] == "synthetic-sessions"
    profile["sessions"][0][1] = "2025-01-06T10:01:00Z"
    with pytest.raises(SimulationError, match="outside declared session"):
        simulate_scenario(scenario)
    profile["sessions"] = None
    assert simulate_scenario(scenario)["cash"] == "799"
    continuous = MarketProfile.from_dict(profile)
    assert continuous.is_open(datetime(2025, 1, 7, tzinfo=UTC)) is None


def test_declared_profile_tick_and_lot_are_enforced(tmp_path: Path) -> None:
    scenario = json.loads((ROOT / "examples/synthetic_scenario.json").read_text())
    profile = {
        "name": "synthetic-increments",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": None,
        "tick_size": "0.05",
        "lot_size": "0.5",
    }
    scenario["profile"] = profile
    result = simulate_scenario(scenario)
    assert result["profile"]["tick_size"] == "0.05"
    assert result["profile"]["lot_size"] == "0.5"
    assert result["cash"] == "799"
    without_increments = json.loads(json.dumps(scenario))
    del without_increments["profile"]["tick_size"]
    del without_increments["profile"]["lot_size"]
    warnings = simulate_scenario(without_increments)["warnings"]
    assert "quantity increment not checked: no lot_size declared" in warnings
    assert "fill price increment not checked: no tick_size declared" in warnings
    invalid_lot = json.loads(json.dumps(scenario))
    invalid_lot["events"][0]["quantity"] = "3.1"
    with pytest.raises(SimulationError, match="lot_size"):
        simulate_scenario(invalid_lot)
    invalid_fill_lot = json.loads(json.dumps(scenario))
    invalid_fill_lot["events"][1]["quantity"] = "1.1"
    with pytest.raises(SimulationError, match="lot_size"):
        simulate_scenario(invalid_fill_lot)
    invalid_tick = json.loads(json.dumps(scenario))
    invalid_tick["events"][1]["price"] = "100.01"
    with pytest.raises(SimulationError, match="tick_size"):
        simulate_scenario(invalid_tick)
    with pytest.raises(SimulationError, match="tick_size"):
        MarketProfile.from_dict(dict(profile, tick_size="0"))
    path = tmp_path / "invalid-profile.json"
    path.write_text(json.dumps(invalid_tick), encoding="utf-8")
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 2 and cli.stdout == ""
    with pytest.raises(SimulationError, match="tick_size"):
        invoke_local_tool({"method": "simulate", "params": invalid_tick})


def test_synthetic_fill_tape_ledger_and_invalid_fills() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_scenario.json").read_text())
    result = simulate_scenario(scenario)
    assert Decimal(result["cash"]) == Decimal("799")
    assert Decimal(result["position"]) == 2
    assert result["orders"][0]["status"] == "cancelled"
    assert result["pnl_when_flat"] is None
    assert result["events"][1]["details"]["fee"] == "1"
    assert result["accounting"]["gross_unrealized_pnl"] == "10"
    assert result["accounting"]["economic_pnl_after_fees"] == "9"
    scenario["events"][1]["ingested_at"] = "2025-01-07T00:00:00Z"
    with pytest.raises(SimulationError, match="unavailable"):
        simulate_scenario(scenario)
    scenario["events"][1]["ingested_at"] = "2025-01-06T10:00:00Z"
    scenario["events"][1]["quantity"] = "4"
    with pytest.raises(SimulationError, match="exceeds"):
        simulate_scenario(scenario)


def test_hypothetical_order_expiry_boundaries_and_cli(tmp_path: Path) -> None:
    from copy import deepcopy

    fixture = ROOT / "examples/synthetic_expiry.json"
    scenario = json.loads(fixture.read_text())
    report = simulate_scenario(scenario)
    assert [event["type"] for event in report["events"]] == ["submit", "fill", "expire", "submit"]
    assert report["events"][2]["source"] == "simulator"
    assert report["events"][2]["event_id"] is None
    assert report["events"][2]["remaining"] == "1"
    assert report["events"][2]["at"] == "2025-01-06T10:02:00+00:00"
    assert [(order["order_id"], order["status"]) for order in report["orders"]] == [
        ("order-1", "expired"),
        ("order-2", "open"),
    ]
    assert (report["cash"], report["position"]) == ("799", "2")
    assert report["accounting"]["economic_pnl_after_fees"] == "9"
    assert simulate_scenario(scenario) == report
    assert invoke_local_tool({"method": "simulate", "params": scenario}) == report
    altered_future = deepcopy(scenario)
    altered_future["events"][-1]["quantity"] = "7"
    assert simulate_scenario(altered_future)["events"][:3] == report["events"][:3]
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(fixture)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(cli.stdout) == report

    cutoff = deepcopy(scenario)
    cutoff["events"] = cutoff["events"][:2]
    cutoff["events"][0]["expires_at"] = "2025-01-06T17:02:00+07:00"
    cutoff["mark"] = {
        key: "2025-01-06T10:01:30Z" for key in ("at", "effective_at", "available_at", "ingested_at")
    } | {"price": "105"}
    pending = simulate_scenario(cutoff)
    assert pending["orders"][0]["status"] == "open"
    cutoff["mark"]["at"] = "2025-01-06T10:02:00Z"
    exact = simulate_scenario(cutoff)
    assert exact["orders"][0]["status"] == "expired"
    assert exact["events"][-1]["type"] == "expire"

    no_mark = deepcopy(cutoff)
    del no_mark["mark"]
    assert simulate_scenario(no_mark)["orders"][0]["status"] == "open"
    for invalid_time in (None, "2025-01-06T10:00:00Z", "2025-01-06T10:02:00.0000001Z"):
        bad = deepcopy(no_mark)
        bad["events"][0]["expires_at"] = invalid_time
        with pytest.raises(SimulationError):
            simulate_scenario(bad)

    late_fill = deepcopy(no_mark)
    late_fill["events"].append(
        {**late_fill["events"][1], "id": "late", "at": "2025-01-06T10:02:00Z", "quantity": "1"}
    )
    with pytest.raises(SimulationError, match="closed order"):
        simulate_scenario(late_fill)
    bad_path = tmp_path / "late-fill.json"
    bad_path.write_text(json.dumps(late_fill))
    rejected = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(bad_path)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert rejected.returncode == 2 and not rejected.stdout
    with pytest.raises(SimulationError, match="closed order"):
        invoke_local_tool({"method": "simulate", "params": late_fill})
    late_cancel = deepcopy(no_mark)
    late_cancel["events"].append(
        {
            "id": "cancel",
            "type": "cancel",
            "order_id": "order-1",
            "at": "2025-01-06T10:02:00Z",
            "sequence": 0,
        }
    )
    with pytest.raises(SimulationError, match="closed order"):
        simulate_scenario(late_cancel)

    cancelled = deepcopy(late_cancel)
    cancelled["events"][-1]["at"] = "2025-01-06T10:01:30Z"
    cancelled["mark"] = scenario["mark"]
    cancelled_report = simulate_scenario(cancelled)
    assert cancelled_report["orders"][0]["status"] == "cancelled"
    assert not any(event["type"] == "expire" for event in cancelled_report["events"])
    filled = deepcopy(cutoff)
    filled["events"][1]["quantity"] = "3"
    filled_report = simulate_scenario(filled)
    assert filled_report["orders"][0]["status"] == "filled"
    assert not any(event["type"] == "expire" for event in filled_report["events"])

    tied = deepcopy(scenario)
    second = {**tied["events"][0], "id": "other", "order_id": "other", "sequence": 1}
    tied["events"].insert(1, second)
    tied_report = simulate_scenario(tied)
    assert [event["order_id"] for event in tied_report["events"] if event["type"] == "expire"] == [
        "order-1",
        "other",
    ]
    session = deepcopy(cutoff)
    session["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": [["2025-01-06T10:00:00Z", "2025-01-06T10:01:30Z"]],
    }
    assert simulate_scenario(session)["orders"][0]["status"] == "expired"


def test_fifo_fill_tape_and_optional_final_mark(tmp_path: Path) -> None:
    events = []
    for day, side, qty, price, fee in (
        (1, "buy", "3", "100", "1"),
        (2, "buy", "2", "110", "1"),
        (3, "sell", "4", "120", "2"),
    ):
        at = f"2025-01-{day:02d}T10:00:00Z"
        events.extend(
            [
                {
                    "id": f"s{day}",
                    "type": "submit",
                    "at": at,
                    "sequence": 0,
                    "order_id": str(day),
                    "side": side,
                    "quantity": qty,
                },
                {
                    "id": f"f{day}",
                    "type": "fill",
                    "at": at,
                    "sequence": 1,
                    "order_id": str(day),
                    "quantity": qty,
                    "price": price,
                    "fee": fee,
                    "effective_at": at,
                    "available_at": at,
                    "ingested_at": at,
                },
            ]
        )
    stamp = "2025-01-04T10:00:00Z"
    scenario = {
        "initial_cash": "1000",
        "currency": "SYNTH",
        "instrument": "example:asset",
        "events": events,
        "mark": {
            "at": stamp,
            "effective_at": stamp,
            "available_at": stamp,
            "ingested_at": stamp,
            "price": "130",
        },
    }
    report = simulate_scenario(scenario)
    accounting = report["accounting"]
    assert report["cash"] == "956" and report["position"] == "1"
    assert accounting["gross_realized_pnl"] == "70"
    assert accounting["open_cost_basis"] == "110"
    assert accounting["gross_unrealized_pnl"] == "20"
    assert accounting["total_fees"] == "4"
    assert accounting["marked_equity"] == "1086"
    assert accounting["economic_pnl_after_fees"] == "86"
    without_mark = dict(scenario)
    del without_mark["mark"]
    assert simulate_scenario(without_mark)["accounting"]["economic_pnl_after_fees"] is None
    invalid = dict(scenario, mark=dict(scenario["mark"], ingested_at="2025-01-05T10:00:00Z"))
    with pytest.raises(SimulationError, match="unavailable"):
        simulate_scenario(invalid)

    close_at = "2025-01-05T10:00:00Z"
    close_events = [
        {
            "id": "s4",
            "type": "submit",
            "at": close_at,
            "sequence": 0,
            "order_id": "4",
            "side": "sell",
            "quantity": "1",
        },
        {
            "id": "f4",
            "type": "fill",
            "at": close_at,
            "sequence": 1,
            "order_id": "4",
            "quantity": "1",
            "price": "130",
            "fee": "1",
            "effective_at": close_at,
            "available_at": close_at,
            "ingested_at": close_at,
        },
    ]
    closed = simulate_scenario(dict(without_mark, events=[*events, *close_events]))
    assert closed["position"] == "0" and closed["pnl_when_flat"] == "85"
    assert closed["accounting"]["gross_realized_pnl"] == "90"
    assert closed["accounting"]["economic_pnl_after_fees"] == "85"

    file = tmp_path / "scenario.json"
    file.write_text(json.dumps(scenario), encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout)["accounting"] == accounting
    assert invoke_local_tool({"method": "simulate", "params": scenario})["accounting"] == accounting


def test_stream_gap_quarantines_updates_until_new_snapshot() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_stream.json").read_text())
    result = replay_numeric_stream(scenario)
    assert [row["state"] for row in result["events"]] == [
        "synchronized",
        "synchronized",
        "sequence_gap",
        "awaiting_snapshot",
        "synchronized",
    ]
    assert [row["value"] for row in result["events"]] == ["100", "101", None, None, "104"]
    scenario["events"][-1]["event_at"] = "2025-01-06T10:00:03Z"
    stale = replay_numeric_stream(scenario)
    assert stale["events"][-1]["state"] == "stale_event"
    assert not stale["synchronized"]
    scenario["events"][2]["sequence"] = 2
    with pytest.raises(SimulationError, match="without duplicates"):
        replay_numeric_stream(scenario)


def test_stream_episode_halts_before_gap_and_never_executes_later_actions(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_stream_episode.json"
    request = json.loads(fixture.read_text())
    result = replay_stream_episode(request)
    assert result["trusted_sequences"] == [1, 2]
    assert result["halt"]["sequence"] == 4 and result["halt"]["state"] == "sequence_gap"
    assert result["trusted_events"][0]["event_at"] == "2025-01-06T10:00:00+00:00"
    assert result["trusted_events"][0]["received_at"] == "2025-01-06T10:00:01+00:00"
    assert result["episode"]["steps"][-1]["info"]["economic_pnl"] == "1"
    assert result["episode"]["steps"][-1]["observation"]["position"] == "2"
    assert result["episode"]["steps"][-1]["terminated"] is False
    assert result["episode"]["steps"][-1]["truncated"] is True
    assert result["stop_reason"] == "untrusted_stream"
    changed = json.loads(fixture.read_text())
    changed["stream"]["events"][-1]["value"] = "999"
    assert replay_stream_episode(changed)["episode"] == result["episode"]
    changed["actions"].append("sell")
    with pytest.raises(SimulationError, match="one action"):
        replay_stream_episode(changed)
    changed = json.loads(fixture.read_text())
    changed["stream"]["events"][2]["type"] = "snapshot"
    assert replay_stream_episode(changed)["halt"]["state"] == "sequence_gap_before_snapshot"
    changed["stream"]["events"][2]["value"] = "not-a-number"
    with pytest.raises(SimulationError):
        replay_stream_episode(changed)
    completed = json.loads(fixture.read_text())
    completed["stream"]["events"] = completed["stream"]["events"][:2]
    complete_report = replay_stream_episode(completed)
    assert complete_report["stop_reason"] == "input_exhausted"
    assert complete_report["episode"]["steps"][-1]["terminated"] is True
    assert complete_report["episode"]["steps"][-1]["truncated"] is False
    stale = json.loads(fixture.read_text())
    stale["stream"]["events"][2]["sequence"] = 3
    stale["stream"]["events"][2]["event_at"] = stale["stream"]["events"][0]["event_at"]
    assert replay_stream_episode(stale)["halt"]["state"] == "stale_event"
    empty = json.loads(fixture.read_text())
    empty["stream"]["events"][0]["type"] = "update"
    empty["actions"] = []
    assert replay_stream_episode(empty)["episode"] is None
    empty["account"]["fee"] = "bad"
    with pytest.raises(SimulationError):
        replay_stream_episode(empty)
    assert invoke_local_tool({"method": "stream_episode", "params": request}) == result
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "stream-episode", str(fixture)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == result


def test_episode_reward_fees_causality_and_flags() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_episode.json").read_text())
    result = replay_policy_tape(scenario)
    assert [step["reward"] for step in result["steps"]] == ["19", "-1"]
    assert result["steps"][-1]["info"]["economic_pnl"] == "18"
    assert result["steps"][-1]["terminated"] is True
    assert result["steps"][-1]["truncated"] is False
    scenario["quotes"][-1]["price"] = "999"
    mutated = replay_policy_tape(scenario)
    assert mutated["steps"][0] == result["steps"][0]
    scenario["max_steps"] = 1
    scenario["actions"] = ["buy"]
    limited = replay_policy_tape(scenario)
    assert limited["steps"][-1]["terminated"] is False
    assert limited["steps"][-1]["truncated"] is True
    scenario["max_steps"] = 2
    scenario["actions"] = ["buy", "sell"]
    simultaneous = replay_policy_tape(scenario)["steps"][-1]
    assert simultaneous["terminated"] is simultaneous["truncated"] is True
    config = {key: value for key, value in scenario.items() if key != "actions"}
    env = QuoteTapeEnvironment(config)
    before, _ = env.reset()
    with pytest.raises(SimulationError, match="short selling"):
        env.step("sell")
    assert env.reset()[0] == before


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
    import os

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


def test_backtest_decision_delay_ledger_and_future_isolation() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    report = moving_average_backtest(scenario)
    assert report["economic_pnl"] == "-36"
    assert report["final_cash"] == "964"
    assert report["final_position"] == "0"
    assert report["total_fees"] == "2"
    assert report["max_drawdown_absolute"] == "36"
    assert report["baseline_buy_and_hold"]["economic_pnl"] == "-19"
    assert report["baseline_buy_and_hold"]["final_position"] == "2"
    assert [row["action"] for row in report["steps"]] == [
        "hold",
        "hold",
        "hold",
        "buy",
        "hold",
        "sell",
    ]
    assert report["steps"][3]["applied_decision"]["decision_at"] == report["steps"][2]["at"]
    changed = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    changed["quotes"][-1]["price"] = "999"
    mutated = moving_average_backtest(changed)
    assert mutated["steps"][:-1] == report["steps"][:-1]
    changed["quotes"][3]["available_at"] = "2025-01-08T00:00:00Z"
    with pytest.raises(SimulationError, match="unavailable"):
        moving_average_backtest(changed)
    scenario["quotes"] = scenario["quotes"][:4]
    with pytest.raises(SimulationError, match="not enough quotes"):
        moving_average_backtest(scenario)


def test_unrepresentable_timestamp_precision_rejected_across_workflows(tmp_path: Path) -> None:
    precise = "2025-01-02T10:00:00.123456900Z"
    csv_text = HEADER + (f"p1,r1,2025-01-02T10:00:00.123456Z,{precise},{precise},102\n")
    with pytest.raises(CsvInputError):
        load_temporal_csv(io.StringIO(csv_text), SERIES)
    with pytest.raises(CsvInputError):
        encode_temporal_snapshot(csv_text.encode(), SERIES, {})
    valid = csv_text.replace(precise, "2025-01-02T10:00:00.123456Z")
    assert load_temporal_csv(io.StringIO(valid), SERIES)[0].observation.value == Decimal("102")
    source = tmp_path / "precise.csv"
    source.write_text(csv_text)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "research",
            str(source),
            *ARGS,
            "--at",
            "2025-01-02T10:00:00.123456Z",
            "--at",
            "2025-01-03T10:00:00Z",
            "--test-size",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and not result.stdout
    scenario = json.loads((ROOT / "examples/synthetic_episode.json").read_text())
    scenario["quotes"][0]["available_at"] = precise
    with pytest.raises(SimulationError):
        QuoteTapeEnvironment({key: value for key, value in scenario.items() if key != "actions"})
    scenario["quotes"][0]["available_at"] = "2025-01-06T10:00:00.0000001+00:00"
    with pytest.raises(SimulationError):
        QuoteTapeEnvironment({key: value for key, value in scenario.items() if key != "actions"})
    episode_file = tmp_path / "precise-episode.json"
    episode_file.write_text(json.dumps(scenario))
    public_episode = subprocess.run(
        [sys.executable, "-m", "vietquant", "episode", str(episode_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert public_episode.returncode == 2 and not public_episode.stdout
    public_tool = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps({"method": "episode", "params": scenario}),
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert public_tool.returncode == 2 and json.loads(public_tool.stdout)["ok"] is False
    valid_source = ROOT / "examples/synthetic_temporal_prices.csv"
    decision_args = [
        value for day in range(1, 8) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")
    ]
    decision_args[1] = "2025-01-01T10:00:00.0000001Z"
    strategy_args = [
        "--initial-cash",
        "1000",
        "--currency",
        "SYNTH",
        "--instrument",
        "x",
        "--quantity",
        "1",
        "--fee",
        "0",
        "--fast-window",
        "1",
        "--slow-window",
        "3",
    ]
    rejected = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "backtest-csv",
            str(valid_source),
            *ARGS,
            *decision_args,
            *strategy_args,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert rejected.returncode == 2 and not rejected.stdout


def test_backtest_signal_does_not_lose_precision_before_mean() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    scenario.update(fast_window=2, slow_window=4, initial_cash="1000", quantity="1", fee="0")
    prices = ["1000000000000E12", "1E-10", "1000000000000E12", "3E-10", "100", "200"]
    scenario["quotes"] = scenario["quotes"][: len(prices)]
    for quote, price in zip(scenario["quotes"], prices, strict=True):
        quote["price"] = price
    report = moving_average_backtest(scenario)
    assert report["steps"][3]["generated_decision"]["target"] == "long"
    assert report["steps"][4]["action"] == "buy"
    assert report["economic_pnl"] == "100"


def test_cost_sensitivity_library_cli_tool_and_invalid_cases(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_backtest.json"
    scenario = json.loads(fixture.read_text())
    costs = [
        {"fee": "1", "slippage": "0"},
        {"fee": "1", "slippage": "0.5"},
        {"fee": "2", "slippage": "0.5"},
    ]
    request = {"scenario": scenario, "costs": costs}
    report = cost_sensitivity(request)
    assert report["first_quote_at"] == "2025-01-01T10:00:00+00:00"
    assert report["final_mark_at"] == "2025-01-07T10:00:00+00:00"
    assert any("not checked" in warning for warning in report["warnings"])
    assert [Decimal(case["economic_pnl"]) for case in report["cases"]] == [-36, -38, -40]
    assert [Decimal(case["pnl_change_from_first"]) for case in report["cases"]] == [0, -2, -4]
    assert [Decimal(case["baseline_buy_and_hold"]["economic_pnl"]) for case in report["cases"]] == [
        -19,
        -20,
        -21,
    ]
    assert [case["fill_count"] for case in report["cases"]] == [2, 2, 2]
    for case, cost in zip(report["cases"], costs, strict=True):
        individual = moving_average_backtest({**scenario, **cost})
        assert case["economic_pnl"] == individual["economic_pnl"]
        assert case["baseline_buy_and_hold"] == individual["baseline_buy_and_hold"]
    assert invoke_local_tool({"method": "cost_sensitivity", "params": request}) == report
    tool_cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps({"method": "cost_sensitivity", "params": request}),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(tool_cli.stdout) == {"ok": True, "result": report}
    assert (
        "cost_sensitivity" in invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    )
    command = [sys.executable, "-m", "vietquant", "sensitivity", str(fixture)]
    cli = subprocess.run(
        [*command, "--cost", "1:0", "--cost", "1:0.5", "--cost", "2:0.5"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == report
    invalid = subprocess.run(
        [*command, "--cost", "1:0", "--cost", "1.0:0.0"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2 and invalid.stdout == ""
    with pytest.raises(SimulationError, match="between 1 and 16"):
        cost_sensitivity({"scenario": scenario, "costs": []})
    with pytest.raises(SimulationError, match="work limit"):
        cost_sensitivity(
            {
                "scenario": {**scenario, "quotes": [scenario["quotes"][0]] * 256},
                "costs": [costs[0]] * 16,
            }
        )
    with pytest.raises(SimulationError):
        cost_sensitivity({"scenario": scenario, "costs": [{"fee": "-1", "slippage": "0"}]})


def test_train_selected_backtest_holdout_and_public_paths(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_selection.json"
    request = json.loads(fixture.read_text())
    result = select_backtest(request)
    selection = result["selection"]
    assert [Decimal(trial["training_economic_pnl"]) for trial in selection["trials"]] == [
        -32,
        -36,
        -36,
    ]
    assert selection["selected_candidate"] == 0
    assert result["split"]["train_quotes"] == result["split"]["test_quotes"] == 7
    assert result["split"]["gap_quotes"] == 1
    expected = moving_average_backtest(
        {
            **request["scenario"],
            **request["candidates"][0],
            "quotes": request["scenario"]["quotes"][8:],
        }
    )
    assert result["test"] == expected
    assert Decimal(result["test"]["economic_pnl"]) == 19

    changed = json.loads(json.dumps(request))
    changed["scenario"]["quotes"][-1]["price"] = "200"
    modified = select_backtest(changed)
    assert modified["selection"] == selection
    assert modified["test"]["economic_pnl"] != result["test"]["economic_pnl"]
    tie = json.loads(json.dumps(request))
    tie["candidates"] = [request["candidates"][1], request["candidates"][2]]
    assert select_backtest(tie)["selection"]["selected_candidate"] == 0

    assert invoke_local_tool({"method": "select_backtest", "params": request}) == result
    assert (
        "select_backtest" in invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    )
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "select-backtest", str(fixture)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == result
    duplicate = {**request, "candidates": [request["candidates"][0]] * 2}
    with pytest.raises(SimulationError, match="duplicate window candidate"):
        select_backtest(duplicate)
    with pytest.raises(SimulationError, match="support every candidate"):
        select_backtest({**request, "test_size": 4})
    changed["scenario"]["quotes"][-1]["available_at"] = "2026-01-01T00:00:00Z"
    with pytest.raises(SimulationError, match="unavailable"):
        select_backtest(changed)


def test_walk_forward_reselection_and_trailing_holdout(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_walk_forward.json"
    request = json.loads(fixture.read_text())
    result = walk_forward_backtest(request)
    assert len(result["folds"]) == 2
    assert [fold["test"]["economic_pnl"] for fold in result["folds"]] == ["19", "7"]
    assert result["final_holdout"]["test"]["economic_pnl"] == "7"
    assert (
        result["folds"][0]["split"]["test_final_mark_at"]
        < result["folds"][1]["split"]["test_first_at"]
    )
    assert (
        result["folds"][1]["split"]["test_final_mark_at"]
        < result["final_holdout"]["split"]["test_first_at"]
    )
    changed = json.loads(json.dumps(request))
    changed["scenario"]["quotes"][-1]["price"] = "200"
    later = walk_forward_backtest(changed)
    assert later["folds"] == result["folds"]
    assert later["final_holdout"]["selection"] == result["final_holdout"]["selection"]
    assert (
        later["final_holdout"]["test"]["economic_pnl"]
        != result["final_holdout"]["test"]["economic_pnl"]
    )
    with pytest.raises(SimulationError, match="overlap"):
        walk_forward_backtest({**request, "step_size": 4})
    assert invoke_local_tool({"method": "walk_forward_backtest", "params": request}) == result
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "walk-forward", str(fixture)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == result

    quotes = request["scenario"]["quotes"]
    csv_text = HEADER + "".join(
        f"{row['at']},r1,{row['effective_at']},{row['available_at']},"
        f"{row['ingested_at']},{row['price']}\n"
        for row in quotes
    )
    temporal = {
        "series": SERIES.to_dict(),
        "csv": csv_text,
        "decisions": [row["at"] for row in quotes],
        "candidates": request["candidates"],
        "train_size": 5,
        "test_size": 5,
        "holdout_size": 5,
        **{
            key: request["scenario"][key]
            for key in ("initial_cash", "currency", "instrument", "quantity", "fee")
        },
    }
    tool = invoke_local_tool({"method": "walk_forward_temporal_backtest", "params": temporal})
    assert [fold["selection"] for fold in tool["folds"]] == [
        fold["selection"] for fold in result["folds"]
    ]
    assert [fold["test"] for fold in tool["folds"]] == [fold["test"] for fold in result["folds"]]
    assert tool["final_holdout"]["selection"] == result["final_holdout"]["selection"]
    assert tool["final_holdout"]["test"] == result["final_holdout"]["test"]
    csv_file = tmp_path / "walk.csv"
    csv_file.write_text(csv_text)
    options = [value for row in quotes for value in ("--at", row["at"])]
    options += [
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
    command = [sys.executable, "-m", "vietquant"]

    def run(*args: str) -> dict:
        out = subprocess.run(
            [*command, *args], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return json.loads(out.stdout)

    csv_report = run("walk-forward-csv", str(csv_file), *ARGS, *options)
    database = str(tmp_path / "walk.sqlite")
    run("store-init", database, "--retain-local")
    snapshot = run("store-put", database, str(csv_file), *ARGS, "--retain-local")
    stored = run("store-walk-forward", database, snapshot["snapshot_id"], *options)
    assert csv_report["folds"] == stored["folds"] == tool["folds"]
    assert csv_report["final_holdout"] == stored["final_holdout"] == tool["final_holdout"]


def test_temporal_selection_csv_snapshot_and_tool(tmp_path: Path) -> None:
    request = json.loads((ROOT / "examples/synthetic_selection.json").read_text())
    quotes = request["scenario"]["quotes"]
    fixture = ROOT / "examples/synthetic_selection_prices.csv"
    text = fixture.read_text()
    command = [sys.executable, "-m", "vietquant"]
    options = [value for row in quotes for value in ("--at", row["at"])]
    options += [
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

    def run(*args: str) -> dict:
        result = subprocess.run(
            [*command, *args], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return json.loads(result.stdout)

    direct = run("select-csv", str(fixture), *ARGS, *options)
    database = str(tmp_path / "snapshot.sqlite")
    run("store-init", database, "--retain-local")
    snapshot = run("store-put", database, str(fixture), *ARGS, "--retain-local")
    stored = run("store-select", database, snapshot["snapshot_id"], *options)
    assert direct["selection"] == stored["selection"]
    assert direct["test"] == stored["test"]
    assert direct["input"]["selected_revisions"] == stored["input"]["selected_revisions"]
    assert direct["test"]["economic_pnl"] == "19"
    tool_params = {
        "series": SERIES.to_dict(),
        "csv": text,
        "decisions": [row["at"] for row in quotes],
        "candidates": request["candidates"],
        "test_size": 7,
        "gap": 1,
        **{
            key: request["scenario"][key]
            for key in ("initial_cash", "currency", "instrument", "quantity", "fee")
        },
    }
    tool = invoke_local_tool({"method": "select_temporal_backtest", "params": tool_params})
    assert tool["selection"] == direct["selection"]
    assert tool["test"] == direct["test"]
    invalid = subprocess.run(
        [*command, "select-csv", str(fixture), *ARGS, *options, "--candidate", "bad"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2 and not invalid.stdout


def test_adverse_slippage_is_applied_once_to_fills_and_baseline() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    scenario["slippage"] = "0.5"
    report = moving_average_backtest(scenario)
    assert Decimal(report["economic_pnl"]) == Decimal("-38")
    assert Decimal(report["total_slippage_cost"]) == Decimal("2")
    assert Decimal(report["total_fees"]) == Decimal("2")
    assert Decimal(report["max_drawdown_absolute"]) == Decimal("38")
    fills = [step for step in report["steps"] if step["action"] != "hold"]
    assert [(row["action"], Decimal(row["fill_price"])) for row in fills] == [
        ("buy", Decimal("106.5")),
        ("sell", Decimal("88.5")),
    ]
    assert Decimal(report["baseline_buy_and_hold"]["economic_pnl"]) == Decimal("-20")
    assert Decimal(report["baseline_buy_and_hold"]["initial_fill_price"]) == Decimal("100.5")
    constrained = dict(scenario, initial_cash="213")
    refused = moving_average_backtest(constrained)
    assert refused["steps"][3]["refusal"] == "insufficient_cash_at_assumed_fill"
    assert refused["steps"][3]["slippage_cost"] == "0"
    assert refused["steps"][3]["fill_price"] is None
    assert refused["steps"][4]["action"] == "buy"
    assert refused["baseline_buy_and_hold"]["status"] == "available"

    episode = json.loads((ROOT / "examples/synthetic_episode.json").read_text())
    episode["slippage"] = "0.5"
    result = replay_policy_tape(episode)
    assert [Decimal(row["reward"]) for row in result["steps"]] == [Decimal("18"), Decimal("-2")]
    assert Decimal(result["steps"][-1]["info"]["economic_pnl"]) == Decimal("16")
    assert Decimal(result["steps"][-1]["info"]["fill_price"]) == Decimal("109.5")
    episode["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": None,
        "tick_size": "1",
        "lot_size": "1",
    }
    env = QuoteTapeEnvironment({k: v for k, v in episode.items() if k != "actions"})
    assert env.action_mask() == (True, False, False)
    before, _ = env.reset()
    with pytest.raises(SimulationError, match="tick_size"):
        env.step("buy")
    after, _, _, _, _ = env.step("hold")
    assert before["cash"] == after["cash"] and after["position"] == "0"
    scenario["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-01T00:00:00Z",
        "coverage_end": "2025-01-08T00:00:00Z",
        "sessions": None,
        "tick_size": "1",
        "lot_size": "1",
    }
    rejected = moving_average_backtest(scenario)
    assert rejected["steps"][3]["refusal"] == "profile_constraint"
    assert rejected["steps"][3]["fill_price"] is None
    assert rejected["baseline_buy_and_hold"]["reason"] == "profile_constraint"
    del episode["profile"]
    episode["slippage"] = "110"
    env = QuoteTapeEnvironment({k: v for k, v in episode.items() if k != "actions"})
    env.step("buy")
    assert env.action_mask() == (True, True, False)
    with pytest.raises(SimulationError, match="unsupported assumed fill price"):
        env.step("sell")
    assert env.step("hold")[0]["position"] == "2"
    with pytest.raises(SimulationError, match="slippage"):
        QuoteTapeEnvironment(
            {**{k: v for k, v in episode.items() if k != "actions"}, "slippage": "-1"}
        )


def test_profile_constraints_across_episode_and_backtest() -> None:
    episode = json.loads((ROOT / "examples/synthetic_episode.json").read_text())
    episode["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": [["2025-01-06T09:00:00Z", "2025-01-06T11:00:00Z"]],
        "tick_size": "1",
        "lot_size": "1",
    }
    config = {key: value for key, value in episode.items() if key != "actions"}
    env = QuoteTapeEnvironment(config)
    assert env.action_mask() == (True, True, False)
    env.step("buy")
    assert env.action_mask() == (True, False, False)
    with pytest.raises(SimulationError, match="outside declared session"):
        env.step("sell")
    assert env.step("hold")[0]["position"] == "2"
    with pytest.raises(SimulationError, match="outside declared session"):
        replay_policy_tape(episode)
    episode["actions"] = ["buy", "hold"]
    assert replay_policy_tape(episode)["profile"]["name"] == "synthetic"

    scenario = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    scenario["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-01T00:00:00Z",
        "coverage_end": "2025-01-08T00:00:00Z",
        "sessions": None,
        "tick_size": "1",
        "lot_size": "1",
    }
    assert moving_average_backtest(scenario)["economic_pnl"] == "-36"
    scenario["quotes"][3]["price"] = "106.01"
    refused = moving_average_backtest(scenario)
    assert refused["steps"][3]["action"] == "hold"
    assert refused["steps"][3]["refusal"] == "profile_constraint"
    assert "tick_size" in refused["steps"][3]["profile_refusal"]
    assert refused["final_position"] == "0"
    scenario["quotes"][3]["price"] = "106"
    scenario["profile"]["sessions"] = [["2025-01-01T00:00:00Z", "2025-01-06T10:00:00Z"]]
    open_at_close = moving_average_backtest(scenario)
    assert open_at_close["steps"][5]["refusal"] == "profile_constraint"
    assert open_at_close["final_position"] == "2"
    assert open_at_close["economic_pnl"] == "-31"
    scenario["profile"]["lot_size"] = "1.5"
    assert (
        moving_average_backtest(scenario)["baseline_buy_and_hold"]["reason"] == "profile_constraint"
    )


def test_temporal_backtest_csv_snapshot_and_revision_boundary(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    rows = load_temporal_csv(io.StringIO(fixture.read_text()), SERIES)
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    options = {
        "initial_cash": "1000",
        "currency": "SYNTH",
        "instrument": "example:asset",
        "quantity": "2",
        "fee": "1",
        "fast_window": 1,
        "slow_window": 3,
    }
    baseline = backtest_temporal_observations(rows, SERIES, times, **options)
    assert baseline["economic_pnl"] == "-36"
    assert baseline["input"]["selected_revisions"][2]["revision"] == "r1"

    future_changed = fixture.read_text().replace(",999\n", ",888\n")
    future_report = backtest_temporal_observations(
        load_temporal_csv(io.StringIO(future_changed), SERIES), SERIES, times, **options
    )
    assert future_report["steps"][:3] == baseline["steps"][:3]
    with pytest.raises(ValueError, match="one unique price"):
        backtest_temporal_observations(
            rows, SERIES, [*times[:3], datetime(2025, 1, 3, 12, tzinfo=UTC), *times[3:]], **options
        )

    command = [sys.executable, "-m", "vietquant"]
    common = ["--at", *(value for instant in times for value in (instant.isoformat(), "--at"))]
    common.pop()
    common += [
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

    def run(*args):
        return subprocess.run(
            [*command, *map(str, args)], cwd=tmp_path, text=True, capture_output=True, check=True
        )

    direct = json.loads(run("backtest-csv", fixture, *ARGS, *common).stdout)
    early = tmp_path / "early.csv"
    early.write_text(fixture.read_text().replace("2025-01-06T09:00:00Z", "2025-01-03T10:00:00Z"))
    changed = json.loads(run("backtest-csv", early, *ARGS, *common).stdout)
    assert changed["steps"][:2] == direct["steps"][:2]
    assert changed["input"]["selected_revisions"][2]["revision"] == "r2"
    assert changed["steps"][2]["quote"] == "999"
    database = tmp_path / "backtest.sqlite"
    run("store-init", database, "--retain-local")
    snapshot = json.loads(run("store-put", database, fixture, *ARGS, "--retain-local").stdout)
    replay = json.loads(run("store-backtest", database, snapshot["snapshot_id"], *common).stdout)
    assert direct["steps"] == replay["steps"] == baseline["steps"]
    assert direct["input"]["selected_revisions"] == replay["input"]["selected_revisions"]
    assert replay["input"]["snapshot_id"] == snapshot["snapshot_id"]
    slip_direct = json.loads(
        run("backtest-csv", fixture, *ARGS, *common, "--slippage", "0.5").stdout
    )
    slip_stored = json.loads(
        run(
            "store-backtest", database, snapshot["snapshot_id"], *common, "--slippage", "0.5"
        ).stdout
    )
    assert slip_direct["steps"] == slip_stored["steps"]
    assert Decimal(slip_direct["economic_pnl"]) == Decimal("-38")
    assert Decimal(slip_stored["total_slippage_cost"]) == Decimal("2")
    profile_file = tmp_path / "profile.json"
    profile_file.write_text(
        json.dumps(
            {
                "name": "synthetic",
                "version": "1",
                "sessions": None,
                "coverage_start": "2025-01-01T00:00:00Z",
                "coverage_end": "2025-01-08T00:00:00Z",
                "tick_size": "5",
                "lot_size": "1",
            }
        )
    )
    direct_profile = json.loads(
        run("backtest-csv", fixture, *ARGS, *common, "--profile", profile_file).stdout
    )
    stored_profile = json.loads(
        run(
            "store-backtest", database, snapshot["snapshot_id"], *common, "--profile", profile_file
        ).stdout
    )
    assert direct_profile["steps"] == stored_profile["steps"]
    assert direct_profile["steps"][3]["refusal"] == "profile_constraint"
    profile_file.write_text('{"name":"first","name":"second"}')
    invalid = subprocess.run(
        [*command, "backtest-csv", str(fixture), *ARGS, *common, "--profile", str(profile_file)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert invalid.returncode == 2 and not invalid.stdout


def test_temporal_backtest_sampled_tape_and_future_duplicate_policy() -> None:
    from vietquant import decode_temporal_snapshot

    fixture = (ROOT / "examples/synthetic_temporal_prices.csv").read_text()
    inserted = (
        "2025-01-03-extra,r1,2025-01-03T10:00:01Z,2025-01-03T10:00:01Z,2025-01-03T10:00:01Z,999\n"
    )
    text = fixture + inserted
    rows = load_temporal_csv(io.StringIO(text), SERIES)
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    options = {
        "initial_cash": "1000",
        "currency": "SYNTH",
        "instrument": "example:asset",
        "quantity": "2",
        "fee": "1",
        "fast_window": 1,
        "slow_window": 3,
    }
    sampled = backtest_temporal_observations(rows, SERIES, times, **options)
    assert sampled["input"]["tape_selection"] == "caller_supplied_decision_times_only"
    assert sampled["steps"][3]["action"] == "buy"
    assert sampled["steps"][3]["quote"] == "106"
    extra = datetime(2025, 1, 3, 10, 0, 1, tzinfo=UTC)
    denser = backtest_temporal_observations(
        rows, SERIES, [*times[:3], extra, *times[3:]], **options
    )
    assert denser["steps"][3]["quote"] == "999"
    assert denser["steps"][3]["refusal"] == "insufficient_cash_at_assumed_fill"
    payload, _ = encode_temporal_snapshot(text.encode(), SERIES, {})
    _, _, _, stored_rows = decode_temporal_snapshot(payload)
    assert backtest_temporal_observations(stored_rows, SERIES, times, **options) == sampled

    duplicate_future = fixture + fixture.splitlines(keepends=True)[-1]
    future_rows = load_temporal_csv(io.StringIO(duplicate_future), SERIES)
    early = backtest_temporal_observations(future_rows, SERIES, times[:5], **options)
    assert early["input"]["selected_revisions"][2]["revision"] == "r1"
    with pytest.raises(ValueError, match="duplicate revision or availability in snapshot"):
        encode_temporal_snapshot(duplicate_future.encode(), SERIES, {})


def test_installed_surface_research_and_simulation_cli(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "vietquant"]
    research = subprocess.run(
        [
            *command,
            "research",
            str(ROOT / "examples/synthetic_temporal.csv"),
            *ARGS,
            "--at",
            "2025-01-06T00:00:00Z",
            "--at",
            "2025-01-08T00:00:00Z",
            "--test-size",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(research.stdout)
    assert result["train"][0]["observations"][-1]["revision"] == "r1"
    assert result["test"][0]["observations"][-1]["revision"] == "r2"
    simulation = subprocess.run(
        [*command, "simulate", str(ROOT / "examples/synthetic_scenario.json")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(simulation.stdout)["cash"] == "799"
    bad = tmp_path / "duplicate.json"
    bad.write_text('{"initial_cash":"1","initial_cash":"1000"}', encoding="utf-8")
    refused = subprocess.run(
        [*command, "simulate", str(bad)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0 and not refused.stdout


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
