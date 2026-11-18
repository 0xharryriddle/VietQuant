"""Public CSV import and as-of CLI on user-supplied synthetic input."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant import ResourceRef, latest_observations, load_observations_csv

HEADER = "kind,namespace,name,version,period,revision,available_at,value\n"
FIRST = "series,synthetic,CPI,v1,2024-12,r1,2025-01-05T10:00:00Z,100.00\n"
REVISED = "series,synthetic,CPI,v1,2024-12,r2,2025-01-07T17:00:00+07:00,103.25\n"
OTHER = "series,synthetic,GDP,v1,2024-12,r1,2025-01-05T10:00:00Z,900\n"
SERIES = ResourceRef("series", "synthetic", "CPI", "v1")
ARGS = ("--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1")


def run_cli(tmp_path: Path, source: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-m", "vietquant", "asof", str(source), *ARGS, *extra],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_library_loads_csv_and_selects_only_available_revision() -> None:
    records = load_observations_csv(io.StringIO(HEADER + REVISED + OTHER + FIRST))
    result = latest_observations(records, SERIES, datetime(2025, 1, 6, tzinfo=UTC))
    assert len(result) == 1
    assert result[0].value == Decimal("100.00")
    assert result[0].revision == "r1"
    assert result[0].series == SERIES


def test_bundled_synthetic_example_through_public_cli(tmp_path: Path) -> None:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_observations.csv"
    early = run_cli(tmp_path, fixture, "--at", "2025-01-06T00:00:00Z")
    late = run_cli(tmp_path, fixture, "--at", "2025-01-08T00:00:00Z")
    assert early.returncode == late.returncode == 0, (early.stderr, late.stderr)
    selected = json.loads(early.stdout)["observations"]
    assert [(row["period"], row["revision"]) for row in selected] == [
        ("2024-11", "r1"),
        ("2024-12", "r1"),
    ]
    assert json.loads(late.stdout)["observations"][-1]["revision"] == "r2"


def test_library_accepts_reordered_columns_and_does_not_close_stream() -> None:
    stream = io.StringIO(
        "value,revision,period,available_at,version,name,namespace,kind\n"
        "100.00,r1,2024-12,2025-01-05T10:00:00Z,v1,CPI,synthetic,series\n"
    )
    records = load_observations_csv(stream)
    assert not stream.closed
    assert records[0].series == SERIES
    assert records[0].value == Decimal("100.00")


def test_cli_checks_all_csv_rows_before_returning_result(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_text(HEADER + FIRST + REVISED.replace("103.25", "invalid"), encoding="utf-8")
    result = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00Z")
    assert result.returncode != 0
    assert result.stdout == ""


def test_real_cli_asof_selects_revision_and_preserves_decimal_precision(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_text(HEADER + REVISED + OTHER + FIRST, encoding="utf-8")
    original = source.read_bytes()
    early = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00Z")
    late = run_cli(tmp_path, source, "--at", "2025-01-07T10:00:00Z")
    assert early.returncode == late.returncode == 0, (early.stderr, late.stderr)
    before, after = json.loads(early.stdout), json.loads(late.stdout)
    assert before["series"] == SERIES.to_dict()
    assert before["as_of"] == "2025-01-06T00:00:00+00:00"
    assert before["observations"] == [
        {
            "period": "2024-12",
            "revision": "r1",
            "available_at": "2025-01-05T10:00:00+00:00",
            "value": "100.00",
        }
    ]
    assert after["observations"][0]["revision"] == "r2"
    assert after["observations"][0]["value"] == "103.25"
    assert after["observations"][0]["available_at"] == "2025-01-07T10:00:00+00:00"
    assert source.read_bytes() == original
    assert early.stderr == late.stderr == ""


def test_no_matching_or_visible_observations_returns_empty_list(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_text(HEADER + FIRST, encoding="utf-8")
    result = run_cli(tmp_path, source, "--at", "2025-01-01T00:00:00Z")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["observations"] == []


@pytest.mark.parametrize(
    "body",
    [
        "",
        HEADER.replace("period,revision", "period,period") + FIRST,
        HEADER.replace(",value", ",price") + FIRST,
        HEADER + "series,synthetic,CPI,v1,2024-12,r1,2025-01-05T10:00:00Z\n",
        HEADER + FIRST.rstrip("\n") + ",unexpected\n",
        HEADER + FIRST.replace("100.00", "NaN"),
        HEADER + FIRST.replace("100.00", " 100.00"),
        HEADER + FIRST.replace("2025-01-05T10:00:00Z", "2025-01-05T10:00:00"),
        HEADER + FIRST.replace("2025-01-05T10:00:00Z", "not-a-date"),
        HEADER + FIRST.replace("2025-01-05T10:00:00Z", "0001-01-01T00:00:00+14:00"),
        HEADER + FIRST.replace("2024-12", '"unterminated'),
    ],
)
def test_malformed_csv_fails_without_partial_stdout(tmp_path: Path, body: str) -> None:
    source = tmp_path / "observations.csv"
    source.write_text(body, encoding="utf-8")
    result = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00Z")
    assert result.returncode != 0
    assert result.stdout == ""
    assert "error" in result.stderr.lower()
    assert "Traceback" not in result.stderr


def test_invalid_cutoff_or_missing_file_fails_without_partial_output(tmp_path: Path) -> None:
    source = tmp_path / "absent.csv"
    naive = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00")
    missing = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00Z")
    assert naive.returncode != 0 and naive.stdout == ""
    assert missing.returncode != 0 and missing.stdout == ""
    assert "Traceback" not in naive.stderr + missing.stderr


def test_visible_duplicate_fails_but_future_duplicate_does_not_change_past(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_text(HEADER + FIRST + REVISED.replace(",r2,", ",r1,"), encoding="utf-8")
    before = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00Z")
    after = run_cli(tmp_path, source, "--at", "2025-01-08T00:00:00Z")
    assert before.returncode == 0
    assert json.loads(before.stdout)["observations"][0]["revision"] == "r1"
    assert after.returncode != 0 and after.stdout == ""


def test_input_values_are_not_echoed_on_validation_error(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    sensitive = "sensitive-fixture-value"
    source.write_text(HEADER + FIRST.replace("100.00", sensitive), encoding="utf-8")
    result = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00Z")
    assert result.returncode != 0
    assert sensitive not in result.stdout + result.stderr


def test_invalid_utf8_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_bytes(HEADER.encode() + b"\xff\n")
    result = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00Z")
    assert result.returncode != 0 and result.stdout == ""
    assert "Traceback" not in result.stderr


def test_cli_rejects_oversized_input_without_partial_output(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_text(HEADER + " " * (16 * 1024 * 1024), encoding="utf-8")
    result = run_cli(tmp_path, source, "--at", "2025-01-06T00:00:00Z")
    assert result.returncode != 0 and result.stdout == ""
    assert "limit" in result.stderr


def test_library_rejects_more_than_row_limit() -> None:
    from vietquant import CsvInputError

    with pytest.raises(CsvInputError, match="limit"):
        load_observations_csv(io.StringIO(HEADER + FIRST * 3), max_rows=2)


def test_describe_cli_uses_visible_revisions_and_reports_snapshot_limits(tmp_path: Path) -> None:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_observations.csv"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    base = [
        sys.executable,
        "-m",
        "vietquant",
        "describe",
        str(fixture),
        *ARGS,
        "--unit",
        "index",
        "--at",
    ]
    early = subprocess.run(
        [*base, "2025-01-06T00:00:00Z"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    late = subprocess.run(
        [*base, "2025-01-08T00:00:00Z"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    before, after = json.loads(early.stdout), json.loads(late.stdout)
    assert before["mean"] == "99.75"
    assert before["absolute_change"] == "0.50"
    assert before["observations"][-1]["revision"] == "r1"
    assert after["observations"][-1]["revision"] == "r2"
    assert after["mean"] == "101.375"
    assert before["unit"] == "index"
    assert any("not a historical decision-time" in text for text in before["warnings"])


def test_describe_zero_baseline_and_invalid_period_are_not_misleading() -> None:
    from vietquant import describe_observations

    records = load_observations_csv(io.StringIO(HEADER + FIRST.replace("100.00", "0")))
    report = describe_observations(records, SERIES, datetime(2025, 1, 6, tzinfo=UTC))
    assert report["relative_change"] is None
    assert any("undefined" in text for text in report["warnings"])
    invalid = load_observations_csv(io.StringIO(HEADER + FIRST.replace("2024-12", "2024-Q4")))
    with pytest.raises(ValueError, match="ISO month or date"):
        describe_observations(invalid, SERIES, datetime(2025, 1, 6, tzinfo=UTC))


def test_split_cli_orders_rows_and_enforces_gap(tmp_path: Path) -> None:
    source = tmp_path / "observations.csv"
    source.write_text(
        HEADER
        + FIRST
        + "series,synthetic,CPI,v1,2024-10,r1,2024-11-05T10:00:00Z,98\n"
        + "series,synthetic,CPI,v1,2024-11,r1,2024-12-05T10:00:00Z,99\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    command = [
        sys.executable,
        "-m",
        "vietquant",
        "split",
        str(source),
        *ARGS,
        "--at",
        "2025-01-06T00:00:00Z",
        "--test-size",
        "1",
        "--gap",
        "1",
    ]
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["train"][0]["period"] == "2024-10"
    assert report["gap"][0]["period"] == "2024-11"
    assert report["test"][0]["period"] == "2024-12"
    assert any("not a historical decision-time" in text for text in report["warnings"])
    invalid = subprocess.run(
        [*command, "--test-size", "3"], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert invalid.returncode != 0 and invalid.stdout == ""


def test_replay_cli_reconstructs_each_availability_boundary(tmp_path: Path) -> None:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_observations.csv"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    base = [sys.executable, "-m", "vietquant", "replay", str(fixture), *ARGS]
    earlier, later = "2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"
    result = subprocess.run(
        [*base, "--at", earlier, "--at", later],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    snapshots = json.loads(result.stdout)["snapshots"]
    assert snapshots[0]["observations"][-1]["revision"] == "r1"
    assert snapshots[1]["observations"][-1]["revision"] == "r2"
    reversed_times = subprocess.run(
        [*base, "--at", later, "--at", earlier],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert reversed_times.returncode != 0 and reversed_times.stdout == ""
