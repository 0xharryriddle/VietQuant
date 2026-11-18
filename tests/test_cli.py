"""Exercise the installed public entry points without market data or network access."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest


def run_cli(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-m", "vietquant", *args],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_doctor_json_reports_real_installed_version_and_runtime(tmp_path: Path) -> None:
    result = run_cli(tmp_path, "doctor", "--json")
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout)
    assert info["package"] == {"name": "vietquant", "version": version("vietquant")}
    assert info["python"]["version"]
    assert info["python"]["implementation"]
    assert info["system"]["os"]
    assert info["system"]["machine"]
    assert result.stderr == ""


def test_doctor_human_output(tmp_path: Path) -> None:
    result = run_cli(tmp_path, "doctor")
    assert result.returncode == 0, result.stderr
    assert f"VietQuant {version('vietquant')}" in result.stdout
    assert "Python " in result.stdout
    assert "System " in result.stdout


def test_version_matches_installed_distribution(tmp_path: Path) -> None:
    result = run_cli(tmp_path, "--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"vietquant {version('vietquant')}"


def test_doctor_does_not_echo_environment_secret(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["VIETQUANT_SECRET_CANARY"] = "never-print-this-sensitive-canary"
    result = subprocess.run(
        [sys.executable, "-m", "vietquant", "doctor", "--json"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert env["VIETQUANT_SECRET_CANARY"] not in (result.stdout + result.stderr)


@pytest.mark.parametrize("args", [(), ("nonexistent",), ("doctor", "--not-a-real-option")])
def test_invalid_invocations_fail(tmp_path: Path, args: tuple[str, ...]) -> None:
    result = run_cli(tmp_path, *args)
    assert result.returncode == 2
    assert "usage:" in result.stderr
