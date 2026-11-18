"""Behavioral preflight tests for the project's actual local verification entrypoint."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    binary = tmp_path / "uv"
    marker = tmp_path / "uv-called"
    binary.write_text('#!/bin/sh\nprintf called > "$VQ_TEST_UV_MARKER"\nexit 42\n')
    binary.chmod(0o755)
    return binary, marker


def run_verify(scratch: Path | str, fake_uv: tuple[Path, Path]) -> subprocess.CompletedProcess[str]:
    binary, marker = fake_uv
    env = os.environ.copy()
    env["PATH"] = f"{binary.parent}{os.pathsep}{env.get('PATH', '')}"
    env["RUNNER_TEMP"] = str(scratch)
    env["VQ_TEST_UV_MARKER"] = str(marker)
    return subprocess.run(
        [str(PROJECT / "verify.sh")],
        cwd=PROJECT,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize("scratch", [".", PROJECT, PROJECT / "src"])
def test_verify_rejects_scratch_inside_source_before_uv(
    scratch: Path | str, fake_uv: tuple[Path, Path]
) -> None:
    result = run_verify(scratch, fake_uv)
    assert result.returncode != 0
    assert "scratch" in result.stderr.lower()
    assert not fake_uv[1].exists(), "verify invoked uv before rejecting unsafe scratch root"


def test_verify_rejects_symlink_to_source_before_uv(
    tmp_path: Path, fake_uv: tuple[Path, Path]
) -> None:
    link = tmp_path / "source-link"
    link.symlink_to(PROJECT, target_is_directory=True)
    result = run_verify(link, fake_uv)
    assert result.returncode != 0
    assert "scratch" in result.stderr.lower()
    assert not fake_uv[1].exists()


def test_verify_rejects_missing_scratch_before_uv(
    tmp_path: Path, fake_uv: tuple[Path, Path]
) -> None:
    result = run_verify(tmp_path / "missing", fake_uv)
    assert result.returncode != 0
    assert "scratch" in result.stderr.lower()
    assert not fake_uv[1].exists()


def test_verify_rejects_unset_scratch_before_uv(
    monkeypatch: pytest.MonkeyPatch, fake_uv: tuple[Path, Path]
) -> None:
    monkeypatch.delenv("TMPDIR", raising=False)
    result = run_verify("", fake_uv)
    assert result.returncode != 0
    assert "scratch" in result.stderr.lower()
    assert not fake_uv[1].exists()


def test_verify_allows_external_scratch_and_propagates_uv_failure(
    tmp_path: Path, fake_uv: tuple[Path, Path]
) -> None:
    result = run_verify(tmp_path, fake_uv)
    assert result.returncode == 42
    assert fake_uv[1].read_text() == "called"


# Execution order of the clean-wheel smoke scripts in verify.sh (an explicit oracle, not parsed
# from the script under test).
SMOKES = [
    "install_metadata",
    "package_data",
    "wheel_api",
    "external_adapter",
    "plugins",
    "tool_session",
    "asof",
    "research_manifest",
    "causal_research",
    "snapshot_store",
    "quality_policy",
    "temporal_backtest",
    "snapshot_group_strategy",
    "examples_cli",
    "stream",
    "simulate",
    "local_tool",
    "lab",
]


@pytest.fixture
def fake_wheel_tools(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Let the real shell runner reach its wheel smokes with controllable outcomes."""
    tools = tmp_path / "tools"
    tools.mkdir()
    uv = tools / "uv"
    python = tools / "clean-python"
    calls = tmp_path / "calls.log"

    uv.write_text(
        f"#!{sys.executable}\n"
        "import os, shutil, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args[0] == 'build':\n"
        "    output = Path(args[args.index('--out-dir') + 1])\n"
        "    output.mkdir(parents=True)\n"
        "    (output / 'fixture.whl').write_bytes(b'fixture')\n"
        "elif args[0] == 'venv':\n"
        "    bindir = Path(args[-1]) / 'bin'\n"
        "    bindir.mkdir(parents=True)\n"
        "    shutil.copy2(os.environ['VQ_FAKE_PYTHON'], bindir / 'python')\n"
    )
    python.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "smokes = os.environ['VQ_FAKE_SMOKES'].split()\n"
        "if len(args) != 3 or args[0] != '-I' or not args[2]:\n"
        "    raise SystemExit(90)\n"
        "script = Path(args[1])\n"
        "if script.parent.name != 'smoke' or script.parent.parent.name != 'tools':\n"
        "    raise SystemExit(91)\n"
        "if not script.is_file() or not Path(args[2], 'verify.sh').is_file():\n"
        "    raise SystemExit(92)\n"
        "with Path(os.environ['VQ_FAKE_CALLS']).open('a') as log:\n"
        "    log.write(script.stem + '\\n')\n"
        "if os.environ.get('VQ_FAKE_MODE') == 'fail_' + script.stem:\n"
        "    raise SystemExit(40 + smokes.index(script.stem))\n"
    )
    for path in (uv, python):
        path.chmod(0o755)
    return uv, python, calls


def run_verify_with_wheel_tools(
    scratch: Path, tools: tuple[Path, Path, Path], mode: str
) -> subprocess.CompletedProcess[str]:
    uv, python, calls = tools
    env = os.environ.copy()
    env.pop("VIETQUANT_VERIFY_RL", None)
    env["PATH"] = f"{uv.parent}{os.pathsep}{env.get('PATH', '')}"
    env["RUNNER_TEMP"] = str(scratch)
    env["VQ_FAKE_PYTHON"] = str(python)
    env["VQ_FAKE_CALLS"] = str(calls)
    env["VQ_FAKE_SMOKES"] = " ".join(SMOKES)
    env["VQ_FAKE_MODE"] = mode
    return subprocess.run(
        [str(PROJECT / "verify.sh")],
        cwd=PROJECT,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )


def test_every_smoke_script_exists_and_none_is_orphaned() -> None:
    on_disk = {path.stem for path in (PROJECT / "tools/smoke").glob("*.py")}
    assert on_disk == {*SMOKES, "rl"}


def test_verify_runs_every_clean_wheel_smoke_in_order(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, "ok")
    assert result.returncode == 0, result.stderr
    assert fake_wheel_tools[2].read_text().splitlines() == SMOKES
    assert "Local verification passed" in result.stdout


@pytest.mark.parametrize("index", range(len(SMOKES)))
def test_verify_stops_at_first_failing_smoke_and_propagates_its_exit_code(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path], index: int
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, f"fail_{SMOKES[index]}")
    assert result.returncode == 40 + index, result.stderr
    assert fake_wheel_tools[2].read_text().splitlines() == SMOKES[: index + 1]
    assert "Local verification passed" not in result.stdout


def _run_install_metadata(monkeypatch: pytest.MonkeyPatch, outputs: dict[str, str]) -> None:
    """Run the real install_metadata smoke with stubbed console/module command output."""
    import runpy

    def fake_run(command, **kwargs):
        key = "version" if command[-1] == "--version" else "doctor"
        if outputs.get(key) == "fail":
            raise subprocess.CalledProcessError(61, command)
        return subprocess.CompletedProcess(command, 0, stdout=outputs[key], stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    runpy.run_path(str(PROJECT / "tools/smoke/install_metadata.py"), run_name="__main__")


def _doctor(machine: str = "fake") -> str:
    import json
    from importlib.metadata import version

    return json.dumps(
        {
            "package": {"name": "vietquant", "version": version("vietquant")},
            "system": {"os": "fake", "machine": machine},
        }
    )


def test_install_metadata_smoke_accepts_matching_console_and_module(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from importlib.metadata import version

    outputs = {"version": f"vietquant {version('vietquant')}\n", "doctor": _doctor()}
    _run_install_metadata(monkeypatch, outputs)
    assert "console and module CLI: OK" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("outputs", "error"),
    [
        ({"version": "vietquant wrong\n"}, "wheel module version mismatch"),
        ({"doctor": "{not json"}, "JSONDecodeError"),
        ({"version": "fail"}, "CalledProcessError"),
        ({"doctor": "fail"}, "CalledProcessError"),
    ],
)
def test_install_metadata_smoke_rejects_bad_results(
    monkeypatch: pytest.MonkeyPatch, outputs: dict[str, str], error: str
) -> None:
    from importlib.metadata import version

    outputs = {"version": f"vietquant {version('vietquant')}\n", "doctor": _doctor(), **outputs}
    with pytest.raises((SystemExit, ValueError, subprocess.CalledProcessError)) as raised:
        _run_install_metadata(monkeypatch, outputs)
    assert error in f"{type(raised.value).__name__} {raised.value}"


def test_install_metadata_smoke_rejects_module_console_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib.metadata import version

    calls = iter([_doctor(), _doctor("different")])

    def fake_run(command, **kwargs):
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, f"vietquant {version('vietquant')}", "")
        return subprocess.CompletedProcess(command, 0, next(calls), "")

    import runpy

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(SystemExit, match="doctor output mismatch"):
        runpy.run_path(str(PROJECT / "tools/smoke/install_metadata.py"), run_name="__main__")
