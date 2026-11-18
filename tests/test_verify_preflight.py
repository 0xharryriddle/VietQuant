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


@pytest.fixture
def fake_wheel_tools(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Let the real shell runner reach its wheel smoke with controllable tool outputs."""
    tools = tmp_path / "tools"
    tools.mkdir()
    uv = tools / "uv"
    python = tools / "clean-python"
    cli = tools / "vietquant"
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
        "    shutil.copy2(os.environ['VQ_FAKE_CLI'], bindir / 'vietquant')\n"
    )
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from importlib.metadata import version\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['-I', '-c']:\n"
        "    if 'import vq_example_adapters as example' in args[2]:\n"
        "        with Path(os.environ['VQ_FAKE_CALLS']).open('a') as log:\n"
        "            log.write('external_adapter\\n')\n"
        "        if os.environ.get('VQ_FAKE_MODE') == 'fail_external_adapter':\n"
        "            raise SystemExit(65)\n"
        "        print('Separate installed adapter example: OK')\n"
        "        raise SystemExit(0)\n"
        "    if 'import vq_tool_session as session_module' in args[2]:\n"
        "        with Path(os.environ['VQ_FAKE_CALLS']).open('a') as log:\n"
        "            log.write('tool_session\\n')\n"
        "        if os.environ.get('VQ_FAKE_MODE') == 'fail_tool_session':\n"
        "            raise SystemExit(66)\n"
        "        print('Wheel tool-session: OK')\n"
        "        raise SystemExit(0)\n"
        "    if 'synthetic-input.csv' in args[2]:\n"
        "        with Path(os.environ['VQ_FAKE_CALLS']).open('a') as log:\n"
        "            log.write('asof\\n')\n"
        "        if os.environ.get('VQ_FAKE_MODE') == 'fail_asof':\n"
        "            raise SystemExit(64)\n"
        "        print('Wheel CSV asof CLI: OK')\n"
        "        raise SystemExit(0)\n"
        "    with Path(os.environ['VQ_FAKE_CALLS']).open('a') as log:\n"
        "        log.write('capabilities\\n')\n"
        "    if os.environ.get('VQ_FAKE_MODE') == 'fail_capabilities':\n"
        "        raise SystemExit(63)\n"
        "    print('Wheel capability consumer: OK')\n"
        "    raise SystemExit(0)\n"
        "if args[:1] == ['-I'] and args[1].endswith('lab_wheel_smoke.py'):\n"
        "    with Path(os.environ['VQ_FAKE_CALLS']).open('a') as log:\n"
        "        log.write('lab\\n')\n"
        "    if os.environ.get('VQ_FAKE_MODE') == 'fail_lab':\n"
        "        raise SystemExit(67)\n"
        "    print('Wheel lab: OK')\n"
        "    raise SystemExit(0)\n"
        "if args and args[0] == '-c':\n"
        "    os.execv(sys.executable, [sys.executable, *args])\n"
        "if args[:2] != ['-m', 'vietquant']:\n"
        "    raise SystemExit(90)\n"
        "kind = 'version' if args[2:] == ['--version'] else 'doctor'\n"
        "with Path(os.environ['VQ_FAKE_CALLS']).open('a') as log:\n"
        "    log.write(kind + '\\n')\n"
        "mode = os.environ.get('VQ_FAKE_MODE', 'ok')\n"
        "if mode == 'fail_' + kind:\n"
        "    raise SystemExit(61 if kind == 'version' else 62)\n"
        "if kind == 'version':\n"
        "    value = 'wrong' if mode == 'mismatch_version' else version('vietquant')\n"
        "    print('vietquant ' + value)\n"
        "elif mode == 'invalid_doctor':\n"
        "    print('{not json')\n"
        "else:\n"
        "    info = {'package': {'name': 'vietquant', 'version': version('vietquant')},\n"
        "            'system': {'os': 'fake', 'machine': 'fake'}}\n"
        "    if mode == 'mismatch_doctor':\n"
        "        info['system']['machine'] = 'different'\n"
        "    print(json.dumps(info))\n"
    )
    cli.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "from importlib.metadata import version\n"
        "print(json.dumps({'package': {'name': 'vietquant', 'version': version('vietquant')},\n"
        "                  'system': {'os': 'fake', 'machine': 'fake'}}))\n"
    )
    for path in (uv, python, cli):
        path.chmod(0o755)
    return uv, python, cli, calls


def run_verify_with_wheel_tools(
    scratch: Path, tools: tuple[Path, Path, Path, Path], mode: str
) -> subprocess.CompletedProcess[str]:
    uv, python, cli, calls = tools
    env = os.environ.copy()
    env.pop("VIETQUANT_VERIFY_RL", None)
    env["PATH"] = f"{uv.parent}{os.pathsep}{env.get('PATH', '')}"
    env["RUNNER_TEMP"] = str(scratch)
    env["VQ_FAKE_PYTHON"] = str(python)
    env["VQ_FAKE_CLI"] = str(cli)
    env["VQ_FAKE_CALLS"] = str(calls)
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


def test_verify_checks_both_clean_wheel_module_commands(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, "ok")
    assert result.returncode == 0, result.stderr
    assert fake_wheel_tools[3].read_text().splitlines() == [
        "version",
        "doctor",
        "capabilities",
        "external_adapter",
        "tool_session",
        "asof",
        "lab",
    ]
    assert "Local verification passed" in result.stdout


@pytest.mark.parametrize(
    ("mode", "expected_calls", "exit_code", "error"),
    [
        ("fail_version", ["version"], 61, ""),
        ("mismatch_version", ["version", "doctor"], 1, "wheel module version mismatch"),
        ("fail_doctor", ["version", "doctor"], 62, ""),
        (
            "mismatch_doctor",
            ["version", "doctor"],
            1,
            "wheel module and console doctor output mismatch",
        ),
        ("invalid_doctor", ["version", "doctor"], 1, "JSONDecodeError"),
        ("fail_capabilities", ["version", "doctor", "capabilities"], 63, ""),
        (
            "fail_external_adapter",
            ["version", "doctor", "capabilities", "external_adapter"],
            65,
            "",
        ),
        (
            "fail_tool_session",
            ["version", "doctor", "capabilities", "external_adapter", "tool_session"],
            66,
            "",
        ),
        (
            "fail_asof",
            ["version", "doctor", "capabilities", "external_adapter", "tool_session", "asof"],
            64,
            "",
        ),
        (
            "fail_lab",
            [
                "version",
                "doctor",
                "capabilities",
                "external_adapter",
                "tool_session",
                "asof",
                "lab",
            ],
            67,
            "",
        ),
    ],
)
def test_verify_rejects_bad_clean_wheel_module_result(
    tmp_path: Path,
    fake_wheel_tools: tuple[Path, Path, Path, Path],
    mode: str,
    expected_calls: list[str],
    exit_code: int,
    error: str,
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, mode)
    assert result.returncode == exit_code, result.stderr
    assert fake_wheel_tools[3].read_text().splitlines() == expected_calls
    assert error in result.stderr
    assert "Local verification passed" not in result.stdout
