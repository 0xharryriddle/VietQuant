"""Behavioral preflight tests for the project's actual local verification entrypoint."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
VERIFY_FLAGS = (
    "VIETQUANT_VERIFY_RL",
    "VIETQUANT_VERIFY_DATA",
    "VIETQUANT_VERIFY_R",
    "VIETQUANT_VERIFY_EXTRAS",
    "VIETQUANT_VERIFY_NATIVE",
    "VIETQUANT_VERIFY_SKIP_LINT",
    "VIETQUANT_VERIFY_SKIP_TESTS",
    "VIETQUANT_VERIFY_STOP_AFTER_TESTS",
    "VIETQUANT_VERIFY_SMOKE_JOBS",
    "PYTEST_ADDOPTS",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
)


@pytest.fixture
def fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    binary = tmp_path / "uv"
    marker = tmp_path / "uv-called"
    binary.write_text('#!/bin/sh\nprintf called > "$VQ_TEST_UV_MARKER"\nexit 42\n')
    binary.chmod(0o755)
    return binary, marker


def run_verify(
    scratch: Path | str, fake_uv: tuple[Path, Path], flags: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    binary, marker = fake_uv
    env = os.environ.copy()
    for name in VERIFY_FLAGS:
        env.pop(name, None)
    env.update(flags or {})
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
    "kit_stdlib",
    "core_only",  # still against the core wheel alone
    "agents",  # against the core and agents wheels together
]
RL_SMOKES = ["rl"]
DATA_SMOKES = ["data", "notebooks"]
R_SMOKE = "r_package"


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
        "with Path(os.environ['VQ_FAKE_UV_LOG']).open('a') as log:\n"
        "    log.write(' '.join(args) + '\\n')\n"
        "if any('pytest_execution_guard' in a for a in args):\n"
        "    Path(os.environ['VQ_FAKE_UV_LOG'] + '.addopts').write_text(\n"
        "        os.environ.get('PYTEST_ADDOPTS', '<unset>'))\n"
        "if args[0] == 'build':\n"
        "    output = Path(args[args.index('--out-dir') + 1])\n"
        "    output.mkdir(parents=True, exist_ok=True)\n"
        "    package = args[args.index('--package') + 1] if '--package' in args else ''\n"
        "    name = {'vietquant': 'vietquant-0.4.0-py3-none-any.whl',\n"
        "            'vietquant-agents': 'vietquant_agents-0.4.0-py3-none-any.whl'}\n"
        "    (output / name.get(package, 'fixture.whl')).write_bytes(b'fixture')\n"
        "elif args[:2] == ['pip', 'check']:\n"
        "    venv = Path(args[args.index('--python') + 1]).parent.parent.name\n"
        "    if os.environ.get('VQ_FAKE_MODE') == 'fail_check_' + venv:\n"
        "        raise SystemExit(47)\n"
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
        "with Path(os.environ['VQ_FAKE_CALLS'] + '.venvs').open('a') as log:\n"
        "    log.write(script.stem + ' ' + Path(sys.argv[0]).parent.parent.name + '\\n')\n"
        "if os.environ.get('VQ_FAKE_MODE') == 'fail_' + script.stem:\n"
        "    raise SystemExit(40 + smokes.index(script.stem))\n"
    )
    for path in (uv, python):
        path.chmod(0o755)
    return uv, python, calls


def run_verify_with_wheel_tools(
    scratch: Path,
    tools: tuple[Path, Path, Path],
    mode: str,
    flags: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a copy of verify.sh and tools/ so the R smoke can be replaced by a stub."""
    uv, python, calls = tools
    project = scratch / "project"
    project.mkdir()
    shutil.copy2(PROJECT / "verify.sh", project / "verify.sh")
    shutil.copytree(
        PROJECT / "tools", project / "tools", ignore=shutil.ignore_patterns("__pycache__")
    )
    r_stub = project / "tools/smoke/r_package.sh"
    r_stub.write_text(
        "#!/usr/bin/env bash\n"
        'printf "r_package\\n" >> "$VQ_FAKE_CALLS"\n'
        'printf "%s\\n" "$RETICULATE_PYTHON" > "$VQ_FAKE_RETICULATE"\n'
        '[ "${VQ_FAKE_MODE:-}" = fail_r_package ] && exit "$VQ_FAKE_R_CODE"\n'
        "exit 0\n"
    )
    r_stub.chmod(0o755)
    work = scratch / "work"
    work.mkdir()
    env = os.environ.copy()
    for name in VERIFY_FLAGS:
        env.pop(name, None)
    env.update(flags or {})
    env["PATH"] = f"{uv.parent}{os.pathsep}{env.get('PATH', '')}"
    env["RUNNER_TEMP"] = str(work)
    env["VQ_FAKE_PYTHON"] = str(python)
    env["VQ_FAKE_CALLS"] = str(calls)
    env["VQ_FAKE_UV_LOG"] = str(scratch / "uv.log")
    env["VQ_FAKE_RETICULATE"] = str(scratch / "reticulate.txt")
    env["VQ_FAKE_SMOKES"] = " ".join([*SMOKES, *RL_SMOKES, *DATA_SMOKES, R_SMOKE])
    env["VQ_FAKE_MODE"] = mode
    env["VQ_FAKE_R_CODE"] = str(40 + [*SMOKES, *RL_SMOKES, *DATA_SMOKES, R_SMOKE].index(R_SMOKE))
    return subprocess.run(
        [str(project / "verify.sh")],
        cwd=project,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )


def test_every_smoke_script_exists_and_none_is_orphaned() -> None:
    on_disk = {path.stem for path in (PROJECT / "tools/smoke").glob("*.py")}
    assert on_disk == {*SMOKES, *RL_SMOKES, *DATA_SMOKES}


def test_verify_runs_every_clean_wheel_smoke_in_parallel_by_default(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, "ok")
    assert result.returncode == 0, result.stderr
    assert sorted(fake_wheel_tools[2].read_text().splitlines()) == sorted(SMOKES)
    assert "Local verification passed" in result.stdout
    uv_lines = (tmp_path / "uv.log").read_text().splitlines()
    assert not any("--extra" in line or "[rl]" in line or "[data]" in line for line in uv_lines)


def test_verify_builds_both_distributions_and_smokes_each_in_its_own_environment(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, "ok")
    assert result.returncode == 0, result.stderr
    lines = (tmp_path / "uv.log").read_text().splitlines()
    builds = [line for line in lines if line.startswith("build ") and "--package" in line]
    assert [line.split("--package ")[1].split()[0] for line in builds] == [
        "vietquant",
        "vietquant-agents",
    ]
    check = next(i for i, line in enumerate(lines) if "check_artifacts.py" in line)
    assert check > max(lines.index(line) for line in builds)
    installs = [line for line in lines if line.startswith("pip install --python")]
    core = next(line for line in installs if "/clean-venv/" in line and "vietquant-0.4.0" in line)
    assert "vietquant_agents" not in core
    both = next(line for line in installs if "/agents-venv/" in line)
    assert "vietquant-0.4.0" in both and "vietquant_agents-0.4.0" in both
    for venv in ("clean-venv", "agents-venv"):
        checks = [
            i
            for i, line in enumerate(lines)
            if line.startswith("pip check --python") and line.endswith(f"/{venv}/bin/python")
        ]
        last_install = max(i for i, line in enumerate(lines) if line in installs and venv in line)
        assert len(checks) == 1 and checks[0] > last_install, venv
    venvs = dict(
        line.split() for line in Path(str(fake_wheel_tools[2]) + ".venvs").read_text().splitlines()
    )
    assert venvs.pop("agents") == "agents-venv"
    assert set(venvs.values()) == {"clean-venv"}


@pytest.mark.parametrize("venv", ["clean-venv", "agents-venv"])
def test_verify_stops_before_the_smokes_when_an_installed_requirement_does_not_hold(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path], venv: str
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, f"fail_check_{venv}")
    assert result.returncode == 47
    assert not fake_wheel_tools[2].exists(), "a smoke ran in an inconsistent environment"
    assert "Local verification passed" not in result.stdout


SERIAL = {"VIETQUANT_VERIFY_SMOKE_JOBS": "1"}


def test_verify_runs_the_clean_wheel_smokes_in_order_with_one_job(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, "ok", SERIAL)
    assert result.returncode == 0, result.stderr
    assert fake_wheel_tools[2].read_text().splitlines() == SMOKES
    assert "Local verification passed" in result.stdout
    uv_lines = (tmp_path / "uv.log").read_text().splitlines()
    assert not any("--extra" in line or "[rl]" in line or "[data]" in line for line in uv_lines)


@pytest.mark.parametrize("index", range(len(SMOKES)))
def test_verify_stops_at_first_failing_smoke_with_one_job(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path], index: int
) -> None:
    result = run_verify_with_wheel_tools(
        tmp_path, fake_wheel_tools, f"fail_{SMOKES[index]}", SERIAL
    )
    assert result.returncode != 0
    assert f"smoke {SMOKES[index]} failed (exit {40 + index})" in result.stderr
    assert fake_wheel_tools[2].read_text().splitlines() == SMOKES[: index + 1]
    assert "Local verification passed" not in result.stdout


RL = {"VIETQUANT_VERIFY_RL": "1"}
DATA = {"VIETQUANT_VERIFY_DATA": "1"}
R = {"VIETQUANT_VERIFY_R": "1"}
OPTIONAL_FLAGS = [
    (RL, [*SMOKES, *RL_SMOKES]),
    (DATA, [*SMOKES, *DATA_SMOKES]),
    ({**RL, **DATA}, [*SMOKES, *RL_SMOKES, *DATA_SMOKES]),
    ({**DATA, **R}, [*SMOKES, *DATA_SMOKES, R_SMOKE]),
    ({**RL, **DATA, **R}, [*SMOKES, *RL_SMOKES, *DATA_SMOKES, R_SMOKE]),
]


@pytest.mark.parametrize(("flags", "expected"), OPTIONAL_FLAGS)
def test_verify_runs_optional_smokes_after_the_stdlib_ones_in_order(
    tmp_path: Path,
    fake_wheel_tools: tuple[Path, Path, Path],
    flags: dict[str, str],
    expected: list[str],
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, "ok", {**SERIAL, **flags})
    assert result.returncode == 0, result.stderr
    assert fake_wheel_tools[2].read_text().splitlines() == expected
    uv_lines = (tmp_path / "uv.log").read_text().splitlines()
    sync = next(line for line in uv_lines if line.startswith("sync "))
    for extra, selected in (("rl", RL), ("data", DATA)):
        wanted = selected.items() <= flags.items()
        assert (f"--extra {extra}" in sync) is wanted, sync
        installed = [x for x in uv_lines if x.startswith("pip install") and f".whl[{extra}]" in x]
        assert bool(installed) is wanted, uv_lines
    reticulate = tmp_path / "reticulate.txt"
    if R_SMOKE in expected:
        assert reticulate.read_text().strip().endswith("clean-venv/bin/python")
    else:
        assert not reticulate.exists()


@pytest.mark.parametrize("failing", [*RL_SMOKES, *DATA_SMOKES, R_SMOKE])
def test_verify_propagates_optional_smoke_failures(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path], failing: str
) -> None:
    order = [*SMOKES, *RL_SMOKES, *DATA_SMOKES, R_SMOKE]
    result = run_verify_with_wheel_tools(
        tmp_path, fake_wheel_tools, f"fail_{failing}", {**SERIAL, **RL, **DATA, **R}
    )
    assert result.returncode == 40 + order.index(failing), result.stderr
    assert fake_wheel_tools[2].read_text().splitlines() == order[: order.index(failing) + 1]
    assert "Local verification passed" not in result.stdout


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ({"VIETQUANT_VERIFY_RL": "2"}, "VIETQUANT_VERIFY_RL must be 0 or 1"),
        ({"VIETQUANT_VERIFY_RL": "true"}, "VIETQUANT_VERIFY_RL must be 0 or 1"),
        ({"VIETQUANT_VERIFY_DATA": "2"}, "VIETQUANT_VERIFY_DATA must be 0 or 1"),
        ({"VIETQUANT_VERIFY_DATA": "yes"}, "VIETQUANT_VERIFY_DATA must be 0 or 1"),
        ({**DATA, "VIETQUANT_VERIFY_R": "2"}, "VIETQUANT_VERIFY_R must be 0 or 1"),
        ({**DATA, "VIETQUANT_VERIFY_R": "on"}, "VIETQUANT_VERIFY_R must be 0 or 1"),
        (R, "requires VIETQUANT_VERIFY_DATA=1"),
        ({**R, "VIETQUANT_VERIFY_DATA": "0"}, "requires VIETQUANT_VERIFY_DATA=1"),
        ({**R, **RL}, "requires VIETQUANT_VERIFY_DATA=1"),
        ({"VIETQUANT_VERIFY_EXTRAS": "2"}, "VIETQUANT_VERIFY_EXTRAS must be 0 or 1"),
        ({"VIETQUANT_VERIFY_NATIVE": "yes"}, "VIETQUANT_VERIFY_NATIVE must be 0 or 1"),
        ({"VIETQUANT_VERIFY_SKIP_LINT": "2"}, "VIETQUANT_VERIFY_SKIP_LINT must be 0 or 1"),
        ({"VIETQUANT_VERIFY_SKIP_TESTS": "yes"}, "VIETQUANT_VERIFY_SKIP_TESTS must be 0 or 1"),
        (
            {"VIETQUANT_VERIFY_STOP_AFTER_TESTS": "on"},
            "VIETQUANT_VERIFY_STOP_AFTER_TESTS must be 0 or 1",
        ),
        (
            {"VIETQUANT_VERIFY_SKIP_TESTS": "1", "VIETQUANT_VERIFY_STOP_AFTER_TESTS": "1"},
            "exclude each other",
        ),
        ({"VIETQUANT_VERIFY_SMOKE_JOBS": "0"}, "VIETQUANT_VERIFY_SMOKE_JOBS must be a positive"),
        ({"VIETQUANT_VERIFY_SMOKE_JOBS": "x"}, "VIETQUANT_VERIFY_SMOKE_JOBS must be a positive"),
    ],
)
def test_verify_rejects_invalid_optional_flags_before_uv(
    tmp_path: Path, fake_uv: tuple[Path, Path], flags: dict[str, str], message: str
) -> None:
    result = run_verify(tmp_path, fake_uv, flags)
    assert result.returncode == 1
    assert message in result.stderr
    assert not fake_uv[1].exists(), "verify invoked uv before rejecting the flag"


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


def _uv_lines(scratch: Path) -> list[str]:
    return (scratch / "uv.log").read_text().splitlines()


def test_verify_skips_the_test_stage_but_still_builds_and_smokes(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(
        tmp_path, fake_wheel_tools, "ok", {"VIETQUANT_VERIFY_SKIP_TESTS": "1"}
    )
    assert result.returncode == 0, result.stderr
    lines = _uv_lines(tmp_path)
    assert not any("pytest_execution_guard" in line for line in lines)
    assert any("ruff check" in line for line in lines)
    assert any(line.startswith("build ") for line in lines)
    assert sorted(fake_wheel_tools[2].read_text().splitlines()) == sorted(SMOKES)


def test_verify_skips_lint_on_request(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(
        tmp_path, fake_wheel_tools, "ok", {"VIETQUANT_VERIFY_SKIP_LINT": "1"}
    )
    assert result.returncode == 0, result.stderr
    lines = _uv_lines(tmp_path)
    assert not any("ruff" in line for line in lines)
    assert any("pytest_execution_guard" in line for line in lines)


def test_verify_can_stop_after_the_test_stage(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(
        tmp_path, fake_wheel_tools, "ok", {"VIETQUANT_VERIFY_STOP_AFTER_TESTS": "1"}
    )
    assert result.returncode == 0, result.stderr
    lines = _uv_lines(tmp_path)
    assert any("pytest_execution_guard" in line for line in lines)
    assert not any(line.startswith("build ") for line in lines)
    assert not fake_wheel_tools[2].exists()
    assert "Stopped after the test stage" in result.stdout
    assert "Local verification passed" not in result.stdout


def _cores() -> int:
    return int(
        subprocess.run(["getconf", "_NPROCESSORS_ONLN"], capture_output=True, text=True).stdout
    )


def test_verify_runs_pytest_on_half_the_cores_when_addopts_is_unset(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(tmp_path, fake_wheel_tools, "ok")
    assert result.returncode == 0, result.stderr
    seen = (tmp_path / "uv.log.addopts").read_text()
    cores = _cores()
    assert seen == (f"-n {cores // 2} --dist loadfile" if cores >= 4 else "<unset>")


def test_verify_keeps_the_callers_pytest_addopts(
    tmp_path: Path, fake_wheel_tools: tuple[Path, Path, Path]
) -> None:
    result = run_verify_with_wheel_tools(
        tmp_path, fake_wheel_tools, "ok", {"PYTEST_ADDOPTS": "-p no:xdist"}
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "uv.log.addopts").read_text() == "-p no:xdist"
