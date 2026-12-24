"""Exercise the installed public entry points without market data or network access."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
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


@pytest.mark.parametrize("installed", [False, True])
def test_doctor_reports_the_agents_distribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    installed: bool,
) -> None:
    from vietquant.cli.main import main

    if installed:
        info = tmp_path / "vietquant_agents-9.9.9.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: vietquant-agents\nVersion: 9.9.9\n", encoding="utf-8"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
    elif _agents_installed():
        pytest.skip("vietquant-agents is installed here")
    expected = "9.9.9" if installed else None
    assert main(["doctor", "--json"]) == 0
    agents = json.loads(capsys.readouterr().out)["agents"]
    assert agents == {"name": "vietquant-agents", "version": expected}
    assert main(["doctor"]) == 0
    assert f"\nvietquant-agents {expected or 'not installed'}\n" in capsys.readouterr().out


def _agents_installed() -> bool:
    try:
        version("vietquant-agents")
    except PackageNotFoundError:
        return False
    return True


def test_version_matches_installed_distribution(tmp_path: Path) -> None:
    result = run_cli(tmp_path, "--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"vietquant {version('vietquant')}"


def test_cli_runs_from_a_source_tree_without_package_metadata(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        # -S: no site-packages, so no installed distribution provides the metadata
        command = [sys.executable, "-S", "-m", "vietquant", *args]
        return subprocess.run(
            command, cwd=tmp_path, env=env, text=True, capture_output=True, check=False
        )

    shown = run("--version")
    assert (shown.returncode, shown.stdout.strip()) == (0, "vietquant 0+source"), shown.stderr
    doctor = run("doctor", "--json")
    assert doctor.returncode == 0, doctor.stderr
    assert json.loads(doctor.stdout)["package"] == {"name": "vietquant", "version": "0+source"}


def test_a_command_nothing_runs_is_an_error_not_doctor(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse

    from vietquant.cli import main as cli

    real = cli.build_parser

    def with_unhandled(tokens: list[str]) -> argparse.ArgumentParser:
        parser = real(tokens)
        sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        sub.add_parser("unhandled").add_argument("--json", action="store_true")
        return parser

    monkeypatch.setattr(cli, "build_parser", with_unhandled)
    for args in (["unhandled", "--json"], ["unhandled"]):
        with pytest.raises(RuntimeError, match="command 'unhandled' but nothing runs it"):
            cli.main(args)
    assert capsys.readouterr().out == ""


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


@pytest.mark.skipif(sys.platform == "win32", reason="Windows lets two servers share a port")
@pytest.mark.parametrize("command", ["app", "lab live"])
def test_a_port_in_use_is_named_as_the_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    from vietquant.cli.main import main

    book = tmp_path / "book.json"
    book.write_text('{"duration_s": 5, "seed": 1}', encoding="utf-8")
    args = ["app", "--workspace", str(tmp_path)] if command == "app" else ["lab", "live", str(book)]
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        assert main([*args, "--port", str(port)]) == 2
    err = capsys.readouterr().err
    assert "in use" in err and "local file" not in err


@pytest.mark.parametrize("args", [(), ("nonexistent",), ("doctor", "--not-a-real-option")])
def test_invalid_invocations_fail(tmp_path: Path, args: tuple[str, ...]) -> None:
    result = run_cli(tmp_path, *args)
    assert result.returncode == 2
    assert "usage:" in result.stderr


def test_lab_book_config_must_be_an_object(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from vietquant.cli.main import main

    pairs = tmp_path / "pairs.json"
    pairs.write_text('[["seed", 3], ["duration_s", 5]]', encoding="utf-8")
    assert main(["lab", "book", str(pairs)]) == 2
    assert capsys.readouterr().err == "vietquant: error: config must be an object\n"
    empty = tmp_path / "empty.json"  # every value from the calibrated defaults, not the demo
    empty.write_text("{}", encoding="utf-8")
    assert main(["lab", "book", str(empty), "--duration", "5"]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "SIM-PERP order book"


def test_optimize_names_the_file_that_is_not_an_object(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from vietquant.cli.main import main

    config, space = tmp_path / "config.json", tmp_path / "space.json"
    config.write_text("[]", encoding="utf-8")
    space.write_text('{"fast": [5, 10]}', encoding="utf-8")
    assert main(["optimize", str(config), "--space", str(space)]) == 2
    assert f"{config} must hold a JSON object" in capsys.readouterr().err
    config.write_text('{"data": {}, "strategy": {"name": "sma_crossover"}}', encoding="utf-8")
    space.write_text("[5, 10]", encoding="utf-8")
    assert main(["optimize", str(config), "--space", str(space)]) == 2
    assert f"{space} must hold a JSON object" in capsys.readouterr().err
