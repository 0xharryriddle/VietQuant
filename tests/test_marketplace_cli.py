"""``vietquant marketplace …`` in-process: index, verify, list, show and install-plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from marketplace_support import build_wheel

from vietquant.cli.marketplace import add_marketplace_parser, run_marketplace_command
from vietquant.marketplace import WARNING, allowed_signers_line, sign_file
from vietquant.sshsig import find_ssh_keygen

URL = "https://example.org/releases/"
SOURCE = "https://github.com/example/vietquant-plugins"


def run(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    commands = parser.add_subparsers(dest="command", required=True)
    add_marketplace_parser(commands)
    return run_marketplace_command(parser.parse_args(["marketplace", *argv]))


@pytest.fixture
def wheel(tmp_path: Path) -> Path:
    return build_wheel(tmp_path / "dist")


@pytest.fixture
def index(tmp_path: Path, wheel: Path) -> Path:
    path = tmp_path / "index.json"
    assert (
        run(
            "index", str(wheel), "--index", str(path), "--url", URL + wheel.name, "--source", SOURCE
        )
        == 0
    )
    return path


def test_index_list_show_round_trip(index, wheel, capsys):
    capsys.readouterr()
    assert run("list", "--index", str(index)) == 0
    listing = capsys.readouterr().out
    assert "vietquant-example-plugins" in listing and "unsigned" in listing
    assert "strategies" in listing and "cost_models" in listing
    assert run("list", "--index", str(index), "--json") == 0
    assert json.loads(capsys.readouterr().out)[0]["artifact"]["filename"] == wheel.name
    assert run("show", "vietquant-example-plugins", "--index", str(index)) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["artifact"]["url"] == URL + wheel.name


def test_verify_ok_then_hash_mismatch(index, wheel, tmp_path, capsys):
    capsys.readouterr()
    args = ("verify", "vietquant-example-plugins", "--index", str(index), "--artifact")
    assert run(*args, str(wheel)) == 0
    out = capsys.readouterr().out
    assert "sha256:    ok" in out and "signature: unsigned" in out and "not sandboxed" in out
    bad = tmp_path / "x" / wheel.name
    bad.parent.mkdir()
    bad.write_bytes(wheel.read_bytes() + b"x")
    assert run(*args, str(bad)) == 1
    captured = capsys.readouterr()
    assert "MISMATCH" in captured.out and "sha256 mismatch" in captured.err
    assert run(*args, str(wheel), "--require-signature") == 1
    assert "unsigned" in capsys.readouterr().err
    assert run(*args, str(wheel), "--json") == 0
    assert json.loads(capsys.readouterr().out)["signature"]["status"] == "unsigned"


@pytest.mark.skipif(find_ssh_keygen() is None, reason="ssh-keygen is not installed")
def test_signed_index_and_verify_with_allowed_signers(tmp_path, wheel, capsys):
    import subprocess

    key = tmp_path / "k"
    subprocess.run([find_ssh_keygen(), "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    sig = tmp_path / "w.sig"
    sig.write_text(sign_file(wheel, key), encoding="utf-8")
    allowed = tmp_path / "allowed"
    allowed.write_text(
        allowed_signers_line("pub@example.org", key.with_suffix(".pub").read_text()), "utf-8"
    )
    path = tmp_path / "signed.json"
    assert (
        run(
            "index",
            str(wheel),
            "--index",
            str(path),
            "--url",
            URL + wheel.name,
            "--source",
            SOURCE,
            "--signature",
            str(sig),
            "--principal",
            "pub@example.org",
        )
        == 0
    )
    assert "(signed)" in capsys.readouterr().out
    args = ("verify", "vietquant-example-plugins", "--index", str(path), "--artifact", str(wheel))
    assert run(*args, "--allowed-signers", str(allowed), "--require-signature") == 0
    assert "signature: valid" in capsys.readouterr().out
    other = tmp_path / "nobody"
    other.write_text("", encoding="utf-8")
    assert run(*args, "--allowed-signers", str(other)) == 1


def test_install_plan_prints_the_pinned_commands_and_the_warning(index, wheel, capsys):
    capsys.readouterr()
    assert run("install-plan", "vietquant-example-plugins", "--index", str(index)) == 0
    out = capsys.readouterr().out
    assert out.count(WARNING) == 2
    assert "--require-hashes" in out and "--hash=sha256:" in out
    assert f"curl -fLO {URL + wheel.name}" in out
    assert (
        run(
            "install-plan", "vietquant-example-plugins", "--index", str(index), "--installer", "pip"
        )
        == 0
    )
    assert "uv pip" not in capsys.readouterr().out


def test_errors_exit_2_with_a_message(index, tmp_path, wheel, capsys):
    capsys.readouterr()
    assert run("show", "nope", "--index", str(index)) == 2
    assert "not in the index" in capsys.readouterr().err
    assert run("list", "--index", str(tmp_path / "missing.json")) == 2
    assert (
        run(
            "index",
            str(tmp_path / "x.zip"),
            "--index",
            str(index),
            "--url",
            URL + "x.zip",
            "--source",
            SOURCE,
        )
        == 2
    )
    assert (
        run(
            "index",
            str(wheel),
            "--index",
            str(index),
            "--url",
            "http://x/" + wheel.name,
            "--source",
            SOURCE,
        )
        == 2
    )
    assert "https URL" in capsys.readouterr().err
    assert (
        run(
            "index",
            str(wheel),
            "--index",
            str(index),
            "--url",
            URL + wheel.name,
            "--source",
            SOURCE,
            "--principal",
            "a",
        )
        == 2
    )
    assert "without a signature file" in capsys.readouterr().err
