"""Security audit (signing): the head signature is only as good as the chain it points into."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from feed_support import T0, add_signal, new_feed

from vietquant.cli.feed import add_feed_parser, run_feed_command
from vietquant.feed import sign_head, verify_feed, verify_signature

needs_ssh = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="needs ssh-keygen")


def _keys(tmp_path: Path) -> tuple[Path, Path]:
    key = tmp_path / "id_ed25519"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "feed@test", "-f", str(key)],
        check=True, capture_output=True,
    )  # fmt: skip
    pub = key.with_suffix(".pub").read_text().split()
    allowed = tmp_path / "allowed_signers"
    allowed.write_text(f"publisher {pub[0]} {pub[1]}\n", encoding="utf-8")
    return key, allowed


def _signed_feed(tmp_path: Path) -> tuple[Path, Path]:
    key, allowed = _keys(tmp_path)
    path = new_feed(tmp_path)
    add_signal(path, "s1", "AAA", 1.0, 5, T0)
    sign_head(path, key)
    return path, allowed


def _cli(*argv: str) -> int:
    parser = argparse.ArgumentParser()
    add_feed_parser(parser.add_subparsers(dest="command", required=True))
    return run_feed_command(parser.parse_args(["feed", *argv]))


@needs_ssh
def test_signature_is_invalid_when_the_logged_entries_no_longer_hash_to_the_head(
    tmp_path: Path,
) -> None:
    path, allowed = _signed_feed(tmp_path)
    assert verify_signature(path, allowed, "publisher")[0] == "valid"
    # rewrite the rationale but keep every stored hash: the "sha256" fields still say the
    # signed head is entry 1, yet no entry hashes to what it claims
    path.write_text(path.read_text(encoding="utf-8").replace("Momentum", "Reversal"), "utf-8")
    assert not verify_feed(path).ok
    status, detail = verify_signature(path, allowed, "publisher")
    assert status == "invalid" and "verification" in detail


@needs_ssh
def test_signature_file_with_wrong_types_is_malformed_not_a_crash(tmp_path: Path) -> None:
    path, allowed = _signed_feed(tmp_path)
    sig = Path(f"{path}.head.json")
    record = json.loads(sig.read_text(encoding="utf-8"))
    for key, bad in (("signature", 5), ("head_sha256", 7), ("seq", True)):
        sig.write_text(json.dumps({**record, key: bad}), encoding="utf-8")
        assert verify_signature(path, allowed, "publisher") == (
            "invalid",
            "signature file is malformed",
        )


@needs_ssh
def test_cli_verify_fails_when_the_requested_signature_file_is_gone(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path, allowed = _signed_feed(tmp_path)
    assert (
        _cli("verify", str(path), "--allowed-signers", str(allowed), "--principal", "publisher")
        == 0
    )
    Path(f"{path}.head.json").unlink()  # whoever strips the signature must not get a pass
    code = _cli("verify", str(path), "--allowed-signers", str(allowed), "--principal", "publisher")
    assert code == 1
    assert "skipped" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ['{"a":NaN}', '{"a":Infinity}', "[" * 5000])
def test_a_log_with_nan_or_absurd_nesting_is_reported_not_raised(tmp_path: Path, bad: str) -> None:
    path = new_feed(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + bad + "\n", encoding="utf-8")
    result = verify_feed(path)
    assert not result.ok and any("line 2" in p for p in result.problems)
