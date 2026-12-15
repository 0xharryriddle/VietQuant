"""One OpenSSH signature implementation behind both the signal feed and the marketplace."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from feed_support import add_signal, new_feed
from marketplace_support import build_wheel

from vietquant import sshsig
from vietquant.feed import FeedError, sign_head, verify_feed, verify_signature
from vietquant.marketplace import NAMESPACE as PLUGIN_NAMESPACE
from vietquant.marketplace import sign_file
from vietquant.marketplace import verify_signature as verify_artifact_signature

needs_ssh = pytest.mark.skipif(sshsig.find_ssh_keygen() is None, reason="ssh-keygen not installed")
FEED_NAMESPACE = "vietquant-feed"


def _key(tmp_path: Path, name: str = "id") -> tuple[Path, Path]:
    key = tmp_path / name
    subprocess.run(
        [sshsig.find_ssh_keygen(), "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(key)],
        check=True,
        capture_output=True,
    )
    public = key.with_suffix(".pub").read_text().split()
    allowed = tmp_path / f"{name}_signers"
    allowed.write_text(f"alice {public[0]} {public[1]}\n", encoding="utf-8")
    return key, allowed


@needs_ssh
def test_a_signature_holds_for_its_bytes_key_and_namespace_only(tmp_path: Path) -> None:
    key, allowed = _key(tmp_path)
    armored = sshsig.sign(b"the head", key, "ns-a")
    assert armored.startswith("-----BEGIN SSH SIGNATURE-----")
    assert sshsig.verify(b"the head", armored, allowed, "alice", "ns-a") == (True, "")
    for data, principal, namespace in (
        (b"another head", "alice", "ns-a"),
        (b"the head", "bob", "ns-a"),
        (b"the head", "alice", "ns-b"),
    ):
        accepted, reason = sshsig.verify(data, armored, allowed, principal, namespace)
        assert not accepted and reason and "\n" not in reason, (data, principal, namespace)


def test_without_ssh_keygen_nothing_is_signed_or_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sshsig, "find_ssh_keygen", lambda: None)
    with pytest.raises(sshsig.SshSigError, match="ssh-keygen was not found"):
        sshsig.sign(b"x", tmp_path / "key", "ns")
    with pytest.raises(sshsig.SshSigError, match="ssh-keygen was not found"):
        sshsig.verify(b"x", "armored", tmp_path / "allowed", "alice", "ns")


@needs_ssh
def test_a_key_that_ssh_keygen_refuses_is_an_error_with_its_reason(tmp_path: Path) -> None:
    with pytest.raises(sshsig.SshSigError, match="ssh-keygen could not sign"):
        sshsig.sign(b"x", tmp_path / "missing-key", "ns")


class _Spy:
    """Stands in for ``sshsig.sign`` and ``sshsig.verify``: records the calls."""

    def __init__(self) -> None:
        self.signed: list[tuple[bytes, str]] = []
        self.verified: list[tuple[bytes, str, str, str]] = []

    def sign(self, data: bytes, private_key: Any, namespace: str) -> str:
        self.signed.append((data, namespace))
        return "-----BEGIN SSH SIGNATURE-----\nAAAA\n-----END SSH SIGNATURE-----\n"

    def verify(
        self, data: bytes, armored: str, allowed: Any, principal: str, namespace: str, **_: Any
    ) -> tuple[bool, str]:
        self.verified.append((data, armored, principal, namespace))
        return True, ""


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> _Spy:
    spy = _Spy()
    monkeypatch.setattr(sshsig, "sign", spy.sign)
    monkeypatch.setattr(sshsig, "verify", spy.verify)
    monkeypatch.setattr(sshsig, "find_ssh_keygen", lambda: "/usr/bin/ssh-keygen")
    return spy


def test_the_feed_and_the_marketplace_both_sign_and_verify_through_the_shared_module(
    tmp_path: Path, spy: _Spy
) -> None:
    # feed: the signed bytes are the chain head and its sequence number
    log = new_feed(tmp_path)
    add_signal(log, "s1", "AAA", 0.5, 5, "2026-01-05T09:00:00+07:00")
    head = verify_feed(log).head
    sign_head(log, tmp_path / "key")
    message = f"{FEED_NAMESPACE}/1\nhead {head}\nseq 1\n".encode()
    assert spy.signed == [(message, FEED_NAMESPACE)]
    assert verify_signature(log, tmp_path / "allowed", "publisher")[0] == "valid"
    assert [(d, p, n) for d, _, p, n in spy.verified] == [(message, "publisher", FEED_NAMESPACE)]

    # marketplace: the signed bytes are the artifact
    wheel = build_wheel(tmp_path)
    armored = sign_file(wheel, tmp_path / "key")
    assert spy.signed[-1] == (wheel.read_bytes(), PLUGIN_NAMESPACE)
    allowed = tmp_path / "allowed"
    allowed.write_text("x", encoding="utf-8")
    result = verify_artifact_signature(
        wheel, {"principal": "alice@example.org", "ssh_signature": armored}, allowed
    )
    assert result.status == "valid"
    assert (spy.verified[-1][0], spy.verified[-1][2:]) == (
        wheel.read_bytes(),
        ("alice@example.org", PLUGIN_NAMESPACE),
    )
    assert FEED_NAMESPACE != PLUGIN_NAMESPACE


def test_a_signer_that_fails_is_reported_in_each_feature_s_own_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: Any) -> str:
        raise sshsig.SshSigError("ssh-keygen could not sign: no such key")

    monkeypatch.setattr(sshsig, "sign", refuse)
    log = new_feed(tmp_path)
    add_signal(log, "s1", "AAA", 0.5, 5, "2026-01-05T09:00:00+07:00")
    with pytest.raises(FeedError, match="could not sign: no such key"):
        sign_head(log, tmp_path / "key")
    assert not Path(f"{log}.head.json").exists()
    with pytest.raises(sshsig.SshSigError, match="could not sign: no such key"):
        sign_file(build_wheel(tmp_path), tmp_path / "key")


@needs_ssh
def test_a_signed_feed_head_is_not_a_signature_of_a_plugin_artifact(tmp_path: Path) -> None:
    key, allowed = _key(tmp_path, "publisher")
    log = new_feed(tmp_path)
    add_signal(log, "s1", "AAA", 0.5, 5, "2026-01-05T09:00:00+07:00")
    record = json.loads(sign_head(log, key).read_text(encoding="utf-8"))
    assert verify_signature(log, allowed, "alice")[0] == "valid"
    head = f"{FEED_NAMESPACE}/1\nhead {record['head_sha256']}\nseq {record['seq']}\n".encode()
    accepted, _ = sshsig.verify(head, record["signature"], allowed, "alice", PLUGIN_NAMESPACE)
    assert not accepted
