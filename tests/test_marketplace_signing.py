"""Publisher signatures with OpenSSH: real keys generated in a temp directory."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from marketplace_support import build_wheel

from vietquant.marketplace import (
    NAMESPACE,
    add_entry,
    allowed_signers_line,
    find_ssh_keygen,
    make_entry,
    sign_file,
    verify_artifact,
    verify_signature,
)
from vietquant.marketplace import signing as signing_module

needs_ssh = pytest.mark.skipif(find_ssh_keygen() is None, reason="ssh-keygen is not installed")
URL = "https://example.org/releases/"
SOURCE = "https://github.com/example/vietquant-plugins"


def keygen(tmp: Path, name: str) -> Path:
    key = tmp / name
    subprocess.run(
        [find_ssh_keygen(), "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(key)],
        check=True,
        capture_output=True,
    )
    return key


@pytest.fixture
def signed(tmp_path: Path):
    """A wheel, its entry signed by alice, and an allowed_signers file that trusts alice."""
    wheel = build_wheel(tmp_path / "dist")
    key = keygen(tmp_path, "alice")
    sig = tmp_path / "wheel.sig"
    sig.write_text(sign_file(wheel, key), encoding="utf-8")
    entry = make_entry(
        wheel,
        url=URL + wheel.name,
        source=SOURCE,
        signature_file=sig,
        principal="alice@example.org",
    )
    allowed = tmp_path / "allowed_signers"
    allowed.write_text(
        allowed_signers_line("alice@example.org", key.with_suffix(".pub").read_text()),
        encoding="utf-8",
    )
    return wheel, entry, allowed, key


@needs_ssh
def test_a_real_signed_artifact_verifies(signed):
    wheel, entry, allowed, _ = signed
    assert entry["signature"]["namespace"] == NAMESPACE == "vietquant-plugin"
    result = verify_signature(wheel, entry["signature"], allowed)
    assert result.status == "valid" and result.principal == "alice@example.org"
    report = verify_artifact(entry, wheel, allowed_signers=allowed, require_signature=True)
    assert report.ok and report.signature.status == "valid"


@needs_ssh
def test_a_modified_artifact_fails_signature_and_hash(signed, tmp_path):
    wheel, entry, allowed, _ = signed
    tampered = tmp_path / "tampered" / wheel.name
    tampered.parent.mkdir()
    tampered.write_bytes(wheel.read_bytes() + b"\0")
    assert verify_signature(tampered, entry["signature"], allowed).status == "invalid"
    report = verify_artifact(entry, tampered, allowed_signers=allowed)
    assert not report.ok
    assert any("sha256 mismatch" in p for p in report.problems)
    assert any("signature invalid" in p for p in report.problems)


@needs_ssh
def test_a_signature_by_a_key_nobody_trusts_is_invalid(signed, tmp_path):
    wheel, entry, _, _ = signed
    mallory = keygen(tmp_path, "mallory")
    only_mallory = tmp_path / "other_signers"
    only_mallory.write_text(
        allowed_signers_line("alice@example.org", mallory.with_suffix(".pub").read_text()),
        encoding="utf-8",
    )
    assert verify_signature(wheel, entry["signature"], only_mallory).status == "invalid"


@needs_ssh
def test_the_principal_must_be_the_one_trusted(signed):
    wheel, entry, allowed, _ = signed
    forged = {**entry["signature"], "principal": "bob@example.org"}
    assert verify_signature(wheel, forged, allowed).status == "invalid"


@needs_ssh
def test_a_key_trusted_for_another_namespace_is_not_trusted_here(signed, tmp_path):
    wheel, entry, _, key = signed
    other = tmp_path / "ns_signers"
    pub = " ".join(key.with_suffix(".pub").read_text().split()[:2])
    other.write_text(f'alice@example.org namespaces="git" {pub}\n', encoding="utf-8")
    assert verify_signature(wheel, entry["signature"], other).status == "invalid"


@needs_ssh
def test_a_missing_allowed_signers_file_is_invalid_not_unsigned(signed, tmp_path):
    wheel, entry, _, _ = signed
    result = verify_signature(wheel, entry["signature"], tmp_path / "nope")
    assert result.status == "invalid" and "not found" in result.detail


@needs_ssh
def test_signing_through_the_index_round_trip(signed, tmp_path):
    wheel, entry, allowed, _ = signed
    index = tmp_path / "index.json"
    add_entry(index, entry)
    from vietquant.marketplace import find_entry, load_index

    loaded = find_entry(load_index(index), entry["name"])
    assert verify_artifact(loaded, wheel, allowed_signers=allowed).signature.status == "valid"


def test_signed_entry_without_an_allowed_signers_file_is_reported_unsigned(signed):
    wheel, entry, _, _ = signed
    result = verify_signature(wheel, entry["signature"], None)
    assert result.status == "unsigned" and "no allowed_signers file" in result.detail


def test_without_ssh_keygen_the_signature_is_reported_unsigned(tmp_path, monkeypatch):
    wheel = build_wheel(tmp_path)
    sig = {
        "principal": "alice@example.org",
        "namespace": NAMESPACE,
        "ssh_signature": "-----BEGIN SSH SIGNATURE-----\nAAAA\n-----END SSH SIGNATURE-----\n",
    }
    monkeypatch.setattr(signing_module, "find_ssh_keygen", lambda: None)
    allowed = tmp_path / "allowed"
    allowed.write_text("x", encoding="utf-8")
    result = verify_signature(wheel, sig, allowed)
    assert result.status == "unsigned" and "ssh-keygen not found" in result.detail


def test_malformed_signatures_are_invalid_without_running_anything(tmp_path):
    wheel = build_wheel(tmp_path)
    cases = [
        {"principal": "-oProxyCommand=x", "ssh_signature": "-----BEGIN SSH SIGNATURE-----\n"},
        {"principal": "alice", "ssh_signature": "not armored"},
        {"principal": "alice", "ssh_signature": "-----BEGIN SSH SIGNATURE-----\n" + "A" * 20_000},
        {
            "principal": "alice",
            "namespace": "git",
            "ssh_signature": "-----BEGIN SSH SIGNATURE-----\n",
        },
    ]
    for sig in cases:
        assert verify_signature(wheel, sig, tmp_path / "allowed").status == "invalid", sig


def test_an_entry_without_a_signature_is_unsigned(tmp_path):
    wheel = build_wheel(tmp_path)
    assert verify_signature(wheel, None, None).status == "unsigned"
    assert verify_signature(wheel, {}, None).status == "unsigned"


def test_allowed_signers_lines_are_restricted_to_the_plugin_namespace():
    line = allowed_signers_line("alice@example.org", "ssh-ed25519 AAAAC3 comment")
    assert line == 'alice@example.org namespaces="vietquant-plugin" ssh-ed25519 AAAAC3\n'
    with pytest.raises(ValueError, match="principal"):
        allowed_signers_line("a b", "ssh-ed25519 AAAA")
    with pytest.raises(ValueError, match="public_key"):
        allowed_signers_line("alice", "not a key")
