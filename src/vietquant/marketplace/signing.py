"""Publisher signatures for plugin artifacts, checked with OpenSSH (``ssh-keygen -Y verify``).

A publisher signs the wheel or sdist with an SSH key::

    ssh-keygen -Y sign -f ~/.ssh/id_ed25519 -n vietquant-plugin my_plugin-1.0-py3-none-any.whl

and the reader lists the publishers they trust in an ``allowed_signers`` file, one line per
publisher, limited to this namespace::

    alice@example.org namespaces="vietquant-plugin" ssh-ed25519 AAAA...

Trust lives in that file, never in the index: an index that carried its own keys would let
whoever edits it approve itself.  ``ssh-keygen`` is the only code that judges a signature; this
module runs it without a shell and reports one of three states: ``valid``, ``invalid`` and
``unsigned`` (nothing was verified: no signature in the index, no ``ssh-keygen`` on this
machine, or no ``allowed_signers`` file given; the detail says which).

Honest limits: a valid signature shows that a holder of a trusted key signed these exact bytes.
It says nothing about what the code does, and plugins run in-process with no sandbox.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "NAMESPACE",
    "SignatureResult",
    "allowed_signers_line",
    "find_ssh_keygen",
    "sign_file",
    "verify_signature",
]

NAMESPACE = "vietquant-plugin"
_PRINCIPAL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@+-]{0,127}$")
_ARMOR = "-----BEGIN SSH SIGNATURE-----"
_MAX_SIGNATURE = 16_384
_TIMEOUT_S = 30


@dataclass(frozen=True)
class SignatureResult:
    """``status`` is ``valid``, ``invalid`` or ``unsigned``; ``detail`` says why."""

    status: str
    detail: str
    principal: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"status": self.status, "detail": self.detail, "principal": self.principal}


def find_ssh_keygen() -> str | None:
    """Path of ``ssh-keygen`` on this machine, or None."""
    return shutil.which("ssh-keygen")


def check_principal(principal: object) -> str:
    if not isinstance(principal, str) or not _PRINCIPAL.fullmatch(principal):
        raise ValueError(
            "signature.principal: letters, digits and . _ @ + - only, such as alice@example.org"
        )
    return principal


def check_armored(text: object) -> str:
    if not isinstance(text, str) or not text.lstrip().startswith(_ARMOR):
        raise ValueError("signature.ssh_signature: not an OpenSSH armored signature")
    if len(text) > _MAX_SIGNATURE:
        raise ValueError(f"signature.ssh_signature: longer than {_MAX_SIGNATURE} characters")
    return text.strip() + "\n"


def allowed_signers_line(principal: str, public_key: str) -> str:
    """One ``allowed_signers`` line trusting ``public_key`` (``ssh-ed25519 AAAA…``) for
    :data:`NAMESPACE` only."""
    check_principal(principal)
    key = " ".join(public_key.split()[:2])
    if not key.startswith(("ssh-", "ecdsa-", "sk-")):
        raise ValueError("public_key: expected an OpenSSH public key such as 'ssh-ed25519 AAAA…'")
    return f'{principal} namespaces="{NAMESPACE}" {key}\n'


def sign_file(artifact: Path | str, private_key: Path | str) -> str:
    """Sign ``artifact`` with an OpenSSH private key and return the armored signature.

    A convenience for publishers and tests; needs ``ssh-keygen``.  The key must not need a
    passphrase prompt.
    """
    keygen = find_ssh_keygen()
    if keygen is None:
        raise RuntimeError("ssh-keygen not found; cannot sign")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "artifact"
        copy.write_bytes(Path(artifact).read_bytes())
        done = subprocess.run(
            [keygen, "-Y", "sign", "-f", str(private_key), "-n", NAMESPACE, str(copy)],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
        signature = Path(f"{copy}.sig")
        if done.returncode != 0 or not signature.is_file():
            raise RuntimeError(f"ssh-keygen could not sign: {done.stderr.strip()}")
        return signature.read_text(encoding="utf-8")


def verify_signature(
    artifact: Path | str,
    signature: Mapping[str, Any] | None,
    allowed_signers: Path | str | None,
    *,
    ssh_keygen: str | None = None,
) -> SignatureResult:
    """Check ``signature`` (``{"principal", "ssh_signature"}``) over the bytes of ``artifact``.

    Never raises for a bad signature: that is ``invalid``.  ``unsigned`` means nothing was
    verified, and the detail names the reason.
    """
    if not signature:
        return SignatureResult("unsigned", "the index entry has no signature")
    try:
        principal = check_principal(signature.get("principal"))
        armored = check_armored(signature.get("ssh_signature"))
    except ValueError as exc:
        return SignatureResult("invalid", str(exc))
    if signature.get("namespace", NAMESPACE) != NAMESPACE:
        return SignatureResult("invalid", f"signature namespace must be {NAMESPACE}", principal)
    keygen = ssh_keygen or find_ssh_keygen()
    if keygen is None:
        return SignatureResult(
            "unsigned", "ssh-keygen not found on this machine; signature not checked", principal
        )
    if allowed_signers is None:
        return SignatureResult(
            "unsigned", "no allowed_signers file given; signature not checked", principal
        )
    allowed = Path(allowed_signers)
    if not allowed.is_file():
        return SignatureResult("invalid", f"allowed_signers file not found: {allowed}", principal)
    data = Path(artifact).read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        sig_path = Path(tmp) / "artifact.sig"
        sig_path.write_text(armored, encoding="utf-8")
        done = subprocess.run(
            [
                keygen,
                "-Y",
                "verify",
                "-f",
                str(allowed),
                "-I",
                principal,
                "-n",
                NAMESPACE,
                "-s",
                str(sig_path),
            ],
            input=data,
            capture_output=True,
            timeout=_TIMEOUT_S,
        )
    if done.returncode == 0:
        return SignatureResult("valid", f"good signature by {principal}", principal)
    reason = (done.stderr or done.stdout).decode("utf-8", "replace").strip().splitlines()
    return SignatureResult("invalid", reason[-1] if reason else "ssh-keygen rejected it", principal)
