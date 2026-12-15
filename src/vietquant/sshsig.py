"""SSH signatures of bytes, made and checked by OpenSSH (``ssh-keygen -Y sign`` and ``-Y verify``).

The one implementation behind the signed head of a signal feed (``vietquant.feed``) and the
publisher signatures of marketplace artifacts (``vietquant.marketplace``).  Each caller names its
own namespace, so a signature made for one purpose is not valid for the other.  ``ssh-keygen`` is
the only code that judges a signature; it runs without a shell, with a timeout, and the key must
not need a passphrase prompt.  Nothing here decides what to trust: the readers' ``allowed_signers``
file does.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

__all__ = ["SshSigError", "find_ssh_keygen", "sign", "verify"]

_TIMEOUT_S = 60


class SshSigError(RuntimeError):
    """``ssh-keygen`` is missing or could not make a signature."""


def find_ssh_keygen() -> str | None:
    """Path of ``ssh-keygen`` on this machine, or None."""
    return shutil.which("ssh-keygen")


def sign(data: bytes, private_key: Path | str, namespace: str) -> str:
    """Sign ``data`` with an OpenSSH private key; returns the armored signature.

    Raises :class:`SshSigError` when ``ssh-keygen`` is not installed or refuses the key.
    """
    keygen = find_ssh_keygen()
    if keygen is None:
        raise SshSigError("ssh-keygen was not found; install OpenSSH to sign or verify")
    with tempfile.TemporaryDirectory() as tmp:
        message = Path(tmp) / "message"
        message.write_bytes(data)
        done = subprocess.run(
            [keygen, "-Y", "sign", "-f", str(private_key), "-n", namespace, str(message)],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
        )
        signature = Path(f"{message}.sig")
        if done.returncode != 0 or not signature.is_file():
            raise SshSigError(
                f"ssh-keygen could not sign: {done.stderr.strip() or 'unknown error'}"
            )
        return signature.read_text(encoding="utf-8")


def verify(
    data: bytes,
    armored: str,
    allowed_signers: Path | str,
    principal: str,
    namespace: str,
    *,
    ssh_keygen: str | None = None,
) -> tuple[bool, str]:
    """Check an armored signature over ``data``: ``(accepted, reason)``.

    ``reason`` is the last line ``ssh-keygen`` printed when it rejected the signature.
    ``ssh_keygen`` is the executable to run (default: the one on ``PATH``, which must exist).
    """
    keygen = ssh_keygen or find_ssh_keygen()
    if keygen is None:
        raise SshSigError("ssh-keygen was not found; install OpenSSH to sign or verify")
    with tempfile.TemporaryDirectory() as tmp:
        sig_path = Path(tmp) / "message.sig"
        sig_path.write_text(armored, encoding="utf-8")
        done = subprocess.run(
            [
                keygen,
                "-Y",
                "verify",
                "-f",
                str(allowed_signers),
                "-I",
                principal,
                "-n",
                namespace,
                "-s",
                str(sig_path),
            ],
            input=data,
            capture_output=True,
            timeout=_TIMEOUT_S,
        )
    if done.returncode == 0:
        return True, ""
    lines = (done.stderr or done.stdout).decode("utf-8", "replace").strip().splitlines()
    return False, lines[-1] if lines else "ssh-keygen rejected it"
