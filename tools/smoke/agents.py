"""The core and agents wheels together: the agents commands run and the files do not overlap.

Runs in an environment with both distributions installed.  Takes the repository root as its only
argument.
"""

from __future__ import annotations

import subprocess
import sys
from importlib import resources
from importlib.metadata import files, version
from pathlib import Path

CLI = Path(sys.executable).with_name("vietquant")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"agents smoke: {message}")


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(CLI), *args], capture_output=True, text=True, timeout=300)


def _package_files(name: str) -> set[str]:
    return {str(f) for f in files(name) or () if str(f).startswith("vietquant/")}


def main() -> None:
    _require(version("vietquant-agents") == version("vietquant"), "the versions differ")
    shared = _package_files("vietquant") & _package_files("vietquant-agents")
    _require(not shared, f"files in both distributions: {sorted(shared)[:5]}")

    listing = _cli("--help")
    _require(listing.returncode == 0, "--help failed")
    _require("needs vietquant-agents" not in listing.stdout, "--help marks a command as missing")
    for command in (("card", "--help"), ("evalbench", "--help"), ("studio", "--help"),
                    ("mcp", "--help"), ("feed", "sign", "--help")):  # fmt: skip
        done = _cli(*command)
        _require(done.returncode == 0, f"{' '.join(command)} exited {done.returncode}")
        _require("vietquant-agents" not in done.stderr, f"{' '.join(command)} asks for the install")
    recipes = _cli("recipes", "list")
    _require(recipes.returncode == 0 and recipes.stdout.strip(), "recipes list failed")

    package = resources.files("vietquant")
    skill = package.joinpath("agents/skills/vietquant-cards/SKILL.md")
    _require(skill.is_file() and bool(skill.read_bytes()), "agent skill data missing")
    lessons = [p for p in package.joinpath("learn/lessons/en").iterdir() if p.name.endswith(".md")]
    _require(len(lessons) == 18, f"expected 18 English lessons, found {len(lessons)}")

    from vietquant import sshsig
    from vietquant.feed import log
    from vietquant.marketplace import signing

    _require(log.sshsig is sshsig and signing.sshsig is sshsig, "feed and marketplace differ")
    layers = _cli("layers", "check")
    _require(layers.returncode == 0, f"layers check failed: {layers.stdout}{layers.stderr}")
    print("Core and agents wheels together: agents commands, data and one signing module: OK")


if __name__ == "__main__":
    main()
