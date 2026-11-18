"""Console script and ``python -m vietquant`` agree with the installed distribution metadata."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def _run(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def main() -> None:
    installed = version("vietquant")
    console = json.loads(_run(str(Path(sys.executable).with_name("vietquant")), "doctor", "--json"))
    module = json.loads(_run(sys.executable, "-I", "-m", "vietquant", "doctor", "--json"))
    module_version = _run(sys.executable, "-I", "-m", "vietquant", "--version").strip()
    if console.get("package") != {"name": "vietquant", "version": installed}:
        raise SystemExit("wheel console metadata mismatch")
    if module_version != f"vietquant {installed}":
        raise SystemExit("wheel module version mismatch")
    if module != console:
        raise SystemExit("wheel module and console doctor output mismatch")
    print("Wheel clean-install, console and module CLI: OK", installed)


if __name__ == "__main__":
    main()
