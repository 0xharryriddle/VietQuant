"""Package data and ``python -m vietquant`` from the installed wheel."""

from __future__ import annotations

import subprocess
import sys
from importlib import resources
from importlib.metadata import version
from pathlib import Path

import vietquant

DATA_FILES = (
    "py.typed",
    "viz/assets/dashboard.js",
    "viz/assets/dashboard.css",
    "app/static/index.html",
    "app/static/app.js",
    "app/static/app.css",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"package data smoke: {message}")


def main() -> None:
    _require(
        Path(vietquant.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
        "vietquant is not from the installed wheel",
    )
    base = resources.files("vietquant")
    for name in DATA_FILES:
        entry = base.joinpath(*name.split("/"))
        _require(entry.is_file(), f"{name} missing from the wheel")
        _require(bool(entry.read_bytes()) or name == "py.typed", f"{name} is empty")
    index = base.joinpath("app/static/index.html").read_text(encoding="utf-8")
    _require("<html" in index.lower(), "app index.html is not an HTML page")

    run = subprocess.run(
        [sys.executable, "-I", "-m", "vietquant", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    _require(run.stdout.strip() == f"vietquant {version('vietquant')}", "module --version")
    print("Wheel package data and python -m vietquant: OK")


if __name__ == "__main__":
    main()
