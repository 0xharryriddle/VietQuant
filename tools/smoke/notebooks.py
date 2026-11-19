"""Execute every code cell of the bundled example notebooks from the installed wheel.

Run with the clean-install interpreter in isolated mode (``python -I``) and the project
root as the only argument; the clean venv must have the ``data`` extra installed.  No Jupyter
is needed: code cells run in order via ``exec`` in a fresh namespace per notebook.  The
notebooks resolve their data through ``Path.cwd().parents[1]``, so each runs with its working
directory set to ``examples/notebooks`` inside a temporary copy of ``examples/``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path


def _code_cells(path: Path) -> list[str]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def main() -> None:
    root = Path(sys.argv[1])
    notebooks = sorted((root / "examples/notebooks").glob("*.ipynb"))
    if not notebooks:
        raise SystemExit("notebooks smoke: no notebooks found")
    executed = 0
    with tempfile.TemporaryDirectory() as scratch:
        copy = Path(scratch).resolve() / "root"
        shutil.copytree(
            root / "examples", copy / "examples", ignore=shutil.ignore_patterns("__pycache__")
        )
        workdir = copy / "examples" / "notebooks"
        previous = Path.cwd()
        os.chdir(workdir)
        try:
            for notebook in notebooks:
                namespace: dict[str, object] = {"__name__": "__main__"}
                for number, source in enumerate(_code_cells(notebook), start=1):
                    try:
                        exec(compile(source, f"{notebook.name}[cell {number}]", "exec"), namespace)  # noqa: S102
                    except Exception as error:
                        traceback.print_exc()
                        raise SystemExit(
                            f"notebooks smoke: {notebook.name} cell {number} failed"
                        ) from error
                    executed += 1
        finally:
            os.chdir(previous)
    print(f"Wheel notebooks: {len(notebooks)} notebooks, {executed} code cells executed: OK")


if __name__ == "__main__":
    main()
