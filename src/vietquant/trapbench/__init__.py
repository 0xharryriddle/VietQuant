"""Trap Bench: does a framework report a realistic result when the researcher walks into a trap?

Fifteen seeded synthetic worlds, each with a reference simulator, the oracle
(:mod:`~vietquant.trapbench.oracle`: implemented separately from the engine, by the same author
and from the same task statement), and a naive baseline that falls into the trap.  ``run_all``
grades VietQuant on all of them, with its opt-in settings (profile ``guarded``) or without them
(``default``); :mod:`~vietquant.trapbench.grading` gives each miss a direction (inflated,
conservative, no trade).  ``Trap.export`` writes a trap directory (``bars.csv``, ``task.json``,
``truth.json``, ...) that other frameworks can be graded on (see ``benchmarks/trapbench/``).  A
top layer like ``studio``: nothing below imports it, and importing it loads no engine code.
"""

from __future__ import annotations

from typing import Any

__all__ = ["TRAP_IDS", "TRAPS", "Trap", "export_all", "run_all", "to_markdown"]


def __getattr__(name: str) -> Any:
    if name in ("TRAP_IDS", "TRAPS", "Trap"):
        from vietquant.trapbench import traps

        return getattr(traps, name)
    if name == "run_all":
        from vietquant.trapbench.runner import run_all

        return run_all
    if name == "to_markdown":
        from vietquant.trapbench.report import to_markdown

        return to_markdown
    if name == "export_all":
        return export_all
    raise AttributeError(f"module 'vietquant.trapbench' has no attribute {name!r}")


def export_all(
    directory: str, traps: list[str] | None = None, seed: int | None = None
) -> list[str]:
    """Export the selected traps (default all) under ``directory``; returns the trap directories."""
    from vietquant.trapbench.traps import TRAP_IDS, TRAPS

    return [str(TRAPS[t].export(directory, seed)) for t in (traps or TRAP_IDS)]
