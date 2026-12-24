"""Every VietQuant name the R package's Python bridge imports must exist.

``r/vietquant/inst/python/vq_bridge.py`` imports inside its functions, so a renamed or removed
name would only fail when an R user calls that function.  This resolves each one here.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from vietquant.distribution import AgentsNotInstalled

BRIDGE = Path(__file__).resolve().parents[1] / "r/vietquant/inst/python/vq_bridge.py"


def _imports() -> list[tuple[str, str | None, int]]:
    """``(module, name or None, line)`` of every ``vietquant`` import in the bridge."""
    found: list[tuple[str, str | None, int]] = []
    for node in ast.walk(ast.parse(BRIDGE.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] == "vietquant":
                found += [(node.module, alias.name, node.lineno) for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names if a.name.split(".")[0] == "vietquant"]
            found += [(name, None, node.lineno) for name in names]
    return found


def _missing(module: str, name: str | None) -> str | None:
    """Why ``from module import name`` fails, or ``None`` when it works or needs an extra that
    is not installed here (a third-party package or the vietquant-agents distribution)."""
    try:
        target = importlib.import_module(module)
        if name is None or hasattr(target, name):
            return None
        importlib.import_module(f"{module}.{name}")
    except AgentsNotInstalled:
        return None
    except ModuleNotFoundError as exc:
        if exc.name is not None and exc.name.split(".")[0] != "vietquant":
            return None
        return f"{type(exc).__name__}: {exc}"
    except ImportError as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def test_every_vietquant_import_of_the_r_bridge_resolves() -> None:
    imports = _imports()
    assert len(imports) > 100  # the bridge reaches most of the package
    broken = [
        f"vq_bridge.py:{line}: from {module} import {name} ({why})"
        for module, name, line in imports
        if (why := _missing(module, name)) is not None
    ]
    assert broken == []
