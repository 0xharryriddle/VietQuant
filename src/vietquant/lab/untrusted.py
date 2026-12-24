"""Guards for configs from callers that do not own the machine."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from vietquant.core.spec import LabConfigError

# ------------------------------------------------------------------- untrusted configs
#
# A lab-like config can name files in many places (``data``, ``execution.detail.bars``,
# ``corporate_actions.path``, ``statuses.path``, ``universe.listings_file`` and
# ``universe.memberships_file``, any ``*_file`` strategy parameter, nested strategies, ``study``,
# ``macro``, analysis stores, DuckDB SQL).  Callers that do not own the machine (the HTTP API,
# the desktop app, MCP tools, the local JSON tool) run every config through
# :func:`guard_untrusted_config` instead of keeping per-surface key lists.

UNTRUSTED_FORBIDDEN_KEYS = frozenset({"study", "macro", "store"})
UNTRUSTED_PATH_KEYS = frozenset(
    {"path", "paths", "file", "files", "csv", "parquet", "sql", "source", "database", "dir"}
)
UNTRUSTED_DATA_FORMS = frozenset(
    {"synthetic", "csv", "instruments", "tz", "session", "market", "close", "off_calendar"}
)
_UNTRUSTED_DEPTH = 64
SEARCH_ROOTS = frozenset(
    {
        "strategy", "costs", "slippage", "account", "execution", "exits", "market", "markets",
        "margin", "financing", "futures", "foreign", "benchmark", "instruments", "analysis",
    }
)  # fmt: skip
SEARCH_BLOCKED_SEGMENTS = frozenset(
    {
        "data", "detail", "bars", "path", "paths", "file", "files", "store", "csv", "parquet",
        "sql", "source", "database", "dir", "study", "macro", "sweep", "query", "dataset",
    }
)  # fmt: skip


def contain_workspace_file(
    name: object, where: str, *, workspace: Path | str | None, allow_absolute: bool = False
) -> str:
    """The resolved absolute path of ``name`` inside ``workspace`` (an existing file).

    Rejects absolute, ``~``, drive, backslash, NUL and ``..`` names (``allow_absolute`` admits an
    absolute name that already resolves inside the workspace, for re-checking a config this
    function has rewritten) and anything that resolves, through symlinks, outside the workspace."""
    if workspace is None:
        raise LabConfigError(f"{where} is disabled: start the server with --workspace.")
    root = Path(workspace).resolve()
    absolute = isinstance(name, str) and allow_absolute and Path(name).is_absolute()
    bad = (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or "\0" in name
        or (not absolute and (name.startswith(("/", "~")) or re.match(r"[A-Za-z]:", name)))
        or ".." in name.split("/")
    )
    if bad:
        raise LabConfigError(f"{where} must be a relative path inside the workspace.")
    assert isinstance(name, str)
    try:
        target = (root / name).resolve()
        found = target.is_relative_to(root) and target.is_file()
    except (OSError, UnicodeEncodeError):  # a name no file system entry can have
        found = False
    if not found:
        raise LabConfigError(f"{where} was not found in the workspace.")
    return str(target)


def refuse_files(name: object, where: str) -> str:
    """The containment rule of surfaces that may not open any file."""
    raise LabConfigError(f"{where}: file access is not available here")


def check_search_name(name: object) -> None:
    """Allow a search/sweep parameter name: a bare strategy parameter or a dotted path under
    one of :data:`SEARCH_ROOTS`, with no file-bearing segment and no ``*_file`` name."""
    if not isinstance(name, str) or not name:
        raise LabConfigError("a search parameter name must be a non-empty string")
    parts = name.split(".")
    bad = (len(parts) > 1 and parts[0] not in SEARCH_ROOTS) or any(
        not part or part in SEARCH_BLOCKED_SEGMENTS or part.endswith("_file") for part in parts
    )
    if bad:
        raise LabConfigError(f"parameter {name!r} cannot be searched: it could name a file or data")


def _untrusted_data(value: object, where: str, contain: Any) -> object:
    if not isinstance(value, dict):
        return value  # the config parser reports the shape error
    extra = sorted(set(value) - UNTRUSTED_DATA_FORMS)
    if extra:
        raise LabConfigError(
            f"{where}: only 'synthetic' or workspace 'csv' data is accepted here (got {extra})."
        )
    out = dict(value)
    if "csv" in out:
        out["csv"] = contain(out["csv"], f"{where}.csv")
    if "instruments" in out:
        out["instruments"] = _untrusted_walk(
            out["instruments"], (*_where_parts(where), "instruments"), contain
        )
    return out


def _where_parts(where: str) -> tuple[str, ...]:
    return tuple(where.split("."))


def _untrusted_walk(node: Any, path: tuple[str, ...], contain: Any) -> Any:
    if len(path) > _UNTRUSTED_DEPTH:
        raise LabConfigError("the config is nested too deeply")
    if isinstance(node, list):
        return [_untrusted_walk(item, (*path, str(i)), contain) for i, item in enumerate(node)]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        where = ".".join((*path, str(key)))
        if not isinstance(key, str):
            raise LabConfigError(f"{where}: keys must be strings")
        if key in UNTRUSTED_FORBIDDEN_KEYS:
            raise LabConfigError(f"{where} is not accepted here: it opens or writes a file.")
        parent = path[-1:]
        if (key == "data" and path in ((), ("env", "config"))) or (
            key == "bars" and parent == ("detail",)
        ):
            out[key] = _untrusted_data(value, where, contain)
        elif parent == ("analysis",) and (
            key == "report_currency" or (key == "risk_free" and isinstance(value, dict))
        ):
            raise LabConfigError(f"{where} reads a macro store, which is not accepted here.")
        elif key.endswith("_file") or key in UNTRUSTED_PATH_KEYS:
            if value is not None and not isinstance(value, str):
                raise LabConfigError(f"{where} must be a plain path string here.")
            out[key] = None if value is None else contain(value, where)
        else:
            if key == "param" and "sweep" in path:
                check_search_name(value)
            out[key] = _untrusted_walk(value, (*path, key), contain)
    return out


def guard_untrusted_config(config: Any, contain: Any) -> Any:
    """A sanitised deep copy of a lab-like config for an untrusted caller, or ``LabConfigError``.

    ``study``, ``macro``, any ``store`` and the analysis store forms are refused outright.  Every
    ``data`` (and ``detail.bars``) section may only be ``synthetic`` or ``csv``; every ``*_file``
    key and every ``path``/``csv``/``parquet``/``sql``/``source``/``database`` key anywhere else
    (nested strategies included) must be a string that ``contain(value, where) -> str`` accepts,
    and the returned copy carries the string ``contain`` returned (a resolved path), so the file
    that was checked is the file that is opened.  Sweep parameter names obey
    :func:`check_search_name`."""
    return _untrusted_walk(config, (), contain)
