"""Config plumbing of a trading node: :class:`NodeConfigError`, the typed field readers that
validate a JSON config, the top-level keys and the kill switch file paths.
"""

from __future__ import annotations

import re
from collections.abc import (
    Iterable,
    Mapping,
)
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.core.domain import (
    to_ns,
)
from vietquant.runtime.killswitch import (
    KillConfig,
)


class NodeConfigError(ValueError):
    """Invalid node configuration; the message names the offending field."""


# -- config -----------------------------------------------------------------------------

_TOP_KEYS = {
    "description",
    "name",
    "mode",
    "market",
    "markets",
    "account",
    "financing",
    "margin",
    "feeds",
    "replay",
    "venue",
    "strategies",
    "risk",
    "record",
    "protections",
    "notify",
    "run",
    "killswitch",
    "reconcile",
    "i_understand_this_sends_real_orders",
}


def _obj(value: Any, path: str, allowed: Iterable[str], required: Iterable[str] = ()) -> dict:
    if not isinstance(value, dict):
        raise NodeConfigError(f"{path} must be an object")
    allowed = set(allowed)
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise NodeConfigError(f"{path}: unknown keys {unknown}; allowed: {sorted(allowed)}")
    missing = sorted(set(required) - set(value))
    if missing:
        raise NodeConfigError(f"{path}: missing keys {missing}")
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise NodeConfigError(f"{path} must be a nonempty string")
    return value


def _strings(value: Any, path: str) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        raise NodeConfigError(f"{path} must be a nonempty list of strings")
    return value


def _int(value: Any, path: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise NodeConfigError(f"{path} must be an integer >= {minimum}")
    return value


def _signed_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise NodeConfigError(f"{path} must be an integer")
    return value


def _bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise NodeConfigError(f"{path} must be true or false")
    return value


def _dec(value: Any, path: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise NodeConfigError(f"{path} must be a decimal string or integer, not {value!r}")
    try:
        out = Decimal(value)
    except Exception:
        raise NodeConfigError(f"{path} must be numeric, got {value!r}") from None
    if not out.is_finite() or out < 0 or (positive and out == 0):
        raise NodeConfigError(f"{path} must be {'positive' if positive else 'nonnegative'}")
    return out


def _time(value: Any, path: str) -> int:
    try:
        moment = datetime.fromisoformat(_text(value, path))
        return to_ns(moment)
    except ValueError:
        raise NodeConfigError(f"{path} must be an ISO-8601 timestamp with a UTC offset") from None


_STATE_DEFAULT = "vietquant-killswitch.json"
_TRIGGER_DEFAULT = "vietquant-kill"
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_MODES = ("backtest", "paper", "testnet", "live")
# finished orders a paper, testnet or live node keeps in memory (``run.retain_orders``)
_RETAIN_ORDERS = 10_000


def _file_label(config: Mapping[str, Any]) -> str | None:
    """The config's ``name`` as it appears in default file names: characters other than
    letters, digits, ``.``, ``_`` and ``-`` become ``_``."""
    raw = config.get("name")
    if not isinstance(raw, str):
        return None
    label = _UNSAFE_NAME.sub("_", raw.strip()).strip("._")[:64]
    return label or None


def killswitch_paths(
    config: Mapping[str, Any], *, base_dir: Path | None = None, mode: str | None = None
) -> tuple[Path | None, Path | None]:
    """``(state file, trigger file)`` of a node config: the ``killswitch.state_file`` and
    ``trigger_file`` (relative paths resolve against ``base_dir``, the config's directory), and
    for ``testnet`` and ``live`` nodes defaults there when not given:
    ``vietquant-killswitch-<name>.json`` / ``vietquant-kill-<name>`` after the config's
    ``name``.  A config without a ``name``, or with ``killswitch.scope: "shared"``, gets the
    directory-wide ``vietquant-killswitch.json`` / ``vietquant-kill`` that every such node there
    shares.  Only the config decides, so ``vietquant live kill CONFIG``, ``live run``, the API
    server and the Python API reach the same files."""
    base = base_dir or Path.cwd()
    try:
        section = KillConfig.from_dict(config.get("killswitch"))
    except (ValueError, TypeError) as exc:
        raise NodeConfigError(str(exc)) from None
    chosen = mode or config.get("mode", "paper")
    label = None if section.scope == "shared" else _file_label(config)
    state_default = _STATE_DEFAULT if label is None else f"vietquant-killswitch-{label}.json"
    trigger_default = _TRIGGER_DEFAULT if label is None else f"vietquant-kill-{label}"

    def resolve(value: str | None, default: str) -> Path | None:
        if value is None:
            return base / default if chosen in ("testnet", "live") else None
        path = Path(value)
        return path if path.is_absolute() else base / path

    return resolve(section.state_file, state_default), resolve(
        section.trigger_file, trigger_default
    )


def legacy_killswitch_paths(
    config: Mapping[str, Any], *, base_dir: Path | None = None, mode: str | None = None
) -> tuple[Path | None, Path | None]:
    """The directory-wide default files a node used before default files were named after the
    node, where they differ from its own (``None`` where they do not).  An armed state or a
    pending request there still blocks the node's start and a request there still trips it:
    an upgrade never re-arms a switch."""
    own = killswitch_paths(config, base_dir=base_dir, mode=mode)
    shared_section = {**(config.get("killswitch") or {}), "scope": "shared"}
    shared = killswitch_paths(
        {**config, "killswitch": shared_section}, base_dir=base_dir, mode=mode
    )
    state, trigger = (None if s == o else s for s, o in zip(shared, own, strict=True))
    return state, trigger


__all__ = ["NodeConfigError", "killswitch_paths", "legacy_killswitch_paths"]
