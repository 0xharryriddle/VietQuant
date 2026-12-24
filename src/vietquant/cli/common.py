"""Shared bounded input helpers for the local command line."""

from __future__ import annotations

import argparse
import errno
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from vietquant.core.jsonio import _load_strict_json

_MAX_CLI_INPUT_CHARS = 16 * 1024 * 1024


def _load_quality_policy(path: Path | None) -> object | None:
    """Read one bounded local JSON policy; explicit JSON null is invalid."""
    if path is None:
        return None
    with path.open("r", encoding="utf-8-sig") as source:
        text = source.read(_MAX_CLI_INPUT_CHARS + 1)
    if len(text) > _MAX_CLI_INPUT_CHARS:
        raise ValueError("quality policy exceeds the local character limit")
    policy = _load_strict_json(text)
    if not isinstance(policy, dict):
        raise ValueError("quality policy must be a JSON object")
    return policy


def _file_error(exc: OSError) -> str:
    """The one-line message for a local file a command could not read or write: the file and
    the system's reason, never the content.  A server's port that is taken says so.

    A missing file in a directory that exists can only fail a read: a write would create it.
    """
    if exc.errno == errno.EADDRINUSE:
        return "the port is already in use; pass another one with --port"
    cause = exc.strerror or type(exc).__name__
    if exc.filename is None:
        return f"unable to read or write a local file ({cause})"
    name = str(exc.filename)
    verb = "read" if exc.errno == errno.ENOENT and Path(name).parent.is_dir() else "read or write"
    return f"cannot {verb} {name if name.isprintable() else repr(name)}: {cause}"


def _refuse_input_overwrite(
    args: argparse.Namespace, inputs: Iterable[str], outputs: Iterable[str]
) -> None:
    """Raise ``ValueError`` when an output flag names one of the command's input files.

    ``inputs`` and ``outputs`` are argument names (a value may be a path, a list of paths or
    ``None``).  The comparison is ``os.path.samefile``, so a relative spelling, a symlink, a hard
    link or another letter case on a case-insensitive disk is the same file."""
    sources = [Path(p) for name in inputs for p in _as_paths(getattr(args, name, None))]
    for name in outputs:
        out = getattr(args, name, None)
        if out is None or not Path(out).is_file():
            continue
        for source in sources:
            if source.is_file() and os.path.samefile(out, source):
                flag = "--" + name.replace("_", "-")
                raise ValueError(
                    f"{flag} {out} is an input of this command; choose another output path"
                )


def _as_paths(value: object) -> list[Any]:
    if value is None:
        return []
    return list(value) if isinstance(value, list | tuple) else [value]


def _column_mapping(values: Iterable[str]) -> dict[str, str]:
    mapping = {}
    for item in values:
        key, sep, column = item.partition("=")
        if not sep or key in mapping:
            raise ValueError("each --column must be a unique FIELD=CSV_COLUMN")
        mapping[key] = column
    return mapping


def _read_temporal_inputs(paths: list[Path], *, max_files: int) -> list[bytes]:
    """Read a bounded ordered set of caller files without exposing their paths."""
    if not 1 <= len(paths) <= max_files:
        raise ValueError("unsupported number of temporal CSV files")
    result = []
    total = 0
    for path in paths:
        with path.open("rb") as source:
            raw = source.read(8 * 1024 * 1024 + 1)
        total += len(raw)
        if len(raw) > 8 * 1024 * 1024 or total > 16 * 1024 * 1024:
            raise ValueError("temporal CSV inputs exceed supported byte limits")
        result.append(raw)
    return result


def _backtest_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "initial_cash": args.initial_cash,
        "currency": args.currency,
        "instrument": args.instrument,
        "quantity": args.quantity,
        "fee": args.fee,
        "slippage": args.slippage,
    }
