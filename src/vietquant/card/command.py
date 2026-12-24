"""Replay commands: the one grammar ``vietquant card reproduce`` accepts, as a pure parser.

``provenance.command`` is a line of text written by whoever made the card.  :func:`parse_command`
says whether that line is one of the commands VietQuant knows how to replay, and with which
options, without running anything: the line is split with :mod:`shlex` (never a shell) and every
option is parsed by a small argparse parser that refuses unknown options.  The badge rules
(:mod:`vietquant.card.badge`) and ``vietquant card check`` use it to report *replay support*;
only ``vietquant card reproduce`` (:func:`vietquant.cli.card.reproduce_card`) runs a parsed
command.

Replay support is not reproduction.  It says the command can be rerun here, not that a rerun gave
the same result, and it does not check that a recipe id exists or that a file is present: a rerun
of ``lab backtest CONFIG``, ``fund run SPEC``, ``ask --csv FILE`` or ``--pack DIR`` also needs
those files (:attr:`ReplayCommand.inputs`).
"""

from __future__ import annotations

import argparse
import functools
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from vietquant.card.model import CardError

__all__ = ["REPLAYABLE", "ReplayCommand", "parse_command", "replay_problem"]

REPLAYABLE = (
    "ask",
    "recipes run",
    "quickstart",
    "lab backtest",
    "fund run",
    "fund demo",
)
_INPUTS = ("config", "spec", "csv", "pack")


@dataclass(frozen=True)
class ReplayCommand:
    """A parsed replay command: its name (one of :data:`REPLAYABLE`) and its options, keyed by
    argparse destination (``max_trials`` for ``--max-trials``); an option not given is None."""

    name: str
    options: Mapping[str, Any]

    @property
    def inputs(self) -> tuple[str, ...]:
        """Local files or directories a rerun reads: the config, spec, CSV or data pack."""
        return tuple(str(self.options[k]) for k in _INPUTS if self.options.get(k))


class _Quiet(argparse.ArgumentParser):
    def error(self, message: str) -> Any:
        raise CardError(f"command in provenance: {message}")

    def exit(self, status: int = 0, message: str | None = None) -> Any:
        raise CardError("command in provenance: unsupported option")


@functools.cache
def _parsers() -> dict[str, _Quiet]:
    out: dict[str, _Quiet] = {}
    common = [("--lang", str), ("--seed", int), ("--days", int), ("--market", str),
              ("--max-trials", int)]  # fmt: skip

    def make(
        name: str, positional: list[str], extra: list[tuple[str, Any]], flags: list[str]
    ) -> None:
        p = _Quiet(prog=name, add_help=False)
        for pos in positional:
            p.add_argument(pos)
        for opt, kind in extra:
            p.add_argument(opt, type=kind)
        for flag in flags:
            p.add_argument(flag, action="store_true")
        out[name] = p

    make(
        "ask", ["question"], [*common, ("--csv", str), ("--pack", str), ("--root", str)], ["--llm"]
    )
    make("recipes run", ["id"], [*common, ("--pack", str)], [])
    make("quickstart", [], [("--lang", str), ("--out", str)], ["--open"])
    make("lab backtest", ["config"], [("--card", str), ("--lang", str)], [])
    make("fund run", ["spec"], [("--seed", int), ("--card", str), ("--lang", str)], [])
    make("fund demo", [], [("--seed", int), ("--card", str), ("--lang", str)], [])
    return out


def parse_command(command: Any) -> ReplayCommand:
    """Parse ``command`` (a card's ``provenance.command``) without running it.

    Raises :class:`~vietquant.card.model.CardError` when the command is missing, is not a
    ``vietquant`` command, is not one of :data:`REPLAYABLE` or carries an option its parser does
    not know.
    """
    if not isinstance(command, str) or not command.strip():
        raise CardError("the card records no provenance.command, so it cannot be reproduced")
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        raise CardError(f"command in provenance: {exc}") from None
    if len(tokens) < 2 or tokens[0] != "vietquant":
        raise CardError("command in provenance must start with `vietquant`")
    parsers = _parsers()
    for name in sorted(parsers, key=lambda n: -len(n.split())):
        words = name.split()
        if tokens[1 : 1 + len(words)] == words:
            parsed = parsers[name].parse_args(tokens[1 + len(words) :])
            return ReplayCommand(name, MappingProxyType(dict(vars(parsed))))
    raise CardError(
        f"command {' '.join(tokens[:3])!r} cannot be reproduced; only "
        f"{', '.join('vietquant ' + c for c in REPLAYABLE)} are rerun"
    )


def replay_problem(command: Any) -> str | None:
    """None when ``command`` parses as a replay command, else why it does not (nothing is run)."""
    try:
        parse_command(command)
    except CardError as exc:
        return str(exc)
    return None
