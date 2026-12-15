"""Every ``vietquant`` command shown in a fenced code block or inline code span of the docs exists.

The first words of a command line must name a command (and subcommand) of the real argument
parser, and each ``--flag`` must be one that command accepts.  Values and positional arguments
are not checked.
"""

from __future__ import annotations

import argparse
import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import pytest

from vietquant.cli.parser import build_parser

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted([*(ROOT / "docs").rglob("*.md"), *ROOT.glob("README*.md")])
# fences that hold shell sessions; unlabelled fences count too
SHELL_LANGS = {"", "bash", "sh", "shell", "zsh", "console"}
FENCE = re.compile(r"^(?P<indent> *)```(?P<lang>[\w-]*)[^\n]*\n(?P<body>.*?)^ *```", re.S | re.M)
# a whole inline code span that is a command: `vietquant card verify X.json`
INLINE = re.compile(r"`(vietquant [^`\n]+)`")
OPERATORS = {"|", "||", "&", "&&", ";", ">", ">>", "<", "<<", "(", ")", "2>", "2>&1"}
# the command name is a plain word: ``vietquant doctor``, never ``vietquant: error`` or prose
COMMAND_WORD = re.compile(r"[a-z][a-z0-9-]*")


def _subparsers(parser: argparse.ArgumentParser) -> argparse._SubParsersAction | None:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return None


def _segments(line: str) -> Iterator[list[str]]:
    """The ``vietquant ...`` commands of one shell line (after ``uv run`` / ``python -m``)."""
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    try:
        tokens = list(lexer)
    except ValueError:  # a quote left open across lines (a JSON body): not a command line
        return
    if "--" in tokens:  # what follows is another program's command line
        tokens = tokens[: tokens.index("--")]
    segment: list[str] = []
    for token in [*tokens, "|"]:
        if token in OPERATORS or re.fullmatch(r"[|&;<>()]+", token):
            words = [w for w in segment if not re.fullmatch(r"\w+=.*", w)] if segment else []
            while words[:2] == ["uv", "run"] or words[:2] == ["python", "-m"]:
                words = words[2:]
            while words and words[0].startswith("--") and words[0] != "--":
                words = words[1:]
            if len(words) >= 2 and words[0] == "vietquant":
                yield words[1:]
            segment = []
        else:
            segment.append(token)


def commands_in(path: Path) -> list[tuple[int, list[str]]]:
    text = path.read_text(encoding="utf-8")
    found = []
    for span in INLINE.finditer(FENCE.sub("", text)):
        line_no = text.count("\n", 0, text.find(span[0])) + 1
        for argv in _segments(span[1].replace("\\|", "|")):
            if COMMAND_WORD.fullmatch(argv[0]):
                found.append((line_no, argv))
    for fence in FENCE.finditer(text):
        if fence["lang"] not in SHELL_LANGS:
            continue
        line_no = text.count("\n", 0, fence.start("body")) + 1
        body = re.sub(r"\\\n\s*", " ", fence["body"])
        for offset, line in enumerate(body.splitlines()):
            line = re.sub(r"^\s*(\$|>)\s+", "", line)
            for argv in _segments(line):
                if COMMAND_WORD.fullmatch(argv[0]):
                    found.append((line_no + offset, argv))
    return found


def _is_flag(token: str) -> bool:
    return token.startswith("-") and token != "--" and not re.fullmatch(r"-\d[\d.,:e-]*", token)


def check(parser: argparse.ArgumentParser, argv: list[str]) -> str | None:
    """The first reason ``argv`` does not fit the parser, or ``None``.

    A usage synopsis (``[--opt X]``, ``<name>``, ``...``) or a ``--`` ends the check.
    """
    path: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--" or token.startswith(("[", "<")) or token in {"...", "…"}:
            return None
        if _is_flag(token):
            flag = token.split("=", 1)[0]
            action = parser._option_string_actions.get(flag)
            if action is None:
                if flag in {"-h", "--help"}:
                    return None
                return f"`{' '.join(path) or 'vietquant'}` has no option {flag}"
            index += 1 if "=" in token or action.nargs == 0 else 2
            continue
        sub = _subparsers(parser)
        if sub is not None:
            if token not in sub.choices:
                return f"`{' '.join(path) or 'vietquant'}` has no command {token!r}"
            parser = sub.choices[token]
            path.append(token)
        index += 1
    return None


@pytest.fixture(scope="module")
def parser() -> argparse.ArgumentParser:
    return build_parser()


def test_the_extraction_finds_the_documented_commands() -> None:
    found = {path: commands_in(path) for path in FILES}
    assert sum(len(v) for v in found.values()) > 400
    assert len([p for p, v in found.items() if v]) > 40


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_documented_commands_exist(parser: argparse.ArgumentParser, path: Path) -> None:
    problems = []
    for line_no, argv in commands_in(path):
        reason = check(parser, argv)
        if reason:
            problems.append(
                f"{path.relative_to(ROOT)}:{line_no}: vietquant {' '.join(argv)}: {reason}"
            )
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    ("argv", "ok"),
    [
        (["doctor", "--json"], True),
        (["doctor", "--nope"], False),
        (["live", "record"], False),
        (["feed", "record", "binance", "--symbols", "BTCUSDT", "--out", "x"], True),
        (["feed", "record", "binance", "--nope", "x"], False),
        (["optimize", "--walk-forward", "5,2"], False),
        (["nonsense"], False),
        (["--version"], True),
    ],
)
def test_the_checker_rejects_what_the_parser_rejects(
    parser: argparse.ArgumentParser, argv: list[str], ok: bool
) -> None:
    assert (check(parser, argv) is None) is ok
