"""Run the code blocks of a lesson the way a student would, in order, in one directory."""

from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

_FENCE = re.compile(r"^```([A-Za-z]*)\n(.*?)^```$", re.DOTALL | re.MULTILINE)


@dataclass
class Block:
    lang: str
    code: str
    start: int  # offset of the fence in the lesson body
    end: int
    expected: str | None = None  # the text of an ``output`` block that follows
    output_span: tuple[int, int] | None = None


def blocks(body: str) -> list[Block]:
    """Code blocks in order; an ``output`` fence attaches to the block before it."""
    found: list[Block] = []
    for match in _FENCE.finditer(body):
        lang, code = match.group(1), match.group(2)
        if lang == "output":
            if not found or found[-1].expected is not None:
                raise AssertionError("an output block must follow one code block")
            found[-1].expected = code
            found[-1].output_span = (match.start(), match.end())
        else:
            found.append(Block(lang, code, match.start(), match.end()))
    return found


def execute(block: Block, namespace: dict, cwd: Path) -> str:
    """stdout of one block: Python runs in ``namespace``, bash lines run vietquant."""
    out = io.StringIO()
    previous = Path.cwd()
    os.chdir(cwd)
    try:
        with contextlib.redirect_stdout(out):
            if block.lang == "python":
                exec(compile(block.code, "<lesson>", "exec"), namespace)  # noqa: S102
            elif block.lang == "bash":
                from vietquant.cli.main import main

                for line in block.code.splitlines():
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    argv = shlex.split(line)
                    if argv[0] != "vietquant":
                        raise AssertionError(f"bash blocks run vietquant only: {line}")
                    code = main(argv[1:])
                    if code != 0:
                        raise AssertionError(f"{line!r} exited {code}")
            else:
                raise AssertionError(f"unknown block language {block.lang!r}")
    finally:
        os.chdir(previous)
    return out.getvalue()
