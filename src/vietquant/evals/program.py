"""The ``program`` scorer: the model writes a FinQA DSL program and VietQuant executes it.

A program is a comma-separated list of steps ``op(arg1, arg2)`` over the operations of the FinQA
paper (Chen et al., 2021): ``add subtract multiply divide exp greater table_max table_min table_sum
table_average``.  An argument is a number (``1,234``, ``5%`` = 0.05, ``const_100``, ``const_m1`` =
-1), a reference ``#k`` to the result of step ``k`` (an earlier step), or, for the ``table_*``
operations, the first cell of a table row (the second argument is ``none``).  ``greater`` returns
``"yes"`` or ``"no"``; every other step returns a number.  The result of the last step is graded.

``Target.value`` is the reference: a number (compared like the ``numeric`` scorer, with its
``rel``/``abs_tol`` and ``meta.percent``) or the string ``yes`` / ``no``.  ``Target.meta["table"]``
(a list of rows of strings) is required only for programs that use ``table_*`` operations.
Anything that is not a well-formed program (prose, a bare number, nested calls, an unknown
operation, a forward reference, a division by zero) scores 0 and says why in ``Score.detail``.

Example response: ``Final answer: subtract(5829, 5735), divide(#0, 5735)``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from vietquant.evals.core import (
    EvalError,
    Score,
    Target,
    _close,
    final_text,
    register_scorer,
)

__all__ = ["OPERATIONS", "ProgramError", "parse_program", "run_program"]

OPERATIONS = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "exp",
    "greater",
    "table_max",
    "table_min",
    "table_sum",
    "table_average",
)
_STEP = re.compile(r"\s*([a-z_]+)\s*\(([^()]*)\)\s*")
_REF = re.compile(r"#(\d{1,9})")
_MAX_STEPS = 32
_MAX_ABS = 1e300


class ProgramError(EvalError):
    """The program is malformed or cannot be executed."""


def parse_program(text: str) -> list[tuple[str, str, str]]:
    """The ``(op, arg1, arg2)`` steps of ``text``."""
    body = text.strip().rstrip(".").strip()
    steps: list[tuple[str, str, str]] = []
    pos = 0
    while pos < len(body):
        match = _STEP.match(body, pos)
        if match is None:
            raise ProgramError("not a program: expected op(arg1, arg2) steps")
        op, raw = match.group(1), match.group(2)
        if op not in OPERATIONS:
            raise ProgramError(f"unknown operation {op!r}")
        args = [a.strip() for a in raw.split(",")]
        if len(args) != 2 or not all(args):
            raise ProgramError(f"{op} takes exactly two arguments")
        steps.append((op, args[0], args[1]))
        pos = match.end()
        if pos < len(body):
            if body[pos] != ",":
                raise ProgramError("steps must be separated by commas")
            pos += 1
        if len(steps) > _MAX_STEPS:
            raise ProgramError(f"more than {_MAX_STEPS} steps")
    if not steps:
        raise ProgramError("empty program")
    return steps


def _number(token: str) -> float:
    text = token.replace(",", "").replace("$", "").strip()
    try:
        return float(text)
    except ValueError:
        pass
    if text.endswith("%"):
        try:
            return float(text[:-1]) / 100.0
        except ValueError:
            pass
    if text.startswith("const_"):
        rest = text[len("const_") :]
        try:
            return -1.0 if rest == "m1" else float(rest)
        except ValueError:
            pass
    raise ProgramError(f"{token!r} is not a number")


def _row(table: Sequence[Sequence[Any]] | None, name: str) -> list[float]:
    if not table:
        raise ProgramError("table operations need the item's table")
    for row in table:
        if row and str(row[0]) == name:
            cells = []
            for cell in row[1:]:
                text = str(cell).replace("$", "").strip().split("(")[0].strip()
                cells.append(_number(text))
            if not cells:
                raise ProgramError(f"table row {name!r} has no values")
            return cells
    raise ProgramError(f"no table row named {name!r}")


def run_program(text: str, table: Sequence[Sequence[Any]] | None = None) -> float | str:
    """Execute ``text``; the last step's result (a float, or ``"yes"``/``"no"``)."""
    results: list[float | str] = []
    for op, a, b in parse_program(text):
        if op.startswith("table_"):
            if _REF.fullmatch(a):
                raise ProgramError("table operations take a row name, not a reference")
            cells = _row(table, a)
            value: float | str = {
                "table_max": max,
                "table_min": min,
                "table_sum": sum,
                "table_average": lambda v: sum(v) / len(v),
            }[op](cells)
        else:
            x, y = (_operand(arg, results) for arg in (a, b))
            if op == "add":
                value = x + y
            elif op == "subtract":
                value = x - y
            elif op == "multiply":
                value = x * y
            elif op == "divide":
                if y == 0:
                    raise ProgramError("division by zero")
                value = x / y
            elif op == "exp":
                try:
                    value = x**y
                except (OverflowError, ZeroDivisionError):
                    raise ProgramError("exp overflows") from None
                if isinstance(value, complex):
                    raise ProgramError("exp is not a real number")
            else:  # greater
                value = "yes" if x > y else "no"
        if isinstance(value, float) and not abs(value) < _MAX_ABS:
            raise ProgramError("result is not finite")
        results.append(value)
    return results[-1]


def _operand(token: str, results: list[float | str]) -> float:
    ref = _REF.fullmatch(token)
    if ref is None:
        return _number(token)
    index = int(ref.group(1))
    if index >= len(results):
        raise ProgramError(f"{token} refers to a step that has not run yet")
    value = results[index]
    if isinstance(value, str):
        raise ProgramError(f"{token} is a yes/no result, not a number")
    return value


@register_scorer("program")
def _score_program(target: Target, response: str) -> Score:
    got = final_text(response)
    try:
        result = run_program(got, target.meta.get("table"))
    except ProgramError as exc:
        return Score(0.0, got, detail=str(exc))
    if isinstance(result, str):
        ok = isinstance(target.value, str) and result == target.value.strip().lower()
        return Score(1.0 if ok else 0.0, got, label=result)
    if isinstance(target.value, str) or target.value is None:
        return Score(0.0, got, detail="the reference is yes/no")
    refs = target.value if isinstance(target.value, (list, tuple)) else [target.value]
    ok = any(
        not isinstance(ref, str)
        and math.isfinite(float(ref))
        and _close(result, float(ref), target)
        for ref in refs
    )
    return Score(1.0 if ok else 0.0, got)
