"""Benchmark modules of the evaluation suite and the helpers they share.

Each module (``numeric``, ``knowledge``, ``nlp``, ``agentic``, ``builtin``) exports ``SPECS`` and
``ADAPTERS`` (see :mod:`vietquant.evals.registry`).  This package only holds what several of them
use: Markdown tables, the answer-format system prompts and :func:`oracle_response`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from vietquant.evals.core import EvalItem, Target

__all__ = [
    "SYSTEM_CHOICE",
    "SYSTEM_NUMBER",
    "SYSTEM_SHORT",
    "markdown_table",
    "oracle_response",
]

_COMMON = (
    "Use only the information given. Work step by step, then end with one line that starts "
    "with 'Final answer:' followed by "
)
SYSTEM_NUMBER = (
    "You are a careful financial analyst. "
    + _COMMON
    + "only the answer: a number in the units of the question (a percentage may be written with "
    "or without the % sign), or yes / no for a comparison."
)
SYSTEM_SHORT = (
    "You are a careful financial analyst. "
    + _COMMON
    + "only the answer: a number, or the exact words from the document, or a list of them "
    "separated by semicolons."
)
SYSTEM_CHOICE = (
    "You are a careful finance expert. Think it through, then end with one line that starts "
    "with 'Final answer:' followed by only the letter of the correct option."
)


def markdown_table(rows: Sequence[Sequence[Any]]) -> str:
    """``rows`` (first row = header) as a Markdown pipe table; cells are flattened to one line."""
    if not rows:
        return ""
    width = max(len(r) for r in rows)

    def cell(value: Any) -> str:
        return " ".join(str(value).replace("|", "\\|").split())

    lines = []
    for index, row in enumerate(rows):
        cells = [cell(v) for v in row] + [""] * (width - len(row))
        lines.append("| " + " | ".join(cells) + " |")
        if index == 0:
            lines.append("|" + " --- |" * width)
    return "\n".join(lines)


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, (list, tuple)) and value else value


def oracle_response(item: EvalItem) -> str:
    """A response that its own target grades as correct: ``Final answer: <reference>``.

    ``answer`` targets use the language's prefix and the Evalbench rendering of the key; the
    ``program`` scorer gets the reference program kept in ``target.meta["program"]``.
    """
    target: Target = item.target
    if target.scorer == "answer":
        from vietquant.evalbench.tasks import format_answer
        from vietquant.training.records import Answer

        return format_answer(Answer.from_dict(target.value), item.lang)
    if target.scorer == "program":
        return f"Final answer: {target.meta['program']}"
    value = _first(target.value)
    if isinstance(value, bool):
        text = "yes" if value else "no"
    elif isinstance(value, (int, float)):
        text = format(Decimal(f"{value:.12g}"), "f")  # no exponent: 1e-05 -> 0.00001
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    return f"Final answer: {text}"
