"""Render a trap bench report as JSON or a markdown table."""

from __future__ import annotations

import json
from typing import Any


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return "-" if value is None else str(value)


def to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=False, allow_nan=False)


def to_markdown(report: dict[str, Any]) -> str:
    """One row per trap: verdicts, the graded metric against the oracle, and the naive path."""
    lines = [
        f"Trap Bench: {report['framework']} {report['version']} ({report['date']})",
        "",
        "| trap | verdict | graded metric | VietQuant | oracle truth | naive (inflated) "
        "| naive verdict |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in report["traps"]:
        lines.append(
            f"| `{r['trap']}` | **{r['verdict']}** | {r['primary']} | {_fmt(r['metric'])} | "
            f"{_fmt(r['truth'])} | {_fmt(r['inflated'])} | {r['naive_verdict']} |"
        )
    s = report["summary"]
    lines += [
        "",
        f"VietQuant caught {s['caught']}/{s['total']}; "
        f"the naive path missed {s['naive_missed']}/{s['total']}.",
    ]
    return "\n".join(lines)
