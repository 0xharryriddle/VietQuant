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


def _signed(value: Any) -> str:
    return "-" if value is None else f"{value:+.3f}"


def _verdict(record: dict[str, Any]) -> str:
    """``caught``, ``n/a`` or ``missed (direction)``."""
    verdict, direction = record["verdict"], record.get("direction")
    if verdict == "missed" and direction:
        return f"missed ({direction.replace('_', ' ')})"
    return str(verdict)


def to_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=False, allow_nan=False)


def to_markdown(report: dict[str, Any]) -> str:
    """One row per trap: the graded verdict and its direction, the graded metric against the
    oracle, the signed difference, the naive path, and the opt-in settings the run used."""
    lines = [
        f"Trap Bench: {report['framework']} {report['version']} ({report['date']}), "
        f"profile {report['profile']}, grading {report['grading']}",
        "",
        "| trap | verdict | graded metric | VietQuant | oracle | VietQuant - oracle "
        "| naive (inflated) | naive verdict | opt-in settings |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in report["traps"]:
        opt_in = ", ".join(f"`{g}`" for g in r["opt_in"]) or "-"
        lines.append(
            f"| `{r['trap']}` | **{_verdict(r)}** | {r['primary']} | {_fmt(r['metric'])} | "
            f"{_fmt(r['truth'])} | {_signed(r['signed_delta'])} | {_fmt(r['inflated'])} | "
            f"{r['naive_verdict']} | {opt_in} |"
        )
    s = report["summary"]
    missed = ", ".join(f"{n} {d.replace('_', ' ')}" for d, n in s["missed"].items() if n)
    lines += [
        "",
        f"VietQuant caught {s['caught']}/{s['total']} (profile {report['profile']}); "
        f"missed {sum(s['missed'].values())}" + (f" ({missed})" if missed else "") + "; "
        f"n/a {s['not_applicable']}. The naive path missed {s['naive_missed']}/{s['total']}.",
    ]
    if s["null_within_tolerance"]:
        traps = ", ".join(f"`{t}`" for t in s["null_within_tolerance"])
        lines.append(
            f"A book that never trades also lands within tolerance on {traps}: there the verdict "
            "rests on the trade count and the refusals the run records, not on the graded metric."
        )
    lines += ["", f"Scope: {report['scope']}"]
    return "\n".join(lines)
