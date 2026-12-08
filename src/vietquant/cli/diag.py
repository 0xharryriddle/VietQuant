"""``vietquant diag``: find the layer or component that is slow or failing.

``run -- <vietquant arguments>`` runs one command in this process with
:mod:`vietquant.diagnostics` switched on and prints the report on stderr when it ends
(``--out FILE`` also writes the JSON).  ``report FILE`` prints a saved report, optionally for
one layer, and ``compare A B`` shows per component what got slower between two saved runs.
Exit codes: ``run`` returns the command's own code; ``report`` and ``compare`` return 0, or 1
when ``compare --fail-on-regression`` finds a regression, and 2 for invalid input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def add_diag_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``diag`` and its subcommands on the top-level parser."""
    top = commands.add_parser(
        "diag",
        help="timings, counters and errors per layer and component",
        description=(
            "Run a command with diagnostics on, read a saved report, or compare two runs. "
            "Components are VietQuant modules; the layer comes from vietquant layers."
        ),
    )
    act = top.add_subparsers(dest="diag_command", required=True)

    p = act.add_parser(
        "run",
        help="run a vietquant command with diagnostics on: diag run -- layers doctor",
        description="Everything after -- is a vietquant command line, run in this process.",
    )
    p.add_argument("--out", type=Path, metavar="FILE", help="also write the JSON report")
    p.add_argument("--top", type=int, default=20, metavar="N", help="components to print")
    p.add_argument("argv", nargs=argparse.REMAINDER, metavar="-- ARGS")

    p = act.add_parser("report", help="print a saved diagnostics file")
    p.add_argument("file", type=Path, metavar="FILE")
    p.add_argument("--top", type=int, default=20, metavar="N")
    p.add_argument("--layer", metavar="LAYER", help="only this layer (or external)")
    p.add_argument("--json", action="store_true")

    p = act.add_parser("compare", help="what got slower between two saved runs")
    p.add_argument("a", type=Path, metavar="A", help="the earlier run")
    p.add_argument("b", type=Path, metavar="B", help="the later run")
    p.add_argument("--top", type=int, default=20, metavar="N")
    p.add_argument("--json", action="store_true")
    p.add_argument(
        "--fail-on-regression",
        type=float,
        metavar="PERCENT",
        help="exit 1 when a component's mean time grew by more than PERCENT or it has more errors",
    )


def run_diag_command(args: argparse.Namespace) -> int:
    """Dispatch a ``diag`` subcommand; invalid input exits 2 with a short message."""
    try:
        return _HANDLERS[args.diag_command](args)
    except (OSError, ValueError) as exc:
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2


def _emit(document: Any) -> None:
    print(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True))


def _run(args: argparse.Namespace) -> int:
    from vietquant import diagnostics

    argv = args.argv[1:] if args.argv[:1] == ["--"] else list(args.argv)
    if not argv:
        raise ValueError("diag run needs a command after --, for example: diag run -- layers list")
    if argv[0] == "diag":
        raise ValueError("diag run cannot wrap another diag command")
    from vietquant.cli.main import main

    was_on = diagnostics.enabled()
    diagnostics.reset()
    diagnostics.enable()
    try:
        with diagnostics.probe("vietquant.cli", f"command {argv[0]}"):
            try:
                code = main(argv)
            except SystemExit as exc:  # argparse errors and explicit exits
                code = exc.code
    finally:
        if not was_on:
            diagnostics.disable()
    data = diagnostics.snapshot()
    print(diagnostics.report(data, top=args.top), file=sys.stderr, end="")
    if args.out:
        diagnostics.dump(args.out, data)
        print(f"diagnostics written to {args.out}", file=sys.stderr)
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


def _report(args: argparse.Namespace) -> int:
    from vietquant import diagnostics, layers

    data = diagnostics.load(args.file)
    if args.layer and args.layer != "external":
        layers.layer(args.layer)  # LayerError is a ValueError: reported as invalid input
    chosen = diagnostics.select(data, layer=args.layer, top=args.top)
    if args.json:
        _emit(chosen)
    else:
        print(diagnostics.report(chosen, top=args.top), end="")
    return 0


def _regressions(rows: list[dict[str, Any]], percent: float) -> list[dict[str, Any]]:
    limit = 1 + percent / 100
    return [
        r
        for r in rows
        if r["errors_delta"] > 0
        or (r["status"] == "both" and r["mean_ratio"] is not None and r["mean_ratio"] > limit)
    ]


def _compare(args: argparse.Namespace) -> int:
    from vietquant import diagnostics

    changes = diagnostics.compare(diagnostics.load(args.a), diagnostics.load(args.b))
    bad = (
        []
        if args.fail_on_regression is None
        else _regressions(changes["components"], args.fail_on_regression)
    )
    if args.json:
        _emit({**changes, "regressions": [(r["component"], r["operation"]) for r in bad]})
    else:
        print(diagnostics.compare_report(changes, top=args.top), end="")
        for row in bad:
            print(
                f"regression: {row['component']} {row['operation']}: mean x"
                f"{row['mean_ratio'] or 0:.2f}, errors {row['errors_a']}->{row['errors_b']}"
            )
    return 1 if bad else 0


_HANDLERS = {"run": _run, "report": _report, "compare": _compare}
