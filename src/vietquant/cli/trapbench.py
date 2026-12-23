"""``vietquant trapbench …``: run the Trap Bench on VietQuant or export its worlds."""

from __future__ import annotations

import argparse
import json
import sys


def add_trapbench_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``trapbench`` and its subcommands on the top-level parser."""
    from vietquant.trapbench.grading import PROFILES
    from vietquant.trapbench.traps import TRAP_IDS

    bench = commands.add_parser(
        "trapbench",
        help="Trap Bench: is the reported result realistic when the researcher walks into a trap?",
        description=(
            f"{len(TRAP_IDS)} seeded synthetic worlds, each with a reference simulator (the "
            "oracle) implemented separately from the engine by the same author. 'run' grades "
            "VietQuant (and a naive baseline that falls into each trap); a miss says whether it "
            "is inflated or conservative; 'export' writes the trap directories that other "
            "frameworks are graded on (see benchmarks/trapbench/); 'robustness' repeats every "
            "trap over a seed range."
        ),
    )
    actions = bench.add_subparsers(dest="trapbench_command", required=True)

    run = actions.add_parser("run", help="run VietQuant and the naive baseline on the traps")
    run.add_argument("--json", action="store_true", help="print the full JSON report")
    run.add_argument(
        "--trap",
        action="append",
        default=[],
        choices=TRAP_IDS,
        metavar="ID",
        help=f"trap to run (repeatable; default all of {', '.join(TRAP_IDS)})",
    )
    run.add_argument("--seed", type=int, help="override every trap's default world seed")
    run.add_argument(
        "--profile",
        choices=PROFILES,
        default="guarded",
        help="guarded (default): the trap's opt-in VietQuant settings on, as published; "
        "default: those settings left at their defaults (markets, universe, margin, study, "
        "audit, trial budget); exits 1 when a trap is not caught",
    )

    export = actions.add_parser("export", help="write bars.csv, task.json and truth.json per trap")
    export.add_argument("directory", metavar="DIR")
    export.add_argument("--trap", action="append", default=[], choices=TRAP_IDS, metavar="ID")
    export.add_argument("--seed", type=int, help="override every trap's default world seed")

    robust = actions.add_parser(
        "robustness", help="run every trap over a seed range (VietQuant caught on every seed?)"
    )
    robust.add_argument("--seeds", default="1-20", help="seed range or list, e.g. 1-20 or 1,5,9")
    robust.add_argument("--trap", action="append", default=[], choices=TRAP_IDS, metavar="ID")
    robust.add_argument("--json", action="store_true", help="print the full JSON report")


def _robustness(args: argparse.Namespace) -> int:
    from vietquant.trapbench.runner import parse_seeds, robustness, robustness_markdown

    try:
        report = robustness(parse_seeds(args.seeds), args.trap or None)
    except (ImportError, ValueError) as exc:
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else robustness_markdown(report))
    return 0 if all(r["caught"] == r["seeds"] for r in report["traps"]) else 1


def run_trapbench(args: argparse.Namespace) -> int:
    """Dispatch a trapbench subcommand.  ``run`` and ``robustness`` exit 1 on a missed trap."""
    if args.trapbench_command == "export":
        from vietquant.trapbench import export_all

        for path in export_all(args.directory, args.trap or None, args.seed):
            print(path)
        return 0
    if args.trapbench_command == "robustness":
        return _robustness(args)
    from vietquant.trapbench.report import to_json, to_markdown
    from vietquant.trapbench.runner import run_all

    try:
        report = run_all(args.trap or None, args.seed, args.profile)
    except ImportError as exc:
        hint = " (the search trap needs the 'fast' extra)" if exc.name == "numpy" else ""
        print(f"vietquant: error: {exc}{hint}", file=sys.stderr)
        return 2
    print(to_json(report) if args.json else to_markdown(report))
    summary = report["summary"]
    return 0 if summary["caught"] == summary["total"] else 1
