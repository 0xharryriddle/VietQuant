"""``vietquant bench``: measure engine, sweep, order-book, RL and runtime throughput."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def add_bench_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``bench`` on the top-level parser."""
    from vietquant.fast.speedbench import SUITES

    bench = commands.add_parser(
        "bench", help="benchmark the engines (event, vectorised, sweep, book, RL, runtime)"
    )
    bench.add_argument("--quick", action="store_true", help="small sizes, one repeat (seconds)")
    bench.add_argument("--json", action="store_true", help="print the report as JSON")
    bench.add_argument(
        "--only", action="append", choices=SUITES, help="run only this suite (repeatable)"
    )
    bench.add_argument("--repeats", type=int, help="runs per benchmark; the best is reported")
    bench.add_argument("--out", type=Path, help="write bench-<mode>.json and .md into this folder")


def write_report(report: dict, out: Path) -> tuple[Path, Path]:
    """Write ``bench-<mode>.json`` and ``bench-<mode>.md`` into ``out``."""
    from vietquant.fast.speedbench import to_markdown

    out.mkdir(parents=True, exist_ok=True)
    stem = f"bench-{report['mode']}"
    json_path, md_path = out / f"{stem}.json", out / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path


def run_bench(args: argparse.Namespace) -> int:
    """Run the suites; invalid input exits 2 with ``vietquant: error: ...``."""
    from vietquant.fast.speedbench import run_suite, to_markdown

    try:
        report = run_suite(quick=args.quick, only=args.only, repeats=args.repeats)
        paths = write_report(report, args.out) if args.out is not None else ()
    except ValueError as exc:
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2
    except OSError:
        print("vietquant: error: unable to write the report", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        sys.stdout.write(to_markdown(report))
    for path in paths:
        print(f"wrote {path}", file=sys.stderr)
    return 0
