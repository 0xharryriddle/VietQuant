"""Run the benchmark suite and write ``results/bench-<mode>.json`` and ``.md``.

    uv run --locked --no-sync python tools/bench/run.py [--quick] [--only SUITE ...]

The suite lives in ``vietquant.fast.speedbench`` (also behind ``vietquant bench``); this script
adds the default report folder next to it.  Numbers depend on the machine; the report records it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from vietquant.cli.bench import write_report
from vietquant.fast.speedbench import SUITES, run_suite, to_markdown

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small sizes, one repeat")
    parser.add_argument("--only", action="append", choices=SUITES, help="suite (repeatable)")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--out", type=Path, default=HERE / "results", help="report folder")
    args = parser.parse_args(argv)
    try:
        report = run_suite(quick=args.quick, only=args.only, repeats=args.repeats)
    except ValueError as exc:
        print(f"bench: error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(to_markdown(report))
    json_path, md_path = write_report(report, args.out)
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
