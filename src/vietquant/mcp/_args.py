"""Command-line options of the MCP server, declared without importing the server.

``vietquant mcp`` builds its parser from this module, so ``vietquant --help`` does not pull in
the tool registry.  Shared by ``vietquant mcp`` and ``python -m vietquant.mcp``.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Options shared by ``vietquant mcp`` and ``python -m vietquant.mcp``."""
    parser.add_argument("--study", required=True, help="study name; every backtest is a trial")
    parser.add_argument("--db", type=Path, help="study database path (default: experiment store)")
    parser.add_argument("--hypothesis", default="", help="hypothesis stored with a new study")
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        type=Path,
        metavar="DIR",
        help="directory bars CSVs may be loaded from (repeatable; default: file loading off)",
    )
    parser.add_argument("--max-trials", type=int, metavar="N", help="study-wide trial budget")
    parser.add_argument("--seal", metavar="YYYY-MM-DD", help="hide bars from this date (lockbox)")
    parser.add_argument(
        "--http",
        metavar="HOST:PORT",
        help="serve Streamable HTTP at /mcp instead of stdio (port 0: pick a free one)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="URL",
        help="extra Origin accepted over HTTP (repeatable; default: loopback origins only)",
    )
    parser.add_argument(
        "--token-env",
        metavar="NAME",
        help="env var holding a bearer token HTTP clients must send (required off loopback)",
    )
    parser.add_argument(
        "--macro-store",
        type=Path,
        metavar="PATH",
        help="point-in-time macro store (default: $VIETQUANT_MACRO if set, else none)",
    )
    parser.add_argument(
        "--allow-network", action="store_true", help="let macro tools contact data providers"
    )
    parser.add_argument(
        "--max-runs", type=int, default=32, metavar="N", help="backtest runs kept in memory"
    )
    parser.add_argument(
        "--toolsets",
        metavar="A,B",
        help="expose only these tool groups; an unknown name lists the valid ones "
        "(default: all; env VIETQUANT_MCP_TOOLSETS)",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="expose only tools annotated readOnlyHint=true",
    )
