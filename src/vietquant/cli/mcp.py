"""``vietquant mcp``: serve the guard-railed research harness over MCP (stdio or HTTP)."""

from __future__ import annotations

import argparse


def add_mcp_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``mcp`` on the top-level parser."""
    from vietquant.mcp.server import add_arguments

    mcp = commands.add_parser(
        "mcp",
        help="MCP server for AI agents: every backtest counted in a study, lockbox sealed",
        description=(
            "Serve MCP over stdio (JSON-RPC lines; stdout carries protocol messages only) or, "
            "with --http HOST:PORT, Streamable HTTP at /mcp. Not a sandbox: for trusted use."
        ),
    )
    add_arguments(mcp)


def run_mcp(args: argparse.Namespace) -> int:
    """Run ``vietquant mcp`` until the client closes stdin (or Ctrl-C over HTTP)."""
    from vietquant.mcp.server import run

    return run(args)
