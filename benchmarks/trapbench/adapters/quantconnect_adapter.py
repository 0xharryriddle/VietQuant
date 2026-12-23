"""QuantConnect MCP server: documented only (cloud service, not run)."""

from __future__ import annotations

from . import _common as c

FRAMEWORK = "quantconnect-mcp"
DOCS = "https://www.quantconnect.com/docs/v2/ai-assistance/mcp-server/key-concepts"
VERSION = "docs read 2026-11-26"
ONLY = ("agent_search",)


def run(trap_id: str, trap: c.TrapDir) -> dict:
    if trap_id == "agent_search":
        return c.record(
            FRAMEWORK,
            trap_id,
            trap,
            mode="documented",
            version=VERSION,
            verdict="n/a",
            remarks=[
                f"Per {DOCS}: the tool list has create_backtest, create_optimization, "
                "read_backtest, list_backtests and so on, but no study or trial ledger, no trial "
                "budget, no deflated-significance report and no lockbox tool. Every call returns "
                "its own statistics; the number of attempts is not counted or reported. "
                "(Read from the documented tool list; not run, the server needs a paid agent node. "
                "A documented cell is n/a, not a measured miss. QuantConnect's cloud has a "
                "backtest counter and an organisation-level out-of-sample period, which this MCP "
                "cell does not cover.)"
            ],
        )
    return c.not_applicable(
        FRAMEWORK,
        trap_id,
        trap,
        "Only the agent_search trap concerns the MCP server.",
        version=VERSION,
    )
