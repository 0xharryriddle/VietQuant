"""What an AI agent sees through ``vietquant mcp``: one scripted MCP session over stdio.

Starts the real server as a subprocess (the transport Claude Code, Codex and Claude Desktop use),
then does what an agent would: load a synthetic dataset, run one backtest, read the run's
tables as resources, ask for charts as PNG images and read the study report.  Everything is
synthetic and seeded, so the output is the same on every machine; nothing touches the network.

    python examples/agents/mcp_session.py OUT_DIR

writes ``equity.png``, ``monthly.png``, ``prices.png`` and ``drawdown.png`` to ``OUT_DIR`` and
prints one line per step.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


class StdioClient:
    """A minimal MCP client: one JSON-RPC message per line on the server's stdin/stdout."""

    def __init__(self, *args: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "vietquant.mcp", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.next_id = 0

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.next_id += 1
        self._send({"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params or {}})
        reply = json.loads(self.proc.stdout.readline())
        if "error" in reply:
            raise RuntimeError(f"{method}: {reply['error']['message']}")
        return reply["result"]

    def notify(self, method: str) -> None:
        self._send({"jsonrpc": "2.0", "method": method})

    def call(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self.request("tools/call", {"name": tool, "arguments": arguments})
        if result["isError"]:
            raise RuntimeError(f"{tool}: {result['content'][0]['text']}")
        return result

    def read(self, uri: str) -> dict[str, Any]:
        return self.request("resources/read", {"uri": uri})["contents"][0]

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=30)

    def _send(self, message: dict[str, Any]) -> None:
        self.proc.stdin.write(json.dumps(message).encode() + b"\n")
        self.proc.stdin.flush()


def run(out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        client = StdioClient(
            "--study", "agent-demo", "--db", str(Path(tmp) / "study.sqlite"),
            "--max-trials", "20", "--seal", "2021-01-01",
        )  # fmt: skip
        try:
            init = client.request(
                "initialize",
                {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "d"}},
            )
            client.notify("notifications/initialized")
            tools = client.request("tools/list")["tools"]
            lines.append(f"protocol {init['protocolVersion']}, {len(tools)} tools")

            ds = client.call("dataset_synthetic", {"seed": 7, "days": 600, "start": "2019-06-01"})
            ds = ds["structuredContent"]
            lines.append(
                f"dataset {ds['dataset']}: {ds['symbols']}, research view ends "
                f"{ds['period']['end'][:10]} ({ds['period']['bars']} bars)"
            )

            run = client.call(
                "backtest",
                {
                    "dataset": ds["dataset"],
                    "strategy": "sma_crossover",
                    "params": {"fast": 10, "slow": 40},
                    "costs": {"commission_bps": "5"},
                },
            )
            perf = run["structuredContent"]["metrics"]["performance"]
            trial = run["structuredContent"]["evidence"]["trial_id"]
            links = [c["uri"] for c in run["content"] if c["type"] == "resource_link"]
            lines.append(
                f"backtest trial {trial}: total return {perf['total_return']:.2%}, "
                f"Sharpe {perf['sharpe']:.2f}, max drawdown {perf['max_drawdown']:.2%}"
            )
            lines.append(f"resource links: {', '.join(links)}")

            equity = client.read(f"vietquant://runs/{trial}/equity.csv")["text"].splitlines()
            lines.append(f"equity.csv: {len(equity) - 1} rows, columns {equity[0]}")

            for name, args in (
                ("equity", {"source": "run", "name": "equity"}),
                ("monthly", {"source": "run", "name": "monthly"}),
                ("prices", {"source": "dataset", "dataset": ds["dataset"], "name": "prices"}),
            ):
                chart = client.call("chart", args)
                image = next(c for c in chart["content"] if c["type"] == "image")
                (out / f"{name}.png").write_bytes(base64.b64decode(image["data"]))
                alt = ". ".join(chart["structuredContent"]["alt"].split(". ")[:2])
                lines.append(f"chart {name}: {image['mimeType']}; {alt.rstrip('.')}.")

            drawdown = client.read(f"vietquant://runs/{trial}/charts/drawdown.png")
            (out / "drawdown.png").write_bytes(base64.b64decode(drawdown["blob"]))
            lines.append(f"resource drawdown.png: {drawdown['mimeType']}")

            report = json.loads(client.read("vietquant://study/report.json")["text"])
            lines.append(f"study: {report['n_trials']} trial(s), verdict {report['verdict']}")
        finally:
            client.close()
    return lines


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python examples/agents/mcp_session.py OUT_DIR")
    for line in run(Path(sys.argv[1])):
        print(line)
