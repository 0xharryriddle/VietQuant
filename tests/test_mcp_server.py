"""MCP server: protocol, guard rails (budget, seal, lockbox, roots) over a real subprocess."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from vietquant.mcp.schema import validate

SEAL = "2020-06-01"


class Client:
    """Spawn ``python -m vietquant.mcp`` and talk JSON-RPC lines to it."""

    def __init__(self, *args: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "vietquant.mcp", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.raw: list[bytes] = []
        self._id = 0

    def send_raw(self, line: bytes) -> dict[str, Any]:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(line + b"\n")
        self.proc.stdin.flush()
        out = self.proc.stdout.readline()
        self.raw.append(out)
        return json.loads(out)

    def request(self, method: str, params: Any = None) -> dict[str, Any]:
        self._id += 1
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            message["params"] = params
        return self.send_raw(json.dumps(message).encode())

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        reply = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        assert "error" not in reply, reply
        return reply["result"]

    def ok(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self.call(name, arguments)
        assert result["isError"] is False, result
        return result["structuredContent"]

    def handshake(self) -> dict[str, Any]:
        reply = self.request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t"}},
        )
        assert self.proc.stdin
        self.proc.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        self.proc.stdin.flush()
        return reply

    def close(self) -> str:
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr
        self.proc.stdin.close()
        self.proc.wait(timeout=30)
        self.raw.extend(self.proc.stdout.read().splitlines(keepends=True))
        return self.proc.stderr.read().decode()


@pytest.fixture
def spawn(tmp_path: Path):
    clients: list[Client] = []

    def make(*extra: str, study: str = "demo") -> Client:
        client = Client("--study", study, "--db", str(tmp_path / "s.db"), *extra)
        clients.append(client)
        client.handshake()
        return client

    yield make
    for client in clients:
        if client.proc.poll() is None:
            client.proc.kill()
        for stream in (client.proc.stdin, client.proc.stdout, client.proc.stderr):
            if stream:
                stream.close()


def _bt(handle: str, fast: int = 10, **extra: Any) -> dict[str, Any]:
    return {
        "dataset": handle,
        "strategy": "sma_crossover",
        "params": {"fast": fast, "slow": 40},
        **extra,
    }


def _synthetic(client: Client, **extra: Any) -> dict[str, Any]:
    return client.ok("dataset_synthetic", {"seed": 7, "days": 400, "start": "2020-01-01", **extra})


def test_initialize_and_tools_list(spawn) -> None:
    client = spawn()
    init = client.request(
        "initialize",
        {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "t"}},
    )["result"]
    assert init["protocolVersion"] == "2024-11-05"
    assert init["capabilities"]["tools"] == {"listChanged": False}
    assert init["serverInfo"]["name"] == "vietquant"
    newer = client.request(
        "initialize",
        {"protocolVersion": "2099-01-01", "capabilities": {}, "clientInfo": {"name": "t"}},
    )["result"]
    assert newer["protocolVersion"] == "2025-11-25"
    assert client.request("ping")["result"] == {}
    tools = client.request("tools/list")["result"]["tools"]
    names = {t["name"] for t in tools}
    assert names == {
        "markets",
        "strategies",
        "dataset_synthetic",
        "dataset_load_csv",
        "backtest",
        "study_report",
        "lockbox_open",
        "budget",
        "optimize",
        "walk_forward",
        "factor_eval",
        "factor_mine",
        "audit_lookahead",
        "labels",
        "portfolio_optimize",
        "analytics",
        "runs",
        "run_table",
        "dataset_bars",
        "dataset_stats",
        "macro_providers",
        "macro_concepts",
        "macro_regions",
        "macro_search",
        "macro_series",
        "macro_world",
        "macro_fetch",
        "chart",
        "dashboard",
        "fund_run",
        "video_brief_schema",
        "video_guide",
        "video_analyze",
        "video_plan",
        "video_check",
        "video_frame",
        "ask_plan",
        "ask_run",
        "recipes_list",
        "recipe_run",
        "card_verify",
        "evals_list",
        "evals_info",
        "evals_items",
        "evals_score",
        "training_reward",
        "evals_compare",
    }
    for tool in tools:
        assert tool["description"]
        for schema in (tool["inputSchema"], tool.get("outputSchema", {"type": "object"})):
            assert schema["type"] == "object"
            assert isinstance(schema.get("properties", {}), dict)
            assert set(schema.get("required", [])) <= set(schema.get("properties", {}))
    # the validator accepts a good call and names the first violation of a bad one
    schema = next(t for t in tools if t["name"] == "backtest")["inputSchema"]
    assert validate({"dataset": "x", "strategy": "y"}, schema) is None
    assert "unknown property" in (validate({"dataset": "x", "strategy": "y", "z": 1}, schema) or "")


def test_agent_backtests_are_counted(spawn) -> None:
    client = spawn()
    assert client.ok("markets")["markets"]
    strategies = client.ok("strategies")["strategies"]
    assert "sma_crossover" in strategies
    dataset = _synthetic(client)
    handle = dataset["dataset"]
    assert dataset["research_view"] is False and dataset["period"]["bars"] == 400
    n = 4
    last = None
    for i in range(n):
        last = client.ok("backtest", _bt(handle, fast=5 + i, costs={"commission_bps": "5"}))
        assert last["evidence"]["n_trials"] == i + 1
    assert last is not None
    evidence = last["evidence"]
    assert evidence["research_view"] is False
    assert len(evidence["config_hash"]) == 64 and len(evidence["result_sha256"]) == 64
    assert (
        evidence["study"] == "demo" and evidence["data_fingerprint"] == dataset["data_fingerprint"]
    )
    assert "performance" in last["metrics"]
    report = client.ok("study_report")
    assert report["n_trials"] == n
    assert report["by_source"] == {"agent": n}
    # the same config reproduces the same result hash
    again = client.ok("backtest", _bt(handle, fast=5))
    first_again = client.ok("backtest", _bt(handle, fast=5))
    assert again["evidence"]["result_sha256"] == first_again["evidence"]["result_sha256"]
    assert again["evidence"]["config_hash"] == first_again["evidence"]["config_hash"]
    assert client.ok("budget")["n_trials"] == n + 2
    stderr = client.close()
    assert "serving study" in stderr
    for line in client.raw:
        message = json.loads(line)
        assert message["jsonrpc"] == "2.0" and ("result" in message or "error" in message)


def test_budget_exhaustion(spawn) -> None:
    client = spawn("--max-trials", "2")
    handle = _synthetic(client)["dataset"]
    client.ok("backtest", _bt(handle, 5))
    client.ok("backtest", _bt(handle, 6))
    state = client.ok("budget")
    assert state["remaining"] == 0 and state["exhausted"] is True
    refused = client.call("backtest", _bt(handle, 7))
    assert refused["isError"] is True
    assert "trial budget exhausted" in refused["content"][0]["text"]
    assert client.ok("study_report")["n_trials"] == 2


def test_seal_hides_lockbox_and_lockbox_opens_once(spawn) -> None:
    client = spawn("--seal", SEAL)
    dataset = _synthetic(client)
    seal_ns = int(datetime.fromisoformat(SEAL).replace(tzinfo=UTC).timestamp() * 1e9)
    assert dataset["research_view"] is True and dataset["period"]["end_ns"] < seal_ns
    handle = dataset["dataset"]
    for fast in (5, 8, 12):
        result = client.ok("backtest", _bt(handle, fast))
        assert result["evidence"]["research_view"] is True
        assert result["period"]["end_ns"] < seal_ns
        assert result["period"]["end"] < SEAL
    first = client.ok("lockbox_open", _bt(handle, 8))
    assert first["contaminated"] is False
    assert first["config_previously_researched"] is True
    assert first["lockbox"]["n_obs"] > 10
    second = client.call("lockbox_open", _bt(handle, 8))
    assert second["isError"] is True and "already opened" in second["content"][0]["text"]
    forced = client.call("lockbox_open", {**_bt(handle, 8), "force": True})
    assert forced["isError"] is True
    report = client.ok("study_report")
    assert report["lockbox"]["opened"] == 1 and not report["lockbox"]["contaminated"]
    assert report["n_trials"] == 3  # opening the lockbox is not a research trial


def test_lockbox_needs_seal(spawn) -> None:
    client = spawn()
    handle = _synthetic(client)["dataset"]
    result = client.call("lockbox_open", _bt(handle))
    assert result["isError"] is True and "--seal" in result["content"][0]["text"]


def test_protocol_errors(spawn) -> None:
    client = spawn()
    assert client.send_raw(b"{not json")["error"]["code"] == -32700
    assert client.send_raw(b"[1,2]")["error"]["code"] == -32600
    assert client.send_raw(b'{"jsonrpc":"2.0","id":1}')["error"]["code"] == -32600
    assert client.request("nope/method")["error"]["code"] == -32601
    assert client.request("tools/call", {"arguments": {}})["error"]["code"] == -32602
    assert client.request("tools/call", {"name": "nope"})["error"]["code"] == -32602
    assert (
        client.request("tools/call", {"name": "budget", "arguments": []})["error"]["code"] == -32602
    )
    assert client.request("initialize", {"capabilities": {}})["error"]["code"] == -32602
    assert (
        client.send_raw(b'{"jsonrpc":"2.0","id":9,"method":"tools/list","params":[]}')["error"][
            "code"
        ]
        == -32602
    )
    # argument-level problems are tool errors, not protocol errors
    bad = client.call("backtest", {"dataset": "ds_missing"})
    assert bad["isError"] is True and "invalid arguments" in bad["content"][0]["text"]
    unknown = client.call("backtest", _bt("ds_missing"))
    assert unknown["isError"] is True and "unknown dataset" in unknown["content"][0]["text"]
    # an oversized line is refused and the stream recovers
    huge = client.send_raw(b"x" * ((1 << 20) + 10))
    assert huge["error"]["code"] == -32600
    assert client.request("ping")["result"] == {}


def test_file_roots(spawn, tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside.csv"
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for day in range(1, 41):
        px = 10 + day * 0.1
        rows.append(
            f"AAA,2020-02-{day:02d}T00:00:00Z,{px},{px + 1},{px - 1},{px},1000"
            if day <= 28
            else f"AAA,2020-03-{day - 28:02d}T00:00:00Z,{px},{px + 1},{px - 1},{px},1000"
        )
    (root / "bars.csv").write_text("\n".join(rows) + "\n")
    outside.write_text("\n".join(rows) + "\n")

    closed = spawn(study="closed")
    refused = closed.call("dataset_load_csv", {"path": str(root / "bars.csv")})
    assert refused["isError"] is True and "--root" in refused["content"][0]["text"]

    client = spawn("--root", str(root), study="open")
    loaded = client.ok("dataset_load_csv", {"path": "bars.csv"})
    assert loaded["symbols"] == ["AAA"] and loaded["period"]["bars"] == 40
    for path in (str(outside), "../outside.csv", "/etc/hosts"):
        result = client.call("dataset_load_csv", {"path": path})
        assert result["isError"] is True, path
        assert "allowed root" in result["content"][0]["text"]
    (root / "link.csv").symlink_to(outside)
    assert client.call("dataset_load_csv", {"path": "link.csv"})["isError"] is True
    # strategy params may not smuggle file reads
    result = client.call(
        "backtest",
        {
            "dataset": loaded["dataset"],
            "strategy": "ml_signal",
            "params": {"predictions_file": "/etc/hosts"},
        },
    )
    assert result["isError"] is True and "file" in result["content"][0]["text"]


def test_loading_other_bars_never_rebinds_a_handle(spawn, tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    for name, close, volume in (("bar0.csv", 12, 34), ("bar1.csv", 123, 4)):
        (root / name).write_text(
            "symbol,timestamp,open,high,low,close,volume\n"
            f"A,2024-01-01T00:00:00Z,100,200,1,{close},{volume}\n"
        )
    client = spawn("--root", str(root))

    def close_and_volume(handle: str) -> list[str]:
        return client.ok("dataset_bars", {"dataset": handle})["rows"][0][5:]

    first = client.ok("dataset_load_csv", {"path": "bar0.csv"})
    assert close_and_volume(first["dataset"]) == ["12", "34"]
    second = client.ok("dataset_load_csv", {"path": "bar1.csv"})
    assert second["dataset"] != first["dataset"]
    assert close_and_volume(first["dataset"]) == ["12", "34"]
    assert close_and_volume(second["dataset"]) == ["123", "4"]
    assert client.ok("dataset_load_csv", {"path": "bar0.csv"}) == first


def test_stdout_only_protocol_and_clean_eof(spawn) -> None:
    client = spawn()
    client.ok("budget")
    stderr = client.close()
    assert client.proc.returncode == 0
    assert "Traceback" not in stderr
    assert client.raw and all(json.loads(line)["jsonrpc"] == "2.0" for line in client.raw)


def test_startup_errors(tmp_path: Path) -> None:
    for args in (["--max-trials", "0"], ["--seal", "not-a-date"], ["--root", str(tmp_path / "x")]):
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "vietquant.mcp",
                "--study",
                "s",
                "--db",
                str(tmp_path / "e.db"),
                *args,
            ],
            input=b"",
            capture_output=True,
            timeout=60,
        )
        assert done.returncode == 2 and done.stdout == b""
