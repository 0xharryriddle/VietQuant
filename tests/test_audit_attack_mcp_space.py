"""Security audit H3: MCP search spaces and run configs must not reach files or SQL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vietquant.mcp.server import McpServer
from vietquant.mcp.tools import ResearchSession
from vietquant.research.study import Study

SECRET = "TOP-SECRET-MARKER-4711"
LEAK_SQL = "SELECT error(content) FROM read_text('{path}')"


class Harness:
    def __init__(self, tmp_path: Path, roots: tuple[Path, ...] = ()) -> None:
        self.study = Study.open("t", path=tmp_path / "s.db")
        self.session = ResearchSession(self.study, roots=roots)
        self.server = McpServer(self.session)
        self._id = 0

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        message = {
            "jsonrpc": "2.0",
            "id": self._id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        reply = self.server.handle_line(json.dumps(message).encode())
        assert reply is not None and "result" in reply, reply
        return reply["result"]

    def dataset(self) -> str:
        out = self.call("dataset_synthetic", {"seed": 7, "days": 300, "start": "2020-01-01"})
        return out["structuredContent"]["dataset"]

    def search(self, tool: str, handle: str, space: dict[str, Any], **extra: Any) -> dict:
        args = {
            "dataset": handle,
            "strategy": "sma_crossover",
            "params": {"fast": 10, "slow": 40},
            "space": space,
            "sampler": "grid",
            "n_trials": 2,
            **extra,
        }
        if tool == "walk_forward":
            args["splitter"] = {"kind": "rolling", "train": 100, "test": 50}
        return self.call(tool, args)


@pytest.fixture
def world(tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text(SECRET + "\n")
    return Harness(tmp_path), secret


BAD_NAMES = [
    "corporate_actions.path",
    "statuses.path",
    "execution.detail.bars.csv",
    "execution.detail.bars.sql.query",
    "execution.detail.bars.sql.database",
    "detail.bars.parquet",
    "study.path",
    "macro.store",
    "analysis.risk_free.store",
    "data.csv",
    "predictions_file",
    "sweep.param",
]


@pytest.mark.parametrize("tool", ["optimize", "walk_forward"])
@pytest.mark.parametrize("name", BAD_NAMES)
def test_h3_space_names_are_allowlisted(world, tool, name):
    h, _ = world
    result = h.search(tool, h.dataset(), {name: ["/etc/hosts", "x"]})
    assert result["isError"] is True
    assert h.study.n_trials == 0


@pytest.mark.parametrize("tool", ["optimize", "walk_forward"])
def test_h3_ordinary_space_still_works(world, tool):
    h, _ = world
    result = h.search(tool, h.dataset(), {"fast": [5, 10], "slow": [30, 40]})
    assert result["isError"] is False, result


def test_h3_guard_blocks_sql_leak_when_applied_late(world):
    """Even a base config smuggling SQL in via the evaluator guard never leaks file text."""
    h, secret = world
    from vietquant.mcp import research_tools

    guard = research_tools.session_guard(h.session)
    spec = {
        "strategy": {"name": "sma_crossover", "params": {}},
        "execution": {"detail": {"bars": {"sql": {"query": LEAK_SQL.format(path=secret)}}}},
    }
    with pytest.raises(Exception) as info:
        guard(spec)
    assert SECRET not in str(info.value)


def test_h3_backtest_rejects_detail_bars_sql(world):
    h, secret = world
    result = h.call(
        "backtest",
        {
            "dataset": h.dataset(),
            "strategy": "sma_crossover",
            "params": {"fast": 5, "slow": 20},
            "execution": {"detail": {"bars": {"sql": {"query": LEAK_SQL.format(path=secret)}}}},
        },
    )
    assert result["isError"] is True
    assert SECRET not in json.dumps(result)


def test_h3_root_contains_csv_in_run_config(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "out.csv"
    outside.write_text("x\n")
    h = Harness(tmp_path, roots=(root,))
    result = h.call(
        "backtest",
        {
            "dataset": h.dataset(),
            "strategy": "sma_crossover",
            "params": {"fast": 5, "slow": 20},
            "execution": {"detail": {"bars": {"csv": str(outside)}}},
        },
    )
    assert result["isError"] is True


def test_h3_module_docstring_claim_is_true():
    from vietquant.mcp import tools

    assert "Nothing here reads files outside the allowed roots" not in (tools.__doc__ or "")
