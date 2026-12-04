"""Server-side tool filtering: --toolsets, --read-only, VIETQUANT_MCP_TOOLSETS."""

from __future__ import annotations

import argparse
import io
import json
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from vietquant.mcp.server import McpServer, add_arguments, run
from vietquant.mcp.tools import TOOLSETS, ResearchSession, parse_toolsets, toolset_of
from vietquant.research.study import Study


def _session(tmp_path: Path) -> ResearchSession:
    return ResearchSession(Study.open("ts", path=tmp_path / "s.db"))


def _names(session: ResearchSession) -> set[str]:
    return set(session.tools)


def test_every_tool_is_in_exactly_one_toolset(tmp_path: Path) -> None:
    for name in _session(tmp_path).tools:
        owners = [
            ts for ts, pats in TOOLSETS.items() if any(fnmatchcase(name, pat) for pat in pats)
        ]
        assert len(owners) == 1, f"tool {name!r} owners: {owners}"


def test_toolset_filter(tmp_path: Path) -> None:
    full = _session(tmp_path)
    everything = _names(full)
    full.restrict(["core", "charts"])
    names = _names(full)
    assert names == {n for n in everything if toolset_of(n) in {"core", "charts"}}
    assert {"backtest", "chart", "lockbox_open"} <= names
    assert "optimize" not in names and "macro_search" not in names


def test_all_by_default(tmp_path: Path) -> None:
    session = _session(tmp_path)
    before = _names(session)
    session.restrict(None)
    assert _names(session) == before


def test_read_only_filter(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.restrict(None, read_only=True)
    assert session.tools
    assert all(t.annotations["readOnlyHint"] is True for t in session.tools.values())
    assert not {"lockbox_open", "backtest", "macro_fetch"} & _names(session)
    assert {"markets", "budget", "study_report"} <= _names(session)


def test_hidden_tool_is_unknown_over_protocol(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.restrict(["data"])
    server = McpServer(session)
    listed = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert {t["name"] for t in listed["result"]["tools"]} == _names(session)
    call = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "backtest", "arguments": {}},
        }
    )
    assert "error" in call and "backtest" in call["error"]["message"]


def test_parse_unknown_lists_valid_names() -> None:
    names = "core, research, data, macro, charts, fund, video, ask, evals"
    with pytest.raises(Exception, match=f"valid toolsets: {names}"):
        parse_toolsets("core,bogus")
    assert parse_toolsets("core, macro") == ["core", "macro"]


def _args(tmp_path: Path, *extra: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return parser.parse_args(["--study", "ts", "--db", str(tmp_path / "s.db"), *extra])


def _serve_tools(args: argparse.Namespace) -> set[str]:
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
    out = io.BytesIO()
    assert run(args, io.BytesIO(request.encode()), out) == 0
    reply = json.loads(out.getvalue().splitlines()[0])
    return {t["name"] for t in reply["result"]["tools"]}


def test_cli_toolsets_and_env_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIETQUANT_MCP_TOOLSETS", raising=False)
    via_flag = _serve_tools(_args(tmp_path, "--toolsets", "charts"))
    assert via_flag == {"chart", "dashboard"}
    monkeypatch.setenv("VIETQUANT_MCP_TOOLSETS", "charts")
    assert _serve_tools(_args(tmp_path)) == via_flag
    monkeypatch.setenv("VIETQUANT_MCP_TOOLSETS", "core")
    assert _serve_tools(_args(tmp_path, "--toolsets", "charts")) == via_flag  # flag wins


def test_cli_unknown_toolset_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(_args(tmp_path, "--toolsets", "nope")) == 2
    assert "valid toolsets" in capsys.readouterr().err


def test_cli_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIETQUANT_MCP_TOOLSETS", raising=False)
    names = _serve_tools(_args(tmp_path, "--read-only"))
    assert "backtest" not in names and "lockbox_open" not in names and "budget" in names
