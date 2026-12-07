"""Server-side tool filtering: --toolsets, --read-only, VIETQUANT_MCP_TOOLSETS."""

from __future__ import annotations

import argparse
import io
import json
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from vietquant import layers
from vietquant.mcp.server import McpServer, add_arguments, run
from vietquant.mcp.tools import (
    TOOLSETS,
    ResearchSession,
    Tool,
    ToolError,
    Toolset,
    parse_toolsets,
    toolset_names,
    toolset_of,
    toolsets,
)
from vietquant.plugins import PluginError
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


def _install_demo(session: ResearchSession) -> None:
    session.add_tool(
        Tool(
            "demo_echo",
            "Echo",
            "Return the text it was given.",
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            None,
            lambda args: {"echo": args["text"]},
            annotations={"readOnlyHint": True},
        )
    )


def test_toolsets_slot_lists_exactly_the_built_in_toolsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(layers, "_session", {})
    registry = layers.slot("mcp_toolsets")
    assert registry is toolsets and registry.slot == "mcp_toolsets"
    assert registry.names() == sorted(TOOLSETS)
    assert toolset_names() == tuple(TOOLSETS)
    assert {name: registry.get(name).patterns for name in TOOLSETS} == TOOLSETS
    tools = _session(tmp_path).tools
    assert {toolset_of(name) for name in tools} == set(TOOLSETS)
    assert list(tools) == sorted(tools, key=lambda name: list(TOOLSETS).index(toolset_of(name)))


def test_plugged_in_toolset_is_installed_and_selectable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(layers, "_session", {})
    monkeypatch.delenv("VIETQUANT_MCP_TOOLSETS", raising=False)
    before = _names(_session(tmp_path))
    layers.plug("mcp_toolsets", "demo-kit", Toolset(("demo_*",), _install_demo))
    try:
        session = _session(tmp_path)
        assert _names(session) == before | {"demo_echo"}
        assert toolset_of("demo_echo") == "demo-kit"
        assert parse_toolsets("core,demo-kit") == ["core", "demo-kit"]
        assert _serve_tools(_args(tmp_path, "--toolsets", "demo-kit")) == {"demo_echo"}
        assert "demo_echo" not in _serve_tools(_args(tmp_path, "--toolsets", "charts"))
        session.restrict(["demo-kit"])
        call = McpServer(session).handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "demo_echo", "arguments": {"text": "hi"}},
            }
        )
        assert call["result"]["isError"] is False
        assert json.loads(call["result"]["content"][0]["text"]) == {"echo": "hi"}
    finally:
        layers.unplug("mcp_toolsets", "demo-kit")
    assert _names(_session(tmp_path)) == before
    with pytest.raises(ToolError, match="unknown toolset 'demo-kit'"):
        parse_toolsets("demo-kit")


def test_switched_off_toolset_is_not_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(layers, "_session", {})
    monkeypatch.delenv("VIETQUANT_MCP_TOOLSETS", raising=False)
    before = _names(_session(tmp_path))
    layers.disable("mcp_toolsets", "charts")
    try:
        assert _names(_session(tmp_path)) == before - {"chart", "dashboard"}
        assert toolset_of("chart") is None and "charts" not in toolset_names()
        with pytest.raises(ToolError, match="'charts' is switched off"):
            parse_toolsets("core,charts")
        assert run(_args(tmp_path, "--toolsets", "charts")) == 2
        assert "switched off" in capsys.readouterr().err
        assert _serve_tools(_args(tmp_path)) == before - {"chart", "dashboard"}
    finally:
        layers.enable("mcp_toolsets", "charts")
    assert _names(_session(tmp_path)) == before
    assert _serve_tools(_args(tmp_path, "--toolsets", "charts")) == {"chart", "dashboard"}


def test_toolsets_slot_refuses_what_is_not_a_toolset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(layers, "_session", {})
    with pytest.raises(PluginError, match="is not a vietquant.mcp.tools.Toolset"):
        layers.plug("mcp_toolsets", "bare-install", _install_demo)
    with pytest.raises(ValueError, match="non-empty tuple"):
        Toolset((), _install_demo)
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("mcp_toolsets", "core", Toolset(("demo_*",), _install_demo))
    for name, patterns in (("stray", ("other_*",)), ("greedy", ("demo_*", "chart"))):
        layers.plug("mcp_toolsets", name, Toolset(patterns, _install_demo))
        try:
            with pytest.raises(ToolError, match="exactly one toolset"):
                _session(tmp_path)
            assert run(_args(tmp_path)) == 2
            assert "exactly one toolset" in capsys.readouterr().err
        finally:
            layers.unplug("mcp_toolsets", name)
