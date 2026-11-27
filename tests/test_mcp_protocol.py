"""MCP protocol upgrade: version gating, resources, prompts, completion, logging."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest

from vietquant.mcp.registry import (
    Prompt,
    PromptArgument,
    Resource,
    ResourceContents,
    ResourceTemplate,
    ToolOutput,
    resource_link,
)
from vietquant.mcp.server import (
    INSTRUCTIONS,
    LATEST_PROTOCOL,
    SUPPORTED_PROTOCOLS,
    McpServer,
)
from vietquant.mcp.tools import ResearchSession, Tool
from vietquant.research.study import Study

UI = {"extensions": {"io.modelcontextprotocol/ui": {"mimeTypes": ["text/html;profile=mcp-app"]}}}


@pytest.fixture
def session(tmp_path: Path) -> ResearchSession:
    return ResearchSession(Study.open("proto", path=tmp_path / "s.db"))


class Rpc:
    def __init__(self, session: ResearchSession, version: str = LATEST_PROTOCOL, caps=None):
        self.server = McpServer(session)
        self.n = 0
        self.init = self.call(
            "initialize",
            {"protocolVersion": version, "capabilities": caps or {}, "clientInfo": {"name": "t"}},
        )["result"]

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.n += 1
        message = {"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}
        reply = self.server.handle_line(json.dumps(message).encode())
        assert reply is not None
        return reply

    def ok(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        reply = self.call(method, params)
        assert "error" not in reply, reply
        return reply["result"]


def test_negotiation_and_capabilities(session) -> None:
    assert LATEST_PROTOCOL == "2025-11-25"
    for version in SUPPORTED_PROTOCOLS:
        init = Rpc(session, version).init
        assert init["protocolVersion"] == version
        caps = init["capabilities"]
        assert caps["tools"] == {"listChanged": False}
        assert caps["resources"] == {"subscribe": False, "listChanged": False}
        assert caps["prompts"] == {"listChanged": False}
        assert caps["logging"] == {}
        assert ("completions" in caps) == (version >= "2025-03-26")
        assert ("title" in init["serverInfo"]) == (version >= "2025-06-18")
        assert "vietquant://guide" in init["instructions"]
    assert Rpc(session, "2099-01-01").init["protocolVersion"] == LATEST_PROTOCOL
    assert len(INSTRUCTIONS) < 1300


def test_tools_list_gating(session) -> None:
    session.add_tool(
        Tool(
            "demo_app",
            "Demo",
            "d",
            {"type": "object", "properties": {}},
            None,
            lambda _a: {"x": 1},
            annotations={"readOnlyHint": True},
            meta={"ui": {"resourceUri": "ui://vietquant/dashboard.html"}},
        )
    )
    new = {t["name"]: t for t in Rpc(session).ok("tools/list")["tools"]}
    assert new["demo_app"]["annotations"] == {"readOnlyHint": True}
    assert new["demo_app"]["_meta"]["ui"]["resourceUri"].startswith("ui://")
    assert new["demo_app"]["title"] == "Demo"
    assert any("outputSchema" in t for t in new.values())
    mid = {t["name"]: t for t in Rpc(session, "2025-03-26").ok("tools/list")["tools"]}
    assert "annotations" in mid["demo_app"]
    for key in ("title", "outputSchema", "_meta"):
        assert all(key not in t for t in mid.values())
    old = Rpc(session, "2024-11-05").ok("tools/list")["tools"]
    assert all("annotations" not in t and "title" not in t for t in old)


def test_tools_list_pagination(session) -> None:
    for i in range(230):
        session.add_tool(Tool(f"t{i}", "T", "d", {"type": "object"}, None, lambda _a: {}))
    rpc = Rpc(session)
    seen: list[str] = []
    cursor = None
    pages = 0
    while True:
        result = rpc.ok("tools/list", {"cursor": cursor} if cursor else {})
        seen += [t["name"] for t in result["tools"]]
        pages += 1
        cursor = result.get("nextCursor")
        if not cursor:
            break
    assert pages >= 3 and len(seen) == len(set(seen)) == len(session.tools)
    assert rpc.call("tools/list", {"cursor": "!!bad"})["error"]["code"] == -32602


def test_tool_call_structured_and_downgrade(session) -> None:
    link = resource_link("vietquant://x/1", "x", description="the chart", mime_type="image/png")
    session.add_tool(
        Tool(
            "app_tool",
            "App",
            "d",
            {"type": "object", "properties": {}},
            None,
            lambda _a: ToolOutput({"v": 1}, content=(link,), meta={"k": 1}),
            meta={"ui": {"resourceUri": "ui://vietquant/dashboard.html"}},
        )
    )
    result = Rpc(session).ok("tools/call", {"name": "app_tool"})
    assert result["structuredContent"] == {"v": 1}
    assert result["_meta"] == {"k": 1}
    assert result["content"][1]["type"] == "resource_link"
    old = Rpc(session, "2025-03-26").ok("tools/call", {"name": "app_tool"})
    assert "structuredContent" not in old and "_meta" not in old
    assert old["content"][1] == {
        "type": "text",
        "text": "vietquant://x/1 (image/png) \u2013 the chart",
    }
    bad = Rpc(session).ok("tools/call", {"name": "app_tool", "arguments": {"a": 1}})
    assert bad["isError"] is False  # extra properties are the tool's business, not protocol
    failure = Rpc(session).ok("tools/call", {"name": "backtest", "arguments": {}})
    assert failure["isError"] is True


def test_client_ui_detection(session) -> None:
    assert Rpc(session).server.client_ui is False
    rpc = Rpc(session, caps=UI)
    assert rpc.server.client_ui is True
    assert session.options.client_ui is True


def test_logging_set_level(session) -> None:
    rpc = Rpc(session)
    assert rpc.ok("logging/setLevel", {"level": "debug"}) == {}
    assert rpc.server.log_level == "debug"
    assert rpc.call("logging/setLevel", {"level": "loud"})["error"]["code"] == -32602


def _register_demo(session: ResearchSession) -> None:
    reg = session.registry
    reg.add_resource(
        Resource(
            "vietquant://demo/a.json",
            "a",
            "A",
            "demo a",
            "application/json",
            lambda: [ResourceContents("vietquant://demo/a.json", "application/json", text="{}")],
            meta={"m": 1},
        )
    )
    reg.add_lister(
        lambda: [
            Resource(
                f"vietquant://many/{i}",
                f"n{i}",
                f"N{i}",
                "d",
                "text/plain",
                lambda i=i: [ResourceContents(f"vietquant://many/{i}", "text/plain", text=str(i))],
            )
            for i in range(250)
        ]
    )
    reg.add_template(
        ResourceTemplate(
            "vietquant://png/{name}",
            "png",
            "PNG",
            "d",
            "image/png",
            lambda v: [
                ResourceContents(f"vietquant://png/{v['name']}", "image/png", blob=b"\x89P")
            ],
            complete=lambda arg, prefix: [f"c{i}" for i in range(150)] if arg == "name" else [],
        )
    )


def test_resources(session) -> None:
    _register_demo(session)
    rpc = Rpc(session)
    names: list[str] = []
    cursor = None
    pages = 0
    while True:
        result = rpc.ok("resources/list", {"cursor": cursor} if cursor else {})
        pages += 1
        assert len(result["resources"]) <= 100
        names += [r["uri"] for r in result["resources"]]
        cursor = result.get("nextCursor")
        if not cursor:
            break
    assert pages >= 3 and "vietquant://guide" in names and "vietquant://many/249" in names
    first = rpc.ok("resources/list")["resources"]
    assert all("title" in r for r in first)
    old = Rpc(session, "2024-11-05").ok("resources/list")["resources"]
    assert all("title" not in r and "_meta" not in r for r in old)
    templates = rpc.ok("resources/templates/list")["resourceTemplates"]
    assert {"vietquant://guide/{topic}", "vietquant://png/{name}"} <= {
        t["uriTemplate"] for t in templates
    }
    got = rpc.ok("resources/read", {"uri": "vietquant://png/x%2Fy"})["contents"][0]
    assert base64.b64decode(got["blob"]) == b"\x89P"
    guide = rpc.ok("resources/read", {"uri": "vietquant://guide"})["contents"][0]
    assert guide["mimeType"] == "text/markdown" and "# VietQuant agent guide" in guide["text"]
    topic = rpc.ok("resources/read", {"uri": "vietquant://guide/charts"})["contents"][0]
    assert "Charts and images" in topic["text"]
    missing = rpc.call("resources/read", {"uri": "vietquant://nope"})["error"]
    assert missing["code"] == -32002 and missing["data"] == {"uri": "vietquant://nope"}
    assert rpc.call("resources/read", {"uri": "vietquant://guide/zzz"})["error"]["code"] == -32002
    assert rpc.call("resources/read", {})["error"]["code"] == -32602


def test_resource_read_tool_error_is_invalid_params(session) -> None:
    from vietquant.mcp.tools import ToolError

    def boom() -> list[ResourceContents]:
        raise ToolError("refused: sealed")

    session.registry.add_resource(Resource("vietquant://b", "b", "B", "d", "text/plain", boom))
    error = Rpc(session).call("resources/read", {"uri": "vietquant://b"})["error"]
    assert error["code"] == -32602 and "refused: sealed" in error["message"]


def test_prompts(session) -> None:
    rpc = Rpc(session)
    prompts = {p["name"]: p for p in rpc.ok("prompts/list")["prompts"]}
    assert {"research_plan", "backtest_review", "macro_brief", "chart_explain"} <= set(prompts)
    required = {a["name"] for a in prompts["macro_brief"]["arguments"] if a["required"]}
    assert required == {"region"}
    got = rpc.ok("prompts/get", {"name": "research_plan", "arguments": {"goal": "momentum"}})
    assert got["messages"][0]["role"] == "user"
    review = rpc.ok("prompts/get", {"name": "backtest_review"})
    assert "No backtest has been run" in review["messages"][0]["content"]["text"]
    review = rpc.ok("prompts/get", {"name": "backtest_review", "arguments": {"trial_id": "7"}})
    text = review["messages"][0]["content"]["text"]
    assert "vietquant://runs/7/summary.json" in text and "lockbox" in text.lower()
    assert "PSR" in text and "turnover" in text.lower()
    chart = rpc.ok("prompts/get", {"name": "chart_explain", "arguments": {"uri": "vietquant://u"}})
    assert chart["messages"][1]["content"]["type"] == "resource"
    missing = rpc.call("prompts/get", {"name": "macro_brief"})["error"]
    assert missing["code"] == -32602 and "region" in missing["message"]
    assert rpc.call("prompts/get", {"name": "nope"})["error"]["code"] == -32602
    assert rpc.call("prompts/get", {"name": "macro_brief", "arguments": {"region": 1}})["error"]
    old = Rpc(session, "2024-11-05").ok("prompts/list")["prompts"]
    assert all("title" not in p for p in old)


def test_completion(session) -> None:
    _register_demo(session)
    session.registry.add_prompt(
        Prompt(
            "p",
            "P",
            "d",
            (PromptArgument("a", "d", complete=lambda prefix: ["x1", "x2"]),),
            lambda _a: [],
        )
    )
    rpc = Rpc(session)

    def complete(ref: dict[str, str], name: str, value: str) -> dict[str, Any]:
        return rpc.ok(
            "completion/complete", {"ref": ref, "argument": {"name": name, "value": value}}
        )["completion"]

    topics = complete({"type": "ref/resource", "uri": "vietquant://guide/{topic}"}, "topic", "c")
    assert topics == {"values": ["charts"], "total": 1, "hasMore": False}
    many = complete({"type": "ref/resource", "uri": "vietquant://png/{name}"}, "name", "")
    assert len(many["values"]) == 100 and many["total"] == 150 and many["hasMore"] is True
    assert complete({"type": "ref/prompt", "name": "p"}, "a", "x")["values"] == ["x1", "x2"]
    regions = complete({"type": "ref/prompt", "name": "macro_brief"}, "region", "AS")
    assert "ASEAN" in regions["values"]
    assert complete({"type": "ref/prompt", "name": "research_plan"}, "goal", "")["values"] == []
    bad = rpc.call(
        "completion/complete",
        {"ref": {"type": "ref/prompt", "name": "zz"}, "argument": {"name": "a", "value": ""}},
    )
    assert bad["error"]["code"] == -32602
