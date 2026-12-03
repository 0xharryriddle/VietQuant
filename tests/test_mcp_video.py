"""MCP video tools: listing, read-only results, image content and input bounds."""

from __future__ import annotations

import base64
import copy
import json
import struct
from pathlib import Path
from typing import Any

import pytest

from vietquant.mcp import video_tools
from vietquant.mcp.registry import SessionOptions
from vietquant.mcp.server import McpServer
from vietquant.mcp.tools import ResearchSession
from vietquant.research.study import Study
from vietquant.video.brief import example_brief

NAMES = {
    "video_brief_schema",
    "video_guide",
    "video_analyze",
    "video_plan",
    "video_check",
    "video_frame",
}


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        study = Study.open("t", path=tmp_path / "s.db")
        self.session = ResearchSession(study, options=SessionOptions())
        if "video_plan" not in self.session.tools:
            video_tools.install(self.session)
        self.server = McpServer(self.session)
        self._id = 0

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        message = {
            "jsonrpc": "2.0",
            "id": self._id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        }
        reply = self.server.handle_line(json.dumps(message).encode())
        assert reply is not None and "result" in reply, reply
        return reply["result"]

    def ok(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self.call(name, arguments)
        assert result["isError"] is False, result
        return result


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


@pytest.fixture
def storyboard(h: Harness) -> dict[str, Any]:
    brief = example_brief("en")
    return h.ok("video_plan", {"brief": brief})["structuredContent"]["storyboard"]


def test_tools_are_listed_and_read_only(h: Harness) -> None:
    assert NAMES <= set(h.session.tools)
    for name in NAMES:
        tool = h.session.tools[name]
        assert tool.annotations and tool.annotations["readOnlyHint"] is True


def test_schema_guide_analyze_plan_check(h: Harness, storyboard: dict[str, Any]) -> None:
    schema = h.ok("video_brief_schema")["structuredContent"]
    assert schema["which"] == "brief" and schema["schema"]["type"] == "object"
    sb_schema = h.ok("video_brief_schema", {"which": "storyboard"})["structuredContent"]
    assert "scenes" in sb_schema["schema"]["properties"]
    guide = h.ok("video_guide", {"topic": "rules"})["structuredContent"]
    assert "Cite every source" in guide["markdown"]
    analysis = h.ok("video_analyze", {"brief": example_brief("en")})["structuredContent"]
    assert isinstance(analysis, dict) and analysis
    report = h.ok("video_check", {"storyboard": storyboard})["structuredContent"]
    assert report["errors"] == sum(1 for i in report["issues"] if i["severity"] == "error")
    assert report["ok"] is (report["errors"] == 0)


def test_frame_returns_png_svg_and_alt(h: Harness, storyboard: dict[str, Any]) -> None:
    scene = storyboard["scenes"][0]["id"]
    result = h.ok("video_frame", {"storyboard": storyboard, "scene": scene})
    blocks = {b["type"]: b for b in result["content"] if b["type"] != "text"}
    png = base64.b64decode(blocks["image"]["data"])
    assert blocks["image"]["mimeType"] == "image/png" and png.startswith(b"\x89PNG")
    width, height = struct.unpack(">II", png[16:24])
    assert width * height <= video_tools.MAX_FRAME_PIXELS
    assert blocks["resource"]["resource"]["mimeType"] == "image/svg+xml"
    assert "<svg" in blocks["resource"]["resource"]["text"]
    payload = result["structuredContent"]
    assert payload["alt"] and (payload["png_width"], payload["png_height"]) == (width, height)


def test_bad_input_is_a_tool_error(h: Harness, storyboard: dict[str, Any]) -> None:
    scene = storyboard["scenes"][0]["id"]
    assert h.call("video_frame", {"storyboard": storyboard, "scene": "nope"})["isError"]
    assert h.call("video_frame", {"storyboard": storyboard, "scene": scene, "build": 99})["isError"]
    assert h.call("video_frame", {"storyboard": storyboard, "scene": scene, "scale": 5})["isError"]
    broken = copy.deepcopy(storyboard)
    broken["format"] = "cinema"
    result = h.call("video_check", {"storyboard": broken})
    assert result["isError"] and "format" in json.dumps(result["content"])
    assert h.call("video_plan", {"brief": {"title": "x"}})["isError"]
    assert h.call("video_analyze", {"brief": "not an object"})["isError"]
    huge = copy.deepcopy(storyboard)
    huge["meta"] = {"pad": "x" * (video_tools.MAX_DOCUMENT_BYTES + 1)}
    result = h.call("video_check", {"storyboard": huge})
    assert result["isError"] and "limit" in json.dumps(result["content"])
    assert h.call("video_guide", {"topic": "nonsense"})["isError"]
