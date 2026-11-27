"""MCP charts and the dashboard app view: images, resources, app handshake assets, lockbox."""

from __future__ import annotations

import base64
import json
import re
import struct
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.data.provenance import Citation
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.store import MacroStore
from vietquant.mcp.registry import APP_MIME, ResourceNotFound, SessionOptions
from vietquant.mcp.server import McpServer
from vietquant.mcp.tools import ResearchSession
from vietquant.mcp.viz_tools import MAX_STORED_CHARTS
from vietquant.research.study import Study

SEAL = "2020-06-01"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
APP_URI = "ui://vietquant/dashboard.html"


def png_size(data: bytes) -> tuple[int, int]:
    assert data.startswith(PNG_MAGIC)
    return struct.unpack(">II", data[16:24])


class Harness:
    def __init__(self, tmp_path: Path, *, seal: str | None = None, macro: Path | None = None):
        self.study = Study.open("t", path=tmp_path / "s.db")
        if seal:
            self.study.seal(seal)
        self.session = ResearchSession(self.study, options=SessionOptions(macro_store=macro))
        self.server = McpServer(self.session)
        self._id = 0

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        message = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}
        reply = self.server.handle_line(json.dumps(message).encode())
        assert reply is not None
        return reply

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        reply = self.rpc("tools/call", {"name": name, "arguments": arguments or {}})
        assert "result" in reply, reply
        return reply["result"]

    def ok(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self.call(name, arguments)
        assert result["isError"] is False, result
        return result

    def err(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        result = self.call(name, arguments)
        assert result["isError"] is True, result
        return result["content"][0]["text"]

    def dataset(self) -> str:
        out = self.ok("dataset_synthetic", {"seed": 7, "days": 400, "start": "2020-01-01"})
        return out["structuredContent"]["dataset"]

    def backtest(self, handle: str) -> str:
        out = self.ok(
            "backtest",
            {"dataset": handle, "strategy": "sma_crossover", "params": {"fast": 10, "slow": 40}},
        )
        return str(out["structuredContent"]["evidence"]["trial_id"])


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def image_of(result: dict[str, Any]) -> bytes:
    (block,) = [c for c in result["content"] if c["type"] == "image"]
    assert block["mimeType"] == "image/png"
    return base64.b64decode(block["data"])


def test_chart_tool_returns_png_of_the_requested_size(h: Harness) -> None:
    h.backtest(h.dataset())
    result = h.ok("chart", {"source": "run", "width": 640, "height": 360, "scale": 2})
    assert png_size(image_of(result)) == (1280, 720)
    out = result["structuredContent"]
    assert (out["width"], out["height"], out["png_width"], out["png_height"]) == (
        640,
        360,
        1280,
        720,
    )
    assert "first" in out["alt"] and "last" in out["alt"]
    assert result["content"][0]["text"].startswith(out["alt"])
    assert out["uri_png"] in result["content"][0]["text"]
    link = [c for c in result["content"] if c["type"] == "resource_link"]
    assert link and link[0]["uri"] == out["uri_svg"]
    default = h.ok("chart", {"source": "run"})
    assert png_size(image_of(default)) == (1600, 840)
    assert default["structuredContent"]["uri_png"].endswith("/charts/equity.png")


def test_chart_tool_never_records_a_trial(h: Harness) -> None:
    h.backtest(h.dataset())
    before = h.study.n_trials
    assert before == 1
    h.ok("chart", {"source": "run", "name": "drawdown", "format": "svg"})
    h.ok("dashboard")
    assert h.study.n_trials == before
    tool = h.session.tools["chart"]
    assert tool.annotations and tool.annotations["readOnlyHint"] is True


def test_chart_tool_svg_is_an_embedded_resource_not_an_image(h: Harness) -> None:
    h.backtest(h.dataset())
    result = h.ok("chart", {"source": "run", "name": "equity", "format": "svg"})
    assert not [c for c in result["content"] if c["type"] == "image"]
    (embedded,) = [c for c in result["content"] if c["type"] == "resource"]
    assert embedded["resource"]["mimeType"] == "image/svg+xml"
    assert embedded["resource"]["text"].lstrip().startswith(("<svg", "<?xml"))
    assert "png_width" not in result["structuredContent"]
    both = h.ok("chart", {"source": "run", "format": "both", "scale": 1})
    assert png_size(image_of(both)) == (800, 420)
    assert [c for c in both["content"] if c["type"] == "resource"]


@pytest.mark.parametrize("name", ["equity", "drawdown", "returns", "monthly", "exposure", "trades"])
def test_every_run_chart_draws(h: Harness, name: str) -> None:
    h.backtest(h.dataset())
    result = h.ok("chart", {"source": "run", "name": name, "scale": 1})
    assert png_size(image_of(result))[0] == 800
    assert result["structuredContent"]["alt"]


def test_unknown_run_chart_is_an_actionable_tool_error(h: Harness) -> None:
    h.backtest(h.dataset())
    message = h.err("chart", {"source": "run", "name": "sharpe"})
    assert "equity" in message and "drawdown" in message
    assert "unknown trial id" in h.err("chart", {"source": "run", "trial_id": "nope"})


def test_run_chart_without_a_run_names_the_next_step(h: Harness) -> None:
    assert "backtest" in h.err("chart", {"source": "run"})


def test_png_budget_is_enforced(h: Harness) -> None:
    message = h.err(
        "chart",
        {"source": "data", "kind": "bar", "data": {"categories": ["a"], "values": [1]}}
        | {"width": 2000, "height": 1500, "scale": 3},
    )
    assert "pixels" in message


def test_run_chart_resources_serve_png_and_svg(h: Harness) -> None:
    tid = h.backtest(h.dataset())
    base = f"vietquant://runs/{tid}/charts"
    (png,) = h.session.registry.read(f"{base}/equity.png")
    assert png.mime_type == "image/png" and png.blob is not None
    assert png_size(png.blob) == (1600, 840)
    (svg,) = h.session.registry.read(f"{base}/drawdown.svg")
    assert svg.mime_type == "image/svg+xml" and "<svg" in (svg.text or "")
    wire = png.to_wire()
    assert base64.b64decode(wire["blob"]) == png.blob
    with pytest.raises(ResourceNotFound):
        h.session.registry.read(f"{base}/equity.gif")
    with pytest.raises(ResourceNotFound):
        h.session.registry.read(f"{base}/sharpe.png")


def test_run_charts_are_listed_and_completed(h: Harness) -> None:
    tid = h.backtest(h.dataset())
    listed = {r.uri for r in h.session.registry.list_resources()}
    assert f"vietquant://runs/{tid}/charts/equity.png" in listed
    assert f"vietquant://runs/{tid}/charts/drawdown.png" in listed
    template = next(
        t
        for t in h.session.registry.templates
        if t.uri_template == "vietquant://runs/{trial_id}/charts/{name}"
    )
    assert "monthly.svg" in template.complete("name", "mon")
    assert template.complete("trial_id", "")[0] == tid
    reply = h.rpc(
        "completion/complete",
        {
            "ref": {"type": "ref/resource", "uri": template.uri_template},
            "argument": {"name": "name", "value": "eq"},
        },
    )
    assert reply["result"]["completion"]["values"] == ["equity.png", "equity.svg"]


def test_dataset_charts_serve_and_complete(h: Harness) -> None:
    handle = h.dataset()
    base = f"vietquant://datasets/{handle}/charts"
    for name in ("prices.png", "correlation.png", "AAA.png"):
        (item,) = h.session.registry.read(f"{base}/{name}")
        assert item.blob is not None and png_size(item.blob)[0] == 1600
    (svg,) = h.session.registry.read(f"{base}/prices.svg")
    assert "<svg" in (svg.text or "")
    template = next(
        t
        for t in h.session.registry.templates
        if t.uri_template == "vietquant://datasets/{dataset}/charts/{name}"
    )
    assert "AAA.png" in template.complete("name", "A")
    assert template.complete("dataset", "ds_") == [handle]
    with pytest.raises(ResourceNotFound):
        h.session.registry.read(f"{base}/ZZZ.png")


def test_dataset_chart_tool_defaults_to_the_only_dataset(h: Harness) -> None:
    assert "dataset" in h.err("chart", {"source": "dataset"})
    h.dataset()
    result = h.ok("chart", {"source": "dataset", "scale": 1})
    assert "rebased to 100" in result["structuredContent"]["alt"]


def test_dataset_charts_never_show_the_sealed_lockbox(tmp_path: Path) -> None:
    h = Harness(tmp_path, seal=SEAL)
    handle = h.dataset()
    full = h.session.datasets[handle].data
    assert max(full.timeline) > int(datetime(2020, 6, 1, tzinfo=UTC).timestamp() * 1e9)
    for name in ("prices", "AAA", "correlation"):
        out = h.ok("chart", {"source": "dataset", "name": name, "format": "svg"})
        alt = out["structuredContent"]["alt"]
        dates = re.findall(r"\d{4}-\d{2}-\d{2}", alt)
        assert dates and max(dates) < SEAL, alt
    svg = h.ok("chart", {"source": "dataset", "name": "AAA", "format": "svg"})
    text = next(c for c in svg["content"] if c["type"] == "resource")["resource"]["text"]
    assert not re.search(r"2020-(0[6-9]|1[0-2])-\d\d", text)
    (item,) = h.session.registry.read(f"vietquant://datasets/{handle}/charts/AAA.svg")
    assert "2021" not in (item.text or "")


def test_inline_data_charts_are_stored_and_served(h: Harness) -> None:
    result = h.ok(
        "chart",
        {
            "source": "data",
            "kind": "bar",
            "data": {
                "title": "Revenue (VND bn)",
                "categories": ["Q1", "Q2", "Q3"],
                "values": [12, 18, -4],
                "y_label": "VND bn",
            },
            "scale": 1,
        },
    )
    out = result["structuredContent"]
    assert out["uri_png"].startswith("vietquant://charts/c_")
    assert "Revenue (VND bn)" in out["alt"]
    (png,) = h.session.registry.read(out["uri_png"])
    assert png.blob == image_of(result)
    (svg,) = h.session.registry.read(out["uri_svg"])
    assert "Revenue (VND bn)" in (svg.text or "")
    with pytest.raises(ResourceNotFound):
        h.session.registry.read("vietquant://charts/c_unknown.png")


@pytest.mark.parametrize(
    ("kind", "data"),
    [
        ("line", {"series": {"a": [1, 2], "b": [1]}}),
        ("line", {"series": {f"s{i}": [1.0, 2.0] for i in range(21)}}),
        ("line", {"series": {"a": [0.0] * 10_001}}),
        ("line", {"series": {"a": [1, "x"]}}),
        ("line", {"series": {"a": [1, float("inf")]}}),
        ("line", {"series": {"a": [1, 2]}, "x": ["2020-01-01", "nonsense"]}),
        ("bar", {"categories": ["a", "b"], "values": [1]}),
        ("histogram", {"values": []}),
        ("histogram", {"values": [1, 2, 3], "bins": 0}),
        ("scatter", {"x": [1, 2], "y": [1]}),
        ("heatmap", {"matrix": [[1, 2], [3]]}),
        ("heatmap", {"matrix": [[1.0] * 201]}),
        ("heatmap", {"matrix": [[1.0] * 150] * 150}),
        ("heatmap", {"matrix": [[1.0, 2.0]], "labels": ["only one"]}),
    ],
)
def test_inline_data_validation_errors_are_tool_errors(
    h: Harness, kind: str, data: dict[str, Any]
) -> None:
    message = h.err("chart", {"source": "data", "kind": kind, "data": data})
    assert message.startswith("cannot draw the chart")


def test_inline_data_needs_kind_and_data(h: Harness) -> None:
    assert "kind" in h.err("chart", {"source": "data"})
    assert "invalid arguments" in h.err("chart", {"source": "data", "kind": "pie", "data": {}})
    assert "invalid arguments" in h.err("chart", {"source": "data", "kind": "bar", "data": 5})


@pytest.mark.parametrize(
    ("kind", "data"),
    [
        ("line", {"x": ["2020-01-01", "2020-01-02", "2020-01-03"], "series": {"a": [1, None, 3]}}),
        ("area", {"x": [1, 2, 3], "series": {"a": [1, 2, 3], "b": [3, 2, 1]}}),
        ("histogram", {"values": [1, 2, 2, 3, 3, 3], "bins": 3}),
        ("scatter", {"x": [1, 2, 3], "y": [2, 1, 4]}),
        ("heatmap", {"matrix": [[1, -1], [0.5, None]], "labels": ["a", "b"]}),
    ],
)
def test_every_inline_kind_draws(h: Harness, kind: str, data: dict[str, Any]) -> None:
    result = h.ok("chart", {"source": "data", "kind": kind, "data": data, "scale": 1})
    assert png_size(image_of(result)) == (800, 420)


def test_stored_charts_are_bounded(h: Harness) -> None:
    uris = []
    for i in range(MAX_STORED_CHARTS + 3):
        out = h.ok(
            "chart",
            {
                "source": "data",
                "kind": "bar",
                "format": "svg",
                "data": {"categories": ["a"], "values": [i + 1]},
            },
        )
        uris.append(out["structuredContent"]["uri_svg"])
    with pytest.raises(ResourceNotFound):
        h.session.registry.read(uris[0])
    (kept,) = h.session.registry.read(uris[-1])
    assert "<svg" in (kept.text or "")


# --------------------------------------------------------------------------- macro


def _macro_store(path: Path) -> Path:
    meta = SeriesMeta("vizfake", "UNRATE", "Unemployment rate", "M", "%", "VNM")
    points = tuple(
        MacroPoint(
            f"2024-{m:02d}",
            Decimal(40 + m) / 10,
            datetime(2024, m, 28, tzinfo=UTC),
            "vintage",
            "r1",
        )
        for m in range(1, 10)
    )
    cite = Citation("vizfake", "/UNRATE", {}, datetime(2026, 1, 1, tzinfo=UTC), "0" * 64)
    with MacroStore(path) as store:
        store.ingest(FetchResult(meta, points, cite), fetched_at=datetime(2026, 6, 1, tzinfo=UTC))
    return path


def test_macro_chart_tool_and_resource(tmp_path: Path) -> None:
    h = Harness(tmp_path, macro=_macro_store(tmp_path / "m.sqlite"))
    result = h.ok("chart", {"source": "macro", "series": "vizfake:UNRATE", "scale": 1})
    out = result["structuredContent"]
    assert "Unemployment rate" in out["alt"] and "Unit: %" in out["alt"]
    assert out["uri_png"].endswith("/charts/vizfake:UNRATE.png")
    assert png_size(image_of(result)) == (800, 420)
    (png,) = h.session.registry.read(out["uri_png"])
    assert png.blob is not None and png.blob.startswith(PNG_MAGIC)
    (svg,) = h.session.registry.read("vietquant://macro/charts/vizfake%3AUNRATE.svg")
    assert "(%)" in (svg.text or "") and "latest knowledge" in (svg.text or "")
    early = h.ok(
        "chart",
        {"source": "macro", "series": "vizfake:UNRATE", "as_of": "2024-04-15", "format": "svg"},
    )
    assert "as of 2024-04-15" in early["structuredContent"]["alt"]
    assert early["structuredContent"]["uri_svg"].startswith("vietquant://charts/")
    assert "3 observations" in early["structuredContent"]["alt"]
    template = next(
        t for t in h.session.registry.templates if t.uri_template.endswith("macro/charts/{name}")
    )
    assert "vizfake:UNRATE.png" in template.complete("name", "viz")


def test_macro_chart_without_store_or_series_is_a_tool_error(h: Harness) -> None:
    assert "series" in h.err("chart", {"source": "macro"})
    assert "store" in h.err("chart", {"source": "macro", "series": "x:y"}).lower()


# --------------------------------------------------------------------------- dashboard + app


def test_dashboard_tool_links_the_app_view_and_ships_an_image(h: Harness) -> None:
    tid = h.backtest(h.dataset())
    reply = h.rpc("tools/list")
    tool = next(t for t in reply["result"]["tools"] if t["name"] == "dashboard")
    assert tool["_meta"]["ui"]["resourceUri"] == APP_URI
    assert tool["_meta"]["ui"]["visibility"] == ["model", "app"]
    assert tool["_meta"]["ui/resourceUri"] == APP_URI
    assert tool["outputSchema"]
    result = h.ok("dashboard")
    structured = result["structuredContent"]
    assert structured["trial_id"] == tid
    assert structured["payload"]["kind"] == "backtest"
    text = result["content"][0]["text"]
    assert tid in text and "charts/equity.png" in text
    assert '"series"' not in text and len(text) < 2000
    assert png_size(image_of(result))[0] == 1600
    assert "unknown trial id" in h.err("dashboard", {"trial_id": "missing"})


def test_dashboard_tool_without_runs_is_an_error(h: Harness) -> None:
    assert "backtest" in h.err("dashboard")


def test_app_resource_is_a_self_contained_mcp_app(h: Harness) -> None:
    listed = {r.uri: r for r in h.session.registry.list_resources()}
    assert listed[APP_URI].mime_type == APP_MIME == "text/html;profile=mcp-app"
    reply = h.rpc("resources/read", {"uri": APP_URI})
    (content,) = reply["result"]["contents"]
    assert content["mimeType"] == "text/html;profile=mcp-app"
    ui = content["_meta"]["ui"]
    assert ui["prefersBorder"] is True
    assert "csp" not in ui
    html = content["text"]
    for needle in (
        "ui/initialize",
        "ui/notifications/initialized",
        "ui/notifications/tool-result",
        "ui/notifications/host-context-changed",
        "ui/notifications/size-changed",
        "ui/resource-teardown",
        "2026-01-26",
        "appCapabilities",
        "structuredContent",
        "window.parent.postMessage",
        "ResizeObserver",
        "window.VietQuantDashboard",
        "function mount(",
    ):
        assert needle in html, needle
    assert html.startswith("<!doctype html>")
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, re.I)
    assert not re.search(r"@import|url\(\s*[\"']?https?:|\bfetch\(|XMLHttpRequest|WebSocket", html)
    assert html.count("</script>") == 2


def test_app_resource_is_deterministic() -> None:
    from vietquant.mcp.app_view import render_app_html

    assert render_app_html() == render_app_html()
