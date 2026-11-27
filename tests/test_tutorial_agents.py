"""Tutorial 28 (docs/tutorials/28-ai-agents-data-and-charts.md): every output it quotes.

Runs ``examples/agents/mcp_session.py`` (a real stdio MCP session against a subprocess server)
and the ``vietquant chart macro`` commands on tutorial 27's synthetic store.  No network.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType

import pytest

from vietquant.cli.main import main

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = (ROOT / "docs" / "tutorials" / "28-ai-agents-data-and-charts.md").read_text("utf-8")


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def test_scripted_session_matches_the_tutorial(tmp_path: Path) -> None:
    session = _load(ROOT / "examples" / "agents" / "mcp_session.py", "tutorial28_session")
    lines = session.run(tmp_path)
    for line in lines:
        assert line in TUTORIAL, line
    for name in ("equity", "monthly", "prices", "drawdown"):
        width, height = _png_size((tmp_path / f"{name}.png").read_bytes())
        assert width >= 800 and height >= 200


def test_macro_charts_as_of_two_dates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from vietquant.macro import provider

    registered = dict(provider._CUSTOM)
    try:
        _load(ROOT / "examples" / "macro" / "make_store.py", "tutorial28_store").build(tmp_path)
    finally:
        provider._CUSTOM.clear()
        provider._CUSTOM.update(registered)
    store = str(tmp_path / "macro.sqlite")
    for when in ("2026-05-01", "2026-07-01"):
        out = tmp_path / f"cpi-{when}.png"
        assert main(["chart", "macro", "demo:VN_CPI_YOY", "--store", store, "--as-of", when,
                     "--out", str(out)]) == 0  # fmt: skip
        assert _png_size(out.read_bytes()) == (1600, 840)
    printed = capsys.readouterr().out.splitlines()
    descriptions = [line for line in printed if line.startswith("Synthetic Vietnam CPI")]
    assert len(descriptions) == 2
    for line in descriptions:
        assert line in TUTORIAL, line


def test_chart_render_returns_the_quoted_size(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import io

    request = {
        "method": "chart_render",
        "params": {
            "kind": "bar",
            "title": "Trades by board",
            "data": {"categories": ["HOSE", "HNX", "UPCoM"], "values": [12, 5, 3]},
        },
    }
    assert json.dumps(request) in TUTORIAL
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(request)))
    assert main(["tool"]) == 0
    answer = json.loads(capsys.readouterr().out)["result"]
    assert (answer["width"], answer["height"]) == (800, 420)
    assert _png_size(base64.b64decode(answer["png_base64"])) == (1600, 840)
