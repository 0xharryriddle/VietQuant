from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from vietquant.viz import dashboard

DAY = 86_400_000


def _backtest() -> dict[str, Any]:
    t = [i * DAY for i in range(4)]
    return {
        "kind": "backtest",
        "title": "Unit </script><b>backtest</b>",
        "subtitle": "synthetic",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "warnings": ["synthetic data"],
        "metrics": [
            {"key": "total_return", "label": "Return", "value": 0.1, "format": "pct"},
            {"key": "sharpe", "label": "Sharpe", "value": None, "format": "ratio"},
        ],
        "series": {
            "t": t,
            "equity": [100.0, 101.0, 99.0, 103.0],
            "benchmark": None,
            "drawdown": [0.0, 0.0, -0.0198, 0.0],
            "rolling_sharpe": [None, None, 1.0, 1.2],
            "rolling_vol": None,
            "gross_exposure": [0.0, 1.0, 1.0, 1.0],
            "net_exposure": [0.0, 1.0, 1.0, 1.0],
        },
        "returns": [0.01, -0.0198, 0.0404],
        "monthly_returns": [{"year": 2024, "month": 1, "value": 0.03}],
        "prices": {
            "AAA": {
                "t": t,
                "o": [1, 2, 3, 4],
                "h": [2, 3, 4, 5],
                "l": [1, 1, 2, 3],
                "c": [2, 3, 3, 4],
                "v": [9, 9, 9, 9],
            }
        },
        "fills": [
            {"t": t[1], "symbol": "AAA", "side": "buy", "qty": 1.0, "price": 2.0, "fee": 0.0}
        ],
        "weights": {"t": t, "symbols": ["AAA", "BBB"], "values": [[0.5, 0.5]] * 4},
        "correlation": {"symbols": ["AAA", "BBB"], "matrix": [[1.0, 0.2], [0.2, 1.0]]},
        "factor": {
            "name": "mom",
            "ic": {"t": t[:2], "value": [0.1, -0.05]},
            "quantiles": {"labels": ["Q1", "Q2"], "mean_return": [-0.01, 0.02]},
        },
        "sweep": {
            "x_param": "fast",
            "y_param": "slow",
            "x_values": [5, 10],
            "y_values": [50],
            "metric": "sharpe",
            "matrix": [[0.5, None]],
        },
    }


def _orderbook() -> dict[str, Any]:
    frame = {
        "t": 0,
        "bids": [[100.0, 5.0], [99.99, 3.0]],
        "asks": [[100.01, 3.0]],
        "mid": 100.005,
        "microprice": 100.006,
        "spread": 0.01,
        "imbalance": 0.25,
        "ofi": 0.0,
        "last_price": 100.0,
        "volume": 0.0,
    }
    return {
        "kind": "orderbook",
        "title": "Book",
        "warnings": [],
        "instrument": {"symbol": "SIM", "tick_size": 0.01, "currency": "USD"},
        "metrics": [{"key": "frames", "label": "Frames", "value": 2, "format": "int"}],
        "frames": [frame, {**frame, "t": 100, "mid": None, "asks": []}],
        "trades": [{"t": 10, "price": 100.0, "qty": 1.0, "side": "buy"}],
        "agent": {
            "name": "AS",
            "t": [0, 100],
            "inventory": [0.0, 1.0],
            "pnl": [0.0, 0.1],
            "bid": [99.99, None],
            "ask": [100.02, None],
            "fills": [{"t": 100, "price": 99.99, "qty": 1.0, "side": "buy"}],
        },
    }


def _payload_json(html: str) -> dict[str, Any]:
    match = re.search(r'<script type="application/json" id="vq-data">(.*?)</script>', html, re.S)
    assert match is not None
    return json.loads(match.group(1))


# ---------------------------------------------------------------- validation


def test_valid_payloads_pass() -> None:
    dashboard.validate_payload(_backtest())
    dashboard.validate_payload(_orderbook())


def test_optional_sections_may_be_absent() -> None:
    payload = _backtest()
    payload["factor"] = None
    payload["sweep"] = None
    del payload["warnings"]
    dashboard.validate_payload(payload)
    book = _orderbook()
    book["agent"] = None
    dashboard.validate_payload(book)


@pytest.mark.parametrize("kind", ["tearsheet", None, 3])
def test_rejects_unknown_kind(kind: object) -> None:
    payload = _backtest()
    payload["kind"] = kind
    with pytest.raises(ValueError, match="kind must be one of"):
        dashboard.validate_payload(payload)


def test_rejects_non_mapping_and_missing_keys() -> None:
    with pytest.raises(ValueError):
        dashboard.validate_payload([])  # type: ignore[arg-type]
    payload = _backtest()
    del payload["fills"]
    with pytest.raises(ValueError, match="missing key 'fills'"):
        dashboard.validate_payload(payload)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("series", "equity"), [1.0, 2.0], "series arrays must have equal length"),
        (("series", "rolling_sharpe"), [1.0], "series arrays must have equal length"),
        (("series", "equity"), [1.0, float("nan"), 1.0, 1.0], "finite numbers"),
        (("series", "drawdown"), [0.0, float("inf"), 0.0, 0.0], "finite numbers"),
        (("series", "t"), [0, 1, "x", 3], "finite numbers"),
        (("returns",), [0.1, True], "finite numbers"),
        (("prices", "AAA", "c"), [1.0], "arrays must have equal length"),
        (("weights", "values"), [[0.5, 0.5]] * 3, "weights.values must have 4 rows"),
        (("weights", "values"), [[0.5]] * 4, "weights.values rows must have 2 columns"),
        (("correlation", "matrix"), [[1.0, 0.2]], "correlation.matrix must have 2 rows"),
        (("sweep", "matrix"), [[0.5]], "sweep.matrix rows must have 2 columns"),
        (("factor", "ic", "value"), [0.1], "factor.ic arrays must have equal length"),
        (("monthly_returns",), [{"year": 2024, "month": 13, "value": 0.1}], "month must be 1-12"),
    ],
)
def test_backtest_rejects_invalid_structure(
    path: tuple[str, ...], value: object, message: str
) -> None:
    payload = copy.deepcopy(_backtest())
    node: Any = payload
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        dashboard.validate_payload(payload)


@pytest.mark.parametrize(
    "fill",
    [
        {"t": 1, "symbol": "AAA", "side": "hold", "qty": 1.0, "price": 2.0, "fee": 0.0},
        {"t": 1, "symbol": "AAA", "side": "buy", "qty": float("nan"), "price": 2.0, "fee": 0.0},
        {"t": 1, "symbol": "AAA", "side": "buy", "qty": 1.0, "price": 2.0},
    ],
)
def test_rejects_bad_fill(fill: dict[str, Any]) -> None:
    payload = _backtest()
    payload["fills"] = [fill]
    with pytest.raises(ValueError):
        dashboard.validate_payload(payload)


@pytest.mark.parametrize(
    "metric",
    [
        {"key": "a", "label": "A", "value": 1.0, "format": "percent"},
        {"key": "a", "label": "A", "value": float("nan"), "format": "pct"},
        {"key": "a", "label": "A", "value": "1", "format": "pct"},
        {"key": "a", "label": "A", "format": "pct"},
    ],
)
def test_rejects_bad_metrics(metric: dict[str, Any]) -> None:
    payload = _orderbook()
    payload["metrics"] = [metric]
    with pytest.raises(ValueError):
        dashboard.validate_payload(payload)


def test_every_documented_metric_format_is_accepted() -> None:
    payload = _orderbook()
    payload["metrics"] = [
        {"key": f, "label": f, "value": 1.0, "format": f}
        for f in ("pct", "ratio", "num", "int", "money", "bps", "periods")
    ]
    dashboard.validate_payload(payload)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p["frames"][0]["bids"].append([100.0]), "pairs"),
        (lambda p: p["frames"][0].__setitem__("mid", float("nan")), "mid"),
        (lambda p: p["frames"][0].__setitem__("t", None), "frames\\[0\\].t"),
        (lambda p: p["instrument"].__setitem__("tick_size", 0), "tick_size"),
        (lambda p: p["trades"][0].__setitem__("side", "x"), "trades\\[0\\]"),
        (lambda p: p["agent"].__setitem__("inventory", [0.0]), "agent arrays"),
        (lambda p: p["agent"].__setitem__("bid", [1.0, float("inf")]), "finite numbers"),
    ],
)
def test_orderbook_rejects_invalid_structure(mutate: Any, message: str) -> None:
    payload = copy.deepcopy(_orderbook())
    mutate(payload)
    with pytest.raises(ValueError, match=message):
        dashboard.validate_payload(payload)


# ---------------------------------------------------------------- rendering


def test_render_dashboard_is_self_contained() -> None:
    for payload in (_backtest(), _orderbook()):
        html = dashboard.render_dashboard(payload)
        assert html.startswith("<!doctype html>")
        assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", html, re.I)
        assert not re.search(r"""url\(\s*["']?(?:https?:)?//""", html, re.I)
        assert "<link" not in html.lower()
        assert 'id="vq-data"' in html
        assert "WebGL" in html or "webgl" in html


def test_payload_round_trips_and_script_breakout_is_escaped() -> None:
    payload = _backtest()
    html = dashboard.render_dashboard(payload)
    assert "<\\/script>" in html
    # exactly the inline application script, the JSON block and nothing injected by the title
    assert html.lower().count("</script>") == 2
    assert "<b>backtest</b>" not in html.split('id="vq-data"')[1].split("</script>")[0]
    embedded = _payload_json(html)
    assert embedded["title"] == payload["title"]
    assert embedded["series"]["equity"] == payload["series"]["equity"]
    assert "&lt;/script&gt;" in html  # <title> is HTML-escaped


def test_line_separators_are_escaped() -> None:
    payload = _orderbook()
    payload["title"] = "a\u2028b\u2029c"
    html = dashboard.render_dashboard(payload)
    assert "\u2028" not in html and "\u2029" not in html
    assert _payload_json(html)["title"] == "a\u2028b\u2029c"


def test_render_dashboard_validates_first() -> None:
    payload = _backtest()
    payload["series"]["equity"] = [1.0]
    with pytest.raises(ValueError):
        dashboard.render_dashboard(payload)


def test_write_dashboard(tmp_path: Path) -> None:
    target = dashboard.write_dashboard(_orderbook(), tmp_path / "nested" / "book.html")
    assert target == tmp_path / "nested" / "book.html"
    assert _payload_json(target.read_text(encoding="utf-8"))["kind"] == "orderbook"


def test_write_dashboard_rejects_invalid_without_creating_file(tmp_path: Path) -> None:
    bad = _orderbook()
    bad["kind"] = "nope"
    with pytest.raises(ValueError):
        dashboard.write_dashboard(bad, tmp_path / "x.html")
    assert not (tmp_path / "x.html").exists()


def test_assets_are_inlined() -> None:
    html = dashboard.render_dashboard(_orderbook())
    assets = Path(dashboard.__file__).parent / "assets"
    assert (assets / "dashboard.css").read_text(encoding="utf-8") in html
    assert (assets / "dashboard.js").read_text(encoding="utf-8") in html


def test_dashboard_script_is_free_of_network_primitives() -> None:
    assets = Path(dashboard.__file__).parent / "assets"
    script = (assets / "dashboard.js").read_text(encoding="utf-8")
    assert not re.search(r"https?://", script)
    assert "</script" not in script.lower()
    for forbidden in ("fetch(", "XMLHttpRequest", "import(", "eval("):
        assert forbidden not in script


# ---------------------------------------------------------------- live + index


def test_live_page_contains_stream_path() -> None:
    html = dashboard.render_live_page(title="Live <SIM>")
    assert _payload_json(html) == {"kind": "live", "title": "Live <SIM>", "stream_path": "/stream"}
    assert "EventSource" in html
    assert "Live &lt;SIM&gt;" in html
    custom = dashboard.render_live_page(title="x", stream_path="/api/sse?id=1&b=2")
    assert _payload_json(custom)["stream_path"] == "/api/sse?id=1&b=2"


@pytest.mark.parametrize("path", ["", "http://evil.example/stream", " /stream"])
def test_live_page_rejects_bad_stream_path(path: str) -> None:
    with pytest.raises(ValueError):
        dashboard.render_live_page(title="x", stream_path=path)


def test_index_links_and_escaping() -> None:
    html = dashboard.render_index(
        [
            {"title": "Run <1>", "href": "runs/a.html", "kind": "backtest", "description": "d & e"},
            {"title": "Book", "href": "book.html"},
        ],
        "Lab & runs",
    )
    assert 'href="runs/a.html"' in html and 'href="book.html"' in html
    assert "Run &lt;1&gt;" in html and "d &amp; e" in html and "Lab &amp; runs" in html
    assert "<script" not in html
    assert not re.search(r"""(?:src|href)\s*=\s*["']?\s*https?://""", html, re.I)


def test_index_empty_and_invalid() -> None:
    assert "No dashboards yet." in dashboard.render_index([], "Empty")
    with pytest.raises(ValueError, match="'title' and 'href'"):
        dashboard.render_index([{"title": "x"}], "t")
    for href in ("https://x.example/a.html", "javascript:alert(1)", "//x.example/a", ""):
        with pytest.raises(ValueError, match="href"):
            dashboard.render_index([{"title": "x", "href": href}], "t")
