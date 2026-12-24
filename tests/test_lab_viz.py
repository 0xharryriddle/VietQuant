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


# ---------------------------------------------------------------- data provenance


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (
            {"synthetic": {"symbols": ["A"], "periods": 40, "seed": 11}},
            {"source": "synthetic", "seed": 11},
        ),
        # a spec without a seed gets none: the label never makes one up
        ({"synthetic": {"symbols": ["A"], "periods": 40}}, {"source": "synthetic"}),
        ({"synthetic": {"symbols": ["A"], "seed": True}}, {"source": "synthetic"}),
        ({"csv": "/home/me/private/bars.csv"}, {"source": "csv", "name": "bars.csv"}),
        ({"parquet": "lake/bars.parquet"}, {"source": "parquet", "name": "bars.parquet"}),
        (
            {"sql": {"query": "SELECT secret FROM t", "database": "x/db.duckdb"}},
            {"source": "sql", "name": "db.duckdb"},
        ),
        (
            {"source": {"name": "feed", "params": {"token": "t"}}},
            {"source": "plugin", "name": "feed"},
        ),
        ({"source": "synthetic", "seed": 7, "duration_s": 60}, {"source": "synthetic", "seed": 7}),
        ({"source": "csv", "path": "/w/tape.csv"}, {"source": "csv", "name": "tape.csv"}),
        ({"source": "lead_lag", "seed": 1}, None),
        ({}, None),
        (None, None),
    ],
)
def test_data_provenance_records_only_what_the_spec_states(data: Any, expected: Any) -> None:
    from vietquant.viz.provenance import data_provenance

    assert data_provenance(data) == expected


def test_attach_data_provenance_labels_synthetic_data_once() -> None:
    from vietquant.viz.provenance import attach_data_provenance, data_label

    payload = _backtest()
    payload["warnings"] = ["fees are estimates"]
    attach_data_provenance(payload, {"synthetic": {"symbols": ["AAA"], "seed": 5}})
    attach_data_provenance(payload, {"synthetic": {"symbols": ["AAA"], "seed": 6}})
    assert payload["data_provenance"] == {"source": "synthetic", "seed": 5}
    assert payload["warnings"][0].startswith("Synthetic data, seed 5: generated by a random model")
    assert payload["warnings"][1:] == ["fees are estimates"]
    assert data_label(payload["data_provenance"]) == "synthetic data, seed 5"
    dashboard.validate_payload(payload)

    uploaded = attach_data_provenance(_backtest(), {"csv": "bars.csv"})
    assert uploaded["data_provenance"] == {"source": "csv", "name": "bars.csv"}
    assert uploaded["warnings"] == ["synthetic data"]  # nothing claims a CSV is generated
    assert "data_provenance" not in attach_data_provenance(_backtest(), {"lake": "x"})


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"source": "random"}, "source"),
        ({"source": "synthetic", "seed": True}, "seed"),
        ({"source": "synthetic", "seed": -1}, "seed"),
        ({"source": "csv", "seed": 3}, "synthetic"),
        ({"source": "csv", "name": ""}, "name"),
        ({"source": "csv", "path": "/abs"}, "only"),
        ("synthetic", "data_provenance"),
    ],
)
def test_data_provenance_schema_rejects(block: Any, message: str) -> None:
    payload = _backtest()
    payload["data_provenance"] = block
    with pytest.raises(ValueError, match=message):
        dashboard.validate_payload(payload)


def test_render_dashboard_page_language() -> None:
    assert '<html lang="en">' in dashboard.render_dashboard(_orderbook())
    assert '<html lang="vi">' in dashboard.render_dashboard(_orderbook(), lang="vi")
    with pytest.raises(ValueError, match="lang"):
        dashboard.render_dashboard(_orderbook(), lang="fr")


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


def test_backtest_payload_handles_symbols_with_unequal_history(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from vietquant import lab
    from vietquant.data.bars import synthetic_universe, write_bars_csv

    _, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2022, 1, 3, tzinfo=UTC), periods=120, seed=5
    )
    late = sorted((b for b in bars if b.symbol == "BBB"), key=lambda b: b.ts_ns)[30:]
    kept = [b for b in bars if b.symbol == "AAA"] + late
    path = tmp_path / "bars.csv"
    with path.open("w", newline="") as stream:
        write_bars_csv(kept, stream)
    run = lab.run_backtest_config(
        {
            "data": {"csv": "bars.csv"},
            "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        },
        base_dir=tmp_path,
    )
    dashboard.validate_payload(run.payload)
    corr = run.payload["correlation"]
    assert corr["symbols"] == ["AAA", "BBB"]
    assert corr["matrix"][0][0] == pytest.approx(1.0)
    assert -1.0 <= corr["matrix"][0][1] <= 1.0
    assert corr["matrix"][0][1] == corr["matrix"][1][0]


# ---------------------------------------------------------------- new analysis sections


def _full_run() -> Any:
    from vietquant import lab

    return lab.run_backtest_config(
        {
            "data": {
                "synthetic": {
                    "symbols": ["AAA", "BBB", "CCC", "DDD", "EEE"],
                    "periods": 300,
                    "seed": 4,
                }
            },
            "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 30}},
            "benchmark": "AAA",
            "costs": {"commission_bps": "5"},
            "analysis": {
                "rolling_window": 30,
                "factor": {"type": "momentum", "lookback": 60, "skip": 5, "horizon": 10},
            },
            "sweep": {
                "x": {"param": "fast", "values": [3, 5, 8]},
                "y": {"param": "slow", "values": [20, 30, 40]},
            },
        }
    )


@pytest.fixture(scope="module")
def full_payload() -> dict[str, Any]:
    return _full_run().payload


def test_real_backtest_payload_carries_every_new_section(full_payload: dict[str, Any]) -> None:
    p = full_payload
    dashboard.validate_payload(p)
    n = len(p["series"]["t"])
    for key in ("rolling_beta", "rolling_corr", "turnover", "cum_fees"):
        assert len(p["series"][key]) == n
    assert 1 <= len(p["drawdowns"]) <= 5
    assert [d["depth"] for d in p["drawdowns"]] == sorted(d["depth"] for d in p["drawdowns"])
    assert p["drawdowns"][0]["depth"] == pytest.approx(min(p["series"]["drawdown"]))
    assert p["annual_returns"]["years"] == [2019]
    assert p["annual_returns"]["strategy"][0] == pytest.approx(
        p["series"]["equity"][-1] / p["series"]["equity"][0] - 1
    )
    assert len(p["allocation"]["symbols"]) == 5
    assert sorted(p["contribution"]["symbols"]) == sorted({f["symbol"] for f in p["fills"]})
    assert len(set(map(len, p["trades"].values()))) == 1
    assert p["qq"] is not None
    assert p["factor"]["decay"]["horizons"] == sorted(p["factor"]["decay"]["horizons"])
    assert json.dumps(p, allow_nan=False)


def test_book_payload_decomposes_maker_pnl() -> None:
    from vietquant import lab

    run = lab.simulate_book(
        {"duration_s": 20, "seed": 2, "depth": 5, "agent": {"type": "avellaneda_stoikov"}}
    )
    p = run.payload
    dashboard.validate_payload(p)
    agent = p["agent"]
    assert len(agent["spread_pnl"]) == len(agent["t"]) == len(agent["inventory_pnl"])
    assert [
        a + b for a, b in zip(agent["spread_pnl"], agent["inventory_pnl"], strict=True)
    ] == pytest.approx(agent["pnl"])
    assert sum(p["volume_profile"]["buy"]) + sum(p["volume_profile"]["sell"]) == pytest.approx(
        sum(t["qty"] for t in p["trades"])
    )
    assert "iframe" in run._repr_html_()


def _mutated(base: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(base)
    target = data
    *parents, leaf = path.split(".")
    for key in parents:
        target = target[key]
    if value is _DELETE:
        del target[leaf]
    else:
        target[leaf] = value
    return data


_DELETE = object()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("drawdowns", [{"start": 1}]),
        ("drawdowns", [{"start": 1, "trough": 2, "recovery": "x", "depth": -0.1, "length": 3}]),
        ("drawdowns", [{"start": 1, "trough": 2, "recovery": None, "depth": -0.1, "length": 1.5}]),
        ("annual_returns", {"years": [2020], "strategy": [0.1, 0.2]}),
        ("annual_returns", {"years": [2020.5], "strategy": [0.1]}),
        ("annual_returns", {"years": [2020], "strategy": ["a"]}),
        ("allocation", {"t": [1], "symbols": ["A"], "values": [[1, 2]]}),
        ("contribution", {"symbols": ["A"], "pnl": []}),
        ("contribution", {"symbols": [1], "pnl": [1.0]}),
        ("qq", {"theoretical": [1.0], "sample": []}),
        ("trades.direction", ["sideways"] * 35),
        ("trades.pnl", [1.0]),
        ("series.turnover", [1.0]),
        ("factor.decay", {"horizons": [1, 2], "ic": [0.1]}),
    ],
)
def test_new_backtest_sections_reject_malformed(
    full_payload: dict[str, Any], path: str, value: Any
) -> None:
    base = copy.deepcopy(full_payload)
    if path == "trades.direction":
        value = ["sideways"] * len(base["trades"]["symbol"])
    with pytest.raises(ValueError, match="invalid dashboard payload"):
        dashboard.validate_payload(_mutated(base, path, value))


def test_new_sections_are_optional(full_payload: dict[str, Any]) -> None:
    base = copy.deepcopy(full_payload)
    for key in ("drawdowns", "annual_returns", "allocation", "contribution", "trades", "qq"):
        del base[key]
    del base["factor"]["decay"]
    dashboard.validate_payload(base)


def test_orderbook_new_sections_validate() -> None:
    from vietquant import lab

    payload = lab.simulate_book({"duration_s": 5, "seed": 1, "depth": 3}).payload
    dashboard.validate_payload(payload)
    for path, value in (
        ("volume_profile", {"price": [1.0], "buy": [1.0], "sell": []}),
        ("spread_hist", {"ticks": [1], "count": ["x"]}),
    ):
        with pytest.raises(ValueError, match="invalid dashboard payload"):
            dashboard.validate_payload(_mutated(payload, path, value))


# ---------------------------------------------------------------- dataset dashboard


class _FakeReport:
    def __init__(self) -> None:
        from datetime import UTC, datetime

        from vietquant.tables import Table

        t0 = datetime(2024, 1, 2, tzinfo=UTC)
        t1 = datetime(2024, 3, 1, tzinfo=UTC)
        self.ok = False
        self.summary = {"score": 87.5, "frequency": "1d", "rows": 3}
        self.symbols = Table(
            {
                "symbol": ["AAA", "BBB"],
                "rows": [3, 2],
                "first": [t0, t0],
                "last": [t1, t1],
                "missing": [0, 1],
                "duplicates": [0, 0],
                "invalid_ohlc": [0, 1],
                "zero_volume": [0, 0],
                "outliers": [0, 0],
                "stale": [0, 0],
                "coverage": [1.0, 0.5],
            }
        )
        self.issues = Table(
            {
                "symbol": ["BBB", "AAA", "BBB"],
                "ts": [t0, None, t1],
                "kind": ["gap", "stale_price", "invalid_ohlc"],
                "severity": ["warning", "info", "error"],
                "detail": ["2 bars missing", "flat </script>", "high < low"],
            }
        )
        self.coverage = Table(
            {
                "symbol": ["AAA", "AAA", "BBB", "BBB"],
                "period": ["2024-01", "2024-02", "2024-01", "2024-02"],
                "expected": [10, 10, 10, 10],
                "present": [10, 10, 5, 0],
            }
        )


def _bars() -> Any:
    from datetime import UTC, datetime

    from vietquant.data.bars import MarketData, synthetic_universe

    _, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2024, 1, 2, tzinfo=UTC), periods=40, seed=2
    )
    return MarketData.from_bars(bars)


def test_dataset_payload_from_report_contract() -> None:
    from vietquant import lab

    p = lab.dataset_payload(_FakeReport(), _bars(), title="Quality </b>")
    dashboard.validate_payload(p)
    assert p["kind"] == "dataset"
    assert p["issues"]["kinds"] == {"gap": 1, "stale_price": 1, "invalid_ohlc": 1}
    assert [r["severity"] for r in p["issues"]["rows"]] == ["error", "warning", "info"]
    assert p["issues"]["rows"][2]["t"] is None
    metrics = {m["key"]: m["value"] for m in p["metrics"]}
    assert metrics["score"] == 87.5 and metrics["errors"] == 1 and metrics["warnings"] == 1
    assert metrics["coverage"] == pytest.approx(25 / 40)
    assert p["coverage"]["present"] == [[10, 10], [5, 0]]
    assert p["warnings"] and p["summary"]["ok"] is False
    assert set(p["prices"]) == {"AAA", "BBB"} and len(p["returns"]) == 78
    assert p["correlation"]["matrix"][0][0] == pytest.approx(1.0)
    page = dashboard.render_dashboard(p)
    assert "</script><b>" not in page.replace("<\\/script>", "")


def test_dataset_payload_without_bars_has_only_report_panels() -> None:
    from vietquant import lab

    p = lab.dataset_payload(_FakeReport(), None, title="t")
    dashboard.validate_payload(p)
    assert p["prices"] == {} and p["returns"] == [] and p["correlation"]["symbols"] == []


def test_dataset_payload_with_real_inspection() -> None:
    from vietquant import lab
    from vietquant.data.inspect import inspect_bars

    data = _bars()
    p = lab.dataset_payload(inspect_bars(data), data, title="real")
    dashboard.validate_payload(p)
    assert p["summary"]["ok"] is True


@pytest.fixture(scope="module")
def dataset_payload() -> dict[str, Any]:
    from vietquant import lab

    return lab.dataset_payload(_FakeReport(), _bars(), title="t")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("summary.ok", "yes"),
        ("summary.frequency", 5),
        ("summary.start", "x"),
        ("symbol_stats.rows", [1]),
        ("symbol_stats.symbol", [1, 2]),
        ("coverage.expected", [[1]]),
        ("coverage.present", [[-1, 1], [1, 1]]),
        ("issues.total", "3"),
        ("issues.kinds", {"gap": -1}),
        (
            "issues.rows",
            [{"symbol": "A", "t": 1, "kind": "gap", "severity": "fatal", "detail": ""}],
        ),
        (
            "issues.rows",
            [{"symbol": "A", "t": "x", "kind": "gap", "severity": "info", "detail": ""}],
        ),
        ("issues.rows", [{"symbol": "A"}]),
        ("prices", {"A": {"t": [1]}}),
        ("returns", [1.0, "x"]),
        ("correlation", {"symbols": ["A"], "matrix": [[1, 2]]}),
        ("symbol_stats", _DELETE),
        ("metrics", [{"key": "x", "label": "x", "value": 1, "format": "weird"}]),
    ],
)
def test_dataset_rejects_malformed(dataset_payload: dict[str, Any], path: str, value: Any) -> None:
    with pytest.raises(ValueError, match="invalid dashboard payload"):
        dashboard.validate_payload(_mutated(dataset_payload, path, value))


def test_backtest_run_exposes_tables() -> None:
    run = _full_run()
    tables = run.tables()
    assert len(tables["equity"]) == len(run.result.timestamps)
    assert set(run.instruments) == {"AAA", "BBB", "CCC", "DDD", "EEE"}


# --------------------------------------------------------------------------- regime study payload

_STUDY_CONFIG: dict[str, Any] = {
    "data": {"synthetic": {"symbols": ["IDX"], "periods": 700, "seed": 5}},
    "spec": {
        "vol_window": 10,
        "dir_window": 10,
        "percentile_window": 80,
        "vol_quantile": 0.6,
        "dir_quantile": 0.5,
        "min_duration": 3,
    },
    "indicators": ["realized_vol", "efficiency_ratio", "adx"],
    "hmm": {"n_states": 2, "train_end": "2019-10-01T00:00:00Z"},
    "strategies": {"trend": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}}},
    "trades": {
        "indicators": {"er": "efficiency_ratio:10", "vol": "realized_volatility:10"},
        "bins": 3,
        "heatmap": ["vol", "er"],
        "n_boot": 100,
        "snooping": {"n_bins": 5, "n_trials": 10, "n_obs": 50},
    },
    "validation": {
        "indicator": "efficiency_ratio:10",
        "percentile_window": 80,
        "first_is_end": "2019-12-01T00:00:00Z",
        "step": 100,
        "holdout_start": "2020-07-01T00:00:00Z",
        "random": {"n": 20},
        "min_duration": 3,
    },
}


@pytest.fixture(scope="module")
def regime_payload() -> dict[str, Any]:
    from vietquant.regimes.study import run_regime_study
    from vietquant.research import validation

    validation._USED.clear()
    try:
        return run_regime_study(copy.deepcopy(_STUDY_CONFIG)).payload
    finally:
        validation._USED.clear()


def _regime_mutated(base: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    data = copy.deepcopy(base)
    target: Any = data
    *parents, leaf = path.split(".")
    for key in parents:
        target = target[int(key) if key.isdigit() else key]
    target[int(leaf) if leaf.isdigit() else leaf] = value
    return data


def test_regime_payload_validates_and_renders(regime_payload: dict[str, Any]) -> None:
    dashboard.validate_payload(regime_payload)
    html = dashboard.render_dashboard(regime_payload)
    assert '"kind":"regime"' in html and "buildRegime" in html
    assert {"hmm", "trades", "snooping", "validation", "lookahead", "uses"} <= set(regime_payload)


def test_regime_payload_panels_are_optional(regime_payload: dict[str, Any]) -> None:
    base = copy.deepcopy(regime_payload)
    for key in (
        "indicators", "acf", "persistence", "whipsaw", "performance", "uses", "lookahead",
        "hmm", "trades", "snooping", "validation",
    ):  # fmt: skip
        del base[key]
    del base["price"]["regime_single"]
    dashboard.validate_payload(base)
    del base["price"]
    with pytest.raises(ValueError, match="invalid dashboard payload"):
        dashboard.validate_payload(base)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("price.t", [1, 2]),
        ("price.close", [1.0]),
        ("price.regime", ["sideways"] * 700),
        ("price.regime_single", [None]),
        ("indicators.panels.0.axis", "momentum"),
        ("indicators.panels.0.values", [1.0]),
        ("indicators.panels.0.enter", "high"),
        ("indicators.correlation.matrix", [[1.0]]),
        ("acf.returns.lower", [0.0]),
        ("acf.abs_returns", None),
        ("persistence.matrix", [[1.0]]),
        ("persistence.spell_length", [1.0]),
        ("whipsaw.n_switches", [1]),
        ("performance.subjects.0.sharpe", [1.0]),
        ("uses.series.0.equity", [1.0, 2.0]),
        ("uses.series.0.sharpe", "high"),
        ("lookahead.look_ahead", ["yes"] * 15),
        ("lookahead.note", 3),
        ("hmm.filtered", [[0.5]]),
        ("hmm.transition", [[1.0]]),
        ("trades.strategies.0.regime", ["sideways"]),
        ("trades.strategies.0.r", [1.0]),
        ("trades.strategies.0.x.er_entry", [1.0]),
        ("trades.strategies.0.binned.0.rows", [{"bin": 0}]),
        ("trades.strategies.0.heatmap", {"x": "a", "y": "b", "rows": [{}]}),
        ("snooping", {"raw_any_rate": 1}),
        ("validation.stitched.filtered", [1.0]),
        ("validation.curve", {"sign": [1], "q": [0.5]}),
        ("validation.folds", {"fold": [0]}),
        ("validation.random", {"sharpes": [1.0]}),
        ("validation.holdout", {"sharpe": "x", "exposure": 0, "n_bars": 1}),
    ],
)
def test_regime_payload_rejects_malformed(
    regime_payload: dict[str, Any], path: str, value: Any
) -> None:
    if path == "lookahead.look_ahead":
        value = ["yes"] * len(regime_payload["lookahead"]["variant"])
    if path == "price.regime":
        value = ["sideways"] * len(regime_payload["price"]["t"])
    with pytest.raises(ValueError, match="invalid dashboard payload"):
        dashboard.validate_payload(_regime_mutated(regime_payload, path, value))


def test_regime_payload_requires_known_kind_fields() -> None:
    with pytest.raises(ValueError, match="kind must be one of"):
        dashboard.validate_payload({"kind": "regimes", "title": "x", "metrics": []})
    with pytest.raises(ValueError, match="missing key 'price'"):
        dashboard.validate_payload({"kind": "regime", "title": "x", "metrics": []})


# --------------------------------------------------------------------------- rl payload

_RL_CONFIG: dict[str, Any] = {
    "seed": 1,
    "env": {"id": "vietquant/Execution-v0", "config": {"horizon_s": 5, "quantity": 20}},
    "agent": {"name": "reinforce", "params": {"bounds": "observed"}},
    "train": {"episodes": 6, "eval_every": 3, "eval_episodes": 2},
    "evaluate": {"episodes": 4, "n_boot": 100},
}


@pytest.fixture(scope="module")
def rl_payload() -> dict[str, Any]:
    from vietquant.rl.experiment import run_rl_experiment

    return run_rl_experiment(copy.deepcopy(_RL_CONFIG)).payload


def test_rl_payload_validates_and_renders(rl_payload: dict[str, Any]) -> None:
    dashboard.validate_payload(rl_payload)
    html = dashboard.render_dashboard(rl_payload)
    assert '"kind":"rl"' in html and "buildRl" in html and "XYChart" in html
    assert rl_payload["evaluation"]["policies"][0] == "agent"
    assert rl_payload["rollout"]["series"][0]["action"] is not None
    assert "https://" not in html.replace("https://www.w3.org", "")  # offline: no external URL


def test_rl_payload_learning_curve_is_optional(rl_payload: dict[str, Any]) -> None:
    base = copy.deepcopy(rl_payload)
    del base["learning"]
    dashboard.validate_payload(base)
    for key in ("evaluation", "env", "agent", "rollout", "actions", "comparison"):
        broken = copy.deepcopy(base)
        del broken[key]
        with pytest.raises(ValueError, match="invalid dashboard payload"):
            dashboard.validate_payload(broken)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("env.id", 3),
        ("env.reward", None),
        ("env.observation.size", 99),
        ("env.observation.names", "x"),
        ("env.action.type", "mixed"),
        ("env.action.names", [1]),
        ("agent.name", None),
        ("agent.params", [1]),
        ("evaluation.policies", []),
        ("evaluation.policies", ["agent", "twap"]),
        ("evaluation.reference", "nope"),
        ("evaluation.mean", [1.0]),
        ("evaluation.ci_low", ["a"] * 5),
        ("evaluation.returns", [[1.0]]),
        ("evaluation.returns.0", ["x"]),
        ("learning.episode", []),
        ("learning.reward", [1.0]),
        ("learning.valid_return", [1.0, 2.0, 3.0]),
        ("rollout.series", []),
        ("rollout.series.0.policy", "other"),
        ("rollout.series.0.cumulative", [1.0]),
        ("rollout.series.0.state", [1.0]),
        ("rollout.series.1.step", ["a"]),
        ("actions.labels", ["a"]),
        ("actions.policies.0.share", [1.0]),
        ("comparison.policy", ["agent"]),
        ("comparison.mean_return", ["x"] * 5),
        ("comparison.diff_pvalue", [1.0]),
    ],
)
def test_rl_payload_rejects_malformed(rl_payload: dict[str, Any], path: str, value: Any) -> None:
    with pytest.raises(ValueError, match="invalid dashboard payload"):
        dashboard.validate_payload(_regime_mutated(rl_payload, path, value))


def test_rl_payload_requires_known_kind_fields() -> None:
    with pytest.raises(ValueError, match="missing key 'env'"):
        dashboard.validate_payload({"kind": "rl", "title": "x", "metrics": []})


def test_log_axis_of_a_narrow_range_still_gets_ticks(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from importlib.resources import files

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = files("vietquant.viz").joinpath("assets", "dashboard.js").read_text(encoding="utf-8")
    source = "\n".join(
        re.search(rf"^function {name}\(.*?^\}}$", script, re.S | re.M).group(0)
        for name in ("niceStep", "linearTicks", "logTicks")
    )
    probe = tmp_path / "ticks.js"
    probe.write_text(  # an equity curve from 105k to 139k VND, padded like yRange
        source + "\nconsole.log(JSON.stringify(logTicks(105000 * 0.97, 139146 * 1.03, 5)));\n",
        encoding="utf-8",
    )
    ticks = json.loads(subprocess.run([node, str(probe)], capture_output=True, text=True).stdout)
    inside = [t for t in ticks["ticks"] if 105000 * 0.97 <= t <= 139146 * 1.03]
    assert len(inside) >= 2  # 1-2-5 multiples of powers of ten put none in this range


def test_dashboard_times_are_dates_for_daily_bars_and_say_utc_otherwise(tmp_path: Path) -> None:
    """A HOSE daily bar stamped at the 15:00 ICT close (08:00 UTC) reads as its date, not as
    "08:00:00.000"; intraday stamps keep their clock and name its zone, on the axis too."""
    import shutil
    import subprocess
    from importlib.resources import files

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = files("vietquant.viz").joinpath("assets", "dashboard.js").read_text(encoding="utf-8")
    consts = [
        re.search(rf"^const {name} = .*$", script, re.M).group(0)
        for name in ("DAY", "pad2", "fmtDateTime", "fmtWhen")
    ]
    functions = [
        re.search(rf"^function {name}\(.*?^\}}$", script, re.S | re.M).group(0)
        for name in ("fmtDate", "fmtClock", "sameTimeOfDay", "fmtTick")
    ]
    probe = tmp_path / "times.js"
    probe.write_text(
        "\n".join([*functions, *consts])
        + """
const daily = [0, 1, 2, 5].map((d) => Date.UTC(2026, 3, 20 + d, 8));
const intraday = [Date.UTC(2026, 3, 21, 2, 15), Date.UTC(2026, 3, 21, 2, 30)];
const when = (xs, i) => fmtWhen(xs[i], sameTimeOfDay(xs), true);
console.log(JSON.stringify({
  daily: when(daily, 1), intraday: when(intraday, 0), midnight: when([0, 86400000], 1),
  axis: [fmtTick(intraday[0], 'm', true), fmtTick(intraday[1], 'm')],
  axisDay: fmtTick(daily[1], 'd', true),
}));
""",
        encoding="utf-8",
    )
    done = subprocess.run([node, str(probe)], capture_output=True, text=True, check=True)
    assert json.loads(done.stdout) == {
        "daily": "2026-04-21",
        "intraday": "2026-04-21 02:15:00.000 UTC",
        "midnight": "1970-01-02",
        "axis": ["02:15 UTC", "02:30"],
        "axisDay": "2026-04-21",
    }


def _in_vietnamese(tmp_path: Path, texts: list[str]) -> list[str]:
    """``tr`` of ``dashboard.js`` with its own table, run on ``texts``."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = (Path(dashboard.__file__).parent / "assets" / "dashboard.js").read_text("utf-8")
    probe = tmp_path / "tr.js"
    probe.write_text(
        script[script.index("const VI = {") : script.index("const L10N_ATTRS")]
        + f"\nconsole.log(JSON.stringify({json.dumps(texts)}.map(tr)));\n",
        encoding="utf-8",
    )
    done = subprocess.run([node, str(probe)], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def test_the_notes_of_a_run_are_shown_in_vietnamese(tmp_path: Path) -> None:
    from vietquant import lab

    run = lab.run_backtest_config(
        {
            "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 80, "seed": 3}},
            "strategy": {"name": "buy_and_hold", "params": {}},
            "account": {"max_leverage": "2"},
        }
    )
    notes = run.payload["warnings"]
    assert len(notes) >= 6  # synthetic, simulated, no fees, no slippage, universe, venue, leverage
    shown = _in_vietnamese(tmp_path, notes)
    assert [n for n, vi in zip(notes, shown, strict=True) if n == vi] == []
    [share] = _in_vietnamese(
        tmp_path, ["12.5% of the rows with a factor value could not enter an IC."]
    )
    assert share.startswith("12,5% ")  # a decimal comma, as in the numbers of the charts


def test_every_reason_an_order_is_refused_for_has_vietnamese_text(tmp_path: Path) -> None:
    from datetime import date
    from decimal import Decimal as D

    from vietquant.core.domain import Side
    from vietquant.markets import get_market, get_rulebook
    from vietquant.markets.rulebook import halt_reason

    hose, book = get_market("vn.hose"), get_rulebook("vn.hnx")
    ended = book.at(date(2026, 12, 28))
    reasons = [
        hose.check_order(Side.BUY, D(quantity), price, D(20000))
        for quantity, price in (
            (0, None), (150, None), (600_000, None), (100, D("20010.5")), (100, D(30000)),
        )
    ]  # fmt: skip
    reasons += [f"trigger {reasons[-1]}", f"released order: {reasons[1]}"]
    reasons += [hose.check_order_type("STOP"), halt_reason(book.id, ended)]
    assert all(reasons)
    shown = _in_vietnamese(tmp_path, [f"2 order(s) rejected: {r}" for r in reasons])
    english = re.compile(r"\b(?:the|is|not|must|order|orders|from|quantity|price|outside)\b")
    for reason, text in zip(reasons, shown, strict=True):
        assert text.startswith("2 lệnh bị từ chối: ") and not english.search(text), reason
    assert shown[-1].endswith(halt_reason(book.id, ended, lang="vi"))  # one wording everywhere


def test_the_market_page_of_an_ended_venue_says_so_in_vietnamese(tmp_path: Path) -> None:
    """The page of a venue that takes no orders any more opens its notes with "Ended: <reason>.";
    on a Vietnamese page that line read "Ended: vn.hnx không nhận lệnh từ ngày …: no share is
    listed on HNX any more: …" because its full stop hid the reason from the table."""
    from vietquant.markets import get_rulebook
    from vietquant.markets.rulebook import halt_status
    from vietquant.viz.builders import market_payload

    note = market_payload("vn.hnx", 2026)["warnings"][0]
    reason = halt_status(get_rulebook("vn.hnx"))["halt_reason"]
    assert note == f"Ended: {reason}."
    [shown] = _in_vietnamese(tmp_path, [note])
    english = re.compile(r"\b(?:Ended|takes|orders|share|listed|moved|after|trade|stock)\b")
    assert shown.startswith("Đã ngừng giao dịch: vn.hnx không nhận lệnh từ ngày ")
    assert not english.search(shown), shown
