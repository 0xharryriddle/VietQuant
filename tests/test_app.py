"""Local web app: security guards, API behaviour, CSV workspace, SSE and static assets."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import shutil
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pytest

from vietquant.app.server import AppServer
from vietquant.rl.registry import list_envs
from vietquant.viz import validate_payload

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

ROOT = Path(__file__).resolve().parents[1]
BARS = ROOT / "examples" / "lab" / "synthetic_bars.csv"
JSON_HEADERS = {"Content-Type": "application/json", "X-VietQuant": "1"}
CSV_HEADERS = {"Content-Type": "text/csv", "X-VietQuant": "1"}
SMALL_BACKTEST = {
    "title": "tiny",
    "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 80, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "costs": {"commission_bps": "5"},
}
SMALL_BOOK = {"duration_s": 3, "seed": 1, "depth": 5, "snapshot_interval_ms": 100}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    app = AppServer(port=0, workspace=tmp_path_factory.mktemp("workspace")).start()
    yield app
    app.shutdown()


def call(server, method, path, body=None, headers=None, host=None):
    host_name, port = server._httpd.server_address[:2]
    conn = http.client.HTTPConnection(host_name, port, timeout=60)
    try:
        sent = dict(headers or {})
        if host is not None:
            sent["Host"] = host
        if isinstance(body, dict | list):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        conn.request(method, path, body=body, headers=sent)
        response = conn.getresponse()
        return response.status, response, response.read()
    finally:
        conn.close()


def post(server, path, body, **kwargs):
    return call(server, "POST", path, body, kwargs.pop("headers", JSON_HEADERS), **kwargs)


def error_of(raw: bytes) -> dict:
    return json.loads(raw)["error"]


def test_constructor_rejects_non_loopback(tmp_path):
    with pytest.raises(ValueError):
        AppServer(host="0.0.0.0", port=0, workspace=tmp_path)


def test_index_and_static_assets_carry_security_headers(server):
    for path, kind in [
        ("/", "text/html"),
        ("/static/index.html", "text/html"),
        ("/static/app.js", "text/javascript"),
        ("/static/app.css", "text/css"),
        ("/static/dashboard.js", "text/javascript"),
        ("/static/dashboard.css", "text/css"),
        ("/static/i18n.js", "text/javascript"),
        ("/healthz", "text/plain"),
    ]:
        status, response, body = call(server, "GET", path)
        assert status == 200, path
        assert response.getheader("Content-Type").startswith(kind)
        assert body
        csp = response.getheader("Content-Security-Policy")
        assert "default-src 'self'" in csp and "script-src 'self'" in csp
        assert "connect-src 'self'" in csp and "img-src 'self' data:" in csp
        assert response.getheader("Cache-Control") == "no-store"
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert response.getheader("Referrer-Policy") == "no-referrer"
    assert b"VietQuantDashboard" in call(server, "GET", "/static/dashboard.js")[2]


def test_catalog_lists_builtin_strategies(server):
    status, _, raw = call(server, "GET", "/api/catalog")
    catalog = json.loads(raw)
    assert status == 200
    assert {"sma_crossover", "buy_and_hold", "inverse_volatility"} <= set(catalog["strategies"])
    assert catalog["strategies"]["sma_crossover"]["params"]["fast"]
    from vietquant.backtest.execution import SLIPPAGE_MODELS

    assert {m["name"] for m in catalog["slippage_models"]} == set(SLIPPAGE_MODELS)
    assert "trend" in catalog["demos"]["backtests"] and "instrument" in catalog["demos"]["book"]
    assert catalog["flow_defaults"]["levels"] == 10
    assert {"vn.hose", "us.equity"} <= set(catalog["markets"])  # the Data page's venue choices


def test_backtest_returns_valid_payload(server):
    status, _, raw = post(server, "/api/backtest", SMALL_BACKTEST)
    result = json.loads(raw)
    assert status == 200
    validate_payload(result["payload"])
    assert result["payload"]["kind"] == "backtest"
    assert "performance" in result["summary"]


def test_backtest_sweep_and_factor(server):
    config = {
        **SMALL_BACKTEST,
        "sweep": {"x": {"param": "fast", "values": [3, 5]}, "metric": "sharpe"},
        "analysis": {"factor": {"type": "momentum", "lookback": 20, "skip": 2, "horizon": 5}},
    }
    status, _, raw = post(server, "/api/backtest", config)
    assert status == 200
    payload = json.loads(raw)["payload"]
    validate_payload(payload)
    assert payload["sweep"]["x_param"] == "fast" and payload["factor"] is not None


def test_book_returns_valid_payload(server):
    status, _, raw = post(server, "/api/book", SMALL_BOOK)
    payload = json.loads(raw)["payload"]
    assert status == 200
    validate_payload(payload)
    assert payload["kind"] == "orderbook" and payload["frames"]


def test_mm_eval(server):
    status, _, raw = post(server, "/api/mm-eval", {"episodes": 1, "episode_s": 5})
    result = json.loads(raw)
    assert status == 200
    assert {"tight_symmetric", "wide_symmetric", "inventory_skew"} == set(result["policies"])
    assert "mean_reward" in result["policies"]["tight_symmetric"]
    status, _, raw = post(server, "/api/mm-eval", {"episodes": 10_000})
    assert status == 400 and error_of(raw)["code"] == "invalid_config"


def test_post_requires_csrf_header_and_content_type(server):
    body = json.dumps(SMALL_BACKTEST)
    assert (
        post(server, "/api/backtest", body, headers={"Content-Type": "application/json"})[0] == 403
    )
    assert post(server, "/api/backtest", body, headers={"X-VietQuant": "1"})[0] == 403
    wrong = {"Content-Type": "text/plain", "X-VietQuant": "1"}
    assert post(server, "/api/backtest", body, headers=wrong)[0] == 403
    assert post(server, "/api/data?name=a.csv", "x", headers=JSON_HEADERS)[0] == 403
    foreign = {**JSON_HEADERS, "Origin": "http://evil.example"}
    assert post(server, "/api/backtest", body, headers=foreign)[0] == 403


def test_foreign_host_rejected(server):
    assert call(server, "GET", "/", host="evil.example")[0] == 403
    assert call(server, "GET", "/api/catalog", host="evil.example:8700")[0] == 403
    assert post(server, "/api/backtest", SMALL_BACKTEST, host="evil.example")[0] == 403
    assert call(server, "GET", "/healthz", host="localhost:1234")[0] == 200
    assert call(server, "GET", "/healthz", host="[::1]:1234")[0] == 200


def test_oversized_bodies_rejected(server):
    status, _, raw = post(server, "/api/backtest", b" " * ((1 << 20) + 1))
    assert status == 413 and error_of(raw)["code"] == "too_large"
    status, _, _ = post(
        server, "/api/data?name=big.csv", b"x" * ((20 << 20) + 1), headers=CSV_HEADERS
    )
    assert status == 413


def test_invalid_config_returns_message(server):
    bad = {**SMALL_BACKTEST, "strategy": {"name": "nope"}}
    status, _, raw = post(server, "/api/backtest", bad)
    error = error_of(raw)
    assert status == 400 and error["code"] == "invalid_config"
    assert "strategy.name must be one of" in error["message"]
    status, _, raw = post(server, "/api/backtest", "{not json")
    assert status == 400 and error_of(raw)["code"] == "invalid_json"
    status, _, raw = post(server, "/api/book", {"duration_s": 10_000})
    assert status == 400 and "duration_s" in error_of(raw)["message"]


def test_unexpected_failure_hides_details(server, monkeypatch):
    from vietquant import lab

    def boom(*args, **kwargs):
        raise RuntimeError("secret /private/path")

    monkeypatch.setattr(lab, "run_backtest_config", boom)
    status, _, raw = post(server, "/api/backtest", {**SMALL_BACKTEST, "title": "boom"})
    assert status == 500
    assert b"secret" not in raw and b"Traceback" not in raw


def test_csv_upload_roundtrip_preview_and_backtest(server):
    text = BARS.read_text()
    status, _, raw = post(server, "/api/data?name=bars.csv", text, headers=CSV_HEADERS)
    info = json.loads(raw)
    assert status == 201 and info["name"] == "bars.csv"
    assert info["symbols"] == ["VNA", "VNB", "VNC", "VND"] and info["rows"] == 2016
    assert info["start"] < info["end"]

    assert post(server, "/api/data?name=bars.csv", text, headers=CSV_HEADERS)[0] == 409
    assert post(server, "/api/data?name=bars.csv&replace=1", text, headers=CSV_HEADERS)[0] == 201

    status, _, raw = call(server, "GET", "/api/data")
    listing = json.loads(raw)
    # the workspace is shared with the other tests of this module, which add their own files
    assert status == 200 and "bars.csv" in [f["name"] for f in listing["files"]]

    status, _, raw = call(server, "GET", "/api/data/bars.csv")
    preview = json.loads(raw)
    assert status == 200 and preview["header"][0] == "symbol"
    assert len(preview["preview"]) == 20 and preview["rows"] == 2016

    config = {
        "data": {"csv": "bars.csv"},
        "strategy": {"name": "inverse_volatility", "params": {"window": 20, "rebalance_every": 10}},
        "benchmark": "VNA",
    }
    status, _, raw = post(server, "/api/backtest", config)
    assert status == 200
    payload = json.loads(raw)["payload"]
    validate_payload(payload)
    # an uploaded file is named, never called synthetic, and has no seed to show
    assert payload["data_provenance"] == {"source": "csv", "name": "bars.csv"}
    assert not any(w.startswith("Synthetic data") for w in payload["warnings"])


def same_size_bars(phase: float) -> str:
    """Four symbols of 200 daily bars whose every field has a fixed width, so two phases give
    files of the same size with different prices."""
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for k, symbol in enumerate(("AAA", "BBB", "CCC", "DDD")):
        for i in range(200):
            day = date(2023, 1, 2) + timedelta(days=i)
            close = 500 + 200 * math.sin(i / (6 + k) + phase + k)
            rows.append(
                f"{symbol},{day.isoformat()}T00:00:00Z,{close:.4f},{close * 1.01:.4f},"
                f"{close * 0.99:.4f},{close:.4f},1000"
            )
    return "\n".join(rows) + "\n"


CACHED_RUNS = [
    (
        "/api/backtest",
        {
            "data": {"csv": "same.csv"},
            "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        },
        lambda result: result["summary"]["performance"]["total_return"],
    ),
    (
        "/api/backtest/html",
        {
            "data": {"csv": "same.csv"},
            "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        },
        lambda page: embedded_payload(page)["series"]["equity"],
    ),
    (
        "/api/portfolio",
        {"data": {"csv": "same.csv"}, "lookback": 120},
        lambda result: result["summary"],
    ),
    ("/api/data/same.csv/inspect", {}, lambda result: result["payload"]["prices"]),
]


@pytest.mark.parametrize(("path", "body", "pick"), CACHED_RUNS, ids=[c[0] for c in CACHED_RUNS])
def test_a_replaced_file_is_read_again_even_with_the_same_size_and_time(tmp_path, path, body, pick):
    """A run, its export and the data report are memoised; a workspace file replaced since by
    one of the same size and modification time must not serve the old result."""

    def run(app):
        status, _, raw = post(app, path, body)
        assert status == 200, raw[:300]
        return pick(raw.decode() if path.endswith("/html") else json.loads(raw))

    target = tmp_path / "same.csv"
    first, second = same_size_bars(0.0), same_size_bars(1.5)
    assert len(first) == len(second) and first != second
    app = AppServer(port=0, workspace=tmp_path).start()
    try:
        target.write_text(first)
        before = run(app)
        stamp = target.stat()
        target.write_text(second)
        os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert (target.stat().st_size, target.stat().st_mtime_ns) == (
            stamp.st_size,
            stamp.st_mtime_ns,
        )
        again = run(app)
    finally:
        app.shutdown()
    fresh_app = AppServer(port=0, workspace=tmp_path).start()  # no cache: the oracle
    try:
        fresh = run(fresh_app)
    finally:
        fresh_app.shutdown()
    assert fresh != before
    assert again == fresh


def test_a_file_replaced_during_a_run_leaves_no_result_under_its_old_content(tmp_path):
    """The file is hashed for the key, replaced, and only then read by the run: that result
    belongs to the new content and must not answer for the old one when it comes back."""
    path, body, pick = CACHED_RUNS[0]
    target = tmp_path / "same.csv"
    first, second = same_size_bars(0.0), same_size_bars(1.5)
    app = AppServer(port=0, workspace=tmp_path)
    guard = app.guard_config

    def replaced_first(config):
        target.write_text(second)
        return guard(config)

    app.start()
    try:
        target.write_text(first)
        app.guard_config = replaced_first
        raced = pick(json.loads(post(app, path, body)[2]))
        app.guard_config = guard
        assert raced == pick(json.loads(post(app, path, body)[2]))
        target.write_text(first)
        restored = pick(json.loads(post(app, path, body)[2]))
    finally:
        app.shutdown()
    assert restored != raced


def test_the_data_listing_describes_the_replaced_file(tmp_path):
    target = tmp_path / "same.csv"
    first = same_size_bars(0.0)
    second = first.replace("AAA,", "ZZZ,")  # same size, other symbol
    app = AppServer(port=0, workspace=tmp_path).start()
    try:
        target.write_text(first)
        assert json.loads(call(app, "GET", "/api/data/same.csv")[2])["symbols"][0] == "AAA"
        stamp = target.stat()
        target.write_text(second)
        os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        info = json.loads(call(app, "GET", "/api/data/same.csv")[2])
    finally:
        app.shutdown()
    assert info["symbols"] == ["BBB", "CCC", "DDD", "ZZZ"]


def test_csv_upload_validation(server):
    for body in (
        "not,a,bar,file\n1,2,3,4\n",
        "\xff\xfe",
        "symbol,timestamp,open,high,low,close,volume\n",
    ):
        raw_body = body.encode("latin-1")
        status, _, raw = post(server, "/api/data?name=bad.csv", raw_body, headers=CSV_HEADERS)
        assert status == 400 and error_of(raw)["code"] == "invalid_csv", body
    for name in ("../evil.csv", "a/b.csv", "evil.txt", ".hidden.csv", "a..b.csv", "x y.csv", ""):
        status, _, raw = post(
            server, f"/api/data?name={quote(name, safe='')}", "x", headers=CSV_HEADERS
        )
        assert status == 400 and error_of(raw)["code"] == "invalid_name", name


def test_path_traversal_rejected(server, tmp_path):
    for path in [
        "/static/../server.py",
        "/static/%2e%2e/server.py",
        "/static/..%2fserver.py",
        "/static/__init__.py",
        "/static/",
        "/api/data/..%2f..%2fetc%2fpasswd",
        "/api/data/../server.py",
        "/api/data/passwd",
        "/api/data/.hidden.csv",
    ]:
        status, _, _ = call(server, "GET", path)
        assert status in (400, 404), path
    for csv_path in [
        "/etc/passwd",
        "../outside.csv",
        "sub/../../x.csv",
        "C:\\x.csv",
        "~/x.csv",
        "nope.csv",
    ]:
        config = {**SMALL_BACKTEST, "data": {"csv": csv_path}}
        status, _, raw = post(server, "/api/backtest", config)
        assert status == 400 and error_of(raw)["code"] == "invalid_config", csv_path


def test_symlink_escape_rejected(server, tmp_path):
    outside = tmp_path / "outside.csv"
    shutil.copy(BARS, outside)
    link = server.workspace / "link.csv"
    link.symlink_to(outside)
    try:
        config = {**SMALL_BACKTEST, "data": {"csv": "link.csv"}}
        status, _, raw = post(server, "/api/backtest", config)
        assert status == 400 and "workspace" in error_of(raw)["message"]
    finally:
        link.unlink()


def test_html_export_is_self_contained(server):
    status, response, raw = post(server, "/api/backtest/html", SMALL_BACKTEST)
    page = raw.decode()
    assert status == 200 and response.getheader("Content-Type").startswith("text/html")
    assert "attachment" in response.getheader("Content-Disposition")
    assert 'id="vq-data"' in page and "VietQuantDashboard" in page
    assert "http://" not in page.replace("http://www.w3.org", "")
    assert "<link" not in page and "src=" not in page
    status, _, raw = post(server, "/api/book/html", SMALL_BOOK)
    assert status == 200 and b'"kind":"orderbook"' in raw.replace(b" ", b"")


def embedded_payload(page: str) -> dict:
    start = page.index('id="vq-data">') + len('id="vq-data">')
    return json.loads(page[start : page.index("</script>", start)])


def test_trend_demo_runs_as_served_with_the_cash_the_form_shows(server):
    """UX-01: the trend demo leaves account out. The form's empty initial-cash field shows the
    catalog default; the run must start from that cash, as if it had been typed in."""
    catalog = json.loads(call(server, "GET", "/api/catalog")[2])
    demo = catalog["demos"]["backtests"]["trend"]
    cash = catalog["defaults"]["account"]["initial_cash"]
    status, _, raw = post(server, "/api/backtest", demo)
    assert status == 200
    served = json.loads(raw)
    status, _, raw = post(server, "/api/backtest", {**demo, "account": {"initial_cash": cash}})
    typed = json.loads(raw)
    assert status == 200
    equity = served["payload"]["series"]["equity"]
    # SMA 20/100 holds nothing before bar 100, so the first equity point is the starting cash
    assert equity[0] == pytest.approx(float(cash)) and float(cash) > 0
    assert equity == typed["payload"]["series"]["equity"]


def test_exports_name_synthetic_data_and_its_seed(server):
    """UX-02/UX-10: the downloaded dashboard and tearsheet say the prices are generated and give
    the seed, and that seed regenerates the very prices the report shows."""
    from vietquant.data.spec import load_data

    status, _, raw = post(server, "/api/backtest/html", SMALL_BACKTEST)
    assert status == 200
    payload = embedded_payload(raw.decode())
    assert payload["data_provenance"] == {"source": "synthetic", "seed": 3}
    assert payload["warnings"][0].startswith("Synthetic data, seed 3: generated by a random model")
    regenerated = load_data(SMALL_BACKTEST["data"]).data
    for symbol, series in payload["prices"].items():
        closes = [float(c) for c in regenerated.series(symbol, "close")[1]]
        assert series["c"] == pytest.approx(closes)
    other = load_data({"synthetic": {**SMALL_BACKTEST["data"]["synthetic"], "seed": 4}}).data
    assert payload["prices"]["AAA"]["c"] != pytest.approx(
        [float(c) for c in other.series("AAA", "close")[1]]
    )

    status, _, raw = post(server, "/api/backtest/tearsheet", SMALL_BACKTEST)
    page = raw.decode()
    assert status == 200
    assert "synthetic data, seed 3" in page  # in the provenance line, in place of "synthetic"
    assert " · synthetic · " not in page
    assert "Synthetic data, seed 3: generated by a random model" in page


def test_order_book_records_the_seed_it_simulated(server):
    """A book config without a seed runs on the spec's seed; the label names that one."""
    status, _, raw = post(server, "/api/book", {k: v for k, v in SMALL_BOOK.items() if k != "seed"})
    payload = json.loads(raw)["payload"]
    assert status == 200
    seed = payload["data_provenance"]["seed"]
    assert payload["data_provenance"]["source"] == "synthetic"
    assert f"seed {seed}" in payload["subtitle"]  # the simulator's own provenance item


def test_html_export_follows_the_requested_language(server):
    for query, lang in (("", "en"), ("?lang=en", "en"), ("?lang=vi", "vi")):
        status, _, raw = post(server, f"/api/backtest/html{query}", SMALL_BACKTEST)
        assert status == 200 and f'<html lang="{lang}">' in raw.decode()
    status, _, raw = post(server, "/api/backtest/html?lang=fr", SMALL_BACKTEST)
    assert status == 400 and error_of(raw)["code"] == "invalid_config"


def read_events(response, minimum_frames: int) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    name = None
    frames = 0
    while frames < minimum_frames:
        line = response.fp.readline().decode().rstrip("\n")
        if not line:
            continue
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            events.append((name, json.loads(line[6:])))
            frames += name == "frame"
    return events


def test_live_sse_streams_meta_then_frames(server):
    host, port = server._httpd.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        conn.request("GET", "/api/live?seed=3&speed=1000&duration=5")
        response = conn.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type") == "text/event-stream"
        assert "default-src 'self'" in response.getheader("Content-Security-Policy")
        events = read_events(response, 5)
    finally:
        conn.close()
    assert events[0][0] == "meta" and events[0][1]["instrument"]["symbol"]
    frames = [data for name, data in events if name == "frame"]
    assert len(frames) >= 5 and "bids" in frames[0] and "trades" in frames[0]


def test_live_rejects_bad_parameters(server):
    for query in ("speed=0", "speed=1001", "speed=abc", "duration=0", "seed=-1"):
        status, _, raw = call(server, "GET", f"/api/live?{query}")
        assert status == 400 and error_of(raw)["code"] == "invalid_config", query


def test_unknown_routes_and_methods(server):
    assert call(server, "GET", "/nope")[0] == 404
    assert call(server, "GET", "/api/backtest")[0] == 404
    assert post(server, "/api/nope", {})[0] == 404


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize(
    "path",
    [
        "src/vietquant/app/static/app.js",
        "src/vietquant/app/static/i18n.js",
        "src/vietquant/viz/assets/dashboard.js",
    ],
)
def test_javascript_parses(path):
    result = subprocess.run(
        ["node", "--check", str(ROOT / path)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- design tokens (docs/design.md)
TEXT_ROLES = ("text", "text-2", "text-3", "accent", "up", "down", "warn")
SURFACES = ("bg", "surface", "sunken")
_SIMPLE = re.compile(r"\.[\w-]+|#[\w-]+|\[[^\]]*\]|::?[\w-]+(?:\([^)]*\))?|\*|[a-zA-Z][\w-]*")


def _top_level(text: str, sep: str) -> list[str]:
    """``text`` split on ``sep`` outside parentheses (``:not(a, b)`` stays whole)."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch == "(") - (ch == ")")
        if depth == 0 and (ch == sep or (sep == " " and ch.isspace())):
            parts.append(text[start:i])
            start = i + 1
    return [p.strip() for p in [*parts, text[start:]] if p.strip()]


def _theme_tokens() -> dict[str, dict[str, str]]:
    css = (ROOT / "src/vietquant/viz/assets/dashboard.css").read_text(encoding="utf-8")

    def block(selector: str) -> dict[str, str]:
        start = css.index(selector + " {") + len(selector) + 2
        return dict(
            re.findall(r"--([\w-]+):\s*(#[0-9a-f]{6})\b", css[start : css.index("}", start)])
        )

    light, dark = block(":root"), block(':root[data-theme="dark"]')
    assert block(':root:not([data-theme="light"])') == dark  # the system and the switch agree
    return {"light": light, "dark": {**light, **dark}}


def _css_rules() -> list[tuple[list[frozenset[str]], str | None, str | None]]:
    """(compound selectors, colour token, background token) of every selector in the app CSS."""
    out = []
    for name in ("viz/assets/dashboard.css", "app/static/app.css"):
        css = (ROOT / "src/vietquant" / name).read_text(encoding="utf-8")
        css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
        for head, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
            color = re.search(r"(?<![\w-])color:\s*var\(--([\w-]+)\)", body)
            fill = re.search(r"background(?:-color)?:\s*var\(--([\w-]+)\)", body)
            if not (color or fill):
                continue
            for selector in _top_level(head, ","):
                plain = re.sub(r"\s*[>+~]\s*", " ", selector)
                compounds = [frozenset(_SIMPLE.findall(c)) for c in _top_level(plain, " ")]
                out.append((compounds, color and color[1], fill and fill[1]))
    return out


def _drawn_pairs() -> set[tuple[str, str]]:
    """Text colour on background pairs the CSS draws: both set by one rule, a colour set on the
    same element as a fill state (``.btn-primary`` under ``.btn-primary:hover``), or a colour set
    inside a filled element (``.upload p`` inside ``.upload.over``) unless a rule for that filled
    state sets the colour again (``.upload.over p``)."""
    rules = _css_rules()
    texts = [(c, color) for c, color, _ in rules if color]
    pairs = set()
    for compounds, color, fill in rules:
        if not fill:
            continue
        last = compounds[-1]
        if color:
            pairs.add((color, fill))
        for inner, ink in texts:
            same = len(inner) == len(compounds) and inner[:-1] == compounds[:-1]
            if not color and same and inner[-1] < last:
                pairs.add((ink, fill))
            inside = any(c <= last for c in inner[:-1])
            again = any(o != inner and o[-1] >= inner[-1] and last in o[:-1] for o, _ in texts)
            if inside and not again:
                pairs.add((ink, fill))
    return pairs


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_design_tokens_meet_the_contrast_the_design_asks_for(theme):
    """UX-15: docs/design.md asks 4.5:1 for every text role on the page surfaces, 3:1 for control
    borders, and 4.5:1 for each text and background pair the app and dashboard CSS draw."""
    from vietquant.video.design import contrast

    tk = _theme_tokens()[theme]
    low = [
        (ink, ground, round(contrast(tk[ink], tk[ground]), 2))
        for ink, ground in {*((r, s) for r in TEXT_ROLES for s in SURFACES), *_drawn_pairs()}
        if contrast(tk[ink], tk[ground]) < 4.5
    ]
    assert not low, low
    assert all(contrast(tk["line-strong"], tk[s]) >= 3 for s in ("bg", "surface"))


def test_catalog_exposes_plugin_names(server):
    from vietquant import plugins

    plugins.register_slippage_model("app_test_slip", lambda params: None)
    try:
        catalog = json.loads(call(server, "GET", "/api/catalog")[2])
    finally:
        plugins.slippage_models._registered.pop("app_test_slip", None)
    found = catalog["plugins"]
    assert {"data_sources", "cost_models", "slippage_models", "market_makers", "describe"} <= set(
        found
    )
    assert "app_test_slip" in found["slippage_models"]
    assert "fixed_bps" not in found["slippage_models"]


def test_inspect_returns_dataset_dashboard_payload(server):
    assert post(server, "/api/data?name=quality.csv", BARS.read_text(), headers=CSV_HEADERS)[0] in (
        201,
        409,
    )
    status, _, raw = post(server, "/api/data/quality.csv/inspect", {})
    result = json.loads(raw)
    assert status == 200 and result["payload"]["kind"] == "dataset"
    validate_payload(result["payload"])
    assert result["payload"]["symbol_stats"]["symbol"] == ["VNA", "VNB", "VNC", "VND"]
    assert "score" in result["summary"]
    status, _, raw = post(server, "/api/data/quality.csv/inspect", {"frequency": "1d"})
    assert status == 200 and json.loads(raw)["summary"]["frequency"] == "1d"


def test_inspect_is_guarded_like_other_posts(server):
    path = "/api/data/quality.csv/inspect"
    body = json.dumps({})
    assert post(server, path, body, headers={"Content-Type": "application/json"})[0] == 403
    assert post(server, path, body, headers={"X-VietQuant": "1"})[0] == 403
    foreign = {**JSON_HEADERS, "Origin": "http://evil.example"}
    assert post(server, path, {}, headers=foreign)[0] == 403
    assert post(server, path, {}, host="evil.example")[0] == 403
    assert call(server, "GET", path)[0] == 400  # not a GET route: parsed as an invalid file name


@pytest.mark.parametrize(
    ("name", "body", "status"),
    [
        ("../etc.csv", {}, 400),
        ("quality.txt", {}, 400),
        ("missing.csv", {}, 404),
        ("quality.csv", {"frequency": 5}, 400),
        ("quality.csv", {"frequency": "x" * 40}, 400),
        ("quality.csv", {"other": 1}, 400),
        ("quality.csv", [], 400),
        ("quality.csv", {"frequency": "1month"}, 400),
        ("quality.csv", {"market": 5}, 400),
    ],
)
def test_inspect_rejects_bad_requests(server, name, body, status):
    post(server, "/api/data?name=quality.csv", BARS.read_text(), headers=CSV_HEADERS)
    assert post(server, f"/api/data/{quote(name, safe='')}/inspect", body)[0] == status


def weekday_bars_at_utc_midnight(count: int) -> str:
    """Weekday daily bars stamped 00:00Z, the way a date-only source writes them."""
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    day = date(2024, 1, 2)
    while len(rows) <= count:
        if day.weekday() < 5:
            rows.append(f"VNA,{day.isoformat()}T00:00:00Z,100,101,99,100,1000")
        day += timedelta(days=1)
    return "\n".join(rows) + "\n"


def test_inspect_dates_daily_bars_on_the_chosen_venue(server):
    """UX-07: without a venue a bar at 00:00Z belongs to the previous UTC day, so every Monday
    bar lands on a Sunday and the weekdays look like gaps. On the HOSE calendar the same bars
    are the venue's trading days and have no gap."""
    csv = weekday_bars_at_utc_midnight(286)
    post(server, "/api/data?name=weekdays.csv&replace=1", csv, headers=CSV_HEADERS)
    path = "/api/data/weekdays.csv/inspect"
    utc = json.loads(post(server, path, {})[2])["summary"]
    status, _, raw = post(server, path, {"market": "vn.hose"})
    venue = json.loads(raw)
    assert status == 200 and utc["issues"]["gap"] > 0
    assert venue["summary"]["issues"]["gap"] == 0
    assert venue["summary"]["score"] > utc["score"]
    assert venue["payload"]["subtitle"].endswith("vn.hose calendar")
    validate_payload(venue["payload"])


def test_inspect_refuses_an_unknown_market_by_name(server):
    post(server, "/api/data?name=quality.csv", BARS.read_text(), headers=CSV_HEADERS)
    status, _, raw = post(server, "/api/data/quality.csv/inspect", {"market": "vn.nope"})
    error = error_of(raw)
    assert status == 400 and error["code"] == "invalid_config"
    assert "'vn.nope'" in error["message"] and "vn.hose" in error["message"]


def test_tearsheet_export_is_standalone_and_guarded(server):
    status, response, raw = post(server, "/api/backtest/tearsheet", SMALL_BACKTEST)
    page = raw.decode()
    assert status == 200 and response.getheader("Content-Type").startswith("text/html")
    assert "tearsheet" in response.getheader("Content-Disposition")
    assert "<svg" in page and "<script" not in page and "<link" not in page
    body = json.dumps(SMALL_BACKTEST)
    assert (
        post(server, "/api/backtest/tearsheet", body, headers={"Content-Type": "application/json"})[
            0
        ]
        == 403
    )
    assert post(server, "/api/backtest/tearsheet", {"data": 1})[0] == 400


SMALL_STUDY = {
    "title": "tiny study",
    "data": {"synthetic": {"symbols": ["IDX"], "periods": 300, "seed": 4}},
    "spec": {"vol_window": 10, "dir_window": 10, "percentile_window": 60, "min_duration": 3},
    "indicators": ["realized_vol", "efficiency_ratio"],
    "strategies": {"trend": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}}},
}


def test_regime_study_returns_valid_payload_and_summary(server):
    status, _, raw = post(server, "/api/regime-study", SMALL_STUDY)
    result = json.loads(raw)
    assert status == 200
    validate_payload(result["payload"])
    assert result["payload"]["kind"] == "regime"
    assert result["summary"]["regimes"]["n_switches"] >= 0 and "uses" in result["summary"]
    assert "look-ahead" in result["summary"]["lookahead"]["note"].lower()


def test_catalog_serves_the_regime_demo(server):
    demo = json.loads(call(server, "GET", "/api/catalog")[2])["demos"]["regime"]
    assert demo["data"]["synthetic"]["periods"] == 3000 and "validation" in demo


def test_regime_study_is_guarded_like_other_posts(server):
    body = json.dumps(SMALL_STUDY)
    path = "/api/regime-study"
    assert post(server, path, body, headers={"Content-Type": "application/json"})[0] == 403
    assert post(server, path, body, headers={"X-VietQuant": "1"})[0] == 403
    wrong = {"Content-Type": "text/plain", "X-VietQuant": "1"}
    assert post(server, path, body, headers=wrong)[0] == 403
    foreign = {**JSON_HEADERS, "Origin": "http://evil.example"}
    assert post(server, path, body, headers=foreign)[0] == 403
    assert post(server, path, SMALL_STUDY, host="evil.example")[0] == 403
    assert post(server, path + "/html", body, headers={"X-VietQuant": "1"})[0] == 403
    status, _, raw = post(server, path, b" " * ((1 << 20) + 1))
    assert status == 413 and error_of(raw)["code"] == "too_large"
    assert call(server, "GET", path)[0] == 404


def test_regime_study_rejects_invalid_config_with_field_names(server):
    for config, field in [
        ({**SMALL_STUDY, "bogus": 1}, "bogus"),
        ({**SMALL_STUDY, "spec": {"shift": 0}}, "spec.shift"),
        ({**SMALL_STUDY, "symbol": "NOPE"}, "symbol"),
    ]:
        status, _, raw = post(server, "/api/regime-study", config)
        error = error_of(raw)
        assert status == 400 and error["code"] == "invalid_config" and field in error["message"]
    status, _, raw = post(server, "/api/regime-study", "{not json")
    assert status == 400 and error_of(raw)["code"] == "invalid_json"
    status, _, raw = post(server, "/api/regime-study", [1])
    assert status == 400 and error_of(raw)["code"] == "invalid_config"


def test_regime_study_csv_paths_stay_in_workspace(server):
    for csv_path in ["/etc/passwd", "../outside.csv", "C:\\x.csv", "~/x.csv", "nope.csv"]:
        config = {**SMALL_STUDY, "data": {"csv": csv_path}}
        status, _, raw = post(server, "/api/regime-study", config)
        assert status == 400 and error_of(raw)["code"] == "invalid_config", csv_path


def test_regime_study_runs_on_uploaded_csv(server):
    post(server, "/api/data?name=regime_bars.csv&replace=1", BARS.read_text(), headers=CSV_HEADERS)
    config = {
        **SMALL_STUDY,
        "data": {"csv": "regime_bars.csv"},
        "symbol": "AAA",
        "strategies": {},
    }
    info = json.loads(call(server, "GET", "/api/data/regime_bars.csv")[2])
    config["symbol"] = info["symbols"][0]
    status, _, raw = post(server, "/api/regime-study", config)
    assert status == 200 and json.loads(raw)["payload"]["price"]["symbol"] == config["symbol"]


def test_regime_study_html_export_is_self_contained(server):
    status, response, raw = post(server, "/api/regime-study/html", SMALL_STUDY)
    page = raw.decode()
    assert status == 200 and "attachment" in response.getheader("Content-Disposition")
    assert 'id="vq-data"' in page and '"kind":"regime"' in page.replace(" ", "")
    assert "<link" not in page and "src=" not in page


def test_regime_study_failure_hides_details(server, monkeypatch):
    from vietquant.app import server as server_module

    def boom(*args, **kwargs):
        raise RuntimeError("secret /private/path")

    monkeypatch.setattr(server_module, "run_regime_study", boom)
    status, _, raw = post(server, "/api/regime-study", {**SMALL_STUDY, "title": "boom"})
    assert status == 500 and b"secret" not in raw and b"Traceback" not in raw


SMALL_RL = {
    "title": "tiny rl",
    "seed": 1,
    "env": {
        "id": "vietquant/Trading-v0",
        "config": {
            "data": {"synthetic": {"symbols": ["SYN"], "periods": 400, "seed": 3}},
            "features": ["returns:1", "rsi:14"],
            "episode_length": 20,
            "random_start": True,
        },
    },
    "split": {"train_end": "2019-10-01T00:00:00Z"},
    "agent": {"name": "q_learning", "params": {"bins": 3}},
    "train": {"episodes": 20, "eval_every": 10, "eval_episodes": 2},
    "evaluate": {"episodes": 6, "n_boot": 100},
}


def with_changes(base, **changes):
    import copy

    out = copy.deepcopy(base)
    for path, value in changes.items():
        node = out
        *parents, leaf = path.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return out


def test_rl_experiment_returns_valid_payload_and_summary(server):
    status, _, raw = post(server, "/api/rl-experiment", SMALL_RL)
    result = json.loads(raw)
    assert status == 200
    validate_payload(result["payload"])
    assert result["payload"]["kind"] == "rl"
    assert result["summary"]["test"]["episodes"] == 6
    assert result["summary"]["train"]["episodes"] == 20
    assert any("tradable" in w for w in result["summary"]["warnings"])


def test_catalog_serves_the_rl_demo_and_environment_list(server):
    catalog = json.loads(call(server, "GET", "/api/catalog")[2])
    demo = catalog["demos"]["rl"]
    assert demo["env"]["id"] == "vietquant/Trading-v0" and demo["agent"]["name"] == "linear_q"
    envs = {e["id"]: e for e in catalog["rl"]["envs"]}
    assert set(envs) == set(list_envs())
    assert envs["vietquant/Execution-v0"]["default_baselines"][0] == "twap"
    assert (
        "cem" in catalog["rl"]["agents"] and "random" in envs["vietquant/Trading-v0"]["baselines"]
    )
    assert catalog["limits"]["rl_max_train_episodes"] >= 100


def test_rl_experiment_is_guarded_like_other_posts(server):
    body = json.dumps(SMALL_RL)
    path = "/api/rl-experiment"
    assert post(server, path, body, headers={"Content-Type": "application/json"})[0] == 403
    assert post(server, path, body, headers={"X-VietQuant": "1"})[0] == 403
    foreign = {**JSON_HEADERS, "Origin": "http://evil.example"}
    assert post(server, path, body, headers=foreign)[0] == 403
    assert post(server, path, SMALL_RL, host="evil.example")[0] == 403
    assert post(server, path + "/html", body, headers={"X-VietQuant": "1"})[0] == 403
    assert post(server, path, b" " * ((1 << 20) + 1))[0] == 413
    assert call(server, "GET", path)[0] == 404


def test_rl_experiment_rejects_invalid_config_with_field_names(server):
    for config, field in [
        ({**SMALL_RL, "bogus": 1}, "bogus"),
        (with_changes(SMALL_RL, **{"agent": {"name": "nope"}}), "agent.name"),
        (with_changes(SMALL_RL, **{"split": {"train_end": "2030-01-01T00:00:00Z"}}), "split"),
    ]:
        status, _, raw = post(server, "/api/rl-experiment", config)
        error = error_of(raw)
        assert status == 400 and error["code"] == "invalid_config" and field in error["message"]
    assert error_of(post(server, "/api/rl-experiment", "{not json")[2])["code"] == "invalid_json"
    for body in ([1], {}):
        status, _, raw = post(server, "/api/rl-experiment", body)
        assert status == 400 and error_of(raw)["code"] == "invalid_config"


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"train.episodes": 3001}, "train.episodes"),
        ({"train.eval_episodes": 21}, "train.eval_episodes"),
        ({"evaluate.episodes": 101}, "evaluate.episodes"),
        ({"evaluate.n_boot": 5001}, "evaluate.n_boot"),
        ({"env.config.episode_length": 1001}, "at most 1000 steps"),
        (
            {"env.config.data": {"synthetic": {"symbols": ["A"], "periods": 5001, "seed": 1}}},
            "periods",
        ),
        (
            {
                "env.config.data": {
                    "synthetic": {"symbols": list("ABCDEFGHI"), "periods": 400, "seed": 1}
                }
            },
            "symbols",
        ),
        ({"env.config.data": {"parquet": "/etc/x.parquet"}}, "synthetic or workspace CSV"),
        ({"agent": {"name": "linear_q", "params": {"degree": 3}}}, "agent.params.degree"),
        ({"agent": {"name": "cem", "params": {"population": 65}}}, "agent.params.population"),
        ({"wrappers": [{"name": "frame_stack", "k": 9}]}, "wrappers[0].k"),
    ],
)
def test_rl_experiment_work_is_bounded(server, changes, field):
    # each request is rejected before any simulation runs, so these return immediately
    status, _, raw = post(server, "/api/rl-experiment", with_changes(SMALL_RL, **changes))
    error = error_of(raw)
    assert status == 400 and error["code"] == "invalid_config" and field in error["message"]


def test_rl_experiment_total_work_is_bounded(server):
    config = with_changes(SMALL_RL, **{"train.episodes": 3000, "env.config.episode_length": 1000})
    started = time.perf_counter()
    status, _, raw = post(server, "/api/rl-experiment", config)
    assert status == 400 and "too large" in error_of(raw)["message"]
    assert time.perf_counter() - started < 5 * _TIME_SCALE
    book = {
        "seed": 1,
        "env": {"id": "vietquant/MarketMaking-v0", "config": {"episode_s": 300}},
        "agent": {"name": "random"},
        "train": {"episodes": 2000},
    }
    status, _, raw = post(server, "/api/rl-experiment", book)
    assert status == 400 and "too large" in error_of(raw)["message"]


def test_rl_experiment_csv_paths_stay_in_workspace(server):
    for csv_path in ["/etc/passwd", "../outside.csv", "C:\\x.csv", "~/x.csv", "nope.csv"]:
        config = with_changes(SMALL_RL, **{"env.config.data": {"csv": csv_path}})
        status, _, raw = post(server, "/api/rl-experiment", config)
        assert status == 400 and error_of(raw)["code"] == "invalid_config", csv_path


def test_rl_experiment_runs_on_uploaded_csv(server):
    post(server, "/api/data?name=rl_bars.csv&replace=1", BARS.read_text(), headers=CSV_HEADERS)
    config = with_changes(
        SMALL_RL,
        **{
            "env.config.data": {"csv": "rl_bars.csv"},
            "env.config.symbol": "VNA",
            "split": {"train_end": "2023-09-01T00:00:00Z"},
        },
    )
    status, _, raw = post(server, "/api/rl-experiment", config)
    assert status == 200 and json.loads(raw)["summary"]["test"]["episodes"] == 6


def test_rl_experiment_html_export_is_self_contained(server):
    status, response, raw = post(server, "/api/rl-experiment/html", SMALL_RL)
    page = raw.decode()
    assert status == 200 and "attachment" in response.getheader("Content-Disposition")
    assert "vietquant-rl-experiment.html" in response.getheader("Content-Disposition")
    assert 'id="vq-data"' in page and '"kind":"rl"' in page.replace(" ", "")
    assert "<link" not in page and "src=" not in page


def test_rl_experiment_failure_hides_details(server, monkeypatch):
    from vietquant.app import server as server_module

    def boom(*args, **kwargs):
        raise RuntimeError("secret /private/path")

    monkeypatch.setattr(server_module, "run_rl_experiment", boom)
    status, _, raw = post(server, "/api/rl-experiment", {**SMALL_RL, "title": "boom"})
    assert status == 500 and b"secret" not in raw and b"Traceback" not in raw


def test_rl_page_is_wired_into_the_app_shell():
    script = (ROOT / "src/vietquant/app/static/app.js").read_text(encoding="utf-8")
    for needle in ("id: 'rl'", "/api/rl-experiment/html", "route: 'rl'", "t('train_an_rl_agent')"):
        assert needle in script, needle
