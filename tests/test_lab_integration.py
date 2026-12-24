"""End-to-end lab paths: config → engine/simulator → analytics → payload → HTML, CLI, tool, live."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant import lab
from vietquant.app import AppServer
from vietquant.data.spec import load_data
from vietquant.localtool.dispatch import invoke_local_tool
from vietquant.market.payload import _bucket_trades
from vietquant.market.spec import book_spec
from vietquant.viz import dashboard

ROOT = Path(__file__).resolve().parents[1]

SMALL_BACKTEST = {
    "title": "integration",
    "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC", "DDD"], "periods": 260, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "costs": {"commission_bps": "5", "sell_tax_bps": "10"},
    "slippage": {"model": "fixed_bps", "bps": "2"},
    "benchmark": "AAA",
    "analysis": {"rolling_window": 20, "factor": {"type": "momentum", "lookback": 40, "skip": 5}},
    "sweep": {
        "x": {"param": "fast", "values": [3, 5]},
        "y": {"param": "slow", "values": [20, 30]},
    },
}

SMALL_BOOK = {
    "instrument": {"symbol": "TEST", "tick_size": "0.01"},
    "duration_s": 8,
    "seed": 5,
    "snapshot_interval_ms": 100,
    "depth": 10,
    "agent": {"type": "avellaneda_stoikov"},
}


def _run_cli(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "vietquant", *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_backtest_config_produces_valid_dashboard_and_is_deterministic() -> None:
    first = lab.run_backtest_config(deepcopy(SMALL_BACKTEST))
    second = lab.run_backtest_config(deepcopy(SMALL_BACKTEST))
    dashboard.validate_payload(first.payload)
    assert first.summary == second.summary
    payload = first.payload
    assert len(payload["series"]["t"]) == len(payload["series"]["equity"]) == 260
    assert payload["series"]["benchmark"] is not None
    assert payload["factor"]["ic"]["t"] and payload["sweep"]["matrix"]
    assert len(payload["sweep"]["matrix"]) == 2 and len(payload["sweep"]["matrix"][0]) == 2
    assert first.summary["sweep"]["trials"] == 4
    assert {m["key"] for m in payload["metrics"]} >= {"sharpe", "max_drawdown", "dsr", "psr"}
    html = dashboard.render_dashboard(payload)
    assert "http://" not in html and "https://" not in html


def test_backtest_equity_reconciles_with_fills_and_final_positions() -> None:
    run = lab.run_backtest_config(deepcopy(SMALL_BACKTEST))
    result = run.result
    fees = sum(fill.fee for fill in result.fills)
    assert run.summary["trading"]["fees"] == pytest.approx(float(fees))
    assert result.equity[0] == result.cash[0]
    assert run.summary["fills"] == len(result.fills) > 0


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda c: c["strategy"].update(name="unknown"), "strategy.name"),
        (lambda c: c.update(benchmark="ZZZ"), "benchmark"),
        (lambda c: c["costs"].update(commission_bps="-1"), "commission_bps"),
        (lambda c: c.update(extra=1), "unknown keys"),
        (lambda c: c["data"].update(csv="x.csv"), "exactly one"),
        (lambda c: c["sweep"]["x"].update(values=list(range(41))), "1-40 values"),
    ],
)
def test_backtest_config_rejects_invalid_input(mutation, message: str) -> None:
    config = deepcopy(SMALL_BACKTEST)
    mutation(config)
    with pytest.raises(lab.LabConfigError, match=message):
        lab.run_backtest_config(config)


def test_csv_backtest_matches_synthetic_backtest(tmp_path: Path) -> None:
    from vietquant.data.bars import write_bars_csv

    loaded = load_data(SMALL_BACKTEST["data"])
    bars = [
        loaded.data.bar(symbol, ts)
        for symbol in loaded.data.symbols
        for ts in loaded.data.series(symbol, "close")[0]
    ]
    with (tmp_path / "bars.csv").open("w", encoding="utf-8", newline="") as stream:
        write_bars_csv(bars, stream)
    config = deepcopy(SMALL_BACKTEST)
    config["data"] = {"csv": "bars.csv"}
    from_csv = lab.run_backtest_config(config, base_dir=tmp_path)
    synthetic = lab.run_backtest_config(deepcopy(SMALL_BACKTEST))
    assert from_csv.result.equity == synthetic.result.equity
    assert from_csv.result.fills == synthetic.result.fills


def test_book_payload_is_consistent_with_simulation() -> None:
    spec = book_spec(SMALL_BOOK)
    simulation = lab.run_book(spec)
    payload = lab.book_payload(spec, simulation)
    dashboard.validate_payload(payload)
    assert len(payload["frames"]) == len(simulation.snapshots)
    assert len(payload["trades"]) == len(simulation.trades) > 0
    bucketed = sum(len(b) for b in _bucket_trades(simulation.snapshots, simulation.trades))
    assert bucketed == len(simulation.trades)
    for frame in payload["frames"]:
        if frame["bids"] and frame["asks"]:
            assert frame["bids"][0][0] < frame["asks"][0][0]
    assert payload["agent"] is not None and payload["agent"]["t"]


def test_stream_frames_match_batch_payload() -> None:
    spec = book_spec(SMALL_BOOK)
    batch = lab.book_payload(spec, lab.run_book(spec))
    streamed = list(lab.stream_frames(spec))
    assert len(streamed) == len(batch["frames"])
    for live, frame in zip(streamed, batch["frames"], strict=True):
        assert live["t"] == frame["t"] and live["bids"] == frame["bids"]
        assert live["asks"] == frame["asks"] and live["ofi"] == pytest.approx(frame["ofi"])
    assert sum(len(f["trades"]) for f in streamed) == len(batch["trades"])


def test_book_spec_rejects_invalid_input() -> None:
    with pytest.raises(lab.LabConfigError, match="duration_s"):
        book_spec({**SMALL_BOOK, "duration_s": 10_000})
    with pytest.raises(lab.LabConfigError, match="agent.type"):
        book_spec({**SMALL_BOOK, "agent": {"type": "random"}})
    with pytest.raises(lab.LabConfigError, match="flow"):
        book_spec({**SMALL_BOOK, "flow": {"no_such_param": 1}})


def test_cli_backtest_book_demo_and_refusals(tmp_path: Path) -> None:
    config = tmp_path / "bt.json"
    config.write_text(json.dumps(SMALL_BACKTEST), encoding="utf-8")
    html = tmp_path / "bt.html"
    run = _run_cli("lab", "backtest", str(config), "--html", str(html))
    assert run.returncode == 0, run.stderr
    summary = json.loads(run.stdout)
    assert summary["strategy"]["name"] == "sma_crossover" and html.stat().st_size > 10_000

    book = tmp_path / "book.json"
    book.write_text(json.dumps(SMALL_BOOK), encoding="utf-8")
    payload_path = tmp_path / "book-payload.json"
    run = _run_cli("lab", "book", str(book), "--payload", str(payload_path))
    assert run.returncode == 0, run.stderr
    assert json.loads(payload_path.read_text())["kind"] == "orderbook"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**SMALL_BACKTEST, "strategy": {"name": "nope"}}), encoding="utf-8")
    refused = _run_cli("lab", "backtest", str(bad))
    assert refused.returncode == 2 and not refused.stdout and "strategy.name" in refused.stderr

    catalog = _run_cli("lab", "strategies")
    assert catalog.returncode == 0 and "xs_momentum" in json.loads(catalog.stdout)


def _cli_error(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    from vietquant.cli.main import main

    assert main(list(args)) == 2
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1
    return err.removeprefix("vietquant: error: ").rstrip("\n")


def _bars_with(cell: str, path: Path) -> None:
    lines = (ROOT / "examples" / "lab" / "synthetic_bars.csv").read_text().splitlines()[:5]
    row = lines[2].split(",")
    row[2] = cell  # the open price of file line 3
    lines[2] = ",".join(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_cli_errors_name_the_file_and_the_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    missing = _cli_error(capsys, "lab", "backtest", "nofile.jsn")
    assert missing == "cannot read nofile.jsn: No such file or directory"
    broken = '{\n  "title": "x",\n}\n'
    Path("comma.json").write_text(broken, encoding="utf-8")
    with pytest.raises(json.JSONDecodeError) as python:  # its words changed in Python 3.13
        json.loads(broken)
    assert _cli_error(capsys, "lab", "backtest", "comma.json") == (
        f"invalid JSON in comma.json at line {python.value.lineno}, column {python.value.colno}: "
        f"{python.value.msg}"
    )
    _bars_with("abc", tmp_path / "bars.csv")
    config = {**SMALL_BACKTEST, "data": {"csv": "bars.csv"}}
    Path("csv.json").write_text(json.dumps(config), encoding="utf-8")
    assert _cli_error(capsys, "lab", "backtest", "csv.json") == (
        "data.csv bars.csv: line 3: open 'abc' is not a number"
    )


def test_cli_errors_never_print_a_config_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    token = "sk-FAKE-0123456789abcdef0123456789abcdef"
    source = {"name": "nope", "params": {"api_key": token}}
    broken = json.dumps({"data": {"source": source}})[:-1] + ',\n  "strategy": }'
    Path("broken.json").write_text(broken, encoding="utf-8")
    err = _cli_error(capsys, "lab", "backtest", "broken.json")
    assert err.startswith("invalid JSON in broken.json at line 2, column 15") and token not in err
    unterminated = '{"data": {"source": {"name": "x", "params": {"api_key": "' + token
    Path("open.json").write_text(unterminated, encoding="utf-8")
    assert token not in _cli_error(capsys, "lab", "backtest", "open.json")
    Path("value.json").write_text(
        json.dumps({**SMALL_BACKTEST, "account": {"initial_cash": token}}), encoding="utf-8"
    )
    assert token not in _cli_error(capsys, "lab", "backtest", "value.json")
    _bars_with(token, tmp_path / "bars.csv")  # a long cell is named by line and column only
    config = {**SMALL_BACKTEST, "data": {"csv": "bars.csv"}}
    Path("csv.json").write_text(json.dumps(config), encoding="utf-8")
    err = _cli_error(capsys, "lab", "backtest", "csv.json")
    assert err == "data.csv bars.csv: line 3: open is not a number"


def test_example_configs_run(tmp_path: Path) -> None:
    for name in ("backtest_trend.json", "backtest_csv.json"):
        run = _run_cli("lab", "backtest", str(ROOT / "examples" / "lab" / name))
        assert run.returncode == 0, (name, run.stderr)
    run = _run_cli(
        "lab", "book", str(ROOT / "examples" / "lab" / "orderbook.json"), "--duration", "5"
    )
    assert run.returncode == 0, run.stderr


def test_tool_lab_methods_are_bounded_and_synthetic_only() -> None:
    methods = invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    assert {"lab_backtest", "lab_orderbook"} <= set(methods)
    params = {k: v for k, v in deepcopy(SMALL_BACKTEST).items() if k != "sweep"}
    summary = invoke_local_tool({"method": "lab_backtest", "params": params})
    json.dumps(summary, allow_nan=False)
    assert summary["performance"]["periods"] == 259
    with pytest.raises(ValueError, match="synthetic data only"):
        invoke_local_tool(
            {"method": "lab_backtest", "params": {**params, "data": {"csv": "/etc/passwd"}}}
        )
    with pytest.raises(ValueError, match="duration_s"):
        invoke_local_tool({"method": "lab_orderbook", "params": {**SMALL_BOOK, "duration_s": 900}})
    book = invoke_local_tool({"method": "lab_orderbook", "params": SMALL_BOOK})
    assert any(metric["key"] == "trades" and metric["value"] > 0 for metric in book["metrics"])


def test_live_page_streams_frames_and_guards_host(tmp_path: Path) -> None:
    spec = book_spec(SMALL_BOOK)
    with pytest.raises(ValueError, match="loopback"):
        AppServer(host="0.0.0.0", port=0, workspace=tmp_path, live=(spec, 1.0))
    server = AppServer(port=0, workspace=tmp_path, live=(spec, 1000.0), max_frames=5).start()
    try:
        with urllib.request.urlopen(server.url + "live", timeout=10) as response:
            assert b"/api/live" in response.read()
            assert "connect-src 'self'" in response.headers["Content-Security-Policy"]
        with urllib.request.urlopen(server.url + "api/live?speed=0.1", timeout=10) as response:
            assert response.headers["Content-Type"] == "text/event-stream"
            events = response.read().decode().strip().split("\n\n")
        names = [event.split("\n", 1)[0] for event in events]
        assert names == ["event: meta"] + ["event: frame"] * 5  # pinned speed ignores the query
        frame = json.loads(events[1].split("data: ", 1)[1])
        assert {"t", "bids", "asks", "trades", "agent"} <= set(frame)
        for path in ("live", "api/live"):
            forged = urllib.request.Request(server.url + path, headers={"Host": "evil.example"})
            with pytest.raises(urllib.error.HTTPError) as denied:
                urllib.request.urlopen(forged, timeout=10)
            assert denied.value.code == 403
    finally:
        server.shutdown()


def test_market_making_baselines_rank_inventory_control_first() -> None:
    scores = lab.evaluate_market_making(episodes=3, seed=0, episode_s=60.0)
    assert scores == lab.evaluate_market_making(episodes=3, seed=0, episode_s=60.0)
    skew, tight = scores["inventory_skew"], scores["tight_symmetric"]
    assert skew["mean_abs_inventory"] < tight["mean_abs_inventory"]
    assert skew["mean_reward"] > tight["mean_reward"]
    assert scores["wide_symmetric"]["mean_fills_per_step"] < tight["mean_fills_per_step"]
    with pytest.raises(lab.LabConfigError, match="episodes"):
        lab.evaluate_market_making(episodes=0)


def test_review_regressions_factor_href_and_bind_host(tmp_path: Path) -> None:
    config = deepcopy(SMALL_BACKTEST)
    config["analysis"]["factor"] = {"type": "momentum", "lookback": 2, "skip": 3}
    with pytest.raises(lab.LabConfigError, match="skip must be smaller"):
        lab.run_backtest_config(config)
    for href in ("java\tscript:alert(1)", "\x01javascript:alert(1)", "//evil.example/x"):
        with pytest.raises(ValueError, match="relative"):
            dashboard.render_index([{"title": "x", "href": href}], title="t")
    assert "orderbook.html" in dashboard.render_index(
        [{"title": "x", "href": "orderbook.html"}], title="t"
    )
    with pytest.raises(ValueError, match="loopback"):
        AppServer(host="::1", port=0, workspace=tmp_path, live=(book_spec(SMALL_BOOK), 1.0))
    for speed in (0.0, 1000.5):
        with pytest.raises(ValueError, match="speed"):
            AppServer(port=0, workspace=tmp_path, live=(book_spec(SMALL_BOOK), speed))


def test_ruined_backtest_still_summarizes() -> None:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.strategy import Strategy
    from vietquant.core.domain import NS_PER_DAY, Bar, Instrument
    from vietquant.data.bars import MarketData

    class ShortEverything(Strategy):
        name = "short_everything"

        def on_bar(self, ctx) -> None:
            if not ctx.portfolio.positions:
                ctx.order_target_percent("A", -0.95)

    prices = ["100", "100", "150", "300", "400"]
    bars = [
        Bar("A", (i + 1) * NS_PER_DAY, Decimal(p), Decimal(p), Decimal(p), Decimal(p))
        for i, p in enumerate(prices)
    ]
    instruments = {"A": Instrument("A")}
    result = run_backtest(
        MarketData.from_bars(bars), instruments, ShortEverything(), BacktestConfig()
    )
    summary = lab.summarize(result, instruments)
    assert summary["performance"]["total_return"] <= -1.0
    assert summary["performance"]["cagr"] is None
    assert any("equity exhausted" in w for w in summary["warnings"])
