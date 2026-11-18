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

import vq_lab
import vq_viz
from vq_tool import invoke_local_tool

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
    first = vq_lab.run_backtest_config(deepcopy(SMALL_BACKTEST))
    second = vq_lab.run_backtest_config(deepcopy(SMALL_BACKTEST))
    vq_viz.validate_payload(first.payload)
    assert first.summary == second.summary
    payload = first.payload
    assert len(payload["series"]["t"]) == len(payload["series"]["equity"]) == 260
    assert payload["series"]["benchmark"] is not None
    assert payload["factor"]["ic"]["t"] and payload["sweep"]["matrix"]
    assert len(payload["sweep"]["matrix"]) == 2 and len(payload["sweep"]["matrix"][0]) == 2
    assert first.summary["sweep"]["trials"] == 4
    assert {m["key"] for m in payload["metrics"]} >= {"sharpe", "max_drawdown", "dsr", "psr"}
    html = vq_viz.render_dashboard(payload)
    assert "http://" not in html and "https://" not in html


def test_backtest_equity_reconciles_with_fills_and_final_positions() -> None:
    run = vq_lab.run_backtest_config(deepcopy(SMALL_BACKTEST))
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
    with pytest.raises(vq_lab.LabConfigError, match=message):
        vq_lab.run_backtest_config(config)


def test_csv_backtest_matches_synthetic_backtest(tmp_path: Path) -> None:
    from vq_bars import write_bars_csv

    loaded = vq_lab.load_data(SMALL_BACKTEST["data"])
    bars = [
        loaded.data.bar(symbol, ts)
        for symbol in loaded.data.symbols
        for ts in loaded.data.series(symbol, "close")[0]
    ]
    with (tmp_path / "bars.csv").open("w", encoding="utf-8", newline="") as stream:
        write_bars_csv(bars, stream)
    config = deepcopy(SMALL_BACKTEST)
    config["data"] = {"csv": "bars.csv"}
    from_csv = vq_lab.run_backtest_config(config, base_dir=tmp_path)
    synthetic = vq_lab.run_backtest_config(deepcopy(SMALL_BACKTEST))
    assert from_csv.result.equity == synthetic.result.equity
    assert from_csv.result.fills == synthetic.result.fills


def test_book_payload_is_consistent_with_simulation() -> None:
    spec = vq_lab.book_spec(SMALL_BOOK)
    simulation = vq_lab.run_book(spec)
    payload = vq_lab.book_payload(spec, simulation)
    vq_viz.validate_payload(payload)
    assert len(payload["frames"]) == len(simulation.snapshots)
    assert len(payload["trades"]) == len(simulation.trades) > 0
    bucketed = sum(len(b) for b in vq_lab._bucket_trades(simulation.snapshots, simulation.trades))
    assert bucketed == len(simulation.trades)
    for frame in payload["frames"]:
        if frame["bids"] and frame["asks"]:
            assert frame["bids"][0][0] < frame["asks"][0][0]
    assert payload["agent"] is not None and payload["agent"]["t"]


def test_stream_frames_match_batch_payload() -> None:
    spec = vq_lab.book_spec(SMALL_BOOK)
    batch = vq_lab.book_payload(spec, vq_lab.run_book(spec))
    streamed = list(vq_lab.stream_frames(spec))
    assert len(streamed) == len(batch["frames"])
    for live, frame in zip(streamed, batch["frames"], strict=True):
        assert live["t"] == frame["t"] and live["bids"] == frame["bids"]
        assert live["asks"] == frame["asks"] and live["ofi"] == pytest.approx(frame["ofi"])
    assert sum(len(f["trades"]) for f in streamed) == len(batch["trades"])


def test_book_spec_rejects_invalid_input() -> None:
    with pytest.raises(vq_lab.LabConfigError, match="duration_s"):
        vq_lab.book_spec({**SMALL_BOOK, "duration_s": 10_000})
    with pytest.raises(vq_lab.LabConfigError, match="agent.type"):
        vq_lab.book_spec({**SMALL_BOOK, "agent": {"type": "random"}})
    with pytest.raises(vq_lab.LabConfigError, match="flow"):
        vq_lab.book_spec({**SMALL_BOOK, "flow": {"no_such_param": 1}})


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


def test_live_server_streams_frames_and_guards_host() -> None:
    from vq_live import LiveServer

    spec = vq_lab.book_spec(SMALL_BOOK)
    with pytest.raises(ValueError, match="loopback"):
        LiveServer(spec, host="0.0.0.0", port=0)
    server = LiveServer(spec, port=0, speed=1000, max_frames=5).start()
    try:
        with urllib.request.urlopen(server.url, timeout=10) as response:
            assert b"/stream" in response.read()
        with urllib.request.urlopen(server.url + "stream", timeout=10) as response:
            assert response.headers["Content-Type"] == "text/event-stream"
            events = response.read().decode().strip().split("\n\n")
        names = [event.split("\n", 1)[0] for event in events]
        assert names == ["event: meta"] + ["event: frame"] * 5
        frame = json.loads(events[1].split("data: ", 1)[1])
        assert {"t", "bids", "asks", "trades", "agent"} <= set(frame)
        forged = urllib.request.Request(server.url, headers={"Host": "evil.example"})
        with pytest.raises(urllib.error.HTTPError) as denied:
            urllib.request.urlopen(forged, timeout=10)
        assert denied.value.code == 403
    finally:
        server.shutdown()


def test_market_making_baselines_rank_inventory_control_first() -> None:
    scores = vq_lab.evaluate_market_making(episodes=3, seed=0, episode_s=60.0)
    assert scores == vq_lab.evaluate_market_making(episodes=3, seed=0, episode_s=60.0)
    skew, tight = scores["inventory_skew"], scores["tight_symmetric"]
    assert skew["mean_abs_inventory"] < tight["mean_abs_inventory"]
    assert skew["mean_reward"] > tight["mean_reward"]
    assert scores["wide_symmetric"]["mean_fills_per_step"] < tight["mean_fills_per_step"]
    with pytest.raises(vq_lab.LabConfigError, match="episodes"):
        vq_lab.evaluate_market_making(episodes=0)


def test_review_regressions_factor_href_and_bind_host() -> None:
    config = deepcopy(SMALL_BACKTEST)
    config["analysis"]["factor"] = {"type": "momentum", "lookback": 2, "skip": 3}
    with pytest.raises(vq_lab.LabConfigError, match="skip must be smaller"):
        vq_lab.run_backtest_config(config)
    for href in ("java\tscript:alert(1)", "\x01javascript:alert(1)", "//evil.example/x"):
        with pytest.raises(ValueError, match="relative"):
            vq_viz.render_index([{"title": "x", "href": href}], title="t")
    assert "orderbook.html" in vq_viz.render_index(
        [{"title": "x", "href": "orderbook.html"}], title="t"
    )
    from vq_live import LiveServer

    with pytest.raises(ValueError, match="loopback"):
        LiveServer(vq_lab.book_spec(SMALL_BOOK), host="::1", port=0)


def test_ruined_backtest_still_summarizes() -> None:
    from vq_bars import MarketData
    from vq_domain import NS_PER_DAY, Bar, Instrument
    from vq_engine import BacktestConfig, run_backtest
    from vq_strategy import Strategy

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
    summary = vq_lab.summarize(result, instruments)
    assert summary["performance"]["total_return"] <= -1.0
    assert summary["performance"]["cagr"] is None
    assert any("equity exhausted" in w for w in summary["warnings"])
