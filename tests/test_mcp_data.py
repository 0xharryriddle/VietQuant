"""MCP data tools: study / dataset / run resources, dataset handles, paged tables, lockbox
hiding, eviction."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from vietquant.data.bars import MarketData
from vietquant.experiments.registry import fingerprint
from vietquant.mcp.data_tools import dashboard_payload, run_record
from vietquant.mcp.registry import ResourceNotFound, SessionOptions
from vietquant.mcp.server import McpServer
from vietquant.mcp.tools import ResearchSession, ToolError
from vietquant.research.study import Study
from vietquant.viz.dashboard import validate_payload

SEAL = "2020-06-01"
SEAL_NS = int(datetime(2020, 6, 1, tzinfo=UTC).timestamp() * 1e9)
HEADER = "symbol,timestamp,open,high,low,close,volume"
CLASH = "0123456789" * 6 + "abcd"


class Harness:
    def __init__(
        self,
        tmp_path: Path,
        *,
        seal: str | None = None,
        max_runs: int = 32,
        roots: Sequence[Path] = (),
    ):
        self.study = Study.open("t", path=tmp_path / "s.db")
        if seal:
            self.study.seal(seal)
        self.session = ResearchSession(
            self.study, roots=roots, options=SessionOptions(max_runs=max_runs)
        )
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
        return result["structuredContent"]

    def err(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        result = self.call(name, arguments)
        assert result["isError"] is True, result
        return result["content"][0]["text"]

    def synthetic(self, seed: int = 7) -> dict[str, Any]:
        return self.ok("dataset_synthetic", {"seed": seed, "days": 400, "start": "2020-01-01"})

    def dataset(self) -> str:
        return self.synthetic()["dataset"]

    def backtest(self, handle: str, fast: int = 10) -> str:
        out = self.ok(
            "backtest",
            {"dataset": handle, "strategy": "sma_crossover", "params": {"fast": fast, "slow": 40}},
        )
        return str(out["evidence"]["trial_id"])

    def read(self, uri: str) -> str:
        (item,) = self.session.registry.read(uri)
        assert item.text is not None
        return item.text

    def rows(self, uri: str) -> list[list[str]]:
        return list(csv.reader(io.StringIO(self.read(uri))))


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def test_mcp_daily_labels_apply_inside_allowed_csv_roots(tmp_path: Path):
    h = Harness(tmp_path, roots=[tmp_path])
    path = tmp_path / "days.csv"
    path.write_text(HEADER + "\nAAA,2026-01-09T17:00:00Z,100,100,100,100,12\n")
    spec = {"path": path.name, "session": "end"}
    assert "go together" in h.err("dataset_load_csv", spec)
    ds = h.ok("dataset_load_csv", {**spec, "market": "vn.hose"})
    assert ds["period"]["start_ns"] == int(datetime(2026, 1, 9, 8, tzinfo=UTC).timestamp() * 1e9)


def test_run_resources(h: Harness) -> None:
    handle = h.dataset()
    tid = h.backtest(handle)
    base = f"vietquant://runs/{tid}"
    summary = json.loads(h.read(f"{base}/summary.json"))
    assert summary["dataset"] == handle
    assert summary["strategy"]["name"] == "sma_crossover"
    assert "performance" in summary["metrics"] and summary["warnings"]
    assert summary["evidence"]["trial_id"] == tid and summary["evidence"]["config_hash"]
    equity = h.rows(f"{base}/equity.csv")
    assert equity[0] == ["timestamp", "equity", "cash", "drawdown", "return"]
    assert len(equity) == 401 and equity[1][0].endswith("Z") and equity[1][4] == ""
    trades = h.rows(f"{base}/trades.csv")
    assert trades[0][:3] == ["timestamp", "order_id", "symbol"]
    assert len(trades) - 1 == summary["metrics"]["fills"]
    orders = h.rows(f"{base}/orders.csv")
    assert orders[0][0] == "id" and len(orders) - 1 == summary["metrics"]["orders"]
    assert h.rows(f"{base}/positions.csv")[0] == ["symbol", "quantity", "avg_price", "realized_pnl"]
    dash = json.loads(h.read(f"{base}/dashboard.json"))
    assert dash["kind"] == "backtest"
    assert dash["data_provenance"] == {"source": "synthetic", "seed": 7}
    assert dash["benchmark_method"] == "equal_weight_no_costs"


def test_dataset_and_study_resources(h: Harness) -> None:
    handle = h.dataset()
    h.backtest(handle)
    summary = json.loads(h.read(f"vietquant://datasets/{handle}/summary.json"))
    assert summary["dataset"] == handle and summary["symbols"] == ["AAA", "BBB", "CCC", "DDD"]
    bars = h.rows(f"vietquant://datasets/{handle}/bars.csv")
    assert ",".join(bars[0]) == HEADER and len(bars) == 1 + 4 * 400
    one = h.rows(f"vietquant://datasets/{handle}/bars/BBB.csv")
    assert len(one) == 401 and {row[0] for row in one[1:]} == {"BBB"}
    report = json.loads(h.read("vietquant://study/report.json"))
    assert report["n_trials"] == 1
    trials = h.rows("vietquant://study/trials.csv")
    assert trials[0][:6] == ["id", "seq", "kind", "source", "label", "config_hash"]
    assert len(trials) == 2 and trials[1][3] == "agent"
    with pytest.raises(ResourceNotFound):
        h.read("vietquant://datasets/ds_nope/bars.csv")
    with pytest.raises(ResourceNotFound):
        h.read(f"vietquant://datasets/{handle}/bars/ZZZ.csv")


def test_templates_and_lister(h: Harness) -> None:
    handle = h.dataset()
    tid = h.backtest(handle)
    templates = h.session.registry.templates
    patterns = {t.uri_template for t in templates}
    assert "vietquant://runs/{trial_id}/equity.csv" in patterns
    assert "vietquant://datasets/{dataset}/bars/{symbol}.csv" in patterns
    encoded = f"vietquant://runs/{quote('a/b', safe='')}/equity.csv"
    assert any(t.match(encoded) == {"trial_id": "a/b"} for t in templates)
    listed = {r.uri for r in h.session.registry.list_resources()}
    assert f"vietquant://runs/{tid}/equity.csv" in listed
    assert f"vietquant://datasets/{handle}/bars.csv" in listed
    assert "vietquant://study/report.json" in listed


def test_sealed_hides_lockbox(tmp_path: Path) -> None:
    h = Harness(tmp_path, seal=SEAL)
    handle = h.dataset()
    bars = h.rows(f"vietquant://datasets/{handle}/bars.csv")
    stamps = [datetime.fromisoformat(r[1]) for r in bars[1:]]
    assert max(stamps).timestamp() * 1e9 < SEAL_NS
    out = h.ok("dataset_bars", {"dataset": handle, "limit": 5000, "columns": ["timestamp"]})
    assert out["total"] == len(bars) - 1 and "lockbox" in out["note"]
    assert all(datetime.fromisoformat(r[0]).timestamp() * 1e9 < SEAL_NS for r in out["rows"])
    late = h.ok("dataset_bars", {"dataset": handle, "start": "2020-06-01"})
    assert late["total"] == 0
    stats = h.ok("dataset_stats", {"dataset": handle})
    assert datetime.fromisoformat(stats["period"]["end"]).timestamp() * 1e9 < SEAL_NS


def test_a_symbol_only_in_the_lockbox_does_not_stop_a_sealed_run(tmp_path: Path) -> None:
    h = Harness(tmp_path, seal=SEAL, roots=[tmp_path])
    lines, day = [HEADER], date(2020, 1, 1)
    while day < date(2020, 8, 1):
        if day.weekday() < 5:
            price = 100 + day.toordinal() % 7
            for symbol in ("AAA", "BBB") if day >= date(2020, 7, 1) else ("AAA",):
                lines.append(
                    f"{symbol},{day}T20:00:00Z,{price},{price + 1},{price - 1},{price},1000"
                )
        day += timedelta(days=1)
    (tmp_path / "bars.csv").write_text("\n".join(lines) + "\n")
    handle = h.ok("dataset_load_csv", {"path": "bars.csv"})["dataset"]
    # the venue applies to every symbol, BBB too, whose bars all lie in the lockbox
    run = {"dataset": handle, "strategy": "buy_and_hold", "params": {"gross": 0.5}}
    run["market"] = "us.equity"
    out = h.ok("backtest", run)
    assert out["evidence"]["research_view"] is True and out["period"]["end_ns"] < SEAL_NS
    assert out["metrics"]["fills"] == 1  # AAA bought; BBB is not in the run
    assert not [w for w in out["warnings"] if w.startswith("No venue rules")]
    search = {**run, "space": {"gross": [0.5, 0.9]}, "sampler": "grid", "n_trials": 2}
    assert h.ok("optimize", search)["trials"]["recorded"] == 2
    # a symbol in no data is still refused
    typo = h.err("backtest", {**run, "markets": {"CCC": "us.equity"}})
    assert "instruments names symbols not in the data: ['CCC']" in typo


def _same_prefix(*inputs: object) -> str:
    return CLASH[:10] + fingerprint(*inputs)[10:]


def _same_digest(*inputs: object) -> str:
    return CLASH


@pytest.mark.parametrize("fake", [_same_prefix, _same_digest], ids=["prefix", "digest"])
def test_a_handle_keeps_its_bars_when_fingerprints_clash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: Any
) -> None:
    monkeypatch.setattr("vietquant.mcp.tools.fingerprint", fake)
    h = Harness(tmp_path, roots=[tmp_path])

    def load(close: str) -> dict[str, Any]:
        row = f"AAA,2024-01-02T00:00:00Z,100,200,1,{close},34"
        (tmp_path / "bars.csv").write_text(f"{HEADER}\n{row}\n")
        return h.ok("dataset_load_csv", {"path": "bars.csv"})

    def close_of(loaded: dict[str, Any]) -> str:
        return h.ok("dataset_bars", {"dataset": loaded["dataset"]})["rows"][0][5]

    first = load("12")
    second = load("13")  # same file and source, other bars
    assert second["data_fingerprint"][:10] == first["data_fingerprint"][:10]
    assert (second["data_fingerprint"] == first["data_fingerprint"]) is (fake is _same_digest)
    assert second["dataset"] != first["dataset"]
    assert close_of(first) == "12" and close_of(second) == "13"
    # loading either version again returns the handle it already has
    assert load("13") == second and load("12") == first
    assert sorted(h.session.datasets) == sorted([first["dataset"], second["dataset"]])


def test_a_clashing_dataset_keeps_its_research_view_and_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = Harness(tmp_path, seal=SEAL)

    def clash_whole_data(data: MarketData) -> str:
        # whole datasets reach past the seal and clash; research views keep their own digest
        return CLASH if data.timeline[-1] >= SEAL_NS else fingerprint(data)

    monkeypatch.setattr("vietquant.mcp.tools.fingerprint", clash_whole_data)
    run = {"strategy": "sma_crossover", "params": {"fast": 10, "slow": 40}}
    first = h.synthetic(seed=7)
    seen = h.ok("backtest", {**run, "dataset": first["dataset"]})["evidence"]["data_fingerprint"]
    second = h.synthetic(seed=8)
    assert second["dataset"] != first["dataset"] and second["data_fingerprint"] == CLASH
    assert first["period"]["end_ns"] < SEAL_NS and second["period"]["end_ns"] < SEAL_NS
    again = h.ok(
        "backtest", {**run, "dataset": first["dataset"], "params": {"fast": 12, "slow": 40}}
    )
    assert again["evidence"]["data_fingerprint"] == seen
    other = h.ok("backtest", {**run, "dataset": second["dataset"]})
    assert other["evidence"]["data_fingerprint"] not in (seen, CLASH)


def test_same_bars_from_another_file_get_another_handle(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    for name in ("a.csv", "b.csv"):
        (root / name).write_text(f"{HEADER}\nAAA,2024-01-02T00:00:00Z,100,200,1,12,34\n")
    h = Harness(tmp_path, roots=[root])
    a = h.ok("dataset_load_csv", {"path": "a.csv"})
    assert h.ok("dataset_load_csv", {"path": "a.csv"}) == a
    b = h.ok("dataset_load_csv", {"path": "b.csv"})
    assert b["data_fingerprint"] == a["data_fingerprint"] and b["dataset"] != a["dataset"]
    assert b["source"] == "csv:b.csv"
    assert json.loads(h.read(f"vietquant://datasets/{a['dataset']}/summary.json")) == a


def test_run_table_paging_and_csv(h: Harness) -> None:
    handle = h.dataset()
    tid = h.backtest(handle)
    page = h.ok("run_table", {"table": "equity", "limit": 150})
    assert page["trial_id"] == tid and page["total"] == 400 and len(page["rows"]) == 150
    assert page["next_offset"] == 150 and page["columns"][0] == "timestamp"
    last = h.ok("run_table", {"trial_id": tid, "table": "equity", "offset": 300, "limit": 150})
    assert len(last["rows"]) == 100 and last["next_offset"] is None
    assert h.ok("run_table", {"table": "returns"})["total"] == 399
    thin = h.ok("run_table", {"table": "equity", "max_points": 10, "limit": 50})
    assert thin["total"] == 10 and thin["rows"][-1][0] == "2021-02-03T00:00:00Z"
    every = h.ok("run_table", {"table": "equity", "every": 100, "limit": 50})
    assert every["total"] == 5
    result = h.call("run_table", {"table": "trades", "format": "csv", "limit": 3})
    assert result["isError"] is False
    text = result["content"][0]["text"]
    assert text.startswith("timestamp,order_id,symbol,side,quantity,price,fee,liquidity\n")
    assert len(text.splitlines()) == 4 and "\r" not in text
    assert "only thin" in h.err("run_table", {"table": "trades", "every": 2})
    assert "at most 5000" in h.err("run_table", {"table": "equity", "limit": 5001})


def test_runs_newest_first_and_latest(h: Harness) -> None:
    handle = h.dataset()
    first = h.backtest(handle, fast=5)
    second = h.backtest(handle, fast=10)
    out = h.ok("runs")
    assert [r["trial_id"] for r in out["runs"]] == [second, first]
    head = out["runs"][0]
    assert head["strategy"] == "sma_crossover" and "sharpe" in head and "trades" in head
    assert str(run_record(h.session, "latest").trial_id) == second
    assert str(run_record(h.session, first).trial_id) == first


def test_unknown_trial_message(h: Harness) -> None:
    handle = h.dataset()
    tid = h.backtest(handle)
    with pytest.raises(ToolError) as info:
        run_record(h.session, "nope")
    message = str(info.value)
    assert tid in message and "in memory" in message and "nope" in message
    assert "in memory" in h.err("run_table", {"trial_id": "nope", "table": "equity"})


def test_dashboard_payload_validates_and_caches(h: Harness) -> None:
    handle = h.dataset()
    h.backtest(handle)
    record = run_record(h.session, "latest")
    payload = dashboard_payload(h.session, record)
    validate_payload(payload)
    assert payload["kind"] == "backtest"
    assert dashboard_payload(h.session, record) is payload


def test_dataset_stats(h: Harness) -> None:
    handle = h.dataset()
    out = h.ok("dataset_stats", {"dataset": handle, "ppy": 365})
    assert [s["symbol"] for s in out["symbols"]] == ["AAA", "BBB", "CCC", "DDD"]
    first = out["symbols"][0]
    assert first["bars"] == 400 and first["missing_bars"] == 0
    assert first["annualised_volatility"] > 0 and first["max_drawdown"] <= 0
    assert out["correlation"]["symbols"] == ["AAA", "BBB", "CCC", "DDD"]
    assert out["correlation"]["matrix"][0][0] == pytest.approx(1.0)
    ranged = h.ok(
        "dataset_bars",
        {"dataset": handle, "symbol": "AAA", "start": "2020-01-10", "end": "2020-01-10"},
    )
    assert ranged["total"] == 1 and ranged["rows"][0][0] == "AAA"
    assert "unknown symbol" in h.err("dataset_bars", {"dataset": handle, "symbol": "ZZZ"})


def test_eviction_makes_old_resources_404(tmp_path: Path) -> None:
    h = Harness(tmp_path, max_runs=2)
    handle = h.dataset()
    ids = [h.backtest(handle, fast=f) for f in (5, 8, 12)]
    assert [str(r.trial_id) for r in h.session.runs] == [ids[2], ids[1]]
    with pytest.raises(ResourceNotFound):
        h.read(f"vietquant://runs/{ids[0]}/equity.csv")
    assert h.read(f"vietquant://runs/{ids[2]}/equity.csv")
    # reading never records trials
    assert h.study.n_trials == 3
