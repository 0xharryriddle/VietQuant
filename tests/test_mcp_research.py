"""MCP research tools: budget charged before running, trial counts, seal, schemas, evidence."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from vietquant.experiments.registry import canonical_json
from vietquant.mcp.server import McpServer
from vietquant.mcp.tools import ResearchSession
from vietquant.research.study import Study

SEAL = "2020-06-01"
SEAL_NS = int(datetime(2020, 6, 1, tzinfo=UTC).timestamp() * 1e9)
SPACE = {"fast": [5, 10, 15], "slow": [30, 40]}  # 6 grid points


class Harness:
    def __init__(
        self,
        tmp_path: Path,
        *,
        max_trials: int | None = None,
        seal: str | None = None,
        name: str = "t",
    ):
        self.study = Study.open(name, path=tmp_path / "s.db")
        if seal:
            self.study.seal(seal)
        self.session = ResearchSession(self.study, max_trials=max_trials)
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

    def dataset(self) -> str:
        out = self.ok("dataset_synthetic", {"seed": 7, "days": 400, "start": "2020-01-01"})
        return out["dataset"]


@pytest.fixture
def make(tmp_path: Path):
    def build(**kwargs: Any) -> Harness:
        return Harness(tmp_path, **kwargs)

    return build


def _search(handle: str, **extra: Any) -> dict[str, Any]:
    return {
        "dataset": handle,
        "strategy": "sma_crossover",
        "params": {"fast": 10, "slow": 40},
        "space": SPACE,
        "sampler": "grid",
        "n_trials": 6,
        **extra,
    }


def _check_evidence(payload: dict[str, Any], study: Study) -> dict[str, Any]:
    evidence = payload["evidence"]
    for key in ("config_hash", "data_fingerprint", "code_version", "study", "result_sha256"):
        assert evidence[key], key
    assert evidence["study"] == study.name
    body = {k: v for k, v in payload.items() if k != "evidence"}
    digest = hashlib.sha256(canonical_json(body).encode()).hexdigest()
    assert evidence["result_sha256"] == digest
    return evidence


def test_research_tools_listed_with_strict_schemas(make) -> None:
    h = make()
    reply = h.server.handle_line(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}')
    assert reply is not None
    tools = {t["name"]: t for t in reply["result"]["tools"]}
    for name in (
        "optimize",
        "walk_forward",
        "factor_eval",
        "factor_mine",
        "audit_lookahead",
        "labels",
        "portfolio_optimize",
        "analytics",
    ):
        assert tools[name]["inputSchema"]["additionalProperties"] is False, name
        assert "evidence" in tools[name]["outputSchema"]["properties"], name


def test_report_qualifies_a_forced_local_reopen_and_mcp_cannot_repeat_it(make) -> None:
    h = make(seal=SEAL, max_trials=1)
    handle = h.dataset()
    args = {"dataset": handle, "strategy": "buy_and_hold", "periods_per_year": 12}
    h.ok("backtest", args)
    assert h.ok("budget")["exhausted"]
    assert h.study.trials()[0].periods_per_year == 12
    h.ok("lockbox_open", args)
    assert "force" in h.err("lockbox_open", {**args, "force": True})
    assert h.ok("study_report")["lockbox"]["opened"] == 1
    data = h.session.datasets[handle].data
    h.study.open_lockbox(data, lambda m: [0.0] * len(m.timeline), config={}, force=True)
    report = h.ok("study_report")
    assert report["eligibility"] == "blocked"
    assert "contaminated" in report["eligibility_reasons"]


def test_optimize_refused_before_running_when_over_budget(make, monkeypatch) -> None:
    h = make(max_trials=5)
    handle = h.dataset()
    from vietquant.research import optimize as ro

    ran: list[int] = []
    original = ro.LabEvaluator.__call__
    monkeypatch.setattr(
        ro.LabEvaluator,
        "__call__",
        lambda self, *a, **k: (ran.append(1), original(self, *a, **k))[1],
    )
    message = h.err("optimize", _search(handle, n_trials=6))
    assert "nothing was run" in message
    assert ran == [] and h.study.n_trials == 0
    assert h.ok("budget")["remaining"] == 5


def test_optimize_trials_equal_evaluations(make, monkeypatch) -> None:
    h = make(max_trials=20)
    handle = h.dataset()
    from vietquant.research import optimize as ro

    ran: list[int] = []
    original = ro.LabEvaluator.__call__
    monkeypatch.setattr(
        ro.LabEvaluator,
        "__call__",
        lambda self, *a, **k: (ran.append(1), original(self, *a, **k))[1],
    )
    out = h.ok("optimize", _search(handle))
    assert len(ran) == 6  # 3 x 2 grid points, each evaluated once
    assert h.study.n_trials == 6 == out["trials"]["recorded"] == out["evidence"]["trials_recorded"]
    assert out["evidence"]["trials_reserved"] == 6
    assert len(out["evidence"]["trial_ids"]) == 6
    assert {t.id for t in h.study.trials(with_returns=False)} == set(out["evidence"]["trial_ids"])
    assert all(t.source.startswith("optimize:") for t in h.study.trials(with_returns=False))
    assert set(out["best_params"]) == {"fast", "slow"}
    _check_evidence(out, h.study)
    # 14 remain: 6 more fit, then 9 would not
    assert h.ok("budget")["remaining"] == 14
    assert "nothing was run" in h.err("optimize", _search(h.dataset(), n_trials=15))
    assert h.study.n_trials == 6


def test_walk_forward_counts_folds_times_trials(make) -> None:
    h = make(max_trials=40)
    handle = h.dataset()
    args = {
        **_search(handle, n_trials=3, sampler="random"),
        "splitter": {"kind": "rolling", "train": 100, "test": 50},
    }
    # 400 bars, train 100 + test 50 stepping 50: folds start at 0, 50, ... 250 => 6 folds
    out = h.ok("walk_forward", args)
    assert out["n_folds_planned"] == len(out["folds"]) == 6
    assert h.study.n_trials == 18 == out["n_trials"] == out["evidence"]["trials_recorded"]
    assert out["evidence"]["trials_reserved"] == 18
    _check_evidence(out, h.study)
    # 22 remain: 8 folds worth would not fit when the splitter makes 6 folds x 4 trials = 24
    message = h.err("walk_forward", {**args, "n_trials": 4})
    assert "6 folds x 4 trials" in message and "nothing was run" in message
    assert h.study.n_trials == 18


def test_walk_forward_rejects_unusable_splitter(make) -> None:
    h = make()
    handle = h.dataset()
    args = {**_search(handle), "splitter": {"kind": "rolling", "train": 390, "test": 50}}
    assert "too short" in h.err("walk_forward", args)
    assert "needs 'test'" in h.err(
        "walk_forward", {**_search(handle), "splitter": {"kind": "rolling", "train": 50}}
    )
    assert h.study.n_trials == 0


def test_factor_eval_counts_each_candidate(make) -> None:
    h = make(max_trials=2)
    handle = h.dataset()
    exprs = ["CSRank(Mean($close, 5))", "CSRank(Std($close, 10))", "NoSuchOp($close)"]
    message = h.err("factor_eval", {"dataset": handle, "expressions": exprs, "min_names": 3})
    assert "nothing was run" in message and h.study.n_trials == 0
    h2 = make(max_trials=10)
    handle = h2.dataset()
    out = h2.ok("factor_eval", {"dataset": handle, "expressions": exprs, "min_names": 3})
    assert out["trials"]["recorded"] == 2 and out["trials"]["invalid"] == 1
    assert h2.study.n_trials == 2 == out["evidence"]["trials_recorded"]
    assert out["evidence"]["trials_reserved"] == 3
    assert len(out["leaderboard"]["expr"]) == 2
    _check_evidence(out, h2.study)


def test_factor_mine_is_bounded_by_the_reservation(make) -> None:
    h = make(max_trials=12)
    handle = h.dataset()
    args = {"dataset": handle, "n_candidates": 10, "batch": 4, "seed": 3, "min_names": 3}
    out = h.ok("factor_mine", args)
    assert 1 <= out["trials"]["recorded"] <= 10
    assert h.study.n_trials == out["trials"]["recorded"] == out["evidence"]["trials_recorded"]
    assert all(t.source == "agent:factor_mine" for t in h.study.trials(with_returns=False))
    _check_evidence(out, h.study)
    used = h.study.n_trials
    assert "nothing was run" in h.err("factor_mine", {**args, "n_candidates": 12 - used + 1})
    assert h.study.n_trials == used


def test_one_data_fingerprint_for_the_same_bars_on_every_path(make, tmp_path: Path) -> None:
    """MCP tools, a lab run with its sweep and a lab-config search on the same bars record the
    fingerprint of the bars before the seal; the full bars give another one."""
    from vietquant.data.spec import load_data
    from vietquant.experiments import fingerprint
    from vietquant.lab.run import run_backtest_config
    from vietquant.research.optimize import optimize

    h = make(seal=SEAL)
    handle = h.dataset()  # synthetic AAA-DDD, seed 7, 400 days from 2020-01-01
    run = {"dataset": handle, "strategy": "sma_crossover", "params": {"fast": 10, "slow": 40}}
    h.ok("backtest", run)
    h.ok("optimize", _search(handle, space={"fast": [5, 15]}, n_trials=2))
    factor = {"dataset": handle, "expressions": ["CSRank(Mean($close, 5))"], "min_names": 3}
    h.ok("factor_eval", factor)
    synthetic = {"symbols": ["AAA", "BBB", "CCC", "DDD"], "periods": 400, "seed": 7}
    data = {"synthetic": {**synthetic, "start": "2020-01-01T00:00:00Z"}}
    spec = {"data": data, "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}}}
    lab = Study.open("lab", path=tmp_path / "s.db")
    lab.seal(SEAL)
    run_backtest_config({**spec, "sweep": {"x": {"param": "fast", "values": [5, 15]}}}, study=lab)
    searched = Study.open("search", path=tmp_path / "s.db")
    searched.seal(SEAL)
    optimize(spec, {"params": {"fast": [5, 15]}}, sampler="grid", n_trials=2, study=searched)
    prints = [
        t.data_fingerprint
        for study in (h.study, lab, searched)
        for t in study.trials(with_returns=False)
    ]
    full = load_data(data).data
    before_seal = full.between(full.timeline[0], SEAL_NS - 1)
    assert len(prints) == 1 + 2 + 1 + 3 + 2
    assert set(prints) == {fingerprint(before_seal)}
    unsealed = Study.open("unsealed", path=tmp_path / "s.db")
    run_backtest_config(spec, study=unsealed)
    assert unsealed.trials()[0].data_fingerprint == fingerprint(full) != prints[0]


def test_audit_lookahead_and_labels_are_not_trials(make) -> None:
    h = make(max_trials=3)
    handle = h.dataset()
    audit = h.ok(
        "audit_lookahead",
        {
            "dataset": handle,
            "strategy": "sma_crossover",
            "params": {"fast": 10, "slow": 40},
            "n_signals": 3,
        },
    )
    assert audit["audit"]["status"] in ("pass", "biased", "inconclusive")
    assert audit["audit"]["n_runs"] >= 1
    coverage = audit["audit"]["coverage"]
    signals, quiet = coverage["signals"], coverage["quiet"]
    assert signals["requested"] == 3 and quiet["requested"] == 1  # n_quiet: max(1, 3 // 4)
    assert signals["population"] == audit["audit"]["n_order_times"]
    assert signals["checked"] == min(3, signals["population"]) and quiet["checked"] == 1
    assert coverage["checked_times"] == audit["audit"]["n_sampled"] == audit["audit"]["n_runs"] - 1
    assert audit["audit"]["scope"] == "sampled" and quiet["scope"] == "sampled"
    assert 0 < quiet["miss_if_one"] < 1 and quiet["affected_for_95"] > 1
    assert "not proof that no decision looks ahead" in audit["note"]
    _check_evidence(audit, h.study)
    labels = h.ok("labels", {"dataset": handle, "symbol": "AAA", "target": 0.03, "max_rows": 5})
    assert labels["n_events"] > 0 and len(labels["rows"]) == 5 and labels["rows_truncated"]
    assert sum(labels["by_touch"].values()) == labels["n_events"]
    _check_evidence(labels, h.study)
    assert h.study.n_trials == 0
    assert "unknown symbol" in h.err("labels", {"dataset": handle, "symbol": "NOPE"})


def test_portfolio_optimize_records_one_trial_each(make) -> None:
    h = make(max_trials=3)
    handle = h.dataset()
    for method, extra in (("herc", {}), ("nco", {}), ("mean_risk", {"measure": "mad"})):
        out = h.ok("portfolio_optimize", {"dataset": handle, "method": method, **extra})
        assert abs(sum(out["weights"].values()) - 1.0) < 1e-6
        assert set(out["weights"]) == {"AAA", "BBB", "CCC", "DDD"}
        assert out["evidence"]["trials_recorded"] == 1
        _check_evidence(out, h.study)
    assert h.study.n_trials == 3
    assert "nothing was run" in h.err("portfolio_optimize", {"dataset": handle, "method": "herc"})
    assert h.study.n_trials == 3
    h2 = make(max_trials=3, name="other")
    assert "distinct dataset symbols" in h2.err(
        "portfolio_optimize",
        {"dataset": h2.dataset(), "method": "herc", "symbols": ["AAA", "ZZZ"]},
    )
    assert h2.study.n_trials == 0


def test_analytics_reads_an_existing_trial(make) -> None:
    h = make()
    handle = h.dataset()
    bt = h.ok(
        "backtest",
        {"dataset": handle, "strategy": "sma_crossover", "params": {"fast": 10, "slow": 40}},
    )
    trial_id = bt["evidence"]["trial_id"]
    out = h.ok("analytics", {"trial_id": trial_id, "bootstrap": 50, "montecarlo_sims": 20})
    for key in ("ulcer_index", "tail_ratio", "kelly", "omega", "recovery_factor"):
        assert key in out["summary"]
    assert out["evidence"]["trial_ids"] == [trial_id]
    assert out["evidence"]["data_fingerprint"] and out["evidence"]["source_config_hash"]
    assert out["montecarlo"] is not None and out["sharpe_interval"] is not None
    # independent oracle: the headline Sharpe equals the recorded trial's annualised Sharpe
    trial = next(t for t in h.study.trials() if t.id == trial_id)
    assert out["summary"]["sharpe"] == pytest.approx(trial.annualized_sharpe, rel=1e-6)
    assert h.study.n_trials == 1
    assert "no trial with id" in h.err("analytics", {"trial_id": 999999})


def test_sealed_period_is_never_returned(make) -> None:
    h = make(seal=SEAL, max_trials=200)
    handle = h.dataset()
    outputs = [
        h.ok("optimize", _search(handle)),
        h.ok(
            "walk_forward",
            {
                **_search(handle, n_trials=2, sampler="random"),
                "splitter": {"kind": "rolling", "train": 60, "test": 30},
            },
        ),
        h.ok(
            "factor_eval",
            {"dataset": handle, "expressions": ["CSRank(Mean($close, 5))"], "min_names": 3},
        ),
        h.ok("factor_mine", {"dataset": handle, "n_candidates": 4, "min_names": 3, "holdout": 0.2}),
        h.ok("labels", {"dataset": handle, "symbol": "BBB"}),
        h.ok("portfolio_optimize", {"dataset": handle, "method": "herc"}),
        h.ok(
            "audit_lookahead",
            {
                "dataset": handle,
                "strategy": "sma_crossover",
                "params": {"fast": 10, "slow": 40},
                "n_signals": 2,
            },
        ),
    ]
    bt = h.ok(
        "backtest",
        {"dataset": handle, "strategy": "sma_crossover", "params": {"fast": 10, "slow": 40}},
    )
    outputs.append(h.ok("analytics", {"trial_id": bt["evidence"]["trial_id"]}))
    seen_dates = 0
    for payload in outputs:
        assert payload["evidence"]["research_view"] is True
        text = json.dumps(payload)
        dates = re.findall(r"\b(\d{4}-\d{2}-\d{2})", text)
        seen_dates += len(dates)
        assert not dates or max(dates) < SEAL, max(dates)
        assert not re.findall(r"\b1[5-9]\d{17}\b", text) or all(
            int(n) < SEAL_NS for n in re.findall(r"\b1[5-9]\d{17}\b", text)
        )
    assert seen_dates > 20
    # no recorded trial touches the lockbox either
    for trial in h.study.trials():
        assert trial.timestamps is None or max(trial.timestamps) < SEAL_NS


def test_schema_and_argument_errors(make) -> None:
    h = make()
    handle = h.dataset()
    base = _search(handle)
    cases = {
        "n_trials": {**base, "n_trials": 0},
        "at most": {**base, "n_trials": 501},
        "unknown property": {**base, "workers": 4},
        "missing required": {k: v for k, v in base.items() if k != "space"},
        "one of": {**base, "sampler": "magic"},
        "type": {**base, "space": [1, 2]},
    }
    for needle, arguments in cases.items():
        message = h.err("optimize", arguments)
        assert "invalid arguments" in message, (needle, message)
    assert "not allowed" in h.err("optimize", {**base, "space": {"data.csv": [1, 2]}})
    assert "not allowed" in h.err("optimize", {**base, "space": {"model_file": ["/etc/passwd"]}})
    assert "invalid arguments" in h.err("factor_eval", {"dataset": handle, "expressions": []})
    assert "invalid arguments" in h.err("factor_mine", {"dataset": handle, "proposer": "llm"})
    assert "invalid arguments" in h.err("labels", {"dataset": handle, "side": 0})
    assert "invalid arguments" in h.err("portfolio_optimize", {"dataset": handle, "method": "x"})
    assert "unknown dataset" in h.err("optimize", _search("ds_nope"))
    assert "unknown strategy" in h.err("optimize", {**base, "strategy": "nope"})
    assert h.study.n_trials == 0


def test_invalid_search_points_are_not_counted(make) -> None:
    h = make(max_trials=10)
    handle = h.dataset()
    # fast >= slow is rejected by the strategy; only the valid points become trials
    out = h.ok(
        "optimize",
        _search(handle, space={"fast": [10, 50], "slow": [40]}, n_trials=2),
    )
    assert out["trials"]["invalid"] == 1 and out["trials"]["recorded"] == 1
    assert h.study.n_trials == 1


def test_portfolio_optimize_goes_through_the_portfolio_slots(make, monkeypatch) -> None:
    from vietquant import layers
    from vietquant.portfolio.optimize import Allocation

    monkeypatch.setattr(layers, "_session", {})
    seen = []

    def even(cov, *, mu=None, constraints=None, names=None, returns=None, **options):
        seen.append(len(cov))
        return Allocation((1.0 / len(cov),) * len(cov), tuple(range(len(cov))), "even_test")

    layers.plug("optimizers", "even_test", even)
    layers.disable("optimizers", "hrp")
    layers.disable("risk_measures", "gmd")
    try:
        h = make(max_trials=5)
        handle = h.dataset()
        reply = h.server.handle_line(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}')
        tools = {t["name"]: t for t in reply["result"]["tools"]}
        schema = tools["portfolio_optimize"]["inputSchema"]["properties"]
        assert "even_test" in schema["inner"]["enum"] and "hrp" not in schema["inner"]["enum"]
        assert "min_cvar" not in schema["inner"]["enum"]
        assert "gmd" not in schema["measure"]["enum"] and "cvar" in schema["measure"]["enum"]
        out = h.ok(
            "portfolio_optimize",
            {"dataset": handle, "method": "nco", "inner": "even_test", "n_clusters": 2},
        )
        assert seen and abs(sum(out["weights"].values()) - 1.0) < 1e-6
        layers.disable("risk_measures", "mad")
        layers.disable("optimizers", "risk_parity")
        text = h.err(
            "portfolio_optimize", {"dataset": handle, "method": "mean_risk", "measure": "mad"}
        )
        assert "risk measure 'mad' is switched off" in text
        text = h.err(
            "portfolio_optimize", {"dataset": handle, "method": "nco", "inner": "risk_parity"}
        )
        assert "optimizer 'risk_parity' is switched off" in text
        layers.disable("optimizers", "mean_risk")
        text = h.err("portfolio_optimize", {"dataset": handle, "method": "mean_risk"})
        assert "optimizer 'mean_risk' is switched off" in text
    finally:
        layers.unplug("optimizers", "even_test")
