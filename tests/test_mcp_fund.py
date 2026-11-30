"""MCP ``fund_run``: toolset membership, counted trials, size limits, untrusted-input rules."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from test_fund_runner import small_spec
from test_mcp_research import Harness

from vietquant.mcp.fund_tools import MAX_INVESTORS, MAX_PERIODS, MAX_PODS
from vietquant.mcp.tools import TOOLSETS, ResearchSession, toolset_of
from vietquant.research.study import Study


@pytest.fixture
def make(tmp_path: Path):
    def build(**kwargs: Any) -> Harness:
        return Harness(tmp_path, **kwargs)

    return build


def _n_trials(h: Harness) -> int:
    return h.ok("budget")["n_trials"]


def test_fund_run_is_listed_in_its_own_toolset(tmp_path: Path) -> None:
    session = ResearchSession(Study.open("t", path=tmp_path / "s.db"))
    assert TOOLSETS["fund"] == ("fund_*",) and toolset_of("fund_run") == "fund"
    tool = session.tools["fund_run"]
    assert (
        tool.annotations["readOnlyHint"] is False and tool.annotations["destructiveHint"] is False
    )
    assert tool.input_schema["required"] == ["spec"]
    session.restrict(["fund"])
    assert set(session.tools) == {"fund_run"}
    again = ResearchSession(Study.open("u", path=tmp_path / "u.db"))
    again.restrict(None, read_only=True)
    assert "fund_run" not in again.tools


def test_fund_run_returns_report_markdown_and_counts_every_pod(make) -> None:
    h = make()
    assert _n_trials(h) == 0
    result = h.call("fund_run", {"spec": small_spec()})
    assert result["isError"] is False, result
    payload = result["structuredContent"]
    assert payload["disclaimer"].startswith("SIMULATION") and payload["title"] == "Test fund"
    assert payload["evidence"]["n_trials"] == 3 and len(payload["evidence"]["trial_ids"]) == 3
    assert payload["evidence"]["study"] == h.study.name and payload["evidence"]["config_hash"]
    assert payload["research"]["trials_this_run"] == 3
    assert {p["name"] for p in payload["pods"]} == {"tsmom", "carry", "crypto"}
    assert len(payload["nav_path"]) <= 260 and payload["nav_path_points"]["total"] > 100
    resources = [c for c in result["content"] if c["type"] == "resource"]
    assert len(resources) == 1 and resources[0]["resource"]["mimeType"] == "text/markdown"
    markdown = resources[0]["resource"]["text"]
    assert "SIMULATION" in markdown and "## Risk report" in markdown
    assert {t.source for t in h.study.trials()} == {"agent"}
    assert _n_trials(h) == 3
    h.ok("fund_run", {"spec": small_spec()})
    assert _n_trials(h) == 6


def test_size_limits_are_enforced_before_any_trial(make) -> None:
    h = make()
    spec = small_spec()
    many = copy.deepcopy(spec)
    many["pods"] = [
        {**copy.deepcopy(spec["pods"][0]), "name": f"p{i}"} for i in range(MAX_PODS + 1)
    ]
    assert f"at most {MAX_PODS} pods" in h.err("fund_run", {"spec": many})
    long = copy.deepcopy(spec)
    long["universe"]["synthetic_global"]["periods"] = MAX_PERIODS + 1
    assert f"at most {MAX_PERIODS} periods" in h.err("fund_run", {"spec": long})
    crowd = copy.deepcopy(spec)
    crowd["fund"]["investors"] = [
        {
            "name": f"inv{i}",
            "orders": [{"date": "2022-02-28", "kind": "subscribe", "amount": 1000}],
        }
        for i in range(MAX_INVESTORS + 1)
    ]
    assert f"at most {MAX_INVESTORS} investors" in h.err("fund_run", {"spec": crowd})
    assert _n_trials(h) == 0
    # the limits themselves are allowed
    edge = copy.deepcopy(spec)
    edge["universe"]["synthetic_global"]["periods"] = 300
    edge["fund"]["investors"] = [
        {
            "name": f"inv{i}",
            "orders": [{"date": "2022-02-28", "kind": "subscribe", "amount": 100000}],
        }
        for i in range(MAX_INVESTORS)
    ]
    assert h.call("fund_run", {"spec": edge})["isError"] is False


def test_trial_budget_must_cover_every_pod(make) -> None:
    h = make(max_trials=2)
    assert "trial budget too small" in h.err("fund_run", {"spec": small_spec()})
    assert _n_trials(h) == 0
    h2 = make(max_trials=3, name="u")
    h2.ok("fund_run", {"spec": small_spec()})
    assert h2.ok("budget")["exhausted"] is True
    assert "trial budget too small" in h2.err("fund_run", {"spec": small_spec()})


def test_untrusted_input_is_rejected(make) -> None:
    h = make()
    with_study = small_spec(study={"name": "x"})
    assert "not available over MCP" in h.err("fund_run", {"spec": with_study})
    files = small_spec()
    files["pods"][0]["strategy"]["params"]["signal_file"] = "/etc/passwd"
    assert "would read a file" in h.err("fund_run", {"spec": files})
    bad = small_spec()
    bad["pods"][1]["capital"] = 0
    assert "pods[1].capital" in h.err("fund_run", {"spec": bad})
    assert "invalid arguments" in h.err("fund_run", {"spec": "not an object"})
    assert "invalid arguments" in h.err("fund_run", {})
    assert _n_trials(h) == 0


def test_sealed_lockbox_hides_the_sealed_bars(make) -> None:
    h = make(seal="2022-08-01")
    payload = h.ok("fund_run", {"spec": small_spec()})
    assert payload["meta"]["end"] < "2022-08-01"
    assert payload["evidence"]["n_trials"] == 3
