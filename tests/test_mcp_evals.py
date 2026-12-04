"""MCP ``evals`` toolset: registry reads, cached prompts, grading, rewards and comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_mcp_research import Harness

from vietquant.mcp.evals_tools import MAX_ITEMS
from vietquant.mcp.server import McpServer
from vietquant.mcp.tools import TOOLSETS, ResearchSession, toolset_of
from vietquant.research.study import Study

NAMES = {"evals_list", "evals_info", "evals_items", "evals_score", "training_reward",
         "evals_compare"}  # fmt: skip
BUILTIN = "vietquant-bank-heldout"  # no sources: always "cached"
NUMERIC = {"scorer": "numeric", "value": 42}


@pytest.fixture(autouse=True)
def empty_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIETQUANT_EVALS_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def _result(scores: dict[str, float], model: str) -> dict[str, Any]:
    return {
        "schema": "vietquant.evals.result/1", "benchmark": "toy", "model": model,
        "items_sha256": "0" * 64, "metrics": {},
        "samples": {k: [{"score": v}] for k, v in scores.items()},
    }  # fmt: skip


def test_toolset_holds_exactly_the_six_read_only_tools(tmp_path: Path) -> None:
    session = ResearchSession(Study.open("t", path=tmp_path / "s.db"))
    assert {n for n in session.tools if toolset_of(n) == "evals"} == NAMES
    assert "evals" in TOOLSETS
    session.restrict(["evals"])
    assert set(session.tools) == NAMES
    for tool in session.tools.values():
        assert tool.annotations["readOnlyHint"] is True
        assert tool.annotations["destructiveHint"] is False
    again = ResearchSession(Study.open("u", path=tmp_path / "u.db"))
    again.restrict(["evals"], read_only=True)
    assert set(again.tools) == NAMES
    listed = McpServer(session).handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert {t["name"] for t in listed["result"]["tools"]} == NAMES


def test_list_filters_and_returns_flags(h: Harness) -> None:
    everything = h.ok("evals_list")
    assert everything["count"] == len(everything["benchmarks"]) > 10
    row = next(r for r in everything["benchmarks"] if r["id"] == BUILTIN)
    assert set(row) == {"id", "title", "domain", "family", "tier", "license", "gated",
                        "commercial"}  # fmt: skip
    adapters = h.ok("evals_list", {"tier": "adapter"})["benchmarks"]
    assert adapters and {r["tier"] for r in adapters} == {"adapter"}
    assert "unknown suite" in h.err("evals_list", {"suite": "nope"})
    assert "tier must be one of" in h.err("evals_list", {"tier": "nope"})


def test_info_has_spec_and_reported_scores_with_sources(h: Harness) -> None:
    ids = [r["id"] for r in h.ok("evals_list")["benchmarks"]]
    out = h.ok("evals_info", {"id": BUILTIN})
    assert out["spec"]["id"] == BUILTIN and "reported" not in out["spec"]
    with_scores = [h.ok("evals_info", {"id": i})["reported"] for i in ids]
    flat = [r for rows in with_scores for r in rows]
    assert flat and all(r["source"] and "score" in r for r in flat)


def test_info_unknown_id(h: Harness) -> None:
    assert "unknown benchmark 'nope'" in h.err("evals_info", {"id": "nope"})


def test_items_come_from_the_cache_without_targets(h: Harness) -> None:
    out = h.ok("evals_items", {"id": BUILTIN, "limit": 3})
    assert out["count"] == 3 == len(out["items"])
    for item in out["items"]:
        assert item["messages"] and "target" not in item and "meta" not in item
    assert h.ok("evals_items", {"id": BUILTIN})["count"] == 5


def test_items_missing_cache_names_the_fetch_command(h: Harness, tmp_path: Path) -> None:
    message = h.err("evals_items", {"id": "vmlu"})
    assert "vietquant evals fetch vmlu" in message
    assert not (tmp_path / "cache").exists()  # nothing was downloaded or created


def test_items_errors(h: Harness) -> None:
    assert "unknown benchmark" in h.err("evals_items", {"id": "nope"})
    assert "never downloads" in h.err("evals_items", {"id": BUILTIN, "offline": False})
    assert h.call("evals_items", {"id": BUILTIN, "limit": MAX_ITEMS + 1})["isError"]
    assert "only the split" in h.err("evals_items", {"id": BUILTIN, "split": "train"})
    assert h.call("evals_items", {"id": "gdpval-finance"})["isError"] is True


def test_score_reports_value_read_and_detail(h: Harness) -> None:
    right = h.ok("evals_score", {"target": NUMERIC, "response": "The answer is 42."})
    assert right["score"] == 1.0 and right["scorer"] == "numeric" and "42" in right["read"]
    wrong = h.ok("evals_score", {"target": NUMERIC, "response": "It is 7."})
    assert wrong["score"] == 0.0 and wrong["read"] is not None
    nothing = h.ok("evals_score", {"target": NUMERIC, "response": "no idea"})
    assert nothing["score"] == 0.0 and nothing["detail"]


@pytest.mark.parametrize(
    "target",
    [{"scorer": "nope", "value": 1}, {"value": 1}, "text", {"scorer": "numeric", "rel": "x"},
     {"scorer": "judge", "value": "x"}],
)  # fmt: skip
def test_score_bad_target(h: Harness, target: Any) -> None:
    assert h.call("evals_score", {"target": target, "response": "42"})["isError"] is True


def test_score_judge_and_unknown_scorer_messages(h: Harness) -> None:
    assert "unknown scorer" in h.err("evals_score", {"target": {"scorer": "nope", "value": 1},
                                                      "response": "x"})  # fmt: skip
    assert "judge endpoint" in h.err("evals_score", {"target": {"scorer": "judge", "value": 1},
                                                      "response": "x"})  # fmt: skip


def test_reward_breakdown_for_target_object_and_json(h: Harness) -> None:
    out = h.ok("training_reward", {"completion": "42", "ground_truth": NUMERIC})
    assert out["reward"] == 1.0 and out["breakdown"]["correct"] == 1.0
    assert out["breakdown"]["scorer"] == "numeric"
    again = h.ok("training_reward", {"completion": [{"role": "assistant", "content": "7"}],
                                     "ground_truth": json.dumps(NUMERIC)})  # fmt: skip
    assert again["reward"] == 0.0


def test_reward_bad_ground_truth(h: Harness) -> None:
    assert "not valid JSON" in h.err("training_reward", {"completion": "1", "ground_truth": "{"})
    assert "neither a Target" in h.err("training_reward", {"completion": "1",
                                                           "ground_truth": {"x": 1}})  # fmt: skip
    assert h.call(
        "training_reward", {"completion": "1", "ground_truth": {"scorer": "nope", "value": 1}}
    )["isError"]


def test_compare_reads_files_under_root(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    ids = [f"i{n}" for n in range(30)]
    (root / "a.json").write_text(json.dumps(_result({i: 0.0 for i in ids}, "a")))
    (root / "b.json").write_text(json.dumps(_result({i: 1.0 for i in ids}, "b")))
    session = ResearchSession(Study.open("t", path=tmp_path / "s.db"), roots=[root])
    harness = Harness(tmp_path, name="c")
    harness.session.roots = session.roots
    out = harness.ok("evals_compare", {"a_path": "a.json", "b_path": str(root / "b.json")})
    assert out["benchmark"] == "toy" and out["diff"] == 1.0 and out["n_shared"] == 30
    assert out["significant"] is True and out["mcnemar"]["b_only"] == 30


def test_compare_refuses_paths_outside_roots_or_without_roots(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_result({"i": 1.0}, "x")))
    (root / "ok.json").write_text(json.dumps(_result({"i": 1.0}, "x")))
    harness = Harness(tmp_path)
    assert "--root" in harness.err("evals_compare", {"a_path": "x", "b_path": "y"})
    harness.session.roots = (root.resolve(),)
    assert "allowed root" in harness.err("evals_compare", {"a_path": str(outside),
                                                          "b_path": "ok.json"})  # fmt: skip
    assert "allowed root" in harness.err("evals_compare", {"a_path": "../outside.json",
                                                          "b_path": "ok.json"})  # fmt: skip


def test_compare_bad_files(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    (root / "junk.json").write_text("{not json")
    (root / "other.json").write_text(json.dumps({"hello": 1}))
    (root / "a.json").write_text(json.dumps(_result({"i": 1.0}, "a")))
    (root / "disjoint.json").write_text(json.dumps(_result({"z": 1.0}, "d")))
    harness = Harness(tmp_path)
    harness.session.roots = (root.resolve(),)
    assert "invalid JSON" in harness.err("evals_compare", {"a_path": "junk.json",
                                                          "b_path": "a.json"})  # fmt: skip
    assert "not a vietquant.evals.result/1" in harness.err(
        "evals_compare", {"a_path": "other.json", "b_path": "a.json"}
    )
    assert "share no items" in harness.err("evals_compare", {"a_path": "a.json",
                                                            "b_path": "disjoint.json"})  # fmt: skip
