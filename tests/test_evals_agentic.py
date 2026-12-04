"""WorfBench graph F1 and the agentic benchmark adapters, on synthetic files in the raw shapes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from vietquant.evals import graph
from vietquant.evals.benchmarks import agentic
from vietquant.evals.core import EvalError, Target, score

GOLD_TEXT = """Node:
1: open the account application
2: verify the customer identity
3: approve the loan
Edge: (START,1) (1,2) (2,3) (3,END)"""


def gold_target() -> Target:
    return Target("graph_f1", graph.parse_workflow(GOLD_TEXT))


# ---------------------------------------------------------------------- graph parsing


def test_parse_workflow_reads_both_edge_layouts():
    parsed = graph.parse_workflow(GOLD_TEXT)
    assert parsed["nodes"] == [
        "START",
        "open the account application",
        "verify the customer identity",
        "approve the loan",
        "END",
    ]
    assert parsed["edges"] == [[0, 1], [1, 2], [2, 3], [3, 4]]
    prompt_style = "Node:\n1. a\n2. b\nEdges:\n(START,1)\n(START,2)\n(1,END)\n(2,END)\n(1,9)"
    assert graph.parse_workflow(prompt_style)["edges"] == [[0, 1], [0, 2], [1, 3], [2, 3]]


@pytest.mark.parametrize(
    "text", ["", "1: a\nEdge: (START,1)", "Node:\nno numbers\n(START,END)", "Node:\n1: a\nno edges"]
)
def test_parse_workflow_rejects_incomplete_text(text):
    assert graph.parse_workflow(text) is None


# ---------------------------------------------------------------------- graph F1


def test_identical_workflow_scores_one():
    got = score(gold_target(), "Here is the plan.\n" + GOLD_TEXT)
    assert got.value == 1.0 and got.read == "3 nodes"
    assert "graph P=1.000 R=1.000" in got.detail


def test_reasoning_block_is_ignored():
    wrapped = "<think>Node:\n1: nonsense\nEdge: (START,1) (1,END)</think>\n" + GOLD_TEXT
    assert score(gold_target(), wrapped).value == 1.0


def test_unparsable_response_scores_zero():
    got = score(gold_target(), "I would just approve everything.")
    assert got.value == 0.0 and got.read is None


def test_missing_node_lowers_recall_and_breaks_the_chain():
    response = """Node:
1: open the account application
2: approve the loan
Edge: (START,1) (1,2) (2,END)"""
    scores = graph.graph_scores(
        graph.parse_workflow(response), graph.parse_workflow(GOLD_TEXT), graph.DEFAULT_THRESHOLD
    )
    # matched: START, 1->1, 2->3, END; shared edges: (START,1) and (3,END) -> largest component 2
    assert scores["precision"] == pytest.approx(2 / 4)
    assert scores["recall"] == pytest.approx(2 / 5)
    assert scores["f1"] == pytest.approx(2 * 0.5 * 0.4 / 0.9)


def test_wrong_edges_between_right_nodes_score_lower():
    reversed_order = """Node:
1: approve the loan
2: verify the customer identity
3: open the account application
Edge: (START,1) (1,2) (2,3) (3,END)"""
    got = score(gold_target(), reversed_order)
    assert 0.0 < got.value < 1.0
    # the node-sequence F1 only credits the longest increasing run (a single node here)
    assert "node-sequence F1=0.333" in got.detail


def test_paraphrase_matches_by_threshold_and_unrelated_text_does_not():
    gold = {"nodes": ["START", "go to sink basin one", "END"], "edges": [[0, 1], [1, 2]]}
    close = graph.parse_workflow("Node:\n1: go to sink basin\nEdge: (START,1) (1,END)")
    far = graph.parse_workflow("Node:\n1: buy shares\nEdge: (START,1) (1,END)")
    assert graph.graph_scores(close, gold)["f1"] == 1.0
    assert graph.graph_scores(far, gold)["f1"] == pytest.approx(1 / 3)  # only START and END match
    strict = Target("graph_f1", gold, meta={"threshold": 0.95})
    assert score(strict, "Node:\n1: go to sink basin\nEdge: (START,1) (1,END)").value < 1.0


def test_matching_is_one_to_one_and_maximises_total_similarity():
    # a greedy pick (0.9 first) would total 0.9; the best assignment is 0.8 + 0.85
    assert graph._assign([[0.9, 0.8], [0.85, 0.0]]) == [1, 0]
    assert graph._assign([[0.5], [0.7], [0.6]]) == [-1, 0, -1]
    gold = {"nodes": ["START", "alpha", "END"], "edges": [[0, 1], [1, 2]]}
    pred = graph.parse_workflow("Node:\n1: alpha\n2: alpha\nEdge: (START,1) (1,2) (2,END)")
    got = graph.graph_scores(pred, gold)  # only one of the two identical nodes can match
    assert got["precision"] == pytest.approx(2 / 4) and got["recall"] == pytest.approx(2 / 3)


def test_node_sequence_f1_accepts_any_topological_order():
    gold = graph.parse_workflow(
        "Node:\n1: left task\n2: right task\n3: join task\n"
        "Edge: (START,1) (START,2) (1,3) (2,3) (3,END)"
    )
    pred = graph.parse_workflow(
        "Node:\n1: right task\n2: left task\n3: join task\nEdge: (START,1) (1,2) (2,3) (3,END)"
    )
    assert graph.node_scores(pred, gold)["f1"] == 1.0
    cyclic = {"nodes": ["START", "a", "b", "END"], "edges": [[0, 1], [1, 2], [2, 1], [2, 3]]}
    assert (
        graph.node_scores(graph.parse_workflow("Node:\n1: a\n2: b\n(START,1)(2,END)"), cyclic)["f1"]
        == 1.0
    )


def test_gold_may_be_given_as_text_and_bad_gold_is_an_error():
    assert score(Target("graph_f1", GOLD_TEXT), GOLD_TEXT).value == 1.0
    with pytest.raises(EvalError, match="workflow text"):
        score(Target("graph_f1", 3), GOLD_TEXT)


# ---------------------------------------------------------------------- specs


def test_specs_follow_the_agreed_ids_and_tiers():
    by_id = {s.id: s for s in agentic.SPECS}
    assert {i for i, s in by_id.items() if s.tier == "extended"} == {
        "vals-finance-agent",
        "finsearchcomp",
        "worfbench",
    }
    assert {i for i, s in by_id.items() if s.tier == "adapter"} == {
        "gdpval-finance",
        "tau2-bench",
        "crmarena-pro",
        "finch",
        "vending-bench-2",
        "stockbench",
        "theagentcompany",
        "fingaia",
    }
    assert "closed-book" in by_id["vals-finance-agent"].description
    assert "tools" in by_id["vals-finance-agent"].description
    assert by_id["worfbench"].scorer == "graph_f1" and by_id["worfbench"].judge is False
    assert by_id["crmarena-pro"].commercial is False
    for spec in agentic.SPECS:
        for source in spec.sources:
            if source.kind in {"hf", "github"}:
                assert len(source.revision) == 40
    assert set(agentic.ADAPTERS) <= set(by_id)


# ---------------------------------------------------------------------- adapters


def write_vals(raw: Path) -> None:
    rows = [
        {
            "Question": "What was Acme's FY24 revenue?\n(give the number)",
            "Answer": "Acme revenue was $5.0 billion.",
            "Question Type": "Quantitative Retrieval",
            "Expert time (mins)": "10",
            "Rubric": "[{'operator': 'correctness', 'criteria': 'revenue $5.0 billion'}, "
            "{'operator': 'contradiction', 'criteria': 'Acme revenue was $5.0 billion.'}]",
        },
        {
            "Question": "Did Beta beat guidance?",
            "Answer": "Yes by 20bps",
            "Question Type": "Beat or Miss",
            "Expert time (mins)": "5",
            "Rubric": json.dumps([{"operator": "correctness", "criteria": "beat by 20bps"}]),
        },
    ]
    with (raw / "finance_agent_benchmark.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_vals_items_carry_the_rubric_and_the_closed_book_mark(tmp_path: Path):
    write_vals(tmp_path)
    items = list(agentic.ADAPTERS["vals-finance-agent"](tmp_path, "public"))
    assert len(items) == 2
    first = items[0]
    assert first.target.scorer == "judge" and first.target.meta["judge_kind"] == "vals"
    assert [c["operator"] for c in first.target.meta["rubric"]] == ["correctness", "contradiction"]
    assert items[1].target.meta["rubric"][0]["criteria"] == "beat by 20bps"
    assert first.messages[0]["role"] == "system" and "Final answer:" in first.messages[0]["content"]
    assert first.messages[1]["content"].startswith("What was Acme's FY24 revenue?\n")
    assert first.meta["mode"] == "closed-book" and "uses tools" in first.meta["note"]
    assert first.id != items[1].id and first.id.startswith("vals-finance-agent_")
    again = list(agentic.ADAPTERS["vals-finance-agent"](tmp_path, "public"))
    assert [i.id for i in again] == [i.id for i in items]
    with pytest.raises(EvalError, match="unknown split"):
        list(agentic.ADAPTERS["vals-finance-agent"](tmp_path, "test"))
    with pytest.raises(EvalError, match="fetch the benchmark first"):
        list(agentic.ADAPTERS["vals-finance-agent"](tmp_path / "none", "public"))


def fsc_row(prompt_id: str, prompt: str, label: str, **extra) -> dict:
    row = {
        "prompt_id": prompt_id,
        "prompt": prompt,
        "response_reference": "ref " + prompt_id,
        "judge_prompt_template": "<Q>{prompt}<R>{response_reference}<S>{response}",
        "judge_system_prompt": "You grade.",
        "label": label,
    }
    row.update(extra)
    return row


def test_finsearchcomp_flags_and_excludes_time_sensitive_items(tmp_path: Path):
    rows = [
        fsc_row("(T2)Hist_001", "revenue of Acme in 2023", "Simple_Historical_Lookup(Global)"),
        fsc_row("(T2)Hist_002", "2023年某公司净利润", "Simple_Historical_Lookup(Greater China)"),
        fsc_row(
            "(T1)Live_001",
            "latest ACME price",
            "Time-Sensitive_Data_Fetching(Global)",
            ground_truth='{"RT_LAST":"1.5"}',
            time="2025/8/14",
        ),
    ]
    (tmp_path / "finsearchcomp_data.json").write_text(json.dumps(rows), encoding="utf-8")
    run = agentic.ADAPTERS["finsearchcomp"]
    default = list(run(tmp_path, "test"))
    assert [i.meta["prompt_id"] for i in default] == ["(T2)Hist_001", "(T2)Hist_002"]
    assert [i.lang for i in default] == ["en", "zh"]
    assert default[1].meta["region"] == "Greater China"
    live = list(run(tmp_path, "realtime"))
    assert len(live) == 1 and live[0].meta["time_sensitive"] is True
    assert live[0].target.meta["ground_truth"] == '{"RT_LAST":"1.5"}'
    assert live[0].meta["date"] == "2025/8/14"
    everything = list(run(tmp_path, "all"))
    assert len(everything) == 3 and sum(i.meta["time_sensitive"] for i in everything) == 1
    meta = default[0].target.meta
    assert meta["judge_kind"] == "finsearchcomp" and meta["judge_system"] == "You grade."
    assert default[0].target.meta["judge_system"] is default[1].target.meta["judge_system"]


def worf_row(ident: str, source: str, gold: str, category=None) -> dict:
    row = {
        "source": source,
        "id": ident,
        "target": "graph",
        "conversations": [
            {"role": "system", "content": "You are a task planner."},
            {"role": "user", "content": f"Task: do {ident}"},
            {"role": "assistant", "content": gold},
        ],
    }
    if category:
        row["category"] = category
    return row


def test_worfbench_items_hold_the_gold_graph_and_not_the_gold_in_the_prompt(tmp_path: Path):
    spec = next(s for s in agentic.SPECS if s.id == "worfbench")
    for index, rel in enumerate(spec.sources[0].paths):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = [worf_row(f"s{index}_1", f"src{index}", GOLD_TEXT, "eval")] if index < 2 else []
        target.write_text(json.dumps(rows), encoding="utf-8")
    items = list(agentic.ADAPTERS["worfbench"](tmp_path, "test"))
    assert len(items) == 2
    item = items[0]
    assert [m["role"] for m in item.messages] == ["system", "user"]
    assert "verify the customer identity" not in json.dumps(list(item.messages))
    assert item.target.scorer == "graph_f1"
    assert item.target.value["nodes"][0] == "START" and item.target.value["nodes"][-1] == "END"
    assert score(item.target, GOLD_TEXT).value == 1.0
    assert item.meta["source"] == "src0" and item.meta["category"] == "eval"
    # the target survives a JSON round trip (rewards read it from the dataset row)
    assert (
        Target.from_dict(json.loads(json.dumps(item.target.to_dict()))).value == item.target.value
    )


def test_worfbench_rejects_a_gold_that_does_not_parse(tmp_path: Path):
    spec = next(s for s in agentic.SPECS if s.id == "worfbench")
    first = tmp_path / spec.sources[0].paths[0]
    first.parent.mkdir(parents=True)
    first.write_text(json.dumps([worf_row("bad_1", "x", "no graph here")]), encoding="utf-8")
    with pytest.raises(EvalError, match="does not parse"):
        list(agentic.ADAPTERS["worfbench"](tmp_path, "test"))


def test_gdpval_keeps_only_finance_rows_and_accepts_wrapped_rows(tmp_path: Path):
    rows_dir = tmp_path / "rows" / "default"
    rows_dir.mkdir(parents=True)
    finance = {
        "task_id": "t-1",
        "sector": "Finance and Insurance",
        "occupation": "Financial Analysts",
        "prompt": "Build a model.",
        "reference_files": ["reference_files/h/model.xlsx"],
        "reference_file_urls": ["https://example.invalid/model.xlsx"],
        "reference_file_hf_uris": ["hf://datasets/x/model.xlsx"],
        "rubric_json": json.dumps([{"score": 1, "criterion": "has a DCF"}]),
    }
    other = {**finance, "task_id": "t-2", "sector": "Government"}
    lines = [json.dumps({"row_idx": 0, "row": finance}), json.dumps(other)]
    (rows_dir / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    items = list(agentic.ADAPTERS["gdpval-finance"](tmp_path, "train"))
    assert len(items) == 1
    item = items[0]
    assert [m["role"] for m in item.messages] == ["user"]
    assert item.meta["reference_files"] == ["reference_files/h/model.xlsx"]
    assert item.target.meta["rubric"][0]["criterion"] == "has a DCF"
    assert item.id == agentic.item_id("gdpval-finance", "t-1")


def test_crm_and_finch_items_keep_ids_stable_across_orgs(tmp_path: Path):
    for name, org in (("tasks_b2b.json", "b2b"), ("tasks_b2c.json", "b2c")):
        row = {
            "idx": 0,
            "answer": ["Authority"],
            "task": "lead_qualification",
            "persona": "p",
            "metadata": {"required": "lead 1", "optional": ""},
            "reward_metric": "exact_match",
            "query": f"Qualify the {org} lead?",
        }
        (tmp_path / name).write_text(json.dumps([row]), encoding="utf-8")
    items = list(agentic.ADAPTERS["crmarena-pro"](tmp_path, "test"))
    assert [i.meta["org"] for i in items] == ["b2b", "b2c"]
    assert items[0].id != items[1].id  # same idx, different org
    assert items[0].target.meta["reference"] == '["Authority"]'

    finch = {
        "id": "7",
        "instruction_en": "Add a control row.",
        "source_files": ["7_src_0.xlsx"],
        "source_files_urls": ["https://example.invalid/7_src_0.xlsx"],
        "reference_outputs": {"files": ["7_ref_0.xlsx"], "text": ""},
        "reference_file_urls": ["https://example.invalid/7_ref_0.xlsx"],
        "task_type": "Validation",
        "business_type": "Report",
        "task_constraints": "Keep every sheet.",
    }
    (tmp_path / "finch_workflows_test.jsonl").write_text(json.dumps(finch) + "\n", encoding="utf-8")
    (item,) = agentic.ADAPTERS["finch"](tmp_path, "test")
    assert item.messages[0]["content"] == "Add a control row.\n\nKeep every sheet."
    assert item.meta["source_files"] == ["7_src_0.xlsx"]
    assert item.meta["reference_files"] == ["7_ref_0.xlsx"]
