"""Numeric QA adapters on synthetic files in the raw upstream shapes, and the program scorer."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from vietquant.evals import registry
from vietquant.evals.benchmarks import markdown_table, numeric, oracle_response
from vietquant.evals.core import EvalError, Target, score
from vietquant.evals.program import ProgramError, run_program

TABLE = [["item", "2019", "2018"], ["sales", "$ 120.5", "100"], ["cost", "40", "(3)"]]


def _dump(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _finqa_row(i: int, ans, program: str) -> dict:
    return {
        "pre_text": ["Intro sentence ."],
        "post_text": ["Closing sentence ."],
        "table": TABLE,
        "id": f"ACME/2019/page_{i}.pdf-{i}",
        "qa": {
            "question": f"question {i}?",
            "answer": "ignored",
            "program": program,
            "exe_ans": ans,
            "gold_inds": {},
        },
    }


def _all_correct(items) -> None:
    assert items
    for item in items:
        if item.target.scorer == "judge":
            continue
        got = score(item.target, oracle_response(item))
        assert got.value == 1.0, (item.id, item.target, got)


def _items(bench: str, raw: Path, split: str):
    items = list(registry.adapter(bench)(raw, split))
    for item in items:
        question = item.meta["question"]
        assert question and question in item.messages[1]["content"]
    assert len({i.id for i in items}) == len(items)
    for item in items:
        assert [m["role"] for m in item.messages] == ["system", "user"]
        assert "Final answer:" in item.messages[0]["content"]
    return items


def test_finqa(tmp_path: Path) -> None:
    rows = [
        _finqa_row(1, 94.0, "subtract(5829, 5735)"),
        _finqa_row(2, 0.00001, "divide(3, 300000)"),
        _finqa_row(3, 1.136, "add(const_1, 25%), divide(1.42, #0)"),
        _finqa_row(4, "no", "greater(2, 3)"),
    ]
    _dump(tmp_path / "dataset/dev.json", rows)
    items = _items("finqa", tmp_path, "dev")
    assert [i.target.scorer for i in items] == ["numeric", "numeric", "numeric", "exact"]
    assert items[0].meta["program"] == "subtract(5829, 5735)"
    assert "| sales | $ 120.5 | 100 |" in items[0].messages[1]["content"]
    assert items[0].group != items[1].group
    _all_correct(items)
    assert score(items[2].target, "Final answer: 1.14").value == 1.0
    assert score(items[2].target, "Final answer: 2.5").value == 0.0
    with pytest.raises(EvalError):
        list(registry.adapter("finqa")(tmp_path, "private_test"))


def test_convfinqa_turns_carry_history(tmp_path: Path) -> None:
    conv = {
        "pre_text": ["pre"],
        "post_text": ["post"],
        "table": TABLE,
        "id": "Single_ACME/2019/page_3.pdf-1",
        "annotation": {
            "dialogue_break": ["what was 2019 sales?", "and 2018?", "what was the change?"],
            "turn_program": ["120.5", "100", "subtract(120.5, 100)"],
            "exe_ans_list": [120.5, 100.0, 20.5],
        },
    }
    _dump(tmp_path / "data/dev.json", [conv])
    items = _items("convfinqa", tmp_path, "dev")
    assert len(items) == 3 and {i.group for i in items} == {conv["id"]}
    first, third = items[0].messages[1]["content"], items[2].messages[1]["content"]
    assert "Conversation so far" not in first
    assert "Q1: what was 2019 sales?\nA1: 120.5\nQ2: and 2018?\nA2: 100.0" in third
    assert third.endswith("(turn 3): what was the change?")
    assert items[2].target.value == 20.5 and items[2].meta["turn"] == 3
    _all_correct(items)
    conv["annotation"]["exe_ans_list"] = [1.0]
    _dump(tmp_path / "data/dev.json", [conv])
    with pytest.raises(EvalError, match="differ in length"):
        list(registry.adapter("convfinqa")(tmp_path, "dev"))


def test_tatqa_answer_types(tmp_path: Path) -> None:
    def q(order, kind, answer, scale="", derivation=""):
        return {
            "uid": f"q{order}",
            "order": order,
            "question": f"question {order}",
            "answer": answer,
            "derivation": derivation,
            "answer_type": kind,
            "scale": scale,
        }

    doc = {
        "table": {"uid": "d1", "table": TABLE},
        "paragraphs": [
            {"uid": "p2", "order": 2, "text": "second paragraph"},
            {"uid": "p1", "order": 1, "text": "first paragraph"},
        ],
        "questions": [
            q(1, "span", ["the modified method"]),
            q(2, "multi-span", ["1,568.6", "690.5"]),
            q(3, "arithmetic", 273, "million", "6,332-6,059"),
            q(4, "arithmetic", 17.7, "percent"),
            q(5, "count", "2"),
        ],
    }
    _dump(tmp_path / "tatqa_dataset_test_gold.json", [doc])
    items = _items("tatqa", tmp_path, "test")
    assert [i.target.scorer for i in items] == ["token_f1"] * 2 + ["numeric"] * 3
    text = items[0].messages[1]["content"]
    assert text.index("first paragraph") < text.index("second paragraph")
    assert items[1].target.value == "1,568.6; 690.5"
    _all_correct(items)
    million = items[2].target
    assert score(million, "Final answer: 273 million").value == 1.0
    assert score(million, "Final answer: 273").value == 1.0
    assert score(million, "Final answer: 300").value == 0.0
    assert score(items[3].target, "Final answer: 17.7%").value == 1.0
    assert score(items[1].target, "Final answer: 690.5; 1,568.6").value == 1.0
    assert score(items[1].target, "Final answer: 690.5").value < 1.0
    assert {i.group for i in items} == {"d1"}


def test_multihiertt_html_tables(tmp_path: Path) -> None:
    def row(uid, answer, program=""):
        return {
            "uid": uid,
            "paragraphs": ["a paragraph"],
            "tables": [
                "<table><tr><td><i>(in millions)</i></td><td>2007</td></tr>"
                "<tr><td>Group</td><td>1,5</td></tr></table>"
            ],
            "qa": {"question": f"q {uid}", "answer": answer, "program": program},
        }

    _dump(
        tmp_path / "multihiertt_data/dev.json",
        [row("a", 0.66977, "divide(1797,2683)"), row("b", "2006"), row("c", "yes")],
    )
    items = _items("multihiertt", tmp_path, "dev")
    assert [i.target.scorer for i in items] == ["numeric", "numeric", "exact"]
    assert "| (in millions) | 2007 |" in items[0].messages[1]["content"]
    assert "Table 0:" in items[0].messages[1]["content"]
    _all_correct(items)


def test_docfinqa_streams_a_pretty_printed_array(tmp_path: Path) -> None:
    rows = [
        {
            "Context": f"Table\tof\tContents {i}",
            "Question": f"what is {i}?",
            "Program": "",
            "Answer": ans,
        }
        for i, ans in enumerate(["127.40", "93.5%", "yes"])
    ]
    (tmp_path / "test.json").write_text(json.dumps(rows, indent=3), encoding="utf-8")
    items = _items("docfinqa", tmp_path, "test")
    assert [i.target.value for i in items] == [127.4, 0.935, "yes"]
    assert "Table of Contents 0" in items[0].messages[1]["content"]
    _all_correct(items)
    # tiny chunks exercise the incremental reader
    streamed = list(numeric._json_array(tmp_path, "test.json", chunk=7))
    assert streamed == rows
    (tmp_path / "cut.json").write_text(json.dumps(rows)[:-5], encoding="utf-8")
    with pytest.raises(EvalError, match="truncated"):
        list(numeric._json_array(tmp_path, "cut.json", chunk=16))


def test_financemath_and_financereasoning(tmp_path: Path) -> None:
    _dump(
        tmp_path / "data/test.json",
        [
            {
                "question_id": "test-0",
                "question": "q0",
                "tables": ["| a |\n|---|\n| 1 |"],
                "python_solution": "def solution(): return 0.043",
                "ground_truth": 0.043,
                "topic": "Portfolio",
            },
            {
                "question_id": "test-1",
                "question": "q1",
                "tables": [],
                "ground_truth": 7.636,
                "python_solution": "",
                "topic": "Accounting",
            },
        ],
    )
    items = _items("financemath", tmp_path, "test")
    _all_correct(items)
    assert score(items[1].target, "Final answer: 7.636").value == 1.0  # not 7,636
    assert score(items[1].target, "Final answer: 7636").value == 0.0
    assert score(items[1].target, "Final answer: 7.7").value == 0.0  # outside 0.15%
    base = tmp_path / "FinanceReasoning"

    def mk(i, gt):
        return {"question_id": i, "question": f"q{i}", "context": "ctx", "ground_truth": gt}

    _dump(base / "easy.json", [mk("e1", 12.5), mk("e2", True)])
    _dump(base / "medium.json", [mk("m1", -4079)])
    _dump(base / "hard.json", [mk("h1", False)])
    everything = _items("financereasoning", tmp_path, "all")
    assert [i.meta["level"] for i in everything] == ["easy", "easy", "medium", "hard"]
    _all_correct(everything)
    assert score(everything[1].target, "Final answer: yes").value == 1.0
    assert score(everything[3].target, "Final answer: True").value == 0.0
    assert [i.id for i in _items("financereasoning", tmp_path, "hard")] == [everything[3].id]


def test_bizbench_tasks(tmp_path: Path) -> None:
    def row(task, answer, **kw):
        base = {
            "question": "q",
            "answer": answer,
            "task": task,
            "context": None,
            "context_type": None,
            "options": None,
            "program": None,
        }
        return {**base, **kw}

    rows = [
        row("FormulaEval", "return 1"),
        row("SEC-NUM", "16,647", question="Operating Lease", context="note", context_type="string"),
        row("FinKnow", "2", options=["flat.", "kinked.", "positive."]),
        row("CodeTAT-QA", "-10.9", context='{"a": 1}', context_type="json", program="answer = 1"),
        row("TAT-QA", "2019", context="ctx"),
        row("ConvFinQA", "yes", context="ctx"),
    ]
    path = tmp_path / "rows/default/test.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    items = _items("bizbench", tmp_path, "test")
    assert len(items) == 5  # FormulaEval needs a sandbox
    assert [i.target.scorer for i in items] == [
        "numeric",
        "choice",
        "numeric",
        "numeric",
        "token_f1",
    ]
    assert items[0].target.value == 16647.0
    assert items[1].target.value == "C" and "C. positive." in items[1].messages[1]["content"]
    _all_correct(items)
    assert score(items[1].target, "Final answer: C").value == 1.0
    assert score(items[1].target, "Final answer: A").value == 0.0


def test_financebench_and_financeqa_split_rule_and_judge(tmp_path: Path) -> None:
    def fb(i, question, answer, kind="metrics-generated"):
        return {
            "financebench_id": f"id_{i}",
            "company": "ACME",
            "doc_name": "ACME_2018_10K",
            "question_type": kind,
            "question_reasoning": None,
            "question": question,
            "answer": answer,
            "justification": "why",
            "evidence": [
                {"evidence_text": "snippet", "doc_name": "ACME_2018_10K", "evidence_page_num": 59}
            ],
        }

    rows = [
        fb(1, "Capex (in USD millions)?", "$1577.00"),
        fb(2, "Operating margin?", "1.9%"),
        fb(3, "Is it capital intensive?", "No, it is efficient because capex is low.", "domain"),
    ]
    (tmp_path / "financebench_merged.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    items = _items("financebench", tmp_path, "test")
    assert [i.target.scorer for i in items] == ["numeric", "numeric", "judge"]
    assert score(items[0].target, "Final answer: $1,577 million").value == 1.0
    assert score(items[1].target, "Final answer: 1.9%").value == 1.0
    judged = items[2].target
    assert judged.meta["reference"].startswith("No,") and judged.meta["rubric"]
    assert [i.meta["rule_scored"] for i in items] == [True, True, False]
    _all_correct(items)

    fields = [
        "context",
        "question",
        "chain_of_thought",
        "answer",
        "file_link",
        "file_name",
        "company",
        "question_type",
    ]
    path = tmp_path / "FinanceQA/test.csv"
    path.parent.mkdir()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for q, a, t in [
            ("Gross profit?", "$32,095 (in millions)", "basic"),
            ("Margin?", "4.53%", "basic"),
            ("Why?", "Because of mix.", "conceptual"),
        ]:
            writer.writerow(
                {
                    "context": "ctx\nline",
                    "question": q,
                    "chain_of_thought": "",
                    "answer": a,
                    "file_link": "",
                    "file_name": "F_10K",
                    "company": "F",
                    "question_type": t,
                }
            )
    qa = _items("financeqa", tmp_path, "test")
    assert [i.target.scorer for i in qa] == ["numeric", "numeric", "judge"]
    assert score(qa[0].target, "Final answer: 32095").value == 1.0
    assert score(qa[1].target, "Final answer: 4.53%").value == 1.0
    _all_correct(qa)


def test_xfinbench_kinds_and_figures(tmp_path: Path) -> None:
    fields = [
        "id",
        "task",
        "question",
        "choice",
        "ground_truth",
        "figure",
        "fin_capability",
        "gold_fin_term_id",
    ]
    rows = [
        ["t_1", "mcq", "Which?", "A. one\nB. two\nC. three", "C", "", "TU", "1"],
        ["t_2", "bool", "Statement.", "", "1.0", "", "TR", "2"],
        ["t_3", "bool", "Statement.", "", "0.0", "", "TR", "2"],
        ["t_4", "calcu", "Compute.", "", "\u2013869.18", "", "NM", "3"],
        ["t_5", "calcu", "Compute two.", "", "56.14, -85.77", "", "NM", "3"],
        ["t_6", "calcu", "Tiny.", "", "1.6e-05", "", "NM", "3"],
        ["t_7", "calcu", "Chart.", "", "5", "test_figure_7.png", "NM", "3"],
        ["t_8", "mcq", "Numeric key.", "", "35.4", "", "NM", "3"],
    ]
    with (tmp_path / "test_set.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)
    items = _items("xfinbench", tmp_path, "test")
    assert [i.meta["id"] for i in items] == ["t_1", "t_2", "t_3", "t_4", "t_5", "t_6", "t_8"]
    assert [i.target.scorer for i in items] == [
        "choice",
        "label",
        "label",
        "numeric",
        "token_f1",
        "numeric",
        "numeric",
    ]
    assert items[0].target.options == ("one", "two", "three")
    assert items[3].target.value == -869.18
    assert (
        score(items[5].target, "Final answer: 0.0").value == 0.0
    )  # no absolute slack on tiny keys
    _all_correct(items)
    assert score(items[2].target, "Final answer: True").value == 0.0


def test_secque_is_all_judged(tmp_path: Path) -> None:
    for name in numeric._SECQUE_FILES:
        kind = name.split("_")[-1].split(".")[0]
        row = {
            "QID": f"q_{kind}",
            "Question": "How did it evolve?",
            "ground_truth_answer": "It rose.",
            "question_type": kind,
            "page_number": "1",
            "accession_number": "0000-23-1",
            "item": "Item 8",
            "context_markdown_with_headers": "## Filing\n| a |",
        }
        (tmp_path / name).write_text(json.dumps(row) + "\n", encoding="utf-8")
    items = _items("secque", tmp_path, "test")
    assert len(items) == 4 and {i.target.scorer for i in items} == {"judge"}
    assert items[0].target.meta["reference"] == "It rose."


def test_missing_file_names_the_fetch_step(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="fetch the benchmark first"):
        list(registry.adapter("finqa")(tmp_path, "test"))


def test_markdown_table_pads_and_escapes() -> None:
    text = markdown_table([["a", "b|c"], ["1"]])
    assert text.splitlines() == ["| a | b\\|c |", "| --- | --- |", "| 1 |  |"]


# ---------------------------------------------------------------------- the program scorer

PROGRAM_TABLE = [["revenue", "$ 10", "20 (a)"], ["cost", "4", "6"]]


@pytest.mark.parametrize(
    ("program", "expected"),
    [
        ("subtract(5829, 5735)", 94.0),
        ("subtract(5829, 5735), divide(#0, 5735)", 94 / 5735),
        ("add(const_1, 25%), divide(1.42, #0)", 1.136),
        ("multiply(const_m1, 1000)", -1000.0),
        ("greater(3, 2)", "yes"),
        ("table_sum(revenue, none), divide(#0, 2)", 15.0),
        ("table_average(cost, none)", 5.0),
        ("table_max(revenue, none)", 20.0),
    ],
)
def test_run_program(program: str, expected) -> None:
    got = run_program(program, PROGRAM_TABLE)
    assert got == pytest.approx(expected) if not isinstance(expected, str) else got == expected


@pytest.mark.parametrize(
    "bad",
    [
        "94",
        "divide(1, 0)",
        "divide(1, 2",
        "sqrt(4, 1)",
        "add(1)",
        "add(#0, 1)",
        "add(1, 2) subtract(1, 2)",
        "exp(10, 1000000)",
        "exp(-8, 0.5)",
        "table_sum(missing, none)",
        "add(1, two)",
        "greater(1, 2), add(#0, 1)",
        "",
    ],
)
def test_run_program_rejects(bad: str) -> None:
    with pytest.raises(ProgramError):
        run_program(bad, PROGRAM_TABLE)


def test_program_scorer() -> None:
    target = Target("program", 94 / 5735, meta={"program": "x", "decimal": "en"}, rel=1e-3)
    ok = score(target, "reasoning\nFinal answer: subtract(5829, 5735), divide(#0, 5735)")
    assert ok.value == 1.0 and ok.read == "subtract(5829, 5735), divide(#0, 5735)"
    assert score(target, "Final answer: divide(94, 5735)").value == 1.0
    assert score(target, "Final answer: subtract(5829, 5735)").value == 0.0
    nope = score(target, "Final answer: 0.0164")
    assert nope.value == 0.0 and "not a program" in nope.detail
    assert score(target, "Final answer: greater(2, 1)").value == 0.0
    yes = Target("program", "yes")
    assert score(yes, "Final answer: greater(2, 1)").value == 1.0
    assert score(yes, "Final answer: greater(1, 2)").value == 0.0
    needs_table = Target("program", 40.0, meta={"table": PROGRAM_TABLE})
    assert (
        score(
            needs_table,
            "Final answer: table_sum(revenue, none), table_sum(cost, none), add(#0, #1)",
        ).value
        == 1.0
    )
    assert "table" in score(Target("program", 1.0), "Final answer: table_sum(cost, none)").detail
