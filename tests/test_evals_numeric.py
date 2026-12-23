"""Numeric QA adapters on synthetic files in the raw upstream shapes, and the program scorer."""

from __future__ import annotations

import csv
import json
import re
import time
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
    # scale "percent" states the unit: a fraction 100 times smaller is a slip, not an answer
    assert items[3].target.meta["unit"] == "percent"
    assert score(items[3].target, "Final answer: 0.177").value == 0.0
    assert score(items[3].target, "Final answer: 17.7").value == 1.0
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


@pytest.mark.parametrize(
    ("value", "meta", "response", "expected"),
    [
        # no unit: a percentage and its fraction may be one quantity (the FinQA convention)
        (5.0, {}, "Final answer: 0.05", 1.0),
        # meta.unit percent: 17.7 means 17.7%
        (17.7, {"unit": "percent"}, "Final answer: 17.7%", 1.0),
        (17.7, {"unit": "percent"}, "Final answer: 17.7", 1.0),
        (17.7, {"unit": "percent"}, "Final answer: 0.177", 0.0),
        (17.7, {"unit": "percent"}, "Final answer: 1770%", 0.0),
        # meta.unit fraction: 0.177 means 17.7%
        (0.177, {"unit": "fraction"}, "Final answer: 17.7%", 1.0),
        (0.177, {"unit": "fraction"}, "Final answer: 0.177", 1.0),
        (0.177, {"unit": "fraction"}, "Final answer: 17.7", 0.0),
        (0.177, {"unit": "fraction"}, "Final answer: 0.177%", 0.0),
        # any other unit fixes the scale too
        (250.0, {"unit": "USD million"}, "Final answer: 2.5", 0.0),
        # percent stated: the conversion needs the response to write %
        (5.0, {"percent": "stated"}, "Final answer: 5%", 1.0),
        (5.0, {"percent": "stated"}, "Final answer: 0.05", 0.0),
        (0.05, {"percent": "stated"}, "Final answer: 5", 0.0),
        (0.05, {"percent": "stated"}, "Final answer: 5%", 1.0),
    ],
)
def test_numeric_scorer_never_takes_a_factor_of_100_when_the_unit_is_known(
    value: float, meta: dict, response: str, expected: float
) -> None:
    assert score(Target("numeric", value, meta=meta), response).value == expected


#: Replies without a final-answer line, and the number each one concludes with (None: unclear).
FREE_NUMBERS = [
    ("18.8%", 18.8),
    ("1. Sales rose from 100 to 115.\n2. That is 15 / 100.\n\nThe growth is 15%.", 15.0),
    ("1224 - 1220 = 4", 4.0),
    ("- 24 million this year\n- 4 million last year\n\nChange = $24 - $4 = **$20 million**", 20.0),
    ("The answer is 15%. The table also shows 8% and 9%.", 15.0),
    ("Rounding the result to 1,000 gives the same.\n\nTherefore, the ratio is 1.81.", 1.81),
    ("As of December 31, 2010, the ratio is approximately 3.44.", 3.44),
    ("The rate for a 10-year bond in 2016 was 2.5%.", 2.5),
    ("The duration of a bond of 10 years is 9.2 years.", 9.2),
    ("\\[ \\sum_{t=1}^{n} C_t = \\boxed{1{,}234.5} \\]", 1234.5),
    ("The change was -$26.9 million.", -26.9),
    ("Vậy tỷ lệ cần tìm là 12.5%.", 12.5),
    ("2008", 2008.0),
    # several numbers and no word that picks one
    ("$21.7 million, $22.3 million and $22.7 million", None),
    ("The figures are 15 and 16.", None),
    ("15900/8600", None),
    ("The value is large.", None),
    # it stops before its result
    ("The rate is 5%.\n\n### Step 3: Now compute the accrued interest for the", None),
]


@pytest.mark.parametrize(("reply", "number"), FREE_NUMBERS)
def test_a_free_reply_is_graded_by_the_number_it_concludes_with(
    reply: str, number: float | None
) -> None:
    meta = {"decimal": "en", "percent": "exact"}
    percent = reply.rstrip(".").endswith("%") or "is 15%." in reply
    gold = 1.0 if number is None else number / 100.0 if percent else number
    graded = score(Target("numeric", gold, meta=meta), reply)
    assert (graded.value, graded.unread) == ((0.0, True) if number is None else (1.0, False))
    first = float(next(iter(re.findall(r"\d+(?:\.\d+)?", reply)), "7"))
    if number is None or first != abs(number):  # the first number of the working is no answer
        target = Target("numeric", first, meta={**meta, "decimal": "en"})
        assert score(target, reply).value == 0.0


@pytest.mark.parametrize(
    ("reply", "right", "wrong"),
    [
        # one number in two notations
        ("So the frequency is approximately 0.238 or 23.8%.", [0.238], [23.8]),
        ("The ratio is 23.8% (0.238).", [0.238], [23.8]),
        # thousands set apart by spaces: a single group only where a number is due
        ("The total is 1 234.", [1234], [1, 234]),
        ("It rose to $12 500.25 million.", [12500.25], [12, 500.25]),
        ("1\u202f234\u202f567,8", [1234567.8], [1, 1234, 567.8]),
        ("Final answer: (1 234)", [-1234], [1, 1234]),
        ("The total is now USD 1 234.", [1234], [1]),
        ("The company sold 1 234 shares.", [], [1, 234, 1234]),
        ("In May 5 123 stores were open.", [123], [5, 5123]),
        # the size of a fall answers "what was the decrease" and "what was the change"
        ("The liability decreased by about 30.8% from 2007.", [0.308, -0.308], [2007]),
        ("The equity is 18.3% lower than the estimate.", [0.183, -0.183], []),
        ("The company reduced its additions for prior years by $6 million.", [6, -6], []),
        ("Final answer: a decrease of $6 million", [6, -6], []),
        ("Trong quý 3, doanh thu giảm khoảng 5%.", [0.05, -0.05], [3]),
        ("第3季度净利润下降了5%。", [0.05, -0.05], [3]),
        # ... a level and a rise are no fall
        ("Sales decreased to 5 million.", [5], [-5]),
        ("Costs fell while sales rose by 5%.", [0.05], [-0.05]),
        ("The return is -5%.", [-0.05], [0.05]),
        # a minus sign in words
        ("The change in cash is negative $72.1.", [-72.1], [72.1]),
        ("Lợi nhuận là âm 1 234 tỷ.", [-1234], [1234]),
        ("The result is minus 1 234.", [-1234], [1234]),
        ("The change is negative 1 234.", [-1234], [1234]),
        ("Final answer: ($72.1) million", [-72.1], [72.1]),
        ("Final answer: (5)", [-5], [5]),
        # ... and one apart from its number, unless it is the marker of a list item
        ("Final answer: - 5%", [-0.05], [0.05]),
        ("Final answer: **- $1 234**", [-1234], [1234]),
        ("So it is \\boxed{- 5}.", [-5], [5]),
        ("- 5%", [-0.05], [0.05]),
        ("Change: - 5%", [-0.05], [0.05]),
        ("5 - 10 = – 5", [-5], [5]),
        ("Final answer:\n- 5%", [0.05], [-0.05]),
        ("The changes are\n- 5%", [0.05], [-0.05]),
        # a final line with a range gives no number; "to 1" makes a ratio
        ("Final answer: 5 to 7", [], [5, 7]),
        ("Final answer: between 5% and 7%", [], [0.05, 0.07]),
        ("Đáp án: 5 triệu đến 7 triệu", [], [5, 7]),
        ("Final answer: 3 to 1", [3], [1]),
        # the number of a condition is not the result, nor is one beside a rounded result
        ("The payoff when the price in six months is $28 is $29.40.", [29.4], [28]),
        ("The cost would be about 15.4 percent if the ratio were 2.", [0.154], [2]),
        ("You can withdraw about $800 a month after 30 years of saving.", [800], [30]),
        ("It went from $6,097 to $6,305, which is an increase of $208.", [208], [6097, 6305]),
        ("The answer to the question is 5. Last year it was 7.", [5], [7]),
        # a remark in brackets, and a number in a name
        ("The answer is 94 million (it was 18.8 million higher in 2008).", [94], [18.8]),
        ("The result was a default (1 in the table). The precision is 52.9%.", [0.529], [1]),
        ("The value is 92.5. It uses the beta against the S&P 500 index.", [92.5], [500]),
        # a comment on the result
        ("The price is 97.\n\nNote: the bond has a life of 5 years.", [97], [5]),
        ("The price is 97. This is because the coupon of 5 is paid once.", [97], [5]),
        ("The minimum coverage ratio is 3.00 to 1.00.", [3], [1]),
        ("It increased by approximately 0.325% (or 3.25%).", [], [0.00325, 0.0325]),
        ("They are $6.26 (in thousands) and $4.83 (in thousands), respectively.", [], [6.26, 4.83]),
        # no result: a question, a sum that stops, or the reply says that it cannot tell
        ("Q4: What was the interest cost for 2016?", [], [2016]),
        ("Number of years: 3\nAverage revenue (2019):", [], [3]),
        ("The equity is:\n\nEquity: $329 /", [], [329]),
        ("- r = 13%\n- t = 1 (time period for the fourth year", [], [1]),
        (
            "\\[ \\text{Cost of equity} = 0.1541 + \\text{beta} \\times \\text{premium} \\]",
            [],
            [0.1541],
        ),
        ("Payments for 2015: $75,970\n\nThe payments before 2015 were $", [], [75970]),
        ("It is recognized over 1 year. So we cannot calculate the exact amount.", [], [1]),
        ("Thời hạn là 5 năm. Không thể tính giá trị chính xác.", [], [5]),
    ],
)
def test_a_free_number_is_read_with_its_sign_and_notation(
    reply: str, right: list[float], wrong: list[float]
) -> None:
    meta = {"decimal": "en", "percent": "exact"}
    graded = {key: score(Target("numeric", key, meta=meta), reply) for key in right + wrong}
    assert {key for key, result in graded.items() if result.value == 1.0} == set(right)
    assert {result.unread for result in graded.values()} == {not right}


#: Synthetic replies in English, Vietnamese and Chinese with the number a person reads in each:
#: ``null`` for none, ``fall 5%`` for the size of a fall, a list where people may differ.
NUMBERS = json.loads(
    (Path(__file__).parent / "fixtures" / "evals" / "numbers.json").read_text(encoding="utf-8")
)
#: The clear ones that are left unread ...
NOT_READ = {
    "Revenue did not fall by 5%; it rose by 6%.",
    "In May 5 stores were opened.",
    "Step 1 result: 500\nStep 2 result: 125",
    "Note that the ratio is 1.5.",
}
#: ... and those read as a number that they do not conclude with.
MISREAD = {
    "The price is $97 when the yield is 5%, and $95 when it is 6%.",
    "The growth rate is 12%. The industry average is 8%.",
    "The dividend was $1.20 per share, for a total of $24 million.",
    "The ratio is 150 over 100.",
    "The ratio is 5.\n\nQuestion: What is 3 + 4?\n3 + 4 = 7",
    "x = 5, y = 6",
}


def _graded_as(reply: str, meant: str) -> bool:
    """Whether the key ``meant`` scores 1 and its negative only for the size of a fall."""
    number = meant.removeprefix("fall ")
    key = float(number.rstrip("%")) / (100 if number.endswith("%") else 1)
    meta = {"decimal": "either", "percent": "exact"}
    right = [
        score(Target("numeric", k, meta=meta, rel=1e-9), reply).value == 1.0 for k in (key, -key)
    ]
    return right == [True, meant.startswith("fall ") or key == 0]


def test_no_free_reply_is_graded_by_a_number_that_a_person_does_not_read_in_it() -> None:
    unread, wrong = set(), set()
    for reply, meant in NUMBERS:
        accepted = meant if isinstance(meant, list) else [meant]
        if score(Target("numeric", 1.0), reply).unread:
            if None not in accepted:
                unread.add(reply)
        elif not any(_graded_as(reply, number) for number in accepted if number is not None):
            wrong.add(reply)
    assert (unread, wrong) == (NOT_READ, MISREAD)


@pytest.mark.parametrize(
    ("reply", "value", "unread"),
    [
        ("Final answer: 94 million (18.8% of sales)", 1.0, False),
        ("Final answer: 94", 1.0, False),
        ("### Final Answer\n\n94 million", 1.0, False),
        ("Final answer: In 2008 it was 94 million", 1.0, False),
        ("Final answer: 1.2e2", 0.0, False),
        ("Final answer: 94 000", 0.0, False),
        ("Final answer: 94 in 2008, 95 in 2009", 1.0, False),
        ("Final answer: 94/95", 0.0, True),
        ("Final answer: 94 - 95 million", 0.0, True),
        ("Final answer: 94 or 95", 0.0, True),
        ("Đáp án: 94 hoặc 95", 0.0, True),
    ],
)
def test_the_number_of_a_final_line(reply: str, value: float, unread: bool) -> None:
    graded = score(Target("numeric", 94.0), reply)
    assert (graded.value, graded.unread) == (value, unread)


@pytest.mark.parametrize(
    ("reference", "reply", "value"),
    [
        # the numbers of a span are copied, so there is no tolerance: 2018 is not 2019
        ("2019", "2018", 0.0),
        ("2019", "It was higher in 2019.", 1.0),
        ("51,932", "51932", 1.0),
        ("51,932", "51,933", 0.0),
        ("$7.4 million", "The balance was $7.4 million.", 1.0),
        ("$7.4 million", "The balance was $740 million.", 1 / 3),  # one shared word
        ("12", "1,200", 0.0),
        ("5.2", "5.2%", 1.0),  # the table may say % in its heading
        ("-7.4", "It was a decrease of 7.4.", 1.0),
        ("-7.4", "It was an increase of 7.4.", 1 / 3),  # the shared word, no more
        # every number of the reference, in any order, and no other
        ("2019; 2018", "2018 and 2019", 1.0),
        ("2019; 2018", "2015", 0.0),
        ("$44,705; 48,296", "$48,296 and $44,705", 1.0),
        ("$44,705; 48,296", "$44,705 and $93,001", 0.4),
        ("99; 93", "99", 2 / 3),
        # a reference with words is not met by the number in it
        ("higher prices in 2019", "2019", 0.4),
    ],
)
def test_a_span_of_numbers_is_met_by_the_same_numbers(
    reference: str, reply: str, value: float
) -> None:
    target = Target("token_f1", reference, meta={"decimal": "en"})
    assert score(target, reply).value == pytest.approx(value)


@pytest.mark.parametrize(
    ("gold", "reply", "value", "unread"),
    [
        ("yes", "Final answer: Yes, because revenue rose.", 1.0, False),
        ("yes", "Yes, revenue rose from 5 to 6.", 1.0, False),
        ("no", "Yes, revenue rose.", 0.0, False),
        (["true", "yes"], "The statement is true.", 1.0, False),
        (["false", "no"], "No, that is not true.", 1.0, False),
        ("yes", "Yes or no", 0.0, True),
        ("yes", "It depends.", 0.0, True),
        ("sales", "Sales.", 1.0, False),
    ],
)
def test_a_yes_or_no_answer_may_come_with_its_reason(
    gold: str | list[str], reply: str, value: float, unread: bool
) -> None:
    graded = score(Target("exact", gold), reply)
    assert (graded.value, graded.unread) == (value, unread)


@pytest.mark.parametrize(
    "unit",
    ["1, ", "5 x ", "1 2 ", "= ", "[1, ", "answer is 1. ", "-$", "_{", "2019 ", '{"a":', "1", " "]
    + ["fell by a ", "0.5 or 50% ", "cannot ", "降", "quý 3 ", "May 3 "],
)
@pytest.mark.parametrize(
    "target",
    [
        Target("numeric", 5.0),
        Target("token_f1", "5; 6"),
        Target("exact", "yes"),
        Target("rouge", "a b c"),
        Target("ner_f1", [["ACME", "ORG"]]),
        Target("program", 94.0),
        Target("graph_f1", {"nodes": ["START", "a", "END"], "edges": [[0, 1], [1, 2]]}),
        Target("bizfin", [1, 2], meta={"kind": "ids_partial"}),
        Target("bizfin", "A", meta={"kind": "letters"}),
    ],
    ids=lambda target: str(target.meta.get("kind", target.scorer)),
)
def test_a_reply_that_loops_is_graded_without_an_error_and_in_seconds(
    target: Target, unit: str
) -> None:
    for reply in (f"5{unit * (50_000 // len(unit))}x", f"Final answer: {unit * 5_000}"):
        start = time.perf_counter()
        assert 0.0 <= score(target, reply).value <= 1.0
        assert time.perf_counter() - start < 5  # a quadratic pattern takes minutes
