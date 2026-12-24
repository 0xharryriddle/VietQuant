"""Knowledge benchmarks: synthetic fixtures in the raw file shapes, oracle answers, scorers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vietquant.evals import bizfin
from vietquant.evals.benchmarks import knowledge
from vietquant.evals.core import EvalError, Target, score


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def oracle(target: Target) -> str:
    if target.scorer == "choice":
        value = target.value
        return "Final answer: " + (", ".join(value) if isinstance(value, list) else value)
    if target.scorer == "bizfin":
        return bizfin.oracle_response(target)
    raise AssertionError(target.scorer)


def _run(benchmark: str, raw: Path, split: str):
    return list(knowledge.ADAPTERS[benchmark](raw, split))


# ---------------------------------------------------------------------- MMLU family


def test_mmlu_pro_filters_category_and_keeps_ten_options(tmp_path: Path) -> None:
    options = [f"option {i}" for i in range(10)]
    _jsonl(
        tmp_path / "rows/default/test.jsonl",
        [
            {
                "question_id": 1,
                "question": "Q1?",
                "options": options,
                "answer": "J",
                "answer_index": 9,
                "category": "business",
                "src": "s",
            },
            {
                "question_id": 2,
                "question": "Q2?",
                "options": options[:4],
                "answer": "B",
                "answer_index": 1,
                "category": "business",
                "src": "s",
            },
            {
                "question_id": 3,
                "question": "Q3?",
                "options": options,
                "answer": "A",
                "answer_index": 0,
                "category": "law",
                "src": "s",
            },
        ],
    )
    items = _run("mmlu-pro-business", tmp_path, "test")
    assert [i.target.value for i in items] == ["J", "B"]
    assert len(items[0].target.options) == 10
    assert "J. option 9" in items[0].messages[1]["content"]
    assert items[0].meta["question"] == "Q1?"
    for item in items:
        assert score(item.target, oracle(item.target)).value == 1.0
    wrong = "A" if items[0].target.value != "A" else "B"
    assert score(items[0].target, f"Final answer: {wrong}").value == 0.0


def test_mmlu_pro_rejects_answer_outside_options(tmp_path: Path) -> None:
    _jsonl(
        tmp_path / "rows/default/test.jsonl",
        [
            {
                "question_id": 1,
                "question": "Q?",
                "options": ["a", "b"],
                "answer": "F",
                "category": "economics",
            }
        ],
    )
    with pytest.raises(EvalError, match="not one of the 2 options"):
        _run("mmlu-pro-economics", tmp_path, "test")


def test_mmlu_business_reads_all_seven_subjects(tmp_path: Path) -> None:
    for number, subject in enumerate(knowledge._MMLU_SUBJECTS):
        _jsonl(
            tmp_path / f"rows/{subject}/test.jsonl",
            [
                {
                    "question": f"What is {subject}?",
                    "subject": subject,
                    "choices": ["w", "x", "y", "z"],
                    "answer": number % 4,
                }
            ],
        )
    items = _run("mmlu-business", tmp_path, "test")
    assert [i.meta["subject"] for i in items] == list(knowledge._MMLU_SUBJECTS)
    assert [i.target.value for i in items] == ["A", "B", "C", "D", "A", "B", "C"]
    assert all(score(i.target, oracle(i.target)).value == 1.0 for i in items)
    assert len({i.id for i in items}) == 7


# ---------------------------------------------------------------------- Chinese sets


def test_cflue_single_multi_and_true_false(tmp_path: Path) -> None:
    rows = [
        {
            "名称": "e",
            "科目": "s",
            "章节": "c1",
            "task": "单项选择题",
            "question": "单选？",
            "choices": "{'A': '一', 'B': '二', 'C': '三'}",
            "answer": "B",
            "analysis": "x",
        },
        {
            "名称": "e",
            "科目": "s",
            "章节": "c2",
            "task": "多项选择题",
            "question": "多选？",
            "choices": "{'A': '一', 'B': '二', 'C': '三', 'D': '四'}",
            "answer": "ACD",
            "analysis": "x",
        },
        {
            "名称": "e",
            "科目": "s",
            "章节": "c3",
            "task": "判断题",
            "question": "对吗？",
            "choices": "{'A': '错', 'B': '对'}",
            "answer": "A",
            "analysis": "x",
        },
    ]
    (tmp_path / "test.json").write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
    single, multi, tf = _run("cflue", tmp_path, "test")
    assert (single.target.value, multi.target.value, tf.target.value) == ("B", ["A", "C", "D"], "A")
    assert multi.target.options == ("一", "二", "三", "四")
    for item in (single, multi, tf):
        assert score(item.target, oracle(item.target)).value == 1.0
    assert score(multi.target, "Final answer: A, C").value == 0.0
    assert score(multi.target, "Final answer: A, C, D").value == 1.0
    assert single.lang == "zh"


def test_cflue_choices_are_parsed_as_data_not_code(tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    row = {
        "task": "单项选择题",
        "question": "q",
        "answer": "A",
        "名称": "",
        "科目": "",
        "章节": "",
        "choices": f"__import__('pathlib').Path({str(marker)!r}).write_text('x')",
    }
    (tmp_path / "test.json").write_text(json.dumps([row]), "utf-8")
    with pytest.raises(EvalError, match="not a Python literal"):
        _run("cflue", tmp_path, "test")
    assert not marker.exists()


def test_fineval_scores_val_and_refuses_hidden_test(tmp_path: Path) -> None:
    csv_text = "\ufeffid,question,A,B,C,D,answer\n0,题目一,甲,乙,丙,丁,C\n1,题目二,甲,乙,丙,丁,A\n"
    (tmp_path / "val").mkdir()
    (tmp_path / "val/accounting_val.csv").write_text(csv_text, "utf-8")
    items = _run("fineval", tmp_path, "val")
    assert [i.target.value for i in items] == ["C", "A"]
    assert items[0].meta["subject"] == "accounting"
    assert score(items[0].target, oracle(items[0].target)).value == 1.0
    with pytest.raises(EvalError, match="splits val, dev"):
        _run("fineval", tmp_path, "test")


def test_financeiq_reads_every_subject_csv(tmp_path: Path) -> None:
    for subject in knowledge._FINANCEIQ_SUBJECTS:
        path = tmp_path / f"data/test/{subject}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f",Question,A,B,C,D,Answer\n0,{subject}题?,甲,乙,丙,丁,D\n", "utf-8")
    items = _run("financeiq", tmp_path, "test")
    assert len(items) == 10 and {i.meta["subject"] for i in items} == set(
        knowledge._FINANCEIQ_SUBJECTS
    )
    assert all(score(i.target, oracle(i.target)).value == 1.0 for i in items)


# ---------------------------------------------------------------------- Vietnamese


def test_vmlu_keeps_economics_business_subjects_and_strips_letters(tmp_path: Path) -> None:
    choices = ["A. một", "B. hai", "C. ba", "D. bốn"]
    _jsonl(
        tmp_path / "valid.jsonl",
        [
            {"id": "28-0007", "question": "Vĩ mô?", "choices": choices, "answer": "C"},
            {"id": "10-0001", "question": "Vật lý?", "choices": choices, "answer": "A"},
            {"id": "50-0002", "question": "Kế toán?", "choices": choices, "answer": "B"},
        ],
    )
    items = _run("vmlu", tmp_path, "valid")
    assert [i.meta["subject"] for i in items] == ["macroeconomics", "accountant"]
    assert items[0].target.options == ("một", "hai", "ba", "bốn")
    assert items[0].lang == "vi"
    assert all(score(i.target, oracle(i.target)).value == 1.0 for i in items)
    with pytest.raises(EvalError, match="splits valid, dev"):
        _run("vmlu", tmp_path, "test")


def test_vnfinsqa_items_are_judge_graded_with_reference(tmp_path: Path) -> None:
    _jsonl(
        tmp_path / "test.jsonl",
        [
            {
                "vnfinsqa_id": "VNFQ-1",
                "question": "Doanh thu HPG?",
                "tickers": "HPG",
                "question_category": "factual",
                "difficulty": "easy",
                "requires_multi_doc": False,
                "ground_truth": "138 nghìn tỷ",
                "ground_truth_short": None,
            }
        ],
    )
    (item,) = _run("vi-vnfinsqa", tmp_path, "test")
    assert item.target.scorer == "judge" and item.target.meta["reference"] == "138 nghìn tỷ"
    assert item.meta["question"] == "Doanh thu HPG?"


# ---------------------------------------------------------------------- BizFinBench.v2


def _biz_row(prompt: str, gold) -> dict:
    return {
        "messages": [{"role": "user", "content": [{"text": prompt}]}],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": [{"text": gold, "type": "text"}]},
            }
        ],
    }


def _biz_fixture(raw: Path) -> None:
    for files in knowledge._BIZFIN_FILES.values():
        for relative in files:
            _jsonl(raw / relative, [])
    en = raw / "en"
    _jsonl(en / "anomaly_information_tracing_en.jsonl", [_biz_row("which news?", "1, 2, 3, 5")])
    _jsonl(en / "event_logic_reasoning_en.jsonl", [_biz_row("order them", "2,1,4,3")])
    _jsonl(en / "financial_data_description_en.jsonl", [_biz_row("check", "[1, 4, 6]")])
    _jsonl(
        en / "financial_multi-turn_perception_en.jsonl",
        [
            _biz_row(
                "match", '[{"description_id":1,"answer":[2]},{"description_id":2,"answer":[1,3]}]'
            ),
            _biz_row("empty", "[]"),
        ],
    )
    _jsonl(en / "financial_quantitative_computation_en.jsonl", [_biz_row("ratio?", "1.2532")])
    _jsonl(en / "stock_price_predict_en.jsonl", [_biz_row("price?", "206.88")])
    _jsonl(en / "user_sentiment_analysis_en.jsonl", [_biz_row("score?", "25.7")])
    _jsonl(raw / "cn/financial_report_analysis.jsonl", [_biz_row("哪家更好", "A,B")])
    _jsonl(raw / "cn/conterfactual_cn.jsonl", [_biz_row("假设", 4.9265)])


def test_bizfinbench_oracle_scores_one_per_task(tmp_path: Path) -> None:
    _biz_fixture(tmp_path)
    items = _run("bizfinbench-v2", tmp_path, "test")
    assert {i.meta["task"] for i in items} == set(knowledge._BIZFIN_TASKS)
    assert len(items) == 9  # the multi-turn row without a gold description is dropped
    assert {i.lang for i in items} == {"en", "zh"}
    for item in items:
        assert score(item.target, oracle(item.target)).value == 1.0, item.meta["task"]
    assert [i.meta["config"] for i in _run("bizfinbench-v2", tmp_path, "cn")] == ["cn", "cn"]
    spec = next(s for s in knowledge.SPECS if s.id == "bizfinbench-v2")
    assert spec.commercial is False and "NC" in spec.license


def test_bizfin_partial_credit_and_strict_rules() -> None:
    partial = Target("bizfin", [1, 2, 3, 4], meta={"kind": "ids_partial"})
    assert score(partial, '{"Irrelevant Content Numbers": [1, 2]}').value == 0.5
    assert score(partial, '{"answer": [1, 2, 9]}').value == 0.0
    assert score(partial, '{"answer": [1, 1, 1, 1, 1]}').value == 0.25  # one id, five times
    assert score(partial, '<think>[1,2,3,4]</think>{"answer": [4,3,2,1]}').value == 1.0
    exact = Target("bizfin", [], meta={"kind": "ids_exact"})
    assert score(exact, '{"answer": []}').value == 1.0
    assert score(exact, '{"answer": [1]}').value == 0.0
    order = Target("bizfin", [2, 1, 4, 3], meta={"kind": "order"})
    assert score(order, '{"answer": "2, 1, 4, 3"}').value == 1.0
    assert score(order, '{"answer": "1,2,3,4"}').value == 0.0
    dialog = Target(
        "bizfin", [{"id": 1, "answer": [2]}, {"id": 2, "answer": [1]}], meta={"kind": "dialog_map"}
    )
    reply = '[{"description_id":1,"answer":[2]},{"description_id":2,"answer":[9]}]'
    assert score(dialog, reply).value == 0.5
    named = '[{"description_id":"mô tả 1","answer":[2]},{"description_id":null,"answer":[1]}]'
    assert score(dialog, named).value == 0.5
    assert score(dialog, f'[{{"description_id":1,"answer":[{"9" * 5_000}]}}]').value == 0.0
    letters = Target("bizfin", "A,B", meta={"kind": "letters"})
    assert score(letters, "so \\boxed{A, B}").value == 1.0
    assert score(letters, "so \\boxed{B,A}").value == 0.0


def test_bizfin_number_and_interval_rules() -> None:
    number = Target("bizfin", "1234.5", rel=0.0, abs_tol=1e-4, meta={"kind": "number"})
    assert score(number, '{"answer": "1,234.5"}').value == 1.0
    assert score(number, '{"answer": 1234.6}').value == 0.0
    interval = Target("bizfin", 200.0, meta={"kind": "interval", "width": 0.01})
    good = "answer_boxed{200}\ninterval_boxed{[198.0,202.0]}"
    assert score(interval, good).value == 1.0
    assert score(interval, "answer_boxed{200}\ninterval_boxed{[190,210]}").value == 0.0
    assert score(interval, "answer_boxed{250}\ninterval_boxed{[247.5,252.5]}").value == 0.0
    wide = Target("bizfin", 200.0, meta={"kind": "interval", "width": 0.10})
    assert score(wide, "answer_boxed{210}\ninterval_boxed{[189.0,231.0]}").value == 1.0


def test_specs_are_consistent() -> None:
    ids = [s.id for s in knowledge.SPECS]
    assert ids == list(knowledge.ADAPTERS) and len(set(ids)) == len(ids)
    for spec in knowledge.SPECS:
        assert spec.family == "knowledge"
        for source in spec.sources:
            assert len(source.revision) == 40
    by_id = {s.id: s for s in knowledge.SPECS}
    assert by_id["fineval"].eval_split == "val" and by_id["vmlu"].eval_split == "valid"
    assert by_id["cflue"].commercial is False
