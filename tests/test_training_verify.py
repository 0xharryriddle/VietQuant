"""Grader: number/date/choice parsing in both languages and the TRL reward adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vietquant.training import tasks, verify
from vietquant.training.records import Answer, TrainingDataError


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("1.234,5", 1234.5),
        ("1,234.5", 1234.5),
        ("0,790", 0.79),
        ("0.790", 0.79),
        ("1,25%", 0.0125),
        ("−3.5%", -0.035),
        ("-12", -12.0),
        ("12,5 tỷ đồng", 12.5e9),
        ("VND 3.2bn", 3.2e9),
        ("45.300 đồng", 45300.0),
        ("no number", None),
    ],
)
def test_parse_number(text: str, value: float | None) -> None:
    got = verify.parse_number(text)
    assert got == (pytest.approx(value) if value is not None else None)


@pytest.mark.parametrize(
    "text", ["2027-01-05", "05/01/2027", "5 Jan 2027", "ngày 5 tháng 1 năm 2027"]
)
def test_parse_date_formats(text: str) -> None:
    assert verify.parse_date(text).isoformat() == "2027-01-05"


def test_extract_final_prefers_last_line_then_tag_then_json() -> None:
    assert verify.extract_final("Final answer: 1\nmore\nFinal answer: 2") == "2"
    assert verify.extract_final("work <answer>B</answer>") == "B"
    assert verify.extract_final('steps {"floor": 1, "ceiling": 2}') == '{"floor": 1, "ceiling": 2}'
    assert verify.extract_final("no answer here") is None


def test_number_tolerance_and_wrong_answer() -> None:
    key = Answer("number", 0.1235, rel=0.0, abs_tol=0.0000510)
    assert verify.score(key, "Final answer: 12.35%") == 1.0
    assert verify.score(key, "Đáp án: 12,35%") == 1.0
    assert verify.score(key, "Final answer: 12.45%") == 0.0
    assert verify.score(key, "Final answer: 0.1235") == 1.0
    assert verify.check(key, "just text").reason == "no final answer line"


def test_choice_set_json_scores() -> None:
    assert verify.score(Answer("choice", "C"), "Final answer: C") == 1.0
    assert verify.score(Answer("choice", "C"), "Final answer: B") == 0.0
    assert verify.score(Answer("set", ["a", "b"]), "Final answer: a, c") == pytest.approx(1 / 3)
    key = Answer("json", {"floor": 100, "ceiling": 120}, rel=0.0, abs_tol=0.5)
    assert verify.score(key, 'Final answer: {"floor": 100, "ceiling": 125}') == 0.5
    assert verify.score(key, "Final answer: floor 100") == 0.0


def test_trl_reward_accepts_strings_and_chat_completions() -> None:
    ex = tasks.generate("sharpe_ratio", seed=3, lang="en")
    answers = [ex.answer.to_dict(), json.dumps(ex.answer.to_dict())]
    completions = [ex.response(), [{"role": "assistant", "content": "Final answer: 999"}]]
    assert verify.trl_reward([None, None], completions, answers) == [1.0, 0.0]
    assert verify.format_reward(completions) == [1.0, 1.0]


def test_score_file(tmp_path: Path) -> None:
    examples = [tasks.generate("simple_return", seed=s, lang="en") for s in range(4)]
    (tmp_path / "ex.jsonl").write_text(
        "".join(json.dumps(e.to_dict()) + "\n" for e in examples), encoding="utf-8"
    )
    rows = [{"id": examples[0].id, "completion": examples[0].response()}]
    rows.append({"id": examples[1].id, "completion": "Final answer: 1,000%"})
    (tmp_path / "c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = verify.score_file(tmp_path / "ex.jsonl", tmp_path / "c.jsonl")
    assert summary["n"] == 2 and summary["mean"] == 0.5 and summary["missing"] == 2
    (tmp_path / "bad.jsonl").write_text("{not json\n", encoding="utf-8")
    with pytest.raises(TrainingDataError, match="invalid JSON"):
        verify.score_file(tmp_path / "bad.jsonl", tmp_path / "c.jsonl")
