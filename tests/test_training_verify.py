"""Grader: number/date/choice parsing in both languages and the TRL reward adapter."""

from __future__ import annotations

import json
import time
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


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Final answer:\n\n  42  \n", "42"),
        ("  **Đáp án** : 7 %  ", "7 %"),
        ("<answer>1</answer> or <answer>2</answer> <answer>3", "2"),
        ("\\boxed{1} then \\boxed{\\frac{1}{2}} then \\boxed{3", "\\frac{1}{2}"),
        ("<think>a</think><think>\\boxed{1}</think>\\boxed{2}", "2"),
        ("<thinking>a <think>b</think> \\boxed{1}</thinking> \\boxed{2}", "2"),
        ("\\boxed{1} <thought>\\boxed{2}", "1"),
    ],
)
def test_the_last_complete_answer_outside_the_reasoning_is_read(text: str, answer: str) -> None:
    assert verify.final_answer(text) == answer


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        # Markdown around the line; a heading of its own; the answer on the next line
        ("### Final answer: 42", "42"),
        ("## **Final Answer:** 42", "42"),
        ("> __Final answer:__ 42", "42"),
        ("Work.\n\n### Final Answer\n\n42", "42"),
        ("### Final answer:\nThe price after rounding is:\n\n42 VND", "42 VND"),
        # LaTeX as it prints
        ("Final answer: \\boxed{42}", "42"),
        ("Final answer:\n\\[\n\\boxed{42}\n\\]", "42"),
        ("Final answer: $\\boxed{\\text{T+2}}$.", "T+2"),
        ("Final answer: 12.35\\%", "12.35%"),
        ("\\boxed{1{,}234.5}", "1,234.5"),
        ("\\boxed{12\\,345}", "12,345"),
        # notations of one number
        ("Final answer: 1.2 \\times 10^{6}", "1.2e6"),
        ("Final answer: 12 percent", "12%"),
        ("Đáp án: 12,5 phần trăm", "12,5%"),
        ("Final answer: -$5", "$-5"),
        ("Final answer: **-\\$5**", "$-5"),
        # a minus sign apart from its number, and the marker of a list item
        ("Final answer: - $5", "$-5"),
        ("Final answer: - **5%**", "-5%"),
        ("\\boxed{- 5}", "-5"),
        ("Final answer:\n- 5", "5"),
        ("### Final Answer\n\n- Net income: $5", "Net income: $5"),
        # an empty line is no answer: the box or the object before or after it is
        ("So \\boxed{42}.\n\nFinal answer:", "42"),
        ('Final answer:\n```json\n{"a": 1}\n```', '{"a": 1}'),
        ('Final answer: {\n  "a": 1,\n  "b": 2\n}', '{\n  "a": 1,\n  "b": 2\n}'),
    ],
)
def test_the_final_answer_is_read_as_it_prints(text: str, answer: str) -> None:
    assert verify.final_answer(text) == answer


@pytest.mark.parametrize(
    ("answer", "reply", "right"),
    [
        (Answer("number", 0.1235, rel=1e-3), "\\boxed{12.35\\%}", True),
        (Answer("number", 0.1235, rel=1e-3), "Final answer: 12.35 percent", True),
        (Answer("number", -26.9, rel=1e-3), "Final answer: -$26.9 million", False),
        (Answer("number", -26.9e6, rel=1e-3), "Final answer: -$26.9 million", True),
        (Answer("number", 26.9e6, rel=1e-3), "Final answer: -$26.9 million", False),
        (Answer("number", -26.9e6, rel=1e-3), "Final answer: - $26.9 million", True),
        (Answer("number", 26.9e6, rel=1e-3), "Final answer:\n- $26.9 million", True),
        (Answer("number", 10_000.0, rel=1e-4), "Đáp án: ₫10{,}000", True),
        (Answer("json", {"a": 1, "b": 2}), 'Final answer: {\n"a": 1,\n"b": 2\n} or {}', False),
        (Answer("json", {"a": 1, "b": 2}), '### Final Answer\n{\n"a": 1,\n"b": 2\n}', True),
    ],
)
def test_answer_2_grades_latex_and_signed_amounts(answer: Answer, reply: str, right: bool) -> None:
    assert verify.score(answer, reply) == float(right)


@pytest.mark.parametrize("policy", verify.POLICIES)
@pytest.mark.parametrize(
    "value",
    ['{"a":' * 20_000, '{"a":' * 20_000 + "1" + "}" * 20_000, '{"a": ' + "1" * 5_000 + "}"],
    ids=["unclosed", "nested", "digits"],
)
def test_json_that_python_refuses_to_read_scores_0(value: str, policy: str) -> None:
    """A reply that loops nests thousands of levels or writes thousands of digits; the grader
    used to stop with a RecursionError or a ValueError, and with it the whole run."""
    key = Answer("json", {"a": 1})
    assert verify.score(key, value, policy=policy) == 0.0
    assert verify.score(key, f"Final answer: {value}", policy=policy) == 0.0


@pytest.mark.parametrize("policy", verify.POLICIES)
@pytest.mark.parametrize(
    "text",
    [
        "A" + "\n" * 100_000 + "x",
        "Final answer" + " " * 100_000 + "x",
        "1" + " " * 100_000 + "x",
        "<think>" * 14_000,
        "\\boxed{" * 14_000,
        "<answer>" * 12_000,
        '{"a":' * 20_000 + "}",
    ],
    ids=["blank lines", "blanks", "blanks after a digit", "think", "boxed", "answer", "json"],
)
def test_a_reply_that_loops_is_read_in_time_linear_in_its_length(text: str, policy: str) -> None:
    start = time.perf_counter()
    assert verify.final_answer(text, policy) is None
    assert time.perf_counter() - start < 2  # rescanning from every blank line takes minutes


def test_number_tolerance_and_wrong_answer() -> None:
    key = Answer("number", 0.1235, rel=0.0, abs_tol=0.0000510)
    assert verify.score(key, "Final answer: 12.35%") == 1.0
    assert verify.score(key, "Đáp án: 12,35%") == 1.0
    assert verify.score(key, "Final answer: 12.45%") == 0.0
    assert verify.score(key, "Final answer: 0.1235") == 1.0
    assert verify.check(key, "just text").reason == "no final answer"
    assert verify.check(key, "just text", policy="answer/1").reason == "no final answer line"


@pytest.mark.parametrize(
    "generator", ["drawdown_length", "mc_standard_error", "ofi_event", "vn_trading_days"]
)
def test_a_count_is_a_whole_number(generator: str) -> None:
    """A key of 2 periods has a tolerance of half a unit, so 2.5 would pass for 2 and for 3."""
    key = tasks.generate(generator, seed=1, lang="en").answer
    count = int(key.value)
    assert key.abs_tol > 0.5
    assert verify.score(key, f"Final answer: {count}") == 1.0
    assert verify.score(key, f"Final answer: {count}.0 {key.unit}") == 1.0
    for guess in (count + 0.5, count - 0.5, count + 1):
        assert verify.score(key, f"Final answer: {guess}") == 0.0
    assert verify.score(key, f"Final answer: {count + 0.5}", policy="answer/1") == 1.0


def test_an_amount_rounded_to_whole_dong_keeps_its_tolerance() -> None:
    key = Answer("number", 1234567.0, rel=0.0, abs_tol=0.51, unit="VND")
    assert verify.score(key, "Final answer: 1234567.4") == 1.0
    assert verify.score(key, "Final answer: 1234568") == 0.0


def test_answer_2_refuses_ambiguous_dates_and_reads_one_date() -> None:
    key = Answer("date", "2027-01-05")
    assert verify.score(key, "Final answer: 5 Jan 2027") == 1.0
    assert verify.score(key, "Final answer: 05/01/2027") == 1.0
    assert verify.score(key, "Final answer: 2027-01-05 or 2027-01-06") == 0.0
    assert verify.score(key, "Final answer: 2027-01-05 or 2027-01-06", policy="answer/1") == 1.0


def test_answer_2_reads_a_three_digit_group_both_ways_and_answer_1_does_not() -> None:
    # 11.444% is 0.11444, within 5e-5 of the key; read as 11,444% it would be 114.44
    share = Answer("number", 0.114443, rel=0.0, abs_tol=0.00005)
    assert verify.score(share, "Final answer: 11.444%") == 1.0
    assert verify.score(share, "Đáp án: 11,444%") == 1.0
    assert verify.score(share, "Final answer: 11.444%", policy="answer/1") == 0.0
    small = Answer("number", 1.834, rel=0.001)
    assert verify.score(small, "Final answer: 1.834") == 1.0
    assert verify.score(small, "Đáp án: 1,834") == 1.0
    assert verify.score(small, "Final answer: 1.934") == 0.0
    large = Answer("number", 1234.0, rel=0.0001)
    assert verify.score(large, "Final answer: 1,234") == 1.0
    assert verify.score(large, "Đáp án: 1.234") == 1.0
    assert verify.score(large, "Final answer: 1,234 or 1,334") == 0.0
    # a đồng amount has no decimals: 10.000 đồng is ten thousand, never ten
    tick = Answer("number", 10.0, rel=0.0, abs_tol=0.5, unit="VND")
    for amount in (
        "10.000 đồng",
        "VND 10,000",
        "₫10.000",
        "10.000 ₫",
        "10.000₫",
        "10.000 (đồng)",
        "10.000 [VND]",
        "10.000 VNĐ",
        "10.000đ/cp",
        "**10.000** đồng",
        "`10.000` đồng",
        "(10.000) đồng",
        "đ10.000",
        "10.000 Việt Nam đồng",
    ):
        assert verify.score(tick, f"Đáp án: {amount}") == 0.0, amount
        assert verify.score(Answer("number", 10_000.0, rel=1e-4), f"Đáp án: {amount}") == 1.0
    assert verify.score(tick, "Đáp án: 10 đồng") == 1.0
    # the bank's own worked answer of this problem ends in a three-decimal number
    example = tasks.generate("deflated_sharpe", seed=170, lang="en")
    assert verify.score(example.answer, example.response()) == 1.0


def test_answer_2_reads_exponents_as_one_number() -> None:
    key = Answer("number", 1.2e-5, rel=0.01)
    for text in ("1.2e-5", "1.2E-05", "1,2e-5", "0.000012", "12e-6"):
        assert verify.score(key, f"Final answer: {text}") == 1.0, text
    assert verify.score(key, "Final answer: 1.2e-5 or 3e-5") == 0.0
    assert verify.score(key, "Final answer: 1.3e-5") == 0.0


def test_answer_2_reads_answers_in_markdown_emphasis_and_code() -> None:
    bounds = Answer("json", {"floor": 100, "ceiling": 125})
    body = '{"floor": 100, "ceiling": 125}'
    for text in (
        f"Final answer: **{body}**",
        f"**Final answer: {body}**",
        f"Final answer: `{body}`",
        f"Final answer: {body}.",
        f"Working.\n```json\n{body}\n```",
    ):
        assert verify.score(bounds, text) == 1.0, text
    assert verify.score(bounds, f"Final answer: {body} or {body}") == 0.0
    assert verify.score(bounds, f"Final answer: **{body}**", policy="answer/1") == 0.0
    rule = Answer("text", "T+2")
    for text in ("**Final answer:** T+2", "Final answer: **T+2**.", "Final answer: `T+2`"):
        assert verify.score(rule, text) == 1.0, text
    assert verify.score(rule, "**Final answer:** T+2", policy="answer/1") == 0.0


def test_answer_2_refuses_a_negated_option() -> None:
    key = Answer("choice", "B", options=("A", "B", "C", "D"))
    assert verify.score(key, "Final answer: not B") == 0.0
    assert verify.score(key, "Đáp án: không phải B") == 0.0
    assert verify.score(key, "Final answer: B, not C") == 1.0
    assert verify.score(key, "Final answer: A, not B") == 0.0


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
    assert summary["policy"] == "answer/2"
    (tmp_path / "bad.jsonl").write_text("{not json\n", encoding="utf-8")
    with pytest.raises(TrainingDataError, match="invalid JSON"):
        verify.score_file(tmp_path / "bad.jsonl", tmp_path / "c.jsonl")
