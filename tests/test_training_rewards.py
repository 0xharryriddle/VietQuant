"""The shared reward core: targets of each scorer, bank answers, shaping."""

from __future__ import annotations

import json

import pytest

from vietquant.evals.core import Target
from vietquant.training import rewards
from vietquant.training.records import Answer
from vietquant.training.rewards import RewardConfig, RewardError


def _gt(target: Target) -> str:
    return json.dumps(target.to_dict())


@pytest.mark.parametrize(
    ("target", "completion", "expected"),
    [
        (Target("exact", "Alpha Beta"), "Final answer: alpha beta", 1.0),
        (Target("exact", "Alpha Beta"), "Final answer: gamma", 0.0),
        (Target("numeric", 12.5), "Work.\nFinal answer: 12.5", 1.0),
        (Target("numeric", 12.5), "Final answer: 13", 0.0),
        (Target("choice", "B", options=("x", "y")), "Final answer: B", 1.0),
        (Target("choice", "B", options=("x", "y")), "Final answer: A", 0.0),
        (Target("label", "buy", options=("buy", "sell")), "Final answer: buy", 1.0),
        (Target("label", "buy", options=("buy", "sell")), "Final answer: sell", 0.0),
        (Target("token_f1", "quarterly revenue"), "Final answer: quarterly revenue", 1.0),
        (
            Target("answer", {"type": "number", "value": 0.25, "rel": 0.001}),
            "Final answer: 25%",
            1.0,
        ),
    ],
)
def test_reward_follows_the_scorer_of_the_target(
    target: Target, completion: str, expected: float
) -> None:
    assert rewards.reward(completion, _gt(target)) == pytest.approx(expected)


def test_partial_credit_comes_from_the_scorer() -> None:
    value = rewards.reward(
        "Final answer: quarterly revenue grew", _gt(Target("token_f1", "the quarterly revenue"))
    )
    assert 0.0 < value < 1.0


def test_answer_json_from_the_bank_is_detected_by_its_keys() -> None:
    answer = Answer("number", 0.25, rel=0.001)
    for truth in (answer, answer.to_dict(), json.dumps(answer.to_dict())):
        assert rewards.reward("Final answer: 0.25", truth) == 1.0
        assert rewards.reward("Final answer: 0.3", truth) == 0.0


def test_target_object_and_dict_are_accepted() -> None:
    target = Target("exact", "x")
    assert rewards.reward("Final answer: x", target) == 1.0
    assert rewards.reward("Final answer: x", target.to_dict()) == 1.0


def test_conversational_completion_and_reasoning_blocks() -> None:
    truth = _gt(Target("exact", "Hanoi"))
    chat = [
        {"role": "assistant", "content": "<think>Final answer: Oslo</think>\nFinal answer: Hanoi"}
    ]
    assert rewards.reward(chat, truth) == 1.0
    parts = [{"role": "assistant", "content": [{"type": "text", "text": "Final answer: Hanoi"}]}]
    assert rewards.reward(parts, truth) == 1.0
    assert rewards.completion_text([{"role": "user", "content": "q"}, *chat]).startswith("<think>")


@pytest.mark.parametrize(
    "truth",
    [None, "", "not json", "[1]", "{}", '{"scorer": 3}', {"type": "number"}, 42],
)
def test_malformed_ground_truth_raises(truth: object) -> None:
    with pytest.raises(RewardError):
        rewards.reward("Final answer: 1", truth)


def test_unknown_scorer_raises_reward_error() -> None:
    with pytest.raises(RewardError, match="unknown scorer"):
        rewards.reward("x", {"scorer": "no-such-scorer", "value": 1})


def test_format_ok_reads_markers_outside_reasoning() -> None:
    assert rewards.format_ok("work\nFinal answer: 3")
    assert rewards.format_ok("<answer>3</answer>")
    assert rewards.format_ok("so \\boxed{3}")
    assert rewards.format_ok("Đáp án: 3")
    assert not rewards.format_ok("it is three")
    assert not rewards.format_ok("<think>Final answer: 3")
    assert not rewards.format_ok("<think>Final answer: 3</think> three")


def test_length_penalty_is_linear_between_target_and_limit() -> None:
    text = " ".join(["w"] * 150)
    assert rewards.length_penalty(text, target=100, limit=200) == pytest.approx(0.5)
    assert rewards.length_penalty(text, target=200, limit=300) == 0.0
    assert rewards.length_penalty(text, target=10, limit=20) == 1.0
    with pytest.raises(RewardError):
        rewards.length_penalty(text, target=5, limit=5)


def test_breakdown_and_shaped_reward() -> None:
    truth = _gt(Target("exact", "x"))
    config = RewardConfig(format_weight=0.1, length_weight=0.5, length_target=0, length_limit=4)
    right = "Final answer: x"  # 3 words -> penalty 0.75
    parts = rewards.breakdown(right, truth, config)
    assert (parts.correct, parts.format, parts.length_penalty) == (1.0, 1.0, 0.75)
    assert parts.total == pytest.approx(1.0 + 0.1 - 0.5 * 0.75)
    assert rewards.reward(right, truth, config) == pytest.approx(parts.total)
    assert parts.scorer == "exact"
    assert rewards.reward(right, truth) == 1.0  # no config: correctness only
    wrong = rewards.breakdown("y", truth, config)
    assert (wrong.correct, wrong.format) == (0.0, 0.0)


def test_config_validation() -> None:
    with pytest.raises(RewardError):
        RewardConfig(format_weight=-1)
    with pytest.raises(RewardError):
        RewardConfig(length_weight=1.0, length_target=10, length_limit=10)
