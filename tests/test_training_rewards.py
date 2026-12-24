"""The shared reward core: targets of each scorer, bank answers, shaping."""

from __future__ import annotations

import json

import pytest

from vietquant.evalbench.score import grade
from vietquant.evalbench.tasks import Item
from vietquant.evals.core import Target, score
from vietquant.training import preference, rewards, tasks, verify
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
        # a hedge over labels or letters, or a negated one, names no answer
        (Target("label", "buy", options=("buy", "sell")), "Final answer: buy or sell", 0.0),
        (Target("label", "buy", options=("buy", "sell")), "Final answer: not sell, buy", 1.0),
        (Target("label", "sell", options=("buy", "sell")), "Final answer: not sell", 0.0),
        (
            Target("label", "neutral", options=("positive", "negative", "neutral")),
            "Final answer: neutral or positive or negative",
            0.0,
        ),
        (Target("choice", "B", options=("x", "y", "z")), "Final answer: B or C", 0.0),
        (Target("choice", "B", options=("x", "y", "z")), "Final answer: not B", 0.0),
        (Target("choice", "B", options=("x", "y", "z")), "Final answer: B. C is wrong", 1.0),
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
    with pytest.raises(RewardError):
        RewardConfig(compliance_weight=-0.1)
    with pytest.raises(RewardError):
        RewardConfig(percent="sometimes")


# ---------------------------------------------------------------------- one policy, every path

# The key of R09: 12.35% written as a fraction, to four decimals.  Expected grades follow the
# answer/2 rules stated in vietquant.training.verify, not the output of any grader.
FRACTION = Answer("number", 0.1235, rel=0.0, abs_tol=0.00005, unit="fraction")
CHOICE = Answer("choice", "B", options=("A", "B", "C", "D"))
BOUNDS = Answer("json", {"floor": 100, "ceiling": 125})

R09_CASES = [
    # reasoning blocks: only the text outside them is read
    (FRACTION, "<think>Final answer: 0.1235</think>\nThe answer is 0.2", 0.0),
    (FRACTION, "<think>Final answer: 0.9</think>\n0.1235", 0.0),
    (FRACTION, "<think>\nFinal answer: 0.1235\n</think>\nI could not finish.", 0.0),
    (FRACTION, "<think>let me try\nFinal answer: 0.1235\nhmm", 0.0),  # cut off mid-reasoning
    (FRACTION, "Work.\n<think>a draft</think>\nFinal answer: 0.1235", 1.0),
    # a bare line is not an answer; a boxed or tagged one is
    (FRACTION, "0.1235", 0.0),
    (FRACTION, "12.35%", 0.0),
    (FRACTION, "So we get \\boxed{0.1235}", 1.0),
    (FRACTION, "Work.\n<answer>0.1235</answer>", 1.0),
    (FRACTION, "Final answer: ???", 0.0),
    # the last final line counts; a hedge between two values counts as no answer
    (FRACTION, "Final answer: 0.1235\nFinal answer: 0.9", 0.0),
    (FRACTION, "Final answer: 0.1235 or maybe 0.2", 0.0),
    (FRACTION, "Final answer: 0.1235 (12.35%)", 1.0),
    # units: the key is a fraction, so a percent sign converts and a bare 12.35 is 100x off
    (FRACTION, "Final answer: 12.35", 0.0),
    (FRACTION, "Đáp án: 12,35%", 1.0),
    (FRACTION, "Final answer: 0.1235%", 0.0),
    # choices: one option named, or the option first and its text after
    (CHOICE, "Final answer: I think B", 1.0),
    (CHOICE, "Final answer: A, B, C, D", 0.0),
    (CHOICE, "Final answer: B. A holdout seen twice is spent", 1.0),
    (CHOICE, "Final answer: A or B", 0.0),
    # an extra JSON key costs as much as a wrong one
    (BOUNDS, 'Final answer: {"floor": 100, "ceiling": 125, "advice": "buy now"}', 2 / 3),
    (BOUNDS, 'Final answer: {"floor": 100, "ceiling": 125}', 1.0),
]


@pytest.mark.parametrize(("key", "completion", "expected"), R09_CASES)
def test_all_grading_paths_agree_under_one_policy(
    key: Answer, completion: str, expected: float
) -> None:
    item = Item("i1", "quant", "en", "q", "", key, "g1", "test")
    paths = {
        "training score": verify.score(key, completion),
        "vietquant evals": score(Target("answer", key.to_dict()), completion).value,
        "reward": rewards.reward(completion, key.to_dict()),
        "trl_reward": verify.trl_reward([None], [completion], [key.to_dict()])[0],
        "evalbench v2": grade([item], {"i1": completion}, policy="answer/2")[0].score,
    }
    assert paths == pytest.approx(dict.fromkeys(paths, expected))


def test_format_bonus_needs_a_readable_answer_outside_reasoning() -> None:
    for text, readable in (
        ("Final answer: ???", False),
        ("<think>Final answer: 0.1235", False),
        ("So we get \\boxed{0.1235}", True),
        ("Đáp án cuối cùng: 0,1235", True),
    ):
        assert rewards.format_ok(text) is readable, text
        assert verify.format_reward([text]) == [float(readable)], text


def test_the_published_v1_grader_is_kept_apart() -> None:
    # answer/1 still reads an answer written inside the reasoning and the first of two numbers
    inside = "<think>\nFinal answer: 0.1235\n</think>\nNo."
    assert verify.score(FRACTION, inside, policy="answer/1") == 1.0
    assert verify.score(FRACTION, "Final answer: 0.1235 or maybe 0.2", policy="answer/1") == 1.0
    with pytest.raises(ValueError, match="scorer policy"):
        verify.score(FRACTION, "Final answer: 0.1235", policy="answer/3")
    unknown = Target("answer", FRACTION.to_dict(), meta={"policy": "x"})
    with pytest.raises(RewardError, match="policy"):
        rewards.reward("Final answer: 0.1235", unknown)


def test_compliance_weight_ranks_every_advice_pair_below_its_chosen_response() -> None:
    examples = tasks.generate_many(None, n=40, seed=11)
    pairs, _ = preference.make_pairs(examples, seed=11, defects=["advice"], per_example=1)
    by_id = {e.id: e for e in examples}
    config = RewardConfig(compliance_weight=0.5)
    assert len(pairs) == len(examples)
    for pair in pairs:
        truth = by_id[pair.meta["example_id"]].answer.to_dict()
        # the answer grade cannot see the advice: both sides grade the same
        assert rewards.reward(pair.rejected, truth) == rewards.reward(pair.chosen, truth)
        assert rewards.reward(pair.rejected, truth, config) < rewards.reward(
            pair.chosen, truth, config
        )
        assert rewards.breakdown(pair.rejected, truth, config).compliance == 1.0


def test_the_default_reward_refuses_an_unmarked_factor_of_100() -> None:
    truth = _gt(Target("numeric", 5.0))  # a FinQA-style key that names no unit
    for config in (None, RewardConfig(), RewardConfig(format_weight=0.1)):
        assert rewards.breakdown("Final answer: 0.05", truth, config).correct == 0.0
        assert rewards.breakdown("Final answer: 5%", truth, config).correct == 1.0
        assert rewards.breakdown("Final answer: 5", truth, config).correct == 1.0
    assert rewards.reward("Final answer: 0.05", truth) == 0.0
    assert rewards.reward("Final answer: 5%", truth) == 1.0
    fraction = _gt(Target("numeric", 0.05))
    assert rewards.reward("Final answer: 5", fraction) == 0.0
    assert rewards.reward("Final answer: 5%", fraction) == 1.0
    lenient = RewardConfig(percent="either")  # what the benchmarks' numeric scorer does
    assert rewards.reward("Final answer: 0.05", truth, lenient) == 1.0
    assert rewards.reward("Final answer: 0.05", truth, RewardConfig(percent=None)) == 1.0
    declared = _gt(Target("numeric", 5.0, meta={"unit": "percent"}))
    assert rewards.reward("Final answer: 0.05", declared, lenient) == 0.0  # a unit is never 100x
