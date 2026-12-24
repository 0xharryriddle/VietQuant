"""Preference pairs: the defect is real and detectable, chosen is the verified answer."""

from __future__ import annotations

import random

import pytest

from vietquant.studio.textcheck import compliance_issues
from vietquant.training import preference, tasks, verify
from vietquant.training.records import TrainingDataError

GRADED_WRONG = {"wrong_arithmetic", "wrong_units", "ignores_costs", "wrong_rule"}


@pytest.fixture(scope="module")
def examples():
    return tasks.generate_many(None, n=len(tasks.list_generators()) * 2, seed=11)


def test_defects_are_detected(examples) -> None:
    pairs, _ = preference.make_pairs(examples, seed=1, per_example=len(preference.DEFECTS))
    by_id = {e.id: e for e in examples}
    assert set(p.defect for p in pairs) == set(preference.DEFECTS)
    for pair in pairs:
        example = by_id[pair.meta["example_id"]]
        assert pair.chosen == example.response() and pair.group == example.group
        assert verify.score(example.answer, pair.chosen) == 1.0
        if pair.defect in GRADED_WRONG:
            assert verify.score(example.answer, pair.rejected) == 0.0, pair.defect
        if pair.defect == "advice":
            assert compliance_issues(pair.rejected, pair.lang)
        else:
            assert compliance_issues(pair.rejected, pair.lang) == []
        assert pair.rejected != pair.chosen and pair.explanation


def test_no_pair_rejects_an_answer_the_grader_accepts() -> None:
    # a 0% weight read as a percent is still 0%, and a band 3 points wider can round to the same
    # ticks: such a "rejected" answer is right, so the pair is dropped and counted
    names = ("min_variance_weight", "drawdown_length", "vn_band_hnx", "vn_band_upcom")
    examples = [
        tasks.generate(name, seed=seed, lang=lang)
        for name in names
        for seed in range(150)
        for lang in ("vi", "en")
    ]
    pairs, dropped = preference.make_pairs(examples, seed=3, per_example=len(preference.DEFECTS))
    by_id = {e.id: e for e in examples}
    for pair in pairs:
        if pair.defect in GRADED_WRONG:
            answer = by_id[pair.meta["example_id"]].answer
            assert verify.score(answer, pair.rejected) == 0.0, (pair.task, pair.defect)
    assert dropped and set(dropped) <= GRADED_WRONG
    emitted = len(pairs) + sum(dropped.values())
    assert emitted == sum(len(preference.applicable(e)) for e in examples)


def test_a_change_that_rounds_away_moves_the_figure_by_one_displayed_unit() -> None:
    ex = next(
        e
        for e in (tasks.generate("drawdown_length", seed=s, lang="en") for s in range(50))
        if e.answer.value == 2
    )
    for seed in range(40):  # every factor of the defect, 0.75 included (2 × 0.75 shows as 2)
        rejected, _ = preference.reject(ex, "wrong_arithmetic", random.Random(seed))
        assert verify.score(ex.answer, rejected) == 0.0, seed


def test_a_final_line_without_a_number_is_named_not_a_crash() -> None:
    # a plugged generator may print its fraction key in words; units cannot be swapped then
    from dataclasses import replace

    ex = tasks.generate("annualized_volatility", seed=0, lang="en")
    worded = replace(ex, final="Final answer: about a fifth")
    for defect in ("wrong_units", "wrong_arithmetic"):
        with pytest.raises(TrainingDataError, match="final line has no number"):
            preference.reject(worded, defect, random.Random(0))


def test_pairs_are_deterministic_and_respect_filters(examples) -> None:
    a, _ = preference.make_pairs(examples, seed=2, defects=["no_steps", "advice"])
    b, _ = preference.make_pairs(examples, seed=2, defects=["no_steps", "advice"])
    assert [p.to_dict() for p in a] == [p.to_dict() for p in b]
    assert {p.defect for p in a} <= {"no_steps", "advice"}


def test_inapplicable_and_unknown_defects_are_rejected(examples) -> None:
    concept = next(e for e in examples if e.task == "concept_lookahead")
    with pytest.raises(TrainingDataError, match="does not apply"):
        preference.reject(concept, "wrong_arithmetic", __import__("random").Random(0))
    with pytest.raises(TrainingDataError, match="unknown defect"):
        preference.make_pairs(examples, seed=1, defects=["typo"])
