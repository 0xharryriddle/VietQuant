"""Preference pairs: the defect is real and detectable, chosen is the verified answer."""

from __future__ import annotations

import pytest

from vietquant.studio.textcheck import compliance_issues
from vietquant.training import preference, tasks, verify
from vietquant.training.records import TrainingDataError

GRADED_WRONG = {"wrong_arithmetic", "wrong_units", "ignores_costs", "wrong_rule"}


@pytest.fixture(scope="module")
def examples():
    return tasks.generate_many(None, n=len(tasks.list_generators()) * 2, seed=11)


def test_defects_are_detected(examples) -> None:
    pairs = preference.make_pairs(examples, seed=1, per_example=len(preference.DEFECTS))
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


def test_pairs_are_deterministic_and_respect_filters(examples) -> None:
    a = preference.make_pairs(examples, seed=2, defects=["no_steps", "advice"])
    b = preference.make_pairs(examples, seed=2, defects=["no_steps", "advice"])
    assert [p.to_dict() for p in a] == [p.to_dict() for p in b]
    assert {p.defect for p in a} <= {"no_steps", "advice"}


def test_inapplicable_and_unknown_defects_are_rejected(examples) -> None:
    concept = next(e for e in examples if e.task == "concept_lookahead")
    with pytest.raises(TrainingDataError, match="does not apply"):
        preference.reject(concept, "wrong_arithmetic", __import__("random").Random(0))
    with pytest.raises(TrainingDataError, match="unknown defect"):
        preference.make_pairs(examples, seed=1, defects=["typo"])
