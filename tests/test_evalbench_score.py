"""Evalbench scoring: grading, clustered bootstrap intervals, result files and Research Cards."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest
from evalbench_support import oracle_reply, small_set

from vietquant.card import load_card, verify_card
from vietquant.evalbench import runners, score
from vietquant.evalbench.tasks import BenchError, build
from vietquant.studio.textcheck import compliance_issues

FULL = build("v1")
SET = small_set(40)


def result_for(
    responses, *, model="m", runner="answers", run=None, date="2026-12-01", selection=SET
):
    graded = score.grade(selection.items, responses, policy=FULL.policy)
    return score.make_result(
        selection, graded, model=model, runner=runner, run=run or {}, run_date=date, full=FULL
    )


def half_right():
    """Oracle on the first half of the items, a blank answer on the rest."""
    n = len(SET) // 2
    return {i.id: (oracle_reply(i) if k < n else "") for k, i in enumerate(SET.items)}


# ------------------------------------------------------------------ bootstrap


def test_ci_of_identical_groups_is_a_point() -> None:
    assert score.bootstrap_ci([(2.0, 2)] * 30) == (1.0, 1.0)
    assert score.bootstrap_ci([(0.0, 2)] * 30) == (0.0, 0.0)
    assert score.bootstrap_ci([(1.0, 2)]) == (0.5, 0.5)


def test_ci_is_deterministic_contains_the_mean_and_scales_with_n() -> None:
    rng = random.Random(3)
    big = [(float(rng.random() < 0.5), 1) for _ in range(400)]
    lo, hi = score.bootstrap_ci(big)
    assert (lo, hi) == score.bootstrap_ci(big)
    mean = sum(g[0] for g in big) / len(big)
    assert lo < mean < hi
    assert 0.07 < hi - lo < 0.13  # about 2 * 1.96 * sqrt(0.25 / 400) = 0.098
    small = big[:40]
    s_lo, s_hi = score.bootstrap_ci(small)
    assert (s_hi - s_lo) > 2 * (hi - lo)  # a tenth of the data: roughly sqrt(10) wider
    assert score.bootstrap_ci(big, seed=1) != score.bootstrap_ci(big, seed=2)


def test_resampling_whole_problems_gives_wider_intervals_than_items() -> None:
    """Both languages of a problem share inputs, so they must not count as two observations."""
    outcomes = [float(random.Random(i).random() < 0.5) for i in range(120)]
    paired = [(2 * o, 2) for o in outcomes]  # each problem answered twice, identically
    split = [(o, 1) for o in outcomes for _ in range(2)]
    p_lo, p_hi = score.bootstrap_ci(paired)
    s_lo, s_hi = score.bootstrap_ci(split)
    assert (p_hi - p_lo) > 1.2 * (s_hi - s_lo)


def test_ci_input_validation() -> None:
    with pytest.raises(BenchError, match="zero items"):
        score.bootstrap_ci([])
    with pytest.raises(BenchError, match="level"):
        score.bootstrap_ci([(1.0, 1)], level=1.5)
    with pytest.raises(BenchError, match="n_resamples"):
        score.bootstrap_ci([(1.0, 1)], n_resamples=10)


# ------------------------------------------------------------------ grading


def test_missing_responses_score_zero_and_are_flagged() -> None:
    first = SET.items[0]
    graded = score.grade(SET.items, {first.id: oracle_reply(first)}, policy=SET.policy)
    assert graded[0].score == 1.0 and graded[0].answered
    assert all(not g.answered and g.score == 0.0 and g.reason == "no response" for g in graded[1:])


def test_blank_response_is_answered_but_has_no_final_line() -> None:
    graded = score.grade(SET.items[:1], {SET.items[0].id: ""}, policy=SET.policy)
    assert (
        graded[0].answered and graded[0].score == 0.0 and graded[0].reason == "no final answer line"
    )


def test_non_text_response_is_rejected() -> None:
    with pytest.raises(BenchError, match="expected text"):
        score.grade(
            SET.items[:1],
            {SET.items[0].id: 3},  # type: ignore[dict-item]
            policy=SET.policy,
        )


# ------------------------------------------------------------------ result document


def test_result_scores_match_a_hand_computation() -> None:
    responses = half_right()
    result = result_for(responses)
    n = len(SET)
    assert result["scores"]["overall"]["mean"] == pytest.approx(0.5)
    assert result["scores"]["overall"]["n"] == n
    for category, block in result["scores"]["by_category"].items():
        rows = [i for i in SET.items if i.category == category]
        want = sum(1 for k, i in enumerate(SET.items) if i.category == category and k < n // 2)
        assert block["n"] == len(rows)
        assert block["mean"] == pytest.approx(want / len(rows), abs=1e-6)
    for lang, block in result["scores"]["by_language"].items():
        assert block["n"] == sum(i.lang == lang for i in SET.items)
    assert set(result["scores"]["by_category_language"]) == {
        f"{c}/{lang}"
        for c in result["scores"]["by_category"]
        for lang in result["scores"]["by_language"]
    }
    for block in (result["scores"]["overall"], *result["scores"]["by_category"].values()):
        assert block["ci_low"] <= block["mean"] <= block["ci_high"]
    assert result["answered"] == n and result["missing"] == 0
    assert result["items"][SET.items[0].id] == 1.0
    assert result["task_set"]["sha256"] == FULL.sha256 and result["task_set"]["n"] == n


def test_oracle_and_blank_results_are_exact_with_degenerate_intervals() -> None:
    oracle = result_for({i.id: oracle_reply(i) for i in SET.items})
    blank = result_for({i.id: "" for i in SET.items})
    assert oracle["scores"]["overall"] == {
        "mean": 1.0,
        "ci_low": 1.0,
        "ci_high": 1.0,
        "n": len(SET),
    }
    assert blank["scores"]["overall"]["mean"] == 0.0 == blank["scores"]["overall"]["ci_high"]


def test_missing_items_are_counted_in_the_result() -> None:
    first = SET.items[0]
    result = result_for({first.id: oracle_reply(first)})
    assert result["answered"] == 1 and result["missing"] == len(SET) - 1


def test_config_hash_ignores_the_date_and_follows_the_settings() -> None:
    a = result_for(half_right(), date="2026-01-01")
    b = result_for(half_right(), date="2026-12-31")
    assert a["config_hash"] == b["config_hash"] and a["date"] != b["date"]
    assert result_for(half_right(), model="other")["config_hash"] != a["config_hash"]
    assert result_for(half_right(), run={"temperature": 0.7})["config_hash"] != a["config_hash"]
    assert result_for(half_right(), runner="openai")["config_hash"] != a["config_hash"]
    narrower = FULL.select(lang="en", limit=10)
    other = result_for({}, selection=narrower)
    assert other["config_hash"] != a["config_hash"]


def test_result_rejects_bad_date_model_and_empty_selection() -> None:
    graded = score.grade(SET.items, {}, policy=SET.policy)
    for kwargs in ({"run_date": "12/01/2026"}, {"model": " "}):
        base = {"model": "m", "runner": "x", "run": {}, "run_date": "2026-12-01", "full": FULL}
        with pytest.raises(BenchError):
            score.make_result(SET, graded, **{**base, **kwargs})
    with pytest.raises(BenchError, match="no items selected"):
        score.make_result(
            SET.select(limit=1).__class__("v1", ()),
            [],
            model="m",
            runner="x",
            run={},
            run_date="2026-12-01",
            full=FULL,
        )


def test_result_is_identical_for_equal_inputs() -> None:
    assert json.dumps(result_for(half_right()), sort_keys=True) == json.dumps(
        result_for(half_right()), sort_keys=True
    )


def test_validate_result_names_the_bad_field(tmp_path: Path) -> None:
    good = result_for(half_right())
    assert score.validate_result(copy.deepcopy(good)) is not None
    cases = {
        "schema": lambda r: r.update(schema="other/1"),
        "model": lambda r: r.pop("model"),
        "date": lambda r: r.update(date="soon"),
        "task_set": lambda r: r["task_set"].pop("sha256"),
        "scores.overall.mean": lambda r: r["scores"]["overall"].update(mean=1.5),
        "ci_low <= mean": lambda r: r["scores"]["overall"].update(ci_low=0.99, mean=0.5),
        "scores.by_category": lambda r: r["scores"].update(by_category={}),
        "answered": lambda r: r.update(answered="all"),
        "errors": lambda r: r.update(errors="none"),
    }
    for fragment, mutate in cases.items():
        broken = copy.deepcopy(good)
        mutate(broken)
        with pytest.raises(BenchError, match=fragment.split(" ")[0]):
            score.validate_result(broken, "r.json")
    path = tmp_path / "bad.json"
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(BenchError, match="invalid JSON"):
        score.load_result(path)
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps(good), encoding="utf-8")
    assert score.load_result(ok)["model"] == "m"


# ------------------------------------------------------------------ Research Card


def test_card_is_a_sealed_bench_card_with_a_truthful_claim(tmp_path: Path) -> None:
    result = result_for(half_right(), model="acme-1")
    card = score.make_card(result, command="vietquant evalbench score r.jsonl --model acme-1")
    assert card.kind == "bench" and card.verdict == "descriptive"
    assert verify_card(card) == []
    assert "acme-1" in card.claim and "50.0%" in card.claim and "95% CI" in card.claim
    keys = {m.key for m in card.metrics}
    assert {"overall", "items", "missing", "lang_vi", "lang_en"} <= keys
    assert sum(m.headline for m in card.metrics) == 4
    assert card.evidence["n_obs"] == len(SET) and card.evidence["findings"] == []
    assert card.provenance["config_hash"] == result["config_hash"]
    assert card.provenance["data"]["fingerprint"] == FULL.sha256
    assert not compliance_issues(card.claim + " " + " ".join(card.limits), "en")
    for suffix in (".json", ".md", ".html"):
        path = card.write(tmp_path / f"card{suffix}")
        loaded = load_card(path)
        assert loaded.card_sha256 == card.card_sha256 and verify_card(loaded) == []


def test_card_does_not_contain_the_run_date() -> None:
    a = score.make_card(result_for(half_right(), date="2026-01-01"))
    b = score.make_card(result_for(half_right(), date="2026-12-31"))
    assert a.result_sha256 == b.result_sha256 and a.card_sha256 == b.card_sha256
    assert "2026-01-01" not in a.to_json()


def test_card_flags_missing_responses_as_a_high_finding() -> None:
    first = SET.items[0]
    card = score.make_card(result_for({first.id: oracle_reply(first)}))
    finding = card.evidence["findings"][0]
    assert finding["id"] == "missing_responses" and finding["severity"] == "high"
    assert str(len(SET) - 1) in finding["title"]


def test_vietnamese_card_uses_decimal_commas_and_passes_the_advice_check() -> None:
    result = result_for(half_right(), model="mô-hình")
    card = score.make_card(result, lang="vi")
    assert "50,0%" in card.claim and card.lang == "vi"
    assert not compliance_issues(card.claim + " " + " ".join(card.limits), "vi")
    with pytest.raises(BenchError, match="lang"):
        score.make_card(result, lang="fr")


def test_card_changes_when_the_score_changes() -> None:
    a = score.make_card(result_for(half_right()))
    b = score.make_card(result_for({i.id: oracle_reply(i) for i in SET.items}))
    assert a.result_sha256 != b.result_sha256


def test_runner_usage_reaches_the_result() -> None:
    out = runners.run_baseline("oracle", SET.items)
    graded = score.grade(SET.items, out.responses, policy=SET.policy)
    result = score.make_result(
        SET,
        graded,
        model="o",
        runner="oracle",
        run=out.run,
        run_date="2026-12-01",
        full=FULL,
        usage={"calls": 3, "tokens": 9},
    )
    assert result["usage"] == {"calls": 3, "tokens": 9}


def test_card_of_a_single_category_run_does_not_name_a_strongest_and_weakest() -> None:
    one = FULL.select(category="traps", limit=20)
    responses = {i.id: oracle_reply(i) for i in one.items}
    card = score.make_card(result_for(responses, selection=one))
    assert "of backtest traps" in card.claim and "strongest" not in card.claim
    assert {m.key for m in card.metrics}.isdisjoint({"strongest", "weakest"})
    assert verify_card(card) == []


# ------------------------------------------------------------------ scorer policy and families


def test_a_v1_result_keeps_the_published_policy_and_no_family_fields() -> None:
    result = result_for(half_right())
    assert result["scorer_policy"] == "answer/1" and score.result_policy(result) == "answer/1"
    assert "family_overlap" not in result["task_set"]
    card = score.make_card(result)
    assert "scorer_policy" not in card.evidence and not any("bank" in x for x in card.limits)
    legacy = copy.deepcopy(result)
    del legacy["scorer_policy"]  # published v1 files predate the field
    assert score.result_policy(score.validate_result(legacy)) == "answer/1"


def test_a_v2_result_states_its_policy_and_its_family_overlap() -> None:
    v2 = build("v2")
    selection = v2.select(lang="en", limit=8)  # quant items: all of a training-bank family
    graded = score.grade(
        selection.items, {i.id: oracle_reply(i) for i in selection.items}, policy=v2.policy
    )
    result = score.make_result(
        selection, graded, model="m", runner="answers", run={}, run_date="2026-12-01", full=v2
    )
    assert result["scorer_policy"] == "answer/2"
    assert result["task_set"]["family_overlap"] == {"quant": {"items": 8, "bank_family": 8}}
    card = score.make_card(result)
    assert card.evidence["scorer_policy"] == "answer/2"
    assert card.evidence["bank_family_items"] == 8
    assert any(x.startswith("8 of 8 items belong to problem families") for x in card.limits)
    assert verify_card(card) == []


def test_a_stated_training_relation_is_recorded_and_shown_on_the_card() -> None:
    graded = score.grade(SET.items, half_right(), policy=FULL.policy)
    common = {"model": "m", "runner": "answers", "run": {}, "run_date": "2026-12-01", "full": FULL}
    tuned = score.make_result(SET, graded, training_relation="bank", **common)
    plain = score.make_result(SET, graded, **common)
    assert tuned["training_relation"] == "bank" and "training_relation" not in plain
    assert tuned["config_hash"] == plain["config_hash"]  # a fact about the model, not a setting
    card = score.make_card(score.validate_result(tuned))
    assert card.evidence["training_relation"] == "bank"
    assert any("trained or tuned on VietQuant's training bank" in x for x in card.limits)
    assert verify_card(card) == []
    vi = score.make_card(
        score.make_result(SET, graded, training_relation="none", **common), lang="vi"
    )
    assert any("chưa được huấn luyện" in x for x in vi.limits)
    assert "training_relation" not in score.make_card(plain).evidence
    with pytest.raises(BenchError, match="training relation must be one of bank, none"):
        score.make_result(SET, graded, training_relation="maybe", **common)
    with pytest.raises(BenchError, match="training_relation: one of bank, none"):
        score.validate_result({**tuned, "training_relation": "yes"})


def test_a_grade_under_another_policy_than_the_task_set_is_refused() -> None:
    graded = score.grade(SET.items, {}, policy="answer/2")
    with pytest.raises(BenchError, match="scorer policy answer/1"):
        score.make_result(
            SET, graded, model="m", runner="x", run={}, run_date="2026-12-01", full=FULL
        )
    with pytest.raises(BenchError, match="scorer policy must be one of"):
        score.grade(SET.items, {}, policy="answer/9")
    bad = copy.deepcopy(result_for({}))
    bad["scorer_policy"] = "lenient"
    with pytest.raises(BenchError, match="scorer_policy"):
        score.validate_result(bad)


def test_the_two_policies_grade_an_answer_hidden_in_reasoning_differently() -> None:
    item = next(i for i in FULL.items if i.answer.type == "number")
    hidden = f"<think>\n{oracle_reply(item)}\n</think>\nI could not finish."
    old = score.grade([item], {item.id: hidden}, policy="answer/1")[0]
    new = score.grade([item], {item.id: hidden}, policy="answer/2")[0]
    assert (old.score, new.score) == (1.0, 0.0)  # v1 results are reproduced as published
