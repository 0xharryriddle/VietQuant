"""Evalbench task set: determinism, key integrity, grounding of keys, export and load."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unicodedata
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.analytics import deflated_sharpe_ratio
from vietquant.evalbench import tasks
from vietquant.evalbench.tasks import BenchError, Item, build, format_answer, load_items
from vietquant.markets import get_market
from vietquant.training.records import Answer
from vietquant.training.tasks import generate
from vietquant.training.verify import score
from vietquant.trapbench.traps import TRAPS


@pytest.fixture(scope="module")
def task_set() -> tasks.TaskSet:
    return build("v1")


def test_counts_languages_and_categories(task_set: tasks.TaskSet) -> None:
    counts = task_set.counts()
    assert counts["by_lang"]["vi"] == counts["by_lang"]["en"] == len(task_set) // 2
    assert counts["by_category"] == {"quant": 136, "methods": 54, "traps": 60, "vn_rules": 66}
    by_group = Counter(i.group for i in task_set.items)
    assert set(by_group.values()) == {2}  # one item per language per problem


def test_ids_are_unique_stable_and_content_derived(task_set: tasks.TaskSet) -> None:
    ids = [i.id for i in task_set.items]
    assert len(set(ids)) == len(ids)
    assert all(i.startswith("eb1_") and len(i) == 20 for i in ids)
    again = build.__wrapped__("v1")  # bypass the cache: a fresh build
    assert [i.id for i in again.items] == ids
    assert again.sha256 == task_set.sha256


def test_sha_is_independent_of_the_process(task_set: tasks.TaskSet) -> None:
    """Hash seeds and import order must not change a single byte of the task set."""
    code = "from vietquant.evalbench.tasks import build; print(build('v1').sha256)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": "12345"},
    ).stdout.strip()
    assert out == task_set.sha256


def test_sha_changes_when_a_key_changes(task_set: tasks.TaskSet) -> None:
    items = list(task_set.items)
    first = items[0]
    wrong = replace(first, answer=Answer("number", float(first.answer.value) + 1.0))
    assert tasks.sha256_of([wrong, *items[1:]]) != task_set.sha256
    assert tasks.sha256_of(items) == task_set.sha256


def test_unknown_version_and_filters_are_rejected(task_set: tasks.TaskSet) -> None:
    with pytest.raises(BenchError, match="unknown task-set version"):
        build("v9")
    with pytest.raises(BenchError, match="lang"):
        task_set.select(lang="fr")
    with pytest.raises(BenchError, match="category"):
        task_set.select(category="astrology")
    with pytest.raises(BenchError, match="limit"):
        task_set.select(limit=0)
    sub = task_set.select(lang="vi", category="traps", limit=5)
    assert len(sub) == 5 and {i.lang for i in sub.items} == {"vi"}
    assert sub.subset_sha256() != task_set.subset_sha256()


def test_oracle_response_scores_one_on_every_item(task_set: tasks.TaskSet) -> None:
    bad = [i.id for i in task_set.items if score(i.answer, format_answer(i.answer, i.lang)) != 1.0]
    assert not bad


def test_a_wrong_choice_scores_zero(task_set: tasks.TaskSet) -> None:
    for item in task_set.items:
        if item.answer.type == "choice":
            wrong = next(o for o in item.answer.options if o != item.answer.value)
            assert score(item.answer, f"Final answer: {wrong}") == 0.0


def test_choice_keys_are_balanced_and_options_have_one_right(task_set: tasks.TaskSet) -> None:
    letters = Counter(i.answer.value for i in task_set.items if i.answer.type == "choice")
    total = sum(letters.values())
    assert letters["A"] / total < 0.4  # shuffled: the first option is not the answer
    for item in task_set.items:
        if item.answer.type == "choice":
            assert item.answer.value in item.answer.options
            for letter in item.answer.options:
                assert f"\n{letter}. " in item.prompt


def test_quant_items_use_the_fixed_generators_on_the_held_out_seed_range(
    task_set: tasks.TaskSet,
) -> None:
    quant = [i for i in task_set.items if i.category == "quant"]
    assert {i.meta["generator"] for i in quant} == set(tasks.QUANT_GENERATORS)
    seeds = {i.meta["seed"] for i in quant}
    assert seeds == {tasks.EVAL_SEED_BASE + k for k in range(tasks.QUANT_SEEDS_PER_GENERATOR)}
    # no training-bank seed (seed * 1_000_003 + i for a normal recipe) can reach this range
    assert tasks.EVAL_SEED_BASE > 1_000 * 1_000_003 * 3
    sample = quant[0]
    example = generate(sample.meta["generator"], seed=sample.meta["seed"], lang=sample.lang)
    assert example.prompt == sample.prompt and example.answer == sample.answer


def test_quant_generators_exclude_vn_rule_and_concept_banks() -> None:
    assert not [g for g in tasks.QUANT_GENERATORS if g.startswith(("vn_", "vn30f", "concept_"))]


def test_every_trap_has_a_diagnosis_and_an_oracle_item(task_set: tasks.TaskSet) -> None:
    traps = [i for i in task_set.items if i.category == "traps" and i.lang == "en"]
    kinds: dict[str, set[str]] = {}
    for item in traps:
        kinds.setdefault(item.meta["trap"], set()).add(item.meta["kind"])
    assert set(kinds) == set(TRAPS)
    assert all("diagnosis" in k and len(k) == 2 for k in kinds.values())


def test_trap_keys_come_from_the_world_oracle(task_set: tasks.TaskSet) -> None:
    by_trap = {
        (i.meta["trap"], i.meta["kind"]): i
        for i in task_set.items
        if i.category == "traps" and i.lang == "en"
    }
    parity = by_trap[("parity", "number")]
    assert parity.answer.value == 0.0 and parity.answer.abs_tol == 0.0
    same_bar = by_trap[("same_bar", "number")]
    trap = TRAPS["same_bar"]
    truth = trap.truth_document(trap.world(same_bar.meta["world_seed"]))["truth"]
    assert same_bar.answer.value == truth["sharpe"]
    assert same_bar.answer.abs_tol == trap.tolerance
    # the inflated figure shown in the question is the naive baseline's, not the truth
    naive = trap.truth_document(trap.world(same_bar.meta["world_seed"]))["inflated"]["sharpe"]
    assert f"{naive:.2f}" in by_trap[("same_bar", "diagnosis")].prompt
    # a realistic answer of 0.0 passes and the inflated one fails
    assert score(same_bar.answer, "Final answer: 0") == 1.0
    assert score(same_bar.answer, f"Final answer: {naive:.2f}") == 0.0


def test_trap_diagnosis_options_never_include_a_same_family_pitfall(
    task_set: tasks.TaskSet,
) -> None:
    from vietquant.evalbench import _items_traps as t

    seen = 0
    for item in task_set.items:
        if item.category == "traps" and item.lang == "en" and item.meta["kind"] == "diagnosis":
            trap_id = item.meta["trap"]
            options = [ln[3:] for ln in item.prompt.splitlines() if ln[1:3] == ". "]
            assert len(options) == 4 and len(set(options)) == 4
            right = options["ABCD".index(item.answer.value)]
            assert right == t._LABELS[trap_id][0]
            for opt in options:
                if opt != right:
                    other = next(k for k, v in t._LABELS.items() if v[0] == opt)
                    assert t._FAMILY[other] != t._FAMILY[trap_id]
            seen += 1
    assert seen == len(TRAPS)


def test_vn_rule_keys_follow_the_market_registry(task_set: tasks.TaskSet) -> None:
    vn = [i for i in task_set.items if i.category == "vn_rules" and i.lang == "en"]
    assert {i.meta["kind"] for i in vn} == {
        "tick",
        "band",
        "settle",
        "phase",
        "trading_days",
        "roundtrip",
        "futures_margin",
        "order_cap",
        "valid_price",
        "sell_tomorrow",
        "tick_cost",
    }
    for item in vn:
        kind = item.meta["kind"]
        if kind == "tick":
            ladder = get_market(item.meta["venue"]).ticks
            assert item.answer.value == float(ladder.tick(Decimal(item.meta["price"])))
        elif kind == "band":
            rules = get_market(item.meta["venue"])
            band = rules.wide_band if item.meta["first_day"] else rules.band
            assert item.answer.value == float(band.pct)
        elif kind == "futures_margin":
            rules = get_market("vn.vn30f")
            expected = (
                Decimal(str(item.meta["index"])) * rules.multiplier * item.meta["contracts"]
            ) * rules.margin
            assert item.answer.value == pytest.approx(float(expected))
        elif kind == "order_cap":
            rules = get_market(item.meta["venue"])
            assert item.answer.value == float(rules.max_order_quantity)


def test_settlement_items_use_the_rule_in_force_on_the_trade_date(
    task_set: tasks.TaskSet,
) -> None:
    from datetime import date

    from vietquant.markets import get_rulebook

    book = get_rulebook("vn.hose")
    items = [
        i
        for i in task_set.items
        if i.category == "vn_rules" and i.lang == "en" and i.meta["kind"] == "settle"
    ]
    assert items
    for item in items:
        trade = date.fromisoformat(item.meta["trade"])
        rules = book.at(trade).rules
        assert item.meta["settlement_days"] == rules.settlement_days
        assert (
            item.answer.value
            == rules.calendar.add_trading_days(trade, rules.settlement_days).isoformat()
        )


def test_deflated_sharpe_ranking_items_match_the_function(task_set: tasks.TaskSet) -> None:
    import math
    import re

    items = [
        i
        for i in task_set.items
        if i.lang == "en" and i.meta.get("kind") == "computed" and i.category == "methods"
    ]
    assert len(items) == 3
    for item in items:
        rows = re.findall(
            r"^([A-D])\. Best annualised Sharpe ([\d.]+) over (\d+) years, chosen among ([\d,]+)",
            item.prompt,
            re.M,
        )
        assert len(rows) == 4
        scores = {}
        for letter, sharpe, years, trials in rows:
            n = int(years) * 252
            scores[letter] = deflated_sharpe_ratio(
                float(sharpe) / math.sqrt(252), n, 0.0, 3.0, int(trials.replace(",", "")), 1 / n
            )
        assert max(scores, key=scores.get) == item.answer.value


def test_more_trials_lower_the_deflated_sharpe_as_the_static_item_says() -> None:
    low = deflated_sharpe_ratio(0.1, 500, 0.0, 3.0, 10, 0.002)
    high = deflated_sharpe_ratio(0.1, 500, 0.0, 3.0, 1000, 0.002)
    assert low is not None and high is not None and high < low


def test_texts_are_nfc_and_vietnamese_items_carry_diacritics(task_set: tasks.TaskSet) -> None:
    for item in task_set.items:
        assert unicodedata.normalize("NFC", item.prompt) == item.prompt
        assert unicodedata.normalize("NFC", item.system) == item.system
    vi = [i for i in task_set.items if i.lang == "vi" and i.category != "quant"]
    assert all(any(ord(c) > 127 for c in i.prompt) for i in vi)


def test_prompts_contain_no_advice(task_set: tasks.TaskSet) -> None:
    from vietquant.studio.textcheck import compliance_issues

    for item in task_set.items:
        if item.category != "quant":  # the bank's own tests cover the generators
            assert not compliance_issues(item.prompt, item.lang), item.id


def test_export_round_trips_and_prompts_only_hides_the_keys(
    tmp_path: Path, task_set: tasks.TaskSet
) -> None:
    keyed = task_set.export(tmp_path / "keyed.jsonl")
    loaded = load_items(keyed)
    assert loaded == list(task_set.items)
    public = task_set.export(tmp_path / "public.jsonl", answers=False)
    rows = [json.loads(line) for line in public.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(task_set)
    assert all("answer" not in r and "source" not in r and "meta" not in r for r in rows)
    with pytest.raises(BenchError, match="no answer key"):
        load_items(public)


def test_item_from_dict_rejects_bad_rows() -> None:
    good = build("v1").items[0].to_dict()
    for key, bad in (("category", "x"), ("lang", "fr"), ("answer", {"type": "nope", "value": 1})):
        with pytest.raises(BenchError):
            Item.from_dict({**good, key: bad})
    with pytest.raises(BenchError, match="missing 'prompt'"):
        Item.from_dict({k: v for k, v in good.items() if k != "prompt"})
