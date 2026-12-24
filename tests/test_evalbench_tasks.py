"""Evalbench task set: determinism, key integrity, grounding of keys, export and load."""

from __future__ import annotations

import json
import math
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
from vietquant.training.tasks import generate, list_generators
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
    assert replace(task_set, items=(wrong, *items[1:])).sha256 != task_set.sha256
    assert replace(task_set, items=tuple(items)).sha256 == task_set.sha256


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


@pytest.mark.parametrize(
    ("trade", "first_sale"),
    # The T+2 cycle applied to settlements from Monday 2022-08-29 (VSD), so the T+3-era trades
    # of Thursday 25 and Friday 26 August released on 29 and 30 August, not 30 and 31.
    [("2022-08-25", "2022-08-29"), ("2022-08-26", "2022-08-30"), ("2022-08-24", "2022-08-29")],
)
def test_a_settlement_item_across_the_t2_cut_over_follows_the_share_release(
    trade: str, first_sale: str
) -> None:
    from datetime import date

    from vietquant.evalbench import _items_vn

    class Pick:
        """Draws the 2022 window, then the trade date under test."""

        def choice(self, seq: list[object]) -> object:
            wanted = date.fromisoformat(trade)
            for value in seq:
                if value == wanted or (isinstance(value, tuple) and value[0] <= wanted <= value[1]):
                    return value
            raise AssertionError(f"{trade} is not offered")

    assert _items_vn._settle(Pick()).answer.value == first_sale  # type: ignore[arg-type]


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


# ---------------------------------------------------------------------- v2


def test_v2_keeps_the_v1_shape_and_v1_is_built_as_published(task_set: tasks.TaskSet) -> None:
    v2 = build("v2")
    assert v2.counts() == task_set.counts() and len({i.id for i in v2.items}) == len(v2)
    assert (task_set.policy, v2.policy) == ("answer/1", "answer/2")
    assert not any("family" in i.meta for i in task_set.items)  # v1 items are unchanged
    reworded = {
        "methods:lookahead_audit_method",
        "vn_rules:band:0",
        "vn_rules:band:2",
        "vn_rules:tick_cost:0",
    }
    curated_v1 = [(i.id, i.answer) for i in task_set.items if i.category != "quant"]
    curated_v2 = [(i.id, i.answer) for i in v2.items if i.category != "quant"]
    assert curated_v1 == curated_v2  # only quant problems are redrawn
    prompts_v1 = {i.id: i.prompt for i in task_set.items if i.category != "quant"}
    changed = [i for i in v2.items if i.category != "quant" and prompts_v1[i.id] != i.prompt]
    assert {i.group for i in changed} == reworded  # an option and the HNX items are reworded
    for item in v2.items:
        assert score(item.answer, format_answer(item.answer, item.lang), policy="answer/2") == 1.0


def test_v1_hash_is_the_hash_of_the_published_results(task_set: tasks.TaskSet) -> None:
    published = {
        json.loads(path.read_text(encoding="utf-8"))["task_set"]["sha256"]
        for path in (Path(__file__).parents[1] / "public" / "evalbench").glob("*.json")
    }
    # the last bits of a few keys depend on the Python version and the platform's math library
    assert published == {task_set.sha256}
    k = next(n for n, i in enumerate(task_set.items) if i.answer.type == "number")
    items = list(task_set.items)
    key = items[k].answer.value
    items[k] = replace(items[k], answer=replace(items[k].answer, value=math.nextafter(key, 9e9)))
    assert tasks.TaskSet("v1", tuple(items)).sha256 == task_set.sha256
    items[k] = replace(items[k], answer=replace(items[k].answer, value=key * (1 + 1e-9)))
    assert tasks.TaskSet("v1", tuple(items)).sha256 != task_set.sha256


def test_v2_rewords_the_lookahead_audit_option_and_v1_keeps_the_published_text(
    task_set: tasks.TaskSet,
) -> None:
    group = "methods:lookahead_audit_method"
    for v1, v2 in zip(
        (i for i in task_set.items if i.group == group),
        (i for i in build("v2").items if i.group == group),
        strict=True,
    ):
        first, rest = (
            ("re-runs the strategy on data truncated at each date", "reruns the strategy with")
            if v1.lang == "en"
            else ("trên dữ liệu bị cắt tại từng ngày", "bỏ dữ liệu tương lai")
        )
        assert first in v1.prompt and rest not in v1.prompt
        assert rest in v2.prompt and first not in v2.prompt
        line = next(x for x in v2.prompt.splitlines() if rest in x)
        assert line.startswith(f"{v2.answer.value}. ")  # the reworded option is still the key


def test_v2_hnx_questions_name_the_last_hnx_session(task_set: tasks.TaskSet) -> None:
    # HNX shares stop trading after 2026-12-23 and move to HOSE (vietquant.markets.vn_history):
    # an undated HNX rule has no current answer, so v2 asks it on that day; v1 stays as published
    v2 = build("v2")
    hnx_v1 = [i for i in task_set.items if i.category != "quant" and "HNX" in i.prompt]
    hnx_v2 = [i for i in v2.items if i.category != "quant" and "HNX" in i.prompt]
    assert hnx_v1 and [i.id for i in hnx_v1] == [i.id for i in hnx_v2]
    for old, new in zip(hnx_v1, hnx_v2, strict=True):
        day = "23 Dec 2026" if new.lang == "en" else "23/12/2026"
        assert day not in old.prompt and day in new.prompt, new.id


def test_v2_quant_problems_come_from_the_heldout_partition() -> None:
    from vietquant.training import identity

    quant = [i for i in build("v2").items if i.category == "quant"]
    assert {i.meta["generator"] for i in quant} == set(tasks.QUANT_GENERATORS)
    for item in quant:
        example = generate(item.meta["generator"], seed=item.meta["seed"], lang=item.lang)
        assert (example.prompt, example.answer) == (item.prompt, item.answer)
        assert item.meta["input_digest"] == example.meta["input_digest"]
        assert identity.is_heldout(item.meta["input_digest"])
        assert item.meta["family"] == item.meta["generator"]


def test_v2_items_declare_their_training_bank_families() -> None:
    v2 = build("v2")
    overlap = v2.family_overlap()
    assert overlap["quant"] == {"items": 136, "bank_family": 136}
    by_family = {i.meta["family"]: i.meta["bank_families"] for i in v2.items}
    assert by_family["methods:lookahead"] == ["concept_lookahead"]
    assert by_family["vn_rules:settle"] == ["vn_settlement_date"]
    assert by_family["methods:dsr_rank"] == ["deflated_sharpe"]
    assert by_family.get("traps:limit_lock") == []  # no bank generator poses that trap
    bank = {g.name for g in list_generators()}
    for name, generators in tasks.BANK_FAMILIES.items():
        assert name in by_family, name  # every declared family has items
        assert generators and set(generators) <= bank, name


def test_the_hash_at_12_digits_survives_last_bit_float_drift() -> None:
    # the 3.11 and 3.12 values of the same trap oracle (sum() changed in Python 3.12)
    items = list(build("v2").items)
    k = next(n for n, i in enumerate(items) if i.answer.type == "number")
    old, new = list(items), list(items)
    old[k] = replace(items[k], answer=replace(items[k].answer, value=-0.4914847008843437))
    new[k] = replace(items[k], answer=replace(items[k].answer, value=-0.4914847008843425))
    assert tasks.sha256_of(old, stable_floats=True) == tasks.sha256_of(new, stable_floats=True)
    assert tasks.sha256_of(old) != tasks.sha256_of(new)


def test_v2_lockbox_item_names_the_current_force_rule_and_v1_keeps_its_text(
    task_set: tasks.TaskSet,
) -> None:
    v1 = next(i for i in task_set.items if i.group == "methods:of_lockbox_peek")
    v2 = next(i for i in build("v2").items if i.group == "methods:of_lockbox_peek")
    published = "vietquant.research.study LockboxSpent; lockbox_open force=true contaminates"
    assert v1.source == published
    assert "lockbox_open tool refuses force" in v2.source and "force=True" in v2.source
    assert (v2.id, v2.prompt, v2.answer) == (v1.id, v1.prompt, v1.answer)
