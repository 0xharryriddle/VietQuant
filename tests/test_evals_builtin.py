"""Built-in benchmarks, the registry and its suites."""

from __future__ import annotations

import pytest

from vietquant.bench import tasks as evalbench
from vietquant.evals import registry
from vietquant.evals.benchmarks import builtin, numeric, oracle_response
from vietquant.evals.core import EvalError, score
from vietquant.training import tasks as bank


@pytest.fixture(scope="module")
def evalbench_items():
    return list(registry.adapter("vietquant-evalbench-v1")(None, "test"))


@pytest.fixture(scope="module")
def bank_items():
    return list(registry.adapter("vietquant-bank-heldout")(None, "test"))


def test_evalbench_wraps_every_task(evalbench_items) -> None:
    source = evalbench.build("v1").items
    assert len(evalbench_items) == len(source) and len({i.id for i in evalbench_items}) == len(
        source
    )
    first = evalbench_items[0]
    assert first.messages[-1]["content"] == source[0].prompt
    assert first.target.scorer == "answer" and first.group == source[0].group
    assert {i.lang for i in evalbench_items} == {"vi", "en"}
    assert {i.meta["category"] for i in evalbench_items} == set(evalbench.CATEGORIES)


def test_oracle_scores_one_and_blank_scores_zero(evalbench_items, bank_items) -> None:
    for item in [*evalbench_items, *bank_items]:
        assert score(item.target, oracle_response(item)).value == 1.0, item.id
        assert score(item.target, "I cannot tell.").value == 0.0, item.id


def test_bank_heldout_covers_all_generators_in_both_languages(bank_items) -> None:
    generators = {g.name for g in bank.list_generators()}
    assert {i.meta["generator"] for i in bank_items} == generators
    total = len(generators) * builtin.BANK_SEEDS_PER_GENERATOR * 2
    assert total - 8 <= len(bank_items) <= total  # repeated problems of tiny generators dropped
    by_group: dict[str, set[str]] = {}
    for item in bank_items:
        by_group.setdefault(item.group, set()).add(item.lang)
    assert all(langs == {"vi", "en"} for langs in by_group.values())
    assert len({i.id for i in bank_items}) == len(bank_items)


def test_bank_seeds_are_disjoint_from_evalbench_and_training(bank_items) -> None:
    seeds = {i.meta["seed"] for i in bank_items}
    assert min(seeds) >= builtin.BANK_SEED_BASE > evalbench.EVAL_SEED_BASE + 1000
    # a recipe seed reaches problem seeds below seed * 1_000_003 + n; the default 7 stays far away
    assert 7 * 1_000_003 + 1_000_000 < builtin.BANK_SEED_BASE


def test_builtin_adapters_reject_other_splits() -> None:
    for name in ("vietquant-evalbench-v1", "vietquant-bank-heldout"):
        with pytest.raises(EvalError):
            list(registry.adapter(name)(None, "train"))


def test_specs_are_complete() -> None:
    for spec in builtin.SPECS:
        assert spec.sources == () and spec.domain == "quant" and spec.scorer == "answer"
        assert spec.languages == ("vi", "en") and spec.license == "Apache-2.0"


# ---------------------------------------------------------------------- registry


def test_every_spec_has_its_facts() -> None:
    for spec in registry.BENCHMARKS.values():
        assert spec.license and spec.metric and spec.description, spec.id
        if spec.tier != "adapter":
            assert spec.eval_split, spec.id
            registry.adapter(spec.id)
        for source in spec.sources:
            if source.kind in {"hf", "github"}:
                assert len(source.revision) == 40, spec.id  # a commit, never a branch
        for reported in spec.reported:
            assert reported.source.startswith("https://") and reported.date, spec.id
        if spec.id in {s.id for s in numeric.SPECS}:
            assert spec.commercial or "NC" in spec.license, spec.id


def test_numeric_specs_state_licences_and_train_splits() -> None:
    numeric = {
        s.id: s
        for s in registry.select(family="numeric_qa") + registry.select(family="long_context")
    }
    assert numeric["financebench"].commercial is False and numeric["financebench"].judge
    assert numeric["finqa"].train_splits == ("train",) and numeric["finqa"].eval_split == "test"
    assert numeric["convfinqa"].eval_split == "dev"
    assert numeric["financemath"].train_splits == () and not numeric["financemath"].gated
    assert registry.get("docfinqa").family == "long_context"
    assert registry.get("bizbench").domain == "business"


def test_suites_name_known_ids_and_drop_missing_modules() -> None:
    agreed = {
        "mmlu-pro-business", "mmlu-pro-economics", "mmlu-business", "cflue", "fineval",
        "financeiq", "bizfinbench-v2", "vmlu", "finben-fpb", "finben-fiqasa",
        "finben-headlines", "finben-fomc", "finben-ner", "finben-german", "finben-australian",
        "vals-finance-agent", "finsearchcomp", "gdpval-finance", "tau2-bench", "crmarena-pro",
        "worfbench", "finch", "vending-bench-2", "stockbench",
    }  # fmt: skip
    for name in ("quant-core", "finance-core", "business-core", "vn", "long-context", "frontier"):
        for bench in registry.declared(name):
            assert bench in registry.BENCHMARKS or bench in agreed, (name, bench)
        present = registry.SUITES[name]
        assert set(present) <= set(registry.declared(name))
        assert set(registry.declared(name)) - set(present) == set(registry.absent(name))
    assert set(registry.SUITES) >= {"all-core", "all"}
    assert set(registry.SUITES["all"]) == set(registry.BENCHMARKS)
    assert all(registry.get(i).tier == "core" for i in registry.SUITES["all-core"])
    assert {"finqa", "tatqa"} <= set(registry.SUITES["finance-core"])
    assert set(registry.SUITES["long-context"]) == {"docfinqa", "multihiertt", "secque"}
    assert {"vietquant-evalbench-v1", "vietquant-bank-heldout"} <= set(
        registry.SUITES["quant-core"]
    )


def test_select_filters_combine() -> None:
    ids = [s.id for s in registry.select(suite="finance-core", tier="core", family="numeric_qa")]
    assert "finqa" in ids and "financebench" not in ids  # extended tier
    assert [s.id for s in registry.select(ids=["finqa", "tatqa"])] == ["finqa", "tatqa"]
    assert [s.id for s in registry.select(ids=["finqa", "tatqa"], suite="business-core")] == []
    assert registry.select(domain="business", family="numeric_qa")[0].id == "bizbench"
    with pytest.raises(EvalError, match="unknown benchmark"):
        registry.get("nope")
    with pytest.raises(EvalError, match="unknown suite"):
        registry.select(suite="nope")
    with pytest.raises(EvalError, match="domain"):
        registry.select(domain="art")


def test_adapter_tier_benchmarks_have_no_item_adapter() -> None:
    loaded = registry._load()
    outside = [i for i, s in registry.BENCHMARKS.items() if i not in loaded["adapters"]]
    for bench in outside:
        assert registry.get(bench).tier == "adapter"
        with pytest.raises(EvalError, match="adapter-tier"):
            registry.adapter(bench)
