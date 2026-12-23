"""Built-in benchmarks, the registry and its suites."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

from vietquant import layers
from vietquant.cli.evals import add_evals_parser, run_evals_command
from vietquant.evalbench import tasks as evalbench
from vietquant.evals import core, fetch, registry
from vietquant.evals.benchmarks import builtin, numeric, oracle_response
from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Score, Target, score
from vietquant.plugins import PluginError
from vietquant.training import identity
from vietquant.training import tasks as bank
from vietquant.training.build import parse_recipe, recipe_problems

ROOT = Path(__file__).resolve().parents[1]
#: The recipe of the published fine-tune (examples/training/finetune_mlx.py).
FINETUNE = {
    "name": "vietquant-exercises-sft",
    "seed": 7,
    "langs": ["vi", "en"],
    "splits": {"validation": 0.03, "test": 0.0},
    "sft": {"n": 4000, "reasoning": True, "formats": ["chat"]},
}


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
    for spec in builtin.SPECS:
        with pytest.raises(EvalError):
            list(registry.adapter(spec.id)(None, "train"))


def _problem(item: EvalItem) -> tuple[str, str]:
    """The bank problem an item poses: its generator and drawn inputs, regenerated from the
    generator and seed it records (independent of the input digests)."""
    example = bank.generate(item.meta["generator"], seed=item.meta["seed"], lang=item.lang)
    return example.task, json.dumps(example.meta["inputs"], sort_keys=True, default=str)


@pytest.fixture(scope="module")
def published_training_problems() -> set[tuple[str, str]]:
    recipes = [FINETUNE, json.loads((ROOT / "examples/training/recipe.json").read_text())]
    return {
        (e.task, json.dumps(e.meta["inputs"], sort_keys=True, default=str))
        for recipe in recipes
        for family in recipe_problems(parse_recipe(recipe)).values()
        for e in family
    }


@pytest.mark.parametrize("bench", ["vietquant-evalbench-v2", "vietquant-bank-heldout-v2"])
def test_heldout_benchmarks_pose_no_problem_of_the_published_recipes(
    bench: str, published_training_problems: set[tuple[str, str]]
) -> None:
    items = [i for i in registry.adapter(bench)(None, "test") if "generator" in i.meta]
    assert len(items) >= 136
    assert not {_problem(i) for i in items} & published_training_problems
    assert all(identity.is_heldout(i.meta["input_digest"]) for i in items)
    assert all(i.meta["bank_families"] == [i.meta["generator"]] for i in items)


def test_v1_benchmarks_held_out_seeds_but_not_problems(
    bank_items, evalbench_items, published_training_problems: set[tuple[str, str]]
) -> None:
    # R09-11: the seed ranges of v1 still pose problems the published recipes train on
    assert {_problem(i) for i in bank_items} & published_training_problems
    quant = [i for i in evalbench_items if "generator" in i.meta]
    assert {_problem(i) for i in quant} & published_training_problems


def test_bank_heldout_v2_covers_generators_in_both_languages_without_repeats() -> None:
    items = list(registry.adapter("vietquant-bank-heldout-v2")(None, "test"))
    generators = {g.name for g in bank.list_generators()}
    # a concept generator asks one fixed question and draws only the order of its options, so
    # a held-out order would repeat a training question with its options and right answer
    concepts = {
        name
        for name in generators
        if set(bank.generate(name, seed=0, lang="en").meta["inputs"]) == {"concept", "order"}
    }
    assert len(concepts) == 7
    assert {i.meta["generator"] for i in items} == generators - concepts
    assert not any(i.target.value["type"] == "choice" for i in items)
    per_problem: dict[str, set[str]] = {}
    for item in items:
        per_problem.setdefault(item.meta["input_digest"], set()).add(item.lang)
    assert all(langs == {"vi", "en"} for langs in per_problem.values())
    assert len(per_problem) * 2 == len(items)
    for item in items[:40]:
        assert score(item.target, oracle_response(item)).value == 1.0, item.id


def test_evalbench_wrappers_grade_under_their_version_policy() -> None:
    for bench, policy in (
        ("vietquant-evalbench-v1", "answer/1"),
        ("vietquant-evalbench-v2", "answer/2"),
    ):
        item = next(iter(registry.adapter(bench)(None, "test")))
        assert item.target.meta["policy"] == policy
        reply = oracle_response(item)
        hidden = f"<think>\n{reply}\n</think>\nI could not finish."
        # the published grader read answers inside the reasoning; answer/2 does not
        assert score(item.target, hidden).value == (1.0 if policy == "answer/1" else 0.0)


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
    assert {"vietquant-evalbench-v2", "vietquant-bank-heldout-v2"} <= set(
        registry.SUITES["quant-core"]
    )
    assert "vietquant-evalbench-v1" not in registry.SUITES["vn"]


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


# ---------------------------------------------------------------------- slots


@pytest.fixture
def switches(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})


def _plugged(benchmark_id: str = "plug-demo.v1", tier: str = "core") -> registry.Benchmark:
    spec = BenchmarkSpec(
        id=benchmark_id,
        title="Plugged",
        domain="quant",
        family="numeric_qa",
        tier=tier,
        languages=("en",),
        license="MIT",
        paper="",
        year=2026,
        sources=(),
        eval_split="test",
        metric="accuracy",
        description="two plugged-in items",
    )

    def items(raw_dir, split):
        for i in (1, 2):
            yield EvalItem(
                id=f"{benchmark_id}-{i}",
                benchmark=benchmark_id,
                split=split,
                messages=({"role": "user", "content": f"Give the number {i}."},),
                target=Target("numeric", float(i)),
                group=f"g{i}",
            )

    return registry.Benchmark(spec, items)


def _evals(capsys, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="vietquant")
    add_evals_parser(parser.add_subparsers(dest="command", required=True))
    code = run_evals_command(parser.parse_args(["evals", *argv]))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_benchmark_slot_lists_the_specs_of_every_module() -> None:
    modules = [import_module(f"vietquant.evals.benchmarks.{m}") for m in registry.MODULES]
    ids = [s.id for module in modules for s in module.SPECS]
    assert registry.benchmarks.slot == "benchmarks"
    assert registry.benchmarks.names() == sorted(ids)
    assert list(registry.BENCHMARKS) == ids
    assert all(i.source == "builtin" for i in registry.benchmarks.describe())


def test_plugged_benchmark_is_listed_selected_and_loaded(
    switches, tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("VIETQUANT_EVALS_CACHE", str(tmp_path / "cache"))
    plugged = layers.plug("benchmarks", "plug-demo.v1", _plugged())
    try:
        assert registry.get("plug-demo.v1") is plugged.spec
        assert registry.adapter("plug-demo.v1") is plugged.adapter
        assert list(registry.BENCHMARKS)[-1] == "plug-demo.v1"
        assert registry.SUITES["all"][-1] == registry.SUITES["all-core"][-1] == "plug-demo.v1"
        assert plugged.spec in registry.select(suite="all-core", domain="quant")
        assert registry.select(ids=["plug-demo.v1"], tier="core") == [plugged.spec]
        assert "plug-demo.v1" not in registry.SUITES["quant-core"]
        assert "| `plug-demo.v1` |" in registry.catalog_markdown()

        items = fetch.load_items("plug-demo.v1", limit=1)
        assert [i.id for i in items] == ["plug-demo.v1-1"] and items[0].split == "test"

        code, out, _ = _evals(capsys, "list", "--json", "--suite", "all-core")
        assert code == 0 and "plug-demo.v1" in [s["id"] for s in json.loads(out)]
        code, out, _ = _evals(capsys, "info", "plug-demo.v1", "--json")
        assert code == 0 and json.loads(out)["title"] == "Plugged"
        target = tmp_path / "items.jsonl"
        code, _, _ = _evals(capsys, "export", "plug-demo.v1", "--out", str(target))
        rows = [json.loads(line) for line in target.read_text().splitlines()]
        assert code == 0 and [r["target"]["value"] for r in rows] == [1.0, 2.0]
    finally:
        layers.unplug("benchmarks", "plug-demo.v1")
    assert "plug-demo.v1" not in registry.BENCHMARKS
    with pytest.raises(EvalError, match="unknown benchmark"):
        registry.get("plug-demo.v1")


def test_plugged_adapter_tier_benchmark_needs_no_adapter(switches) -> None:
    outside = registry.Benchmark(_plugged("plug-env", tier="adapter").spec)
    layers.plug("benchmarks", "plug-env", outside)
    try:
        assert registry.get("plug-env").tier == "adapter"
        assert "plug-env" in registry.SUITES["all"]
        assert "plug-env" not in registry.SUITES["all-core"]
        with pytest.raises(EvalError, match="adapter-tier"):
            registry.adapter("plug-env")
    finally:
        layers.unplug("benchmarks", "plug-env")


def test_switched_off_benchmark_leaves_every_lookup_and_suite(switches, capsys) -> None:
    before = registry.catalog_markdown()
    layers.disable("benchmarks", "finqa")
    try:
        for lookup in (registry.get, registry.adapter, fetch.load_items):
            with pytest.raises(EvalError, match="switched off"):
                lookup("finqa")
        with pytest.raises(EvalError, match="switched off"):
            registry.select(ids=["finqa"])
        assert "finqa" not in registry.BENCHMARKS
        assert all("finqa" not in ids for ids in registry.SUITES.values())
        assert "finqa" in registry.declared("finance-core")
        assert "finqa" in registry.absent("finance-core")
        chosen = [s.id for s in registry.select(suite="finance-core")]
        assert "finqa" not in chosen and "tatqa" in chosen
        assert "`finqa`" not in registry.catalog_markdown()
        code, _, err = _evals(capsys, "info", "finqa")
        assert code == 2 and "switched off" in err
        code, out, _ = _evals(capsys, "list", "--json", "--suite", "finance-core")
        assert code == 0 and "finqa" not in [s["id"] for s in json.loads(out)]
    finally:
        layers.enable("benchmarks", "finqa")
    assert registry.get("finqa").id == "finqa"
    assert "finqa" in registry.SUITES["finance-core"]
    assert registry.catalog_markdown() == before


def test_benchmark_slot_refuses_what_is_not_a_benchmark(switches) -> None:
    plugged = _plugged()
    with pytest.raises(PluginError, match="Benchmark"):
        layers.plug("benchmarks", "plug-demo.v1", plugged.spec)
    with pytest.raises(PluginError, match="plug-demo.v1"):
        layers.plug("benchmarks", "other-name", plugged)
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("benchmarks", "finqa", replace(plugged, spec=registry.get("finqa")))
    with pytest.raises(EvalError, match="no adapter"):
        registry.Benchmark(plugged.spec)
    assert "plug-demo.v1" not in registry.benchmarks.known()


def test_scorer_slot_lists_the_built_in_scorers() -> None:
    names = ["answer", "bizfin", "choice", "exact", "graph_f1", "judge", "label", "ner_f1",
             "numeric", "program", "rouge", "token_f1"]  # fmt: skip
    assert core.scorers.slot == "scorers"
    assert core.scorers.names() == names
    for name in names:
        assert core.scorer_for(name) is core.SCORERS[name]


def test_plugged_scorer_grades_targets_and_specs(switches) -> None:
    def shout(target: Target, response: str) -> Score:
        return Score(float(response == str(target.value).upper()), response)

    layers.plug("scorers", "shout", shout)
    try:
        assert score(Target("shout", "abc"), "ABC").value == 1.0
        assert score(Target("shout", "abc"), "abc").value == 0.0
        assert replace(_plugged().spec, scorer="shout").scorer == "shout"
    finally:
        layers.unplug("scorers", "shout")
    with pytest.raises(EvalError, match="unknown scorer 'shout'"):
        score(Target("shout", "abc"), "ABC")
    with pytest.raises(EvalError, match="unknown scorer"):
        replace(_plugged().spec, scorer="shout")


def test_register_scorer_plugs_into_the_slot(switches) -> None:
    @core.register_scorer("always_one")
    def always_one(target: Target, response: str) -> Score:
        return Score(1.0, response)

    try:
        assert "always_one" in core.scorers and "always_one" not in core.SCORERS
        assert score(Target("always_one", None), "x").value == 1.0
        with pytest.raises(EvalError, match="already defined"):
            core.register_scorer("always_one")(always_one)
        with pytest.raises(EvalError, match="already defined"):
            core.register_scorer("numeric")(always_one)
    finally:
        core.scorers.unregister("always_one")


def test_switched_off_scorer_is_refused(switches) -> None:
    target = Target("numeric", 2.0)
    assert score(target, "Final answer: 2").value == 1.0
    layers.disable("scorers", "numeric")
    try:
        with pytest.raises(EvalError, match="switched off"):
            score(target, "Final answer: 2")
        assert "numeric" not in core.scorers
    finally:
        layers.enable("scorers", "numeric")
    assert score(target, "Final answer: 2").value == 1.0


def test_scorer_slot_refuses_what_is_not_callable(switches) -> None:
    with pytest.raises(PluginError, match="callable"):
        layers.plug("scorers", "not_a_scorer", "numeric")
    assert "not_a_scorer" not in core.scorers.known()
