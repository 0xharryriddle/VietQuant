"""Exercise bank: every generator's key is reproducible, graded correct and clean."""

from __future__ import annotations

import math
import unicodedata
from decimal import Decimal

import pytest

from vietquant import layers
from vietquant.plugins import PluginError
from vietquant.studio.textcheck import compliance_issues
from vietquant.training import build, tasks, verify
from vietquant.training.records import Answer, TrainingDataError

GENERATORS = [g.name for g in tasks.list_generators()]


def test_bank_covers_many_domains() -> None:
    assert len(GENERATORS) >= 36
    assert len({g.domain for g in tasks.list_generators()}) >= 10


@pytest.mark.parametrize("name", GENERATORS)
def test_generator_is_deterministic_graded_and_clean(name: str) -> None:
    for seed in range(3):
        pair = [tasks.generate(name, seed=seed, lang=lang) for lang in ("vi", "en")]
        assert pair[0].group == pair[1].group
        assert pair[0].id != pair[1].id
        for example in pair:
            assert example.to_dict() == tasks.generate(name, seed=seed, lang=example.lang).to_dict()
            assert verify.score(example.answer, example.response()) == 1.0
            text = example.prompt + example.response()
            assert unicodedata.is_normalized("NFC", text)
            assert compliance_issues(text, example.lang) == []
            assert example.final.startswith(tasks.FINAL[example.lang])


def test_simple_return_key_matches_independent_formula() -> None:
    ex = tasks.generate("simple_return", seed=4, lang="en")
    p0, p1 = ex.meta["inputs"]["p0"], ex.meta["inputs"]["p1"]
    assert ex.answer.value == pytest.approx(p1 / p0 - 1, abs=1e-15)


def test_hose_band_key_matches_hand_rounding() -> None:
    ex = tasks.generate("vn_band_hose", seed=9, lang="vi")
    ref = Decimal(ex.meta["inputs"]["reference"])
    ceiling_raw, floor_raw = ref * Decimal("1.07"), ref * Decimal("0.93")

    def tick(price: Decimal) -> int:
        return 10 if price < 10_000 else 50 if price < 50_000 else 100

    ceiling = math.floor(ceiling_raw / tick(ceiling_raw)) * tick(ceiling_raw)
    floor = math.ceil(floor_raw / tick(floor_raw)) * tick(floor_raw)
    assert ex.answer.value == {"floor": floor, "ceiling": ceiling}


def test_bs_call_key_matches_closed_form() -> None:
    ex = tasks.generate("bs_call_price", seed=2, lang="en")
    i = ex.meta["inputs"]
    d1 = (math.log(i["s"] / i["k"]) + (i["r"] + i["sigma"] ** 2 / 2) * i["t"]) / (
        i["sigma"] * math.sqrt(i["t"])
    )
    d2 = d1 - i["sigma"] * math.sqrt(i["t"])

    def n(x: float) -> float:
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    want = i["s"] * n(d1) - i["k"] * math.exp(-i["r"] * i["t"]) * n(d2)
    assert ex.answer.value == pytest.approx(want, rel=1e-9)


def test_generate_many_counts_languages_and_is_stable() -> None:
    first = tasks.generate_many(None, n=10, seed=5, langs=("vi", "en"))
    assert len(first) == 20
    assert [e.id for e in first] == [e.id for e in tasks.generate_many(None, n=10, seed=5)]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "nope", "seed": 1, "lang": "en"}, "unknown generator"),
        ({"name": "simple_return", "seed": 1, "lang": "fr"}, "lang"),
        ({"name": "simple_return", "seed": -1, "lang": "en"}, "seed"),
    ],
)
def test_generate_rejects_bad_requests(kwargs: dict, match: str) -> None:
    name = kwargs.pop("name")
    with pytest.raises(TrainingDataError, match=match):
        tasks.generate(name, **kwargs)


# ---------------------------------------------------------------------- slot


@pytest.fixture
def switches(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})


def _doubling(rng) -> tasks.Draft:
    x = rng.randrange(1, 50)
    return tasks.Draft(
        inputs={"x": x},
        oracle="tests.doubling",
        answer=Answer("number", float(2 * x)),
        prompts=lambda lang: [f"Double {x}.", f"What is twice {x}?"],
        steps=lambda lang: [f"2 * {x} = {2 * x}"],
        shown=lambda lang: str(2 * x),
    )


def test_generator_slot_lists_the_bank() -> None:
    assert tasks.generators.slot == "task_generators"
    assert tasks.generators.names() == sorted(tasks.GENERATORS) == sorted(GENERATORS)
    assert [g.name for g in tasks.list_generators()] == list(tasks.GENERATORS)
    assert all(i.source == "builtin" for i in tasks.generators.describe())


def test_plugged_generator_is_generated_listed_and_selected(switches) -> None:
    generator = tasks.Generator("doubling", "arithmetic", 1, "Twice a number.", _doubling)
    layers.plug("task_generators", "doubling", generator)
    try:
        ex = tasks.generate("doubling", seed=4, lang="en")
        assert ex.task == "doubling" and ex.domain == "arithmetic"
        assert ex.answer.value == 2 * ex.meta["inputs"]["x"]
        assert ex.id == tasks.generate("doubling", seed=4, lang="en").id
        assert verify.score(ex.answer, ex.final) == 1.0
        assert tasks.list_generators("arithmetic") == [generator]
        assert tasks.list_generators()[-1] is generator
        assert {e.task for e in tasks.generate_many(["doubling"], n=2, seed=1)} == {"doubling"}
        assert build._select({"domains": ["arithmetic"]}) == ["doubling"]
    finally:
        layers.unplug("task_generators", "doubling")
    with pytest.raises(TrainingDataError, match="unknown generator"):
        tasks.generate("doubling", seed=4, lang="en")
    assert len(tasks.list_generators()) == len(GENERATORS)


def test_register_outside_the_bank_plugs_into_the_slot(switches) -> None:
    tasks.register("doubling_too", "arithmetic", 1, "Twice a number.")(_doubling)
    try:
        assert "doubling_too" not in tasks.GENERATORS
        assert tasks.generate("doubling_too", seed=0, lang="vi").task == "doubling_too"
        with pytest.raises(ValueError, match="already defined"):
            tasks.register("simple_return", "arithmetic", 1, "Taken.")(_doubling)
    finally:
        tasks.generators.unregister("doubling_too")


def test_switched_off_generator_is_refused(switches) -> None:
    stable = [e.id for e in tasks.generate_many(None, n=10, seed=5)]
    layers.disable("task_generators", "simple_return")
    try:
        with pytest.raises(TrainingDataError, match="switched off"):
            tasks.generate("simple_return", seed=1, lang="en")
        with pytest.raises(TrainingDataError, match="switched off"):
            tasks.generate_many(["simple_return"], n=1, seed=1)
        assert "simple_return" not in {g.name for g in tasks.list_generators()}
        assert all(e.task != "simple_return" for e in tasks.generate_many(None, n=60, seed=5))
    finally:
        layers.enable("task_generators", "simple_return")
    assert tasks.generate("simple_return", seed=1, lang="en").task == "simple_return"
    assert [e.id for e in tasks.generate_many(None, n=10, seed=5)] == stable


def test_generator_slot_refuses_what_is_not_a_generator(switches) -> None:
    with pytest.raises(PluginError, match="Generator"):
        layers.plug("task_generators", "bare_function", _doubling)
    assert "bare_function" not in tasks.generators.known()
