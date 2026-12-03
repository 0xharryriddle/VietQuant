"""Exercise bank: every generator's key is reproducible, graded correct and clean."""

from __future__ import annotations

import math
import unicodedata
from decimal import Decimal

import pytest

from vietquant.studio.textcheck import compliance_issues
from vietquant.training import tasks, verify
from vietquant.training.records import TrainingDataError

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
