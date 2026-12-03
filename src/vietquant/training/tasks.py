"""Exercise generators: quantitative-finance problems whose answer keys VietQuant computes.

Each generator draws synthetic inputs from ``random.Random(seed)``, calls the VietQuant function
that is the source of truth (named in ``meta.oracle``) and renders a question, a worked solution
of numbered steps and a final answer line in Vietnamese or English.  Inputs are drawn before the
language is chosen, so the two languages of one problem share inputs and ``group``.

Conventions stated in every question (so a solver can reproduce the key): percentages in the
answer key are fractions (``12,35%`` is ``0.1235``); returns shown in a question are rounded to
the displayed precision *before* the key is computed; prices are in VND unless the question says
index points.  Market rules (bands, ticks, lots, fees, settlement, holidays) are read from
:mod:`vietquant.markets` at generation time, so the bank follows the rulebook the installed
version holds.

Honest limits: the inputs are simulated, the phrasings are templates (two per language per
generator), and the worked solutions show one standard method, not every valid one.
"""

from __future__ import annotations

import random
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from vietquant.training.records import (
    Answer,
    Example,
    TrainingDataError,
    content_id,
    require_lang,
    require_langs,
)

__all__ = [
    "GENERATORS",
    "SYSTEM",
    "Draft",
    "Generator",
    "generate",
    "generate_many",
    "list_generators",
]

GENERATOR_VERSION = 1

SYSTEM = {
    "en": (
        "You are VietQuant's quantitative finance assistant. Work exactly, show each step with "
        "its intermediate values, state the conventions you use, and end with one line that "
        "starts with 'Final answer:'. You explain methods and numbers; you never recommend "
        "buying, selling or holding a security."
    ),
    "vi": (
        "Bạn là trợ lý tài chính định lượng của VietQuant. Hãy tính chính xác, trình bày từng "
        "bước kèm giá trị trung gian, nêu rõ quy ước đang dùng và kết thúc bằng một dòng bắt "
        "đầu bằng 'Đáp án:'. Bạn giải thích phương pháp và con số; bạn không khuyến nghị mua, "
        "bán hay nắm giữ chứng khoán nào."
    ),
}
FINAL = {"en": "Final answer:", "vi": "Đáp án:"}


@dataclass(frozen=True)
class Draft:
    """What a generator returns: inputs, the key and per-language text builders."""

    inputs: dict
    oracle: str
    answer: Answer
    prompts: Callable[[str], Sequence[str]]
    steps: Callable[[str], Sequence[str]]
    shown: Callable[[str], str]


@dataclass(frozen=True)
class Generator:
    name: str
    domain: str
    difficulty: int
    description: str
    fn: Callable[[random.Random], Draft]


GENERATORS: dict[str, Generator] = {}


def register(name: str, domain: str, difficulty: int, description: str):
    """Decorator adding a draft function to :data:`GENERATORS`."""

    def wrap(fn: Callable[[random.Random], Draft]) -> Callable[[random.Random], Draft]:
        if name in GENERATORS:
            raise ValueError(f"duplicate generator {name!r}")
        GENERATORS[name] = Generator(name, domain, difficulty, description, fn)
        return fn

    return wrap


def _load() -> None:
    from vietquant.training import (  # noqa: F401
        _bank_concepts,
        _bank_markets,
        _bank_methods,
        _bank_portfolio,
        _bank_risk,
        _bank_tail,
    )


def list_generators(domain: str | None = None) -> list[Generator]:
    _load()
    return [g for g in GENERATORS.values() if domain is None or g.domain == domain]


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def generate(name: str, *, seed: int, lang: str) -> Example:
    """One problem of generator ``name`` for ``seed`` in ``lang``."""
    _load()
    require_lang(lang)
    if name not in GENERATORS:
        raise TrainingDataError(f"unknown generator {name!r}; run `vietquant training list`")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise TrainingDataError("seed must be a whole number >= 0")
    gen = GENERATORS[name]
    draft = gen.fn(random.Random(f"{name}:{seed}"))
    variants = draft.prompts(lang)
    pick = random.Random(f"{name}:{seed}:variant").randrange(len(variants))
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(draft.steps(lang), 1))
    group = content_id("g", name, draft.inputs)
    return Example(
        id=content_id("ex", name, draft.inputs, lang, pick),
        task=name,
        domain=gen.domain,
        difficulty=gen.difficulty,
        lang=lang,
        group=group,
        system=SYSTEM[lang],
        prompt=_nfc(variants[pick]),
        reasoning=_nfc(steps),
        final=_nfc(f"{FINAL[lang]} {draft.shown(lang)}"),
        answer=draft.answer,
        meta={
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
            "oracle": draft.oracle,
            "inputs": draft.inputs,
            "variant": pick,
            "synthetic": True,
        },
    )


def generate_many(
    names: Sequence[str] | None, *, n: int, seed: int, langs: Sequence[str] = ("vi", "en")
) -> list[Example]:
    """``n`` problems round-robin over ``names`` (all when None), each in every language."""
    _load()
    langs = require_langs(list(langs))
    pool = list(GENERATORS) if names is None else list(names)
    unknown = [name for name in pool if name not in GENERATORS]
    if unknown or not pool:
        raise TrainingDataError(f"unknown generator(s): {', '.join(unknown) or '(none given)'}")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise TrainingDataError("n must be a whole number >= 0")
    out: list[Example] = []
    for i in range(n):
        name = pool[i % len(pool)]
        problem_seed = seed * 1_000_003 + i
        out.extend(generate(name, seed=problem_seed, lang=lang) for lang in langs)
    return out
