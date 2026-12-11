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
from dataclasses import dataclass, replace

from vietquant.plugins import PluginError, Registry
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
    "generators",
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
    """One exercise generator: ``fn(rng)`` draws the inputs of a problem from the seeded ``rng``
    and returns its :class:`Draft`."""

    name: str
    domain: str
    difficulty: int
    description: str
    fn: Callable[[random.Random], Draft]


#: The built-in bank, filled when its modules are imported; :data:`generators` is the lookup.
GENERATORS: dict[str, Generator] = {}

_BANK = "vietquant.training._bank_"


def register(name: str, domain: str, difficulty: int, description: str):
    """Decorator adding a draft function as generator ``name``: the bank modules fill
    :data:`GENERATORS`, any other module plugs into :data:`generators`."""

    def wrap(fn: Callable[[random.Random], Draft]) -> Callable[[random.Random], Draft]:
        generator = Generator(name, domain, difficulty, description, fn)
        if fn.__module__.startswith(_BANK):
            if name in GENERATORS:
                raise ValueError(f"duplicate generator {name!r}")
            GENERATORS[name] = generator
        else:
            generators.register(name, generator)
        return fn

    return wrap


def _load() -> dict[str, Generator]:
    from vietquant.training import (  # noqa: F401
        _bank_concepts,
        _bank_markets,
        _bank_methods,
        _bank_portfolio,
        _bank_risk,
        _bank_tail,
    )

    # isort: split
    # after the original bank, so that the order of its generators (and with it the round-robin
    # of ``generate_many``) is unchanged
    from vietquant.training import _bank_foundations, _bank_hft  # noqa: F401

    return GENERATORS


def _is_generator(value: object) -> bool:
    return isinstance(value, Generator)


#: The ``task_generators`` slot: the bank plus registered and installed generators by name.
generators: Registry[Generator] = Registry(
    "task generator",
    "vietquant.task_generators",
    _is_generator,
    "a vietquant.training.tasks.Generator(name, domain, difficulty, description, fn) with "
    "fn(rng: random.Random) -> Draft",
    _load,
    usage="tasks.generate(N, seed=..., lang=...); vietquant training sample N; "
    'recipe "generators": [N]',
)


def _names() -> list[str]:
    """Usable generator names: the bank in definition order, then plugged-in ones by name."""
    names = generators.names()
    usable = set(names)
    return [n for n in GENERATORS if n in usable] + [n for n in names if n not in GENERATORS]


def _generator(name: str) -> Generator:
    try:
        generator = generators.get(name)
    except PluginError as exc:
        if name in generators.known():
            raise TrainingDataError(str(exc)) from None
        raise TrainingDataError(
            f"unknown generator {name!r}; run `vietquant training list`"
        ) from None
    return generator if generator.name == name else replace(generator, name=name)


def list_generators(domain: str | None = None) -> list[Generator]:
    """The usable generators, optionally of one ``domain``."""
    return [g for g in map(_generator, _names()) if domain is None or g.domain == domain]


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def generate(name: str, *, seed: int, lang: str) -> Example:
    """One problem of generator ``name`` for ``seed`` in ``lang``."""
    require_lang(lang)
    gen = _generator(name)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise TrainingDataError("seed must be a whole number >= 0")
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
    langs = require_langs(list(langs))
    usable = _names()
    pool = usable if names is None else list(names)
    unknown = [name for name in pool if name not in usable]
    if unknown or not pool:
        for name in unknown:
            if generators.is_disabled(name):
                _generator(name)
        raise TrainingDataError(f"unknown generator(s): {', '.join(unknown) or '(none given)'}")
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise TrainingDataError("n must be a whole number >= 0")
    out: list[Example] = []
    for i in range(n):
        name = pool[i % len(pool)]
        problem_seed = seed * 1_000_003 + i
        out.extend(generate(name, seed=problem_seed, lang=lang) for lang in langs)
    return out
