"""Benchmarks VietQuant generates itself: no download, graded by the ``answer`` scorer.

``vietquant-evalbench-v1`` wraps the items of :mod:`vietquant.evalbench.tasks` (quant, methods,
traps and Vietnamese market rules; keys computed by VietQuant functions).
``vietquant-bank-heldout`` draws every generator of the exercise bank
(:mod:`vietquant.training.tasks`) on a seed range of its own: ``BANK_SEED_BASE + k`` for
``k < BANK_SEEDS_PER_GENERATOR``.  Training recipes reach a
problem seed of ``seed * 1_000_003 + i`` (plus fixed offsets), so a recipe stays clear of this
range for any ``seed`` below 4,999,000; the Evalbench range (``EVAL_SEED_BASE``) is a different one.
Generators with a tiny input space (some concept questions) can repeat a training problem or
two seeds of this range: repeats inside the benchmark are dropped, repeats of training problems
are not, so decontaminate training data against it with ``NgramIndex``.
Both cover Vietnamese and English; the two languages of a problem share a ``group``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Target, item_id

__all__ = ["ADAPTERS", "BANK_SEEDS_PER_GENERATOR", "BANK_SEED_BASE", "SPECS"]

#: First seed of the bank's held-out range (the Evalbench range starts at 4,000,000,000,000).
BANK_SEED_BASE = 5_000_000_000_000
BANK_SEEDS_PER_GENERATOR = 4

_EVALBENCH = "vietquant-evalbench-v1"
_BANK = "vietquant-bank-heldout"


def _check(bench: str, split: str) -> None:
    if split != "test":
        raise EvalError(f"{bench} has only the split 'test', not {split!r}")


def _evalbench(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    from vietquant.evalbench import tasks

    _check(_EVALBENCH, split)
    for item in tasks.build("v1").items:
        yield EvalItem(
            id=item_id(_EVALBENCH, item.id),
            benchmark=_EVALBENCH,
            split=split,
            messages=tuple(item.messages()),
            target=Target("answer", item.answer.to_dict()),
            group=item.group,
            lang=item.lang,
            meta={
                "question": item.prompt,
                "category": item.category,
                "source": item.source,
                **item.meta,
            },
        )


def _bank(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    from vietquant.training.records import LANGS
    from vietquant.training.tasks import generate, list_generators

    _check(_BANK, split)
    seen: set[str] = set()  # generators with few distinct inputs repeat a problem on two seeds
    for generator in list_generators():
        for k in range(BANK_SEEDS_PER_GENERATOR):
            seed = BANK_SEED_BASE + k
            for lang in LANGS:
                example = generate(generator.name, seed=seed, lang=lang)
                if example.id in seen:
                    continue
                seen.add(example.id)
                yield EvalItem(
                    id=item_id(_BANK, example.id),
                    benchmark=_BANK,
                    split=split,
                    messages=(
                        {"role": "system", "content": example.system},
                        {"role": "user", "content": example.prompt},
                    ),
                    target=Target("answer", example.answer.to_dict()),
                    group=example.group,
                    lang=lang,
                    meta={
                        "question": example.prompt,
                        "generator": generator.name,
                        "domain": example.domain,
                        "difficulty": example.difficulty,
                        "seed": seed,
                    },
                )


SPECS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        id=_EVALBENCH,
        title="VietQuant Evalbench v1",
        domain="quant",
        family="numeric_qa",
        tier="core",
        languages=("vi", "en"),
        license="Apache-2.0",
        paper="",
        year=2026,
        sources=(),
        eval_split="test",
        metric="answer key check: numbers within the key's tolerance, text, set, JSON and date "
        "keys; a final-answer line is required",
        scorer="answer",
        description="316 items in Vietnamese and English: quant exercises, methods, traps and "
        "Vietnamese market rules. Keys come from VietQuant functions; the seeds are held out "
        "from the training recipes.",
        homepage="https://github.com/0xharryriddle/VietQuant",
        tags=("builtin", "vietnam", "quant", "answer-key"),
    ),
    BenchmarkSpec(
        id=_BANK,
        title="VietQuant exercise bank, held-out seeds",
        domain="quant",
        family="numeric_qa",
        tier="core",
        languages=("vi", "en"),
        license="Apache-2.0",
        paper="",
        year=2026,
        sources=(),
        eval_split="test",
        metric="answer key check: numbers within the key's tolerance, text, set, JSON and date "
        "keys; a final-answer line is required",
        scorer="answer",
        description="Every generator of the exercise bank (risk, portfolio, derivatives, Vietnam "
        "market rules and more) on four seeds each from a held-out range, in both languages. "
        "Same generators as the training bank, new inputs: it measures generalisation across "
        "inputs, not across problem types (see Evalbench for that).",
        homepage="https://github.com/0xharryriddle/VietQuant",
        tags=("builtin", "vietnam", "quant", "answer-key", "held-out"),
    ),
)

ADAPTERS: dict[str, Callable[[Path, str], Iterable[EvalItem]]] = {
    _EVALBENCH: _evalbench,
    _BANK: _bank,
}
