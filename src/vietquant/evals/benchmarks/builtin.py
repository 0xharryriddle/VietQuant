"""Benchmarks VietQuant generates itself: no download, graded by the ``answer`` scorer.

``vietquant-evalbench-v2`` wraps the items of :mod:`vietquant.evalbench.tasks` ``v2`` (quant,
methods, traps and Vietnamese market rules; keys computed by VietQuant functions), graded under
scorer policy ``answer/2`` exactly as ``vietquant evalbench`` grades them.
``vietquant-bank-heldout-v2`` draws every generator of the exercise bank
(:mod:`vietquant.training.tasks`) on up to :data:`BANK_PROBLEMS_PER_GENERATOR` problems of the
held-out input partition (:mod:`vietquant.training.identity`), found from seed
:data:`BANK_SEED_BASE` on.  Training recipes never draw a held-out problem, so neither benchmark
repeats a training problem whatever the recipe seed; both share families (generators) with the
bank, which every item records in ``meta.family`` and ``meta.bank_families``.  A generator whose
input space is tiny contributes fewer problems, and the concept generators none: each poses one
fixed question and draws only the order of its options, so a held-out order would repeat the
question, options and right answer of a training row.

The ``v1`` benchmarks are kept to rerun earlier results: ``vietquant-evalbench-v1`` (policy
``answer/1``, the published Evalbench grader) and ``vietquant-bank-heldout`` (seeds
``BANK_SEED_BASE + k`` for ``k < BANK_SEEDS_PER_GENERATOR``).  Evalbench v1 keeps its published
wording; the bank-heldout questions follow the installed bank, so an earlier result is comparable
only when its ``items_sha256`` is equal.  Their seeds are held out, their
problems are not: generators with a small input space repeat training problems (80 of 596
bank-heldout items and 4 of Evalbench v1's 136 quant items repeat a problem of the published
fine-tuning recipe); ``vietquant training overlap`` counts them for any recipe.
Both languages of a problem share a ``group``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Target, item_id

if TYPE_CHECKING:
    from vietquant.training.records import Example

__all__ = [
    "ADAPTERS",
    "BANK_PROBLEMS_PER_GENERATOR",
    "BANK_SEEDS_PER_GENERATOR",
    "BANK_SEED_BASE",
    "SPECS",
]

#: First seed of the bank's held-out range (the Evalbench range starts at 4,000,000,000,000).
BANK_SEED_BASE = 5_000_000_000_000
#: ``vietquant-bank-heldout`` (v1): seeds per generator.
BANK_SEEDS_PER_GENERATOR = 4
#: ``vietquant-bank-heldout-v2``: distinct held-out problems per generator.
BANK_PROBLEMS_PER_GENERATOR = 4

_EVALBENCH = "vietquant-evalbench-v1"
_EVALBENCH_2 = "vietquant-evalbench-v2"
_BANK = "vietquant-bank-heldout"
_BANK_2 = "vietquant-bank-heldout-v2"
_METRIC = (
    "answer key check: numbers within the key's tolerance, text, set, JSON and date keys; a "
    "final-answer line is required"
)


def _check(bench: str, split: str) -> None:
    if split != "test":
        raise EvalError(f"{bench} has only the split 'test', not {split!r}")


def _evalbench_items(bench: str, version: str, split: str) -> Iterator[EvalItem]:
    from vietquant.evalbench import tasks

    _check(bench, split)
    task_set = tasks.build(version)
    for item in task_set.items:
        yield EvalItem(
            id=item_id(bench, item.id),
            benchmark=bench,
            split=split,
            messages=tuple(item.messages()),
            target=Target("answer", item.answer.to_dict(), meta={"policy": task_set.policy}),
            group=item.group,
            lang=item.lang,
            meta={
                "question": item.prompt,
                "category": item.category,
                "source": item.source,
                **item.meta,
            },
        )


def _evalbench(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    return _evalbench_items(_EVALBENCH, "v1", split)


def _evalbench_2(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    return _evalbench_items(_EVALBENCH_2, "v2", split)


def _bank_item(bench: str, split: str, example: Example, seed: int) -> EvalItem:
    meta = {
        "question": example.prompt,
        "generator": example.task,
        "domain": example.domain,
        "difficulty": example.difficulty,
        "seed": seed,
    }
    if bench == _BANK_2:
        meta |= {
            "family": example.task,
            "bank_families": [example.task],
            "input_digest": example.meta["input_digest"],
        }
    return EvalItem(
        id=item_id(bench, example.id),
        benchmark=bench,
        split=split,
        messages=(
            {"role": "system", "content": example.system},
            {"role": "user", "content": example.prompt},
        ),
        target=Target("answer", example.answer.to_dict()),
        group=example.group,
        lang=example.lang,
        meta=meta,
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
                yield _bank_item(_BANK, split, example, seed)


#: Inputs of a generator that poses one fixed question and draws only the order of its options
#: (the concept questions): a held-out order is no held-out problem.
_ORDER_ONLY = frozenset({"concept", "order"})


def _bank_2(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    from vietquant.training.tasks import generate_heldout, list_generators

    _check(_BANK_2, split)
    for generator in list_generators():
        examples = generate_heldout(
            generator.name, count=BANK_PROBLEMS_PER_GENERATOR, base_seed=BANK_SEED_BASE
        )
        if examples and set(examples[0].meta["inputs"]) <= _ORDER_ONLY:
            continue  # its question, options and right answer are all in the training bank
        for example in examples:
            yield _bank_item(_BANK_2, split, example, example.meta["seed"])


SPECS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        id=_EVALBENCH_2,
        title="VietQuant Evalbench v2",
        domain="quant",
        family="numeric_qa",
        tier="core",
        languages=("vi", "en"),
        license="Apache-2.0",
        paper="",
        year=2026,
        sources=(),
        eval_split="test",
        metric=_METRIC + " (scorer policy answer/2)",
        scorer="answer",
        description="316 items in Vietnamese and English: quant exercises, methods, traps and "
        "Vietnamese market rules. Keys come from VietQuant functions; quant problems come from "
        "the held-out input partition, which no training recipe draws. Items record the "
        "training-bank families they share.",
        homepage="https://github.com/0xharryriddle/VietQuant",
        tags=("builtin", "vietnam", "quant", "answer-key", "held-out"),
    ),
    BenchmarkSpec(
        id=_BANK_2,
        title="VietQuant exercise bank, held-out problems",
        domain="quant",
        family="numeric_qa",
        tier="core",
        languages=("vi", "en"),
        license="Apache-2.0",
        paper="",
        year=2026,
        sources=(),
        eval_split="test",
        metric=_METRIC,
        scorer="answer",
        description="Every generator of the exercise bank (risk, portfolio, derivatives, Vietnam "
        "market rules and more) on up to four problems each from the held-out input partition, "
        "in both languages, except the fixed-question concept items. Same generators as the "
        "training bank, inputs no training recipe draws: it measures generalisation across "
        "inputs within the bank's families, not across problem types.",
        homepage="https://github.com/0xharryriddle/VietQuant",
        tags=("builtin", "vietnam", "quant", "answer-key", "held-out"),
    ),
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
        metric=_METRIC + " (scorer policy answer/1, as published)",
        scorer="answer",
        description="The published 316 items, kept to rerun earlier results. Quant seeds are "
        "held out from the training recipes but 4 of the 136 quant items repeat a training "
        "problem; use vietquant-evalbench-v2 for new comparisons.",
        homepage="https://github.com/0xharryriddle/VietQuant",
        tags=("builtin", "vietnam", "quant", "answer-key", "legacy"),
    ),
    BenchmarkSpec(
        id=_BANK,
        title="VietQuant exercise bank, held-out seeds (v1)",
        domain="quant",
        family="numeric_qa",
        tier="core",
        languages=("vi", "en"),
        license="Apache-2.0",
        paper="",
        year=2026,
        sources=(),
        eval_split="test",
        metric=_METRIC,
        scorer="answer",
        description="Every generator of the exercise bank on four seeds each from a held-out "
        "range. The questions follow the installed bank, so earlier results compare only when "
        "their items_sha256 is equal. The seeds are held out, the problems are not: "
        "generators with a small input space repeat training problems (80 of 596 items for the "
        "published fine-tuning recipe). Use vietquant-bank-heldout-v2 for new comparisons.",
        homepage="https://github.com/0xharryriddle/VietQuant",
        tags=("builtin", "vietnam", "quant", "answer-key", "legacy"),
    ),
)

ADAPTERS: dict[str, Callable[[Path, str], Iterable[EvalItem]]] = {
    _EVALBENCH_2: _evalbench_2,
    _BANK_2: _bank_2,
    _EVALBENCH: _evalbench,
    _BANK: _bank,
}
