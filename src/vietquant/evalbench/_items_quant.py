"""Evalbench ``quant`` items: generators of the exercise bank on held-out problems.

``v1`` (:func:`build_items`) takes two seeds of a held-out seed range per generator; ``v2``
(:func:`build_heldout_items`) takes the first two problems of the held-out input partition found
from that range, which no training recipe can draw.
"""

from __future__ import annotations

from vietquant.evalbench._common import item_id
from vietquant.evalbench.tasks import (
    EVAL_SEED_BASE,
    QUANT_GENERATORS,
    QUANT_SEEDS_PER_GENERATOR,
    Item,
)
from vietquant.training.records import LANGS
from vietquant.training.tasks import generate, generate_heldout


def build_items() -> list[Item]:
    items: list[Item] = []
    for name in QUANT_GENERATORS:
        for k in range(QUANT_SEEDS_PER_GENERATOR):
            seed = EVAL_SEED_BASE + k
            for lang in LANGS:
                example = generate(name, seed=seed, lang=lang)
                group = f"quant:{name}:{seed}"
                items.append(
                    Item(
                        id=item_id("quant", group, lang),
                        category="quant",
                        lang=lang,
                        prompt=example.prompt,
                        system=example.system,
                        answer=example.answer,
                        group=group,
                        source=str(example.meta["oracle"]),
                        meta={
                            "generator": name,
                            "domain": example.domain,
                            "difficulty": example.difficulty,
                            "seed": seed,
                        },
                    )
                )
    return items


def build_heldout_items() -> list[Item]:
    """The ``v2`` quant items: per generator, the first :data:`QUANT_SEEDS_PER_GENERATOR` problems
    of the held-out partition found from :data:`EVAL_SEED_BASE` on, in both languages."""
    items: list[Item] = []
    for name in QUANT_GENERATORS:
        examples = generate_heldout(
            name, count=QUANT_SEEDS_PER_GENERATOR, base_seed=EVAL_SEED_BASE, langs=LANGS
        )
        for example in examples:
            digest = example.meta["input_digest"]
            group = f"quant:{name}:{digest[:16]}"
            items.append(
                Item(
                    id=item_id("quant", group, example.lang),
                    category="quant",
                    lang=example.lang,
                    prompt=example.prompt,
                    system=example.system,
                    answer=example.answer,
                    group=group,
                    source=str(example.meta["oracle"]),
                    meta={
                        "generator": name,
                        "family": name,
                        "bank_families": [name],
                        "input_digest": digest,
                        "domain": example.domain,
                        "difficulty": example.difficulty,
                        "seed": example.meta["seed"],
                    },
                )
            )
    return items
