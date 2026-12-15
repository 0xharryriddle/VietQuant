"""Evalbench ``quant`` items: generators of the exercise bank on a held-out seed range."""

from __future__ import annotations

from vietquant.evalbench._common import item_id
from vietquant.evalbench.tasks import (
    EVAL_SEED_BASE,
    QUANT_GENERATORS,
    QUANT_SEEDS_PER_GENERATOR,
    Item,
)
from vietquant.training.records import LANGS
from vietquant.training.tasks import generate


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
