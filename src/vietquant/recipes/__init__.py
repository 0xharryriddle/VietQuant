"""Recipes: classic research questions that run through the ask engine in seconds.

``RECIPES`` is the catalogue (bilingual titles and questions, a category and default data);
``run_recipe(id)`` plans and runs one on seeded synthetic data and returns the
:class:`~vietquant.ask.AskResult` whose card is sealed and reproducible.  See ``docs/recipes.md``.
"""

from __future__ import annotations

from typing import Any

from vietquant.recipes.catalog import CATALOG
from vietquant.recipes.model import Recipe

__all__ = [
    "CATEGORIES",
    "RECIPES",
    "Recipe",
    "get_recipe",
    "list_recipes",
    "recipes_table",
    "run_recipe",
]

RECIPES: tuple[Recipe, ...] = CATALOG
_BY_ID = {r.id: r for r in RECIPES}
CATEGORIES: tuple[str, ...] = tuple(dict.fromkeys(r.category for r in RECIPES))

if len(_BY_ID) != len(RECIPES):  # pragma: no cover - guards the catalogue at import time
    raise RuntimeError("duplicate recipe id in the catalogue")


def get_recipe(recipe_id: str) -> Recipe:
    """The recipe with ``recipe_id``; the error lists close ids."""
    from vietquant.ask.plan import AskError

    try:
        return _BY_ID[recipe_id]
    except KeyError:
        close = [i for i in _BY_ID if recipe_id and (recipe_id in i or i in recipe_id)][:5]
        hint = f" (did you mean {', '.join(close)}?)" if close else ""
        raise AskError(
            f"unknown recipe {recipe_id!r}{hint}; list them with `vietquant recipes list`"
        ) from None


def list_recipes(category: str | None = None) -> tuple[Recipe, ...]:
    """All recipes, or those of one ``category``."""
    if category is None:
        return RECIPES
    if category not in CATEGORIES:
        from vietquant.ask.plan import AskError

        raise AskError(f"unknown category {category!r}; choose from {', '.join(CATEGORIES)}")
    return tuple(r for r in RECIPES if r.category == category)


def run_recipe(
    recipe_id: str,
    *,
    lang: str = "en",
    seed: int = 7,
    data: dict[str, Any] | None = None,
    study_dir: Any = None,
    max_trials: int | None = None,
    roots: Any = (),
) -> Any:
    """Run one recipe end to end; ``data`` overrides its synthetic-data hints (e.g. ``days``)."""
    from vietquant.ask.run import run_plan

    recipe = get_recipe(recipe_id)
    plan = recipe.plan(lang=lang, seed=seed, data=data, max_trials=max_trials)
    if data:
        plan = _with_options(plan, data)
    return run_plan(plan, study_dir=study_dir, roots=roots)


def _with_options(plan: Any, data: dict[str, Any]) -> Any:
    from dataclasses import replace

    options = dict(plan.options)
    for key in ("days", "market", "pack"):
        if key in data:
            options[key] = data[key]
    return replace(plan, options=options)


def recipes_table() -> str:
    """The Markdown table of ``docs/recipes.md`` (one row per recipe, both languages)."""
    rows = [
        "| ID | Category | Question (English) | Câu hỏi (Tiếng Việt) |",
        "| --- | --- | --- | --- |",
    ]
    for r in RECIPES:
        rows.append(f"| `{r.id}` | {r.category} | {r.question['en']} | {r.question['vi']} |")
    return "\n".join(rows) + "\n"
