"""Recipes: classic research questions that run through the ask engine in seconds.

``RECIPES`` is the catalogue (bilingual titles and questions, a category and default data) and
``recipes`` the registry behind it, which also holds plugged-in recipes (slot ``recipes``);
``run_recipe(id)`` plans and runs one on seeded synthetic data and returns the
:class:`~vietquant.ask.AskResult` whose card is sealed and reproducible.  See ``docs/recipes.md``.
"""

from __future__ import annotations

from typing import Any

from vietquant.plugins import PluginError, Registry
from vietquant.recipes.catalog import CATALOG
from vietquant.recipes.model import Recipe

__all__ = [
    "CATEGORIES",
    "RECIPES",
    "Recipe",
    "get_recipe",
    "list_recipes",
    "recipes",
    "recipes_table",
    "run_recipe",
]

RECIPES: tuple[Recipe, ...] = CATALOG
_BY_ID = {r.id: r for r in RECIPES}
CATEGORIES: tuple[str, ...] = tuple(dict.fromkeys(r.category for r in RECIPES))

if len(_BY_ID) != len(RECIPES):  # pragma: no cover - guards the catalogue at import time
    raise RuntimeError("duplicate recipe id in the catalogue")


def _is_recipe(value: object) -> bool:
    return (
        isinstance(value, Recipe)
        and isinstance(value.title, dict)
        and isinstance(value.question, dict)
        and {"vi", "en"} <= value.title.keys()
        and {"vi", "en"} <= value.question.keys()
    )


recipes: Registry[Recipe] = Registry(
    "recipe",
    "vietquant.recipes",
    _is_recipe,
    "a vietquant.recipes.Recipe(id, category, title, question, intent, params, data) whose id "
    "is the registered name, with 'vi' and 'en' texts in title and question and an intent of "
    "vietquant.ask.intents.INTENTS",
    lambda: _BY_ID,
    usage="get_recipe(N), run_recipe(N); `vietquant recipes show|run N`; MCP recipe_run id=N",
    name_pattern=r"[a-z0-9][a-z0-9-]{0,63}",
)


def _plugged(name: str) -> Recipe:
    from vietquant.ask.plan import AskError

    try:
        recipe = recipes.get(name)
    except PluginError as exc:
        raise AskError(str(exc)) from None
    if recipe.id != name:
        raise AskError(f"recipe {name!r} is registered with another id ({recipe.id!r})")
    return recipe


def get_recipe(recipe_id: str) -> Recipe:
    """The recipe with ``recipe_id`` (built-in or plugged in); the error lists close ids."""
    from vietquant.ask.plan import AskError

    if isinstance(recipe_id, str) and recipe_id in recipes.known():
        return _plugged(recipe_id)
    close = [r.id for r in list_recipes() if recipe_id and (recipe_id in r.id or r.id in recipe_id)]
    hint = f" (did you mean {', '.join(close[:5])}?)" if close else ""
    raise AskError(f"unknown recipe {recipe_id!r}{hint}; list them with `vietquant recipes list`")


def list_recipes(category: str | None = None) -> tuple[Recipe, ...]:
    """All recipes, or those of one ``category``: the catalogue in its order, then plugged-in
    recipes by id.  Recipes that are switched off are left out."""
    names = set(recipes.names())
    extra = sorted(names - _BY_ID.keys())
    if len(names) == len(_BY_ID) and not extra:
        rows = RECIPES
    else:
        rows = (*(r for r in RECIPES if r.id in names), *(_plugged(name) for name in extra))
    if category is None:
        return rows
    categories = tuple(dict.fromkeys((*CATEGORIES, *(r.category for r in rows))))
    if category not in categories:
        from vietquant.ask.plan import AskError

        raise AskError(f"unknown category {category!r}; choose from {', '.join(categories)}")
    return tuple(r for r in rows if r.category == category)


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
