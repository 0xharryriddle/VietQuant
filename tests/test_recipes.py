"""The recipe catalogue: structure, bilingual quality, planner agreement, docs and runs."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pytest
from recipes_support import check_recipe, slice_of

from vietquant.ask import AskError, plan_question
from vietquant.ask.intents import INTENTS, parse_question
from vietquant.recipes import (
    CATEGORIES,
    RECIPES,
    get_recipe,
    list_recipes,
    recipes_table,
    run_recipe,
)

DOC = Path(__file__).resolve().parents[1] / "docs" / "recipes.md"


def test_catalogue_has_at_least_fifty_distinct_well_formed_recipes():
    assert len(RECIPES) >= 50
    assert len({r.id for r in RECIPES}) == len(RECIPES)
    for lang in ("vi", "en"):
        assert len({r.question[lang] for r in RECIPES}) == len(RECIPES)
    for r in RECIPES:
        assert re.fullmatch(r"[a-z0-9][a-z0-9-]*", r.id)
        assert r.category in CATEGORIES and r.intent in INTENTS and r.intent != "advice"
        for text in (*r.title.values(), *r.question.values()):
            assert text and text == unicodedata.normalize("NFC", text) and text == text.strip()
        assert r.question["vi"].endswith("?") and r.question["en"].endswith("?")
        # Vietnamese text carries real diacritics, not stripped ASCII
        assert re.search(r"[ăâđêôơưáàảãạéèẻẽẹíìỉĩịóòỏõọúùủũụýỳỷỹỵ]", r.question["vi"], re.I)


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda r: r.id)
def test_recipe_questions_parse_to_their_intent_in_both_languages(recipe):
    for lang in ("en", "vi"):
        parsed = parse_question(recipe.question[lang])
        assert parsed is not None, (recipe.id, lang)
        assert parsed.intent == recipe.intent, (recipe.id, lang)
        plan = plan_question(recipe.question[lang])
        assert plan.recipe == recipe.id and plan.lang == lang


def test_recipe_parameters_match_what_the_planner_extracts():
    for r in RECIPES:
        parsed = parse_question(r.question["en"])
        for key, value in r.params.items():
            if key in ("named",) or key not in parsed.params:
                continue
            assert parsed.params[key] == value, (r.id, key)


def test_lookup_listing_and_unknown_ids():
    assert get_recipe("january-effect").intent == "seasonality"
    assert {r.category for r in list_recipes("vietnam")} == {"vietnam"}
    assert list_recipes() == RECIPES
    with pytest.raises(AskError, match="unknown recipe 'sma'.*sma-20-50"):
        get_recipe("sma")
    with pytest.raises(AskError, match="unknown category"):
        list_recipes("astrology")
    with pytest.raises(AskError, match="lang"):
        run_recipe("january-effect", lang="de")


def test_docs_table_matches_the_catalogue():
    text = DOC.read_text(encoding="utf-8")
    assert recipes_table() in text, "regenerate the table in docs/recipes.md from recipes_table()"
    assert text.count("| `") == len(RECIPES)


def test_vietnamese_cards_use_vietnamese_text():
    card = check_recipe("vn-limit-up-continuation", "vi")
    assert "kịch trần" in card.claim and card.lang == "vi"
    assert check_recipe("us-settlement-rule", "vi").claim.startswith("Theo hồ sơ quy định")


@pytest.mark.parametrize("recipe_id", slice_of(0))
def test_recipes_run_part_a(recipe_id: str):
    check_recipe(recipe_id)
