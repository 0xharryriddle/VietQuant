"""The recipe catalogue: structure, bilingual quality, planner agreement, docs and runs."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest
from recipes_support import check_recipe, slice_of

from vietquant import layers
from vietquant.ask import AskError, plan_question
from vietquant.ask.intents import INTENTS, parse_question
from vietquant.plugins import PluginError
from vietquant.recipes import (
    CATEGORIES,
    RECIPES,
    Recipe,
    get_recipe,
    list_recipes,
    recipes,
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


def test_a_market_must_be_registered_and_recipes_run_refuses_one_it_ignores(capsys):
    from vietquant.cli.main import main

    sma = get_recipe("sma-20-50")
    with pytest.raises(AskError, match="unknown market 'us.nyse'"):
        sma.plan(lang="en", seed=7, data={"market": "us.nyse"})
    with pytest.raises(AskError, match="unknown market 'us.nyse'"):
        run_recipe("sma-20-50", data={"market": "us.nyse"})
    planned = sma.plan(lang="en", seed=7, data={"market": "us.equity"})
    assert planned.steps[0][1]["market"] == "us.equity"
    # a calendar analysis of synthetic bars applies no market rules, so a market changes nothing
    january = get_recipe("january-effect")
    assert not january.uses_market() and sma.uses_market()
    # planning, asking and replaying old cards keep a valid market that changes nothing
    assert january.plan(lang="en", seed=7, options={"market": "vn.hose"}).data.market == "vn.hose"
    assert plan_question(january.question["en"], market="us.equity").recipe == "january-effect"
    weekday = plan_question("Does the day of the week matter for returns?", market="vn.hose")
    assert weekday.data.market == "vn.hose"
    # only the recipes run command refuses it instead of recording a market that changed nothing
    assert main(["recipes", "run", "january-effect", "--market", "vn.hose"]) == 2
    assert "january-effect gives the same steps for every market" in capsys.readouterr().err
    assert main(["recipes", "run", "january-effect", "--market", "us.nyse"]) == 2
    assert "unknown market 'us.nyse'" in capsys.readouterr().err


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


def _plugged_recipe() -> Recipe:
    return replace(
        get_recipe("january-effect"),
        id="plugged-january",
        title={"vi": "Tháng 1 (cắm thêm)", "en": "January (plugged in)"},
        question={
            "vi": "Tháng 1 có khác các tháng còn lại không, theo công thức cắm thêm?",
            "en": "Is January different from the other months, by the plugged-in recipe?",
        },
    )


def test_recipes_slot_lists_exactly_the_catalogue(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(layers, "_session", {})
    registry = layers.slot("recipes")
    assert registry is recipes and registry.slot == "recipes"
    assert registry.names() == sorted(r.id for r in RECIPES)
    assert registry.get("january-effect") is get_recipe("january-effect")


def test_plugged_in_recipe_is_listed_asked_and_run(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(layers, "_session", {})
    recipe = _plugged_recipe()
    layers.plug("recipes", recipe.id, recipe)
    try:
        assert get_recipe(recipe.id) is recipe
        assert list_recipes() == (*RECIPES, recipe)
        assert recipe in list_recipes("seasonality")
        assert plan_question(recipe.question["en"]).recipe == recipe.id
        card = check_recipe(recipe.id)
        assert card.title.endswith(recipe.title["en"]) and "Synthetic" in card.title
    finally:
        layers.unplug("recipes", recipe.id)
    assert list_recipes() == RECIPES
    with pytest.raises(AskError, match="unknown recipe 'plugged-january'"):
        get_recipe(recipe.id)


def test_switched_off_recipe_disappears(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.disable("recipes", "january-effect")
    try:
        with pytest.raises(AskError, match="switched off"):
            get_recipe("january-effect")
        with pytest.raises(AskError, match="switched off"):
            run_recipe("january-effect")
        listed = list_recipes()
        assert len(listed) == len(RECIPES) - 1
        assert "january-effect" not in {r.id for r in listed}
        assert plan_question(RECIPES[0].question["en"]).recipe != "january-effect"
    finally:
        layers.enable("recipes", "january-effect")
    assert get_recipe("january-effect") is RECIPES[0] and list_recipes() == RECIPES


def test_recipes_slot_refuses_what_is_not_a_recipe(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(layers, "_session", {})
    with pytest.raises(PluginError, match="is not a vietquant.recipes.Recipe"):
        layers.plug("recipes", "not-a-recipe", {"id": "not-a-recipe"})
    with pytest.raises(PluginError, match="is not a vietquant.recipes.Recipe"):
        layers.plug("recipes", "one-language", replace(_plugged_recipe(), question={"en": "?"}))
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("recipes", "january-effect", _plugged_recipe())
    layers.plug("recipes", "other-name", _plugged_recipe())
    try:
        with pytest.raises(AskError, match="registered with another id"):
            get_recipe("other-name")
    finally:
        layers.unplug("recipes", "other-name")
