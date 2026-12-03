"""Shared checks for the recipe run tests (split over files to keep each one fast)."""

from __future__ import annotations

from vietquant.card import verify_card
from vietquant.recipes import RECIPES, run_recipe
from vietquant.studio.textcheck import compliance_issues

EVIDENCE = {"trials", "deflated_sharpe", "pbo", "lookahead_audit", "lockbox", "findings", "n_obs"}
VERDICTS = {"supported", "not_supported", "inconclusive", "descriptive"}


def slice_of(index: int, parts: int = 3):
    return [r.id for r in RECIPES][index::parts]


def check_recipe(recipe_id: str, lang: str = "en"):
    result = run_recipe(recipe_id, lang=lang)
    card = result.card
    assert verify_card(card) == [], recipe_id
    assert card.kind == "recipe" and card.lang == lang and f"recipe:{recipe_id}" in card.tags
    assert card.verdict in VERDICTS
    assert EVIDENCE <= set(card.evidence)
    assert card.evidence["lockbox"] == "not_used"
    assert compliance_issues(card.claim, lang) == []
    assert 0 < len(card.claim) <= 600 and card.question and card.hypothesis
    assert card.provenance["command"] == f"vietquant recipes run {recipe_id} --lang {lang} --seed 7"
    assert len(card.headline) <= 4
    if card.verdict != "descriptive":
        assert card.evidence["rejection_rule"]
    return card
