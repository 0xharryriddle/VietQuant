"""Badge rules: each rule is tested to pass and to fail, and the SVG is well-formed."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pytest
from registry_support import make_card

from vietquant.card.badge import (
    LEVELS,
    RULES,
    badge_svg,
    evaluate,
    independent_reproductions,
    is_strategy_card,
    rules_markdown,
)

ROOT = Path(__file__).resolve().parent.parent


def evidence(**over):
    base = dict(make_card().evidence)
    base.update(over)
    return {k: v for k, v in base.items() if v != "__drop__"}


def failed(card, level="verified", **kwargs):
    return [r.split(":")[0] for r in evaluate(card, **kwargs)[level].reasons]


def repro(card, by, **over):
    rec = {
        "card_id": card.id,
        "by": by,
        "at": "2026-12-02",
        "method": "custom",
        "command": "vietquant recipes run x",
        "expected_result_sha256": card.result_sha256,
        "got_result_sha256": card.result_sha256,
        "match": True,
    }
    rec.update(over)
    return rec


def test_complete_strategy_card_is_verified():
    badges = evaluate(make_card())
    assert badges["verified"].earned and badges["verified"].reasons == ()
    assert not badges["reproduced"].earned and not badges["lockbox"].earned


def test_every_rule_has_a_level_a_requirement_and_a_vietnamese_text():
    assert {r.level for r in RULES} == set(LEVELS)
    assert len({r.id for r in RULES}) == len(RULES)
    assert all(r.text and r.text_vi and r.text_vi != r.text for r in RULES)


def test_sealed_rule_rejects_unsealed_and_tampered_cards():
    card = make_card()
    assert failed(replace(card, card_sha256="")) == ["sealed"]
    assert failed(replace(card, claim="Sharpe 9.99 over 1,260 bars.")) == ["sealed"]
    assert failed(replace(card, limits=("Other limits.",))) == ["sealed"]  # card hash only
    assert "sealed_repro" in failed(replace(card, card_sha256=""), "reproduced")


def test_trials_rule():
    assert failed(make_card(evidence=evidence(trials="__drop__"))) == ["trials"]
    assert failed(make_card(evidence=evidence(trials={"n": 0, "budget": None}))) == ["trials"]
    assert failed(make_card(evidence=evidence(trials={"n": True, "budget": None}))) == ["trials"]
    assert failed(make_card(evidence=evidence(trials={"n": 3, "budget": "many"}))) == ["trials"]
    assert failed(make_card(evidence=evidence(trials={"n": 1, "budget": None}))) == []


def test_trials_are_required_of_a_strategy_card_only():
    descriptive = make_card(kind="recipe", evidence=evidence(trials="__drop__"))
    assert not is_strategy_card(descriptive)
    assert failed(descriptive) == []
    assert evaluate(descriptive)["verified"].earned
    flagged = make_card(kind="recipe", evidence=evidence(trials="__drop__", strategy=True))
    assert failed(flagged) == ["trials"]


@pytest.mark.parametrize(
    "over",
    [
        {"deflated_sharpe": None},
        {"pbo": None},
        {"deflated_sharpe": 1.2},
        {"pbo": -0.1},
        {"pbo": True},
        {"deflated_sharpe": "0.4"},
        {"deflated_sharpe": float("nan")},
    ],
)
def test_strategy_card_needs_probabilities_for_dsr_and_pbo(over):
    assert failed(make_card(evidence=evidence(**over))) == ["dsr_pbo"]


def test_dsr_and_pbo_are_not_required_of_a_card_that_tests_no_strategy():
    ev = evidence(deflated_sharpe=None, pbo=None, lookahead_audit="not_run")
    assert failed(make_card(kind="fund", evidence=ev)) == []
    assert failed(make_card(kind="fund", evidence={**ev, "strategy": True})) == [
        "dsr_pbo",
        "lookahead",
    ]
    assert is_strategy_card(make_card(kind="study")) and not is_strategy_card(
        make_card(kind="fund")
    )


@pytest.mark.parametrize("state", ["fail", "not_run", None, "PASS"])
def test_lookahead_audit_must_pass_for_a_strategy(state):
    assert failed(make_card(evidence=evidence(lookahead_audit=state))) == ["lookahead"]


def test_limits_rule():
    assert failed(make_card(limits=())) == ["limits"]
    assert failed(make_card(limits=("  ", ""))) == ["limits"]


def test_advice_rule_covers_title_claim_and_limits_in_both_languages():
    assert failed(make_card(claim="Buy now: Sharpe 0.9 over 1,260 bars.")) == ["no_advice"]
    assert failed(make_card(limits=("Guaranteed to work.",))) == ["no_advice"]
    assert failed(make_card(title="Strong buy crossover")) == ["no_advice"]
    vi = make_card(lang="vi", claim="Mua ngay vì Sharpe cao.", limits=("Dữ liệu tổng hợp.",))
    assert failed(vi) == ["no_advice"]


def test_reproduce_command_rule():
    for command in ("", "   ", None, "python run.py"):
        prov = {**make_card().provenance, "command": command}
        assert failed(make_card(provenance=prov)) == ["command"], command


def test_reproduced_needs_an_independent_matching_reproduction():
    card = make_card()
    assert failed(card, "reproduced") == ["reproductions"]
    ok = [repro(card, "bob")]
    assert failed(card, "reproduced", reproductions=ok, added_by="alice") == []
    # the author's own rerun is not independent
    assert failed(card, "reproduced", reproductions=[repro(card, "alice")], added_by="alice")
    # a mismatch is recorded but does not count
    bad = [repro(card, "bob", got_result_sha256="0" * 64, match=False)]
    assert failed(card, "reproduced", reproductions=bad, added_by="alice")
    # a record whose hashes disagree with the card does not count even if it says match
    lie = [repro(card, "bob", expected_result_sha256="1" * 64, got_result_sha256="1" * 64)]
    assert failed(card, "reproduced", reproductions=lie, added_by="alice")
    assert failed(card, "reproduced", reproductions=[repro(card, "")], added_by="alice")


def test_independent_reproductions_count_each_reproducer_once():
    card = make_card()
    recs = [repro(card, "bob"), repro(card, "bob"), repro(card, "carol"), repro(card, "alice")]
    found = independent_reproductions(card, recs, added_by="alice")
    assert [r["by"] for r in found] == ["bob", "carol"]


def test_lockbox_rule():
    card = make_card(evidence=evidence(lockbox="opened"))
    assert evaluate(card)["lockbox"].earned
    assert failed(make_card(), "lockbox") == ["lockbox_opened"]
    assert failed(make_card(evidence=evidence(lockbox="sealed")), "lockbox") == ["lockbox_opened"]
    no_hash = make_card(
        evidence=evidence(lockbox="opened"), provenance={"command": "vietquant ask x"}
    )
    assert failed(no_hash, "lockbox") == ["lockbox_opened"]


def test_lockbox_reason_never_prints_a_python_none():
    for state in (None, "not_used"):
        reason = evaluate(make_card(evidence=evidence(lockbox=state)))["lockbox"].reasons[0]
        assert reason == "lockbox_opened: No lockbox was used for this card."
    sealed = evaluate(make_card(evidence=evidence(lockbox="sealed")))["lockbox"].reasons[0]
    assert "lockbox is sealed;" in sealed and "'" not in sealed.split(";")[0]
    audit = evaluate(make_card(evidence=evidence(lookahead_audit=None)))["verified"].reasons[0]
    assert "None" not in audit and "missing" in audit


def test_levels_are_independent_of_each_other():
    card = make_card(evidence=evidence(lockbox="opened"), limits=())
    badges = evaluate(card)
    assert not badges["verified"].earned and badges["lockbox"].earned


# ------------------------------------------------------------------------------------- SVG


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("earned", [True, False])
@pytest.mark.parametrize("lang", ["en", "vi"])
def test_svg_is_well_formed_and_states_the_status_in_words(level, earned, lang):
    svg = badge_svg(level, earned=earned, lang=lang)
    root = ET.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert root.get("role") == "img" and root.get("aria-label", "").startswith("VietQuant: ")
    texts = [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")]
    assert texts[0] == "VietQuant"
    label = root.get("aria-label")
    assert label == f"VietQuant: {texts[1]}"
    assert int(root.get("width")) > 60 and int(root.get("height")) == 22
    assert svg == badge_svg(level, earned=earned, lang=lang)  # deterministic


def test_svg_earned_and_not_earned_differ_by_words_and_shape_not_colour_alone():
    on, off = badge_svg("verified"), badge_svg("verified", earned=False)
    assert "not verified" in off and "not verified" not in on
    assert "<path" in on and "<path" not in off  # the check mark
    assert re.search(r">verified<", on)
    assert "đã xác minh" in badge_svg("verified", lang="vi")
    assert "chưa tái lập" in badge_svg("reproduced", earned=False, lang="vi")


def test_svg_rejects_unknown_level_and_language():
    with pytest.raises(ValueError, match="level"):
        badge_svg("gold")
    with pytest.raises(ValueError, match="lang"):
        badge_svg("verified", lang="fr")


# ---------------------------------------------------------------------------- the docs match


def test_docs_badges_embeds_the_generated_rule_table():
    text = (ROOT / "docs" / "badges.md").read_text(encoding="utf-8")
    match = re.search(r"<!-- rules:start -->\n(.*?)<!-- rules:end -->", text, re.DOTALL)
    assert match is not None
    assert match.group(1) == rules_markdown()
    for rule in RULES:
        assert f"`{rule.id}`" in match.group(1)
