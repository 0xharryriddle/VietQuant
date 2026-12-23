"""Badge rules: each rule is tested to pass and to fail, the policies stay apart, the report keeps
integrity, replay support, the claim check and the lockbox apart, and the SVG is well-formed."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pytest
from registry_support import make_card

from vietquant.card import Metric, ResearchCard
from vietquant.card.badge import (
    LEGACY_POLICY,
    LEGACY_RULES,
    LEVELS,
    POLICY,
    RULES,
    assess,
    badge_svg,
    evaluate,
    independent_reproductions,
    is_strategy_card,
    rules_for,
    rules_markdown,
)

ROOT = Path(__file__).resolve().parent.parent


def evidence(**over):
    base = dict(make_card().evidence)
    base.update(over)
    return {k: v for k, v in base.items() if v != "__drop__"}


def failed(card, level="verified", **kwargs):
    return [r.split(":")[0] for r in evaluate(card, **kwargs)[level].reasons]


def p01(**over):
    """The review's probe P01: NAV 100 -> 80 is a return of (80 - 100) / 100 = -20%, yet the
    claim says it grew by 20 percent; DSR .01, PBO .99, an opened lockbox and a command that
    does not exist."""
    fields = {
        "kind": "backtest",
        "title": "Arithmetic",
        "question": "Did NAV grow?",
        "claim": "NAV increased by 20 percent.",
        "verdict": "supported",
        "metrics": (Metric("net", "Net return", -0.2, "pct"),),
        "limits": ("Simulation only",),
        "evidence": {
            "trials": {"n": 2, "budget": 1},
            "pbo": 0.99,
            "deflated_sharpe": 0.01,
            "lookahead_audit": "pass",
            "lockbox": "opened",
        },
        "provenance": {"command": "vietquant imaginary", "config_hash": "x"},
    }
    fields.update(over)
    return ResearchCard(**fields).sealed()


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


@pytest.mark.parametrize("rules", [RULES, LEGACY_RULES])
def test_every_rule_has_a_level_a_requirement_and_a_vietnamese_text(rules):
    assert {r.level for r in rules} == set(LEVELS)
    assert len({r.id for r in rules}) == len(rules)
    assert all(r.text and r.text_vi and r.text_vi != r.text for r in rules)


def test_policies_are_named_and_an_unknown_one_is_refused():
    assert rules_for() is RULES and rules_for(POLICY) is RULES
    assert rules_for(LEGACY_POLICY) is LEGACY_RULES
    with pytest.raises(ValueError, match="badge policy"):
        evaluate(make_card(), policy="vietquant.badges/0")


def test_sealed_rule_rejects_unsealed_and_tampered_cards():
    card = make_card()
    assert failed(replace(card, card_sha256="")) == ["sealed"]
    assert failed(replace(card, claim="The crossover beat the benchmark.")) == ["sealed"]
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


@pytest.mark.parametrize("state", ["fail", "inconclusive", "not_run", None, "PASS"])
def test_lookahead_audit_must_pass_for_a_strategy(state):
    assert failed(make_card(evidence=evidence(lookahead_audit=state))) == ["lookahead"]


def test_empty_lookahead_pass_is_not_validated_by_resealing():
    ev = evidence(
        lookahead_audit="pass", lookahead_checked=0, lookahead_candidates=91, lookahead_scope="none"
    )
    assert failed(make_card(evidence=ev)) == ["evidence_consistent"]


def test_limits_rule():
    assert failed(make_card(limits=())) == ["limits"]
    assert failed(make_card(limits=("  ", ""))) == ["limits"]


def test_advice_rule_covers_title_claim_and_limits_in_both_languages():
    assert failed(make_card(claim="Buy now: Sharpe 0.72 over 1,260 bars.")) == ["no_advice"]
    assert failed(make_card(limits=("Guaranteed to work.",))) == ["no_advice"]
    assert failed(make_card(title="Strong buy crossover")) == ["no_advice"]
    vi = make_card(lang="vi", claim="Mua ngay vì Sharpe cao.", limits=("Dữ liệu tổng hợp.",))
    assert failed(vi) == ["no_advice"]


@pytest.mark.parametrize(
    "command",
    [
        "",
        "   ",
        None,
        "python run.py",
        "vietquant imaginary",
        "vietquant evalbench run openai --model m",
        "vietquant ask 'q' --data /etc/passwd",
        "vietquant ask 'unterminated",
        "vietquant recipes run x; rm -rf /",
    ],
)
def test_replay_command_rule_parses_the_command_and_refuses_what_it_cannot_replay(command):
    prov = {**make_card().provenance, "command": command}
    assert failed(make_card(provenance=prov)) == ["replay_command"], command


@pytest.mark.parametrize(
    "command",
    [
        "vietquant recipes run january-effect --lang en --seed 0",
        "vietquant ask 'Is there a January effect?' --lang en --seed 7 --days 1260",
        "vietquant lab backtest cfg.json --lang vi",
        "vietquant fund demo --seed 3",
        "vietquant quickstart --lang vi",
    ],
)
def test_replay_command_rule_accepts_the_commands_card_reproduce_reruns(command):
    prov = {**make_card().provenance, "command": command}
    assert failed(make_card(provenance=prov)) == []


def test_the_legacy_command_rule_only_looked_for_the_word_vietquant():
    for command in ("vietquant imaginary", "echo vietquant"):
        card = make_card(provenance={**make_card().provenance, "command": command})
        assert failed(card, policy=LEGACY_POLICY) == [], command
    for command in ("", None, "python run.py"):
        card = make_card(provenance={**make_card().provenance, "command": command})
        assert failed(card, policy=LEGACY_POLICY) == ["command"], command


def test_a_claim_that_contradicts_its_own_figures_is_not_checked_off():
    # the claim writes the Sharpe metric (0.72 for seed 7) with another value, sign or unit
    for claim in ("Sharpe 0.27 over 1,260 bars.", "Sharpe −0.72 over 1,260 bars.",
                  "Sharpe 72% over 1,260 bars."):  # fmt: skip
        reasons = evaluate(make_card(claim=claim))["verified"].reasons
        assert [r.split(":")[0] for r in reasons] == ["claim_consistent"], claim
        assert "metric sharpe" in reasons[0]
        assert evaluate(make_card(claim=claim), policy=LEGACY_POLICY)["verified"].earned
    verdict = make_card(claim="Sharpe 0.72, so the hypothesis is supported.")
    assert failed(verdict) == ["claim_consistent"]  # the card's verdict is inconclusive


def test_probe_p01_is_not_read_as_a_checked_claim_or_a_replayable_card():
    card = p01()
    badges = evaluate(card)
    assert not any(badge.earned for badge in badges.values())
    # an unknown command, and 2 trials counted against a budget of 1
    assert failed(card) == ["replay_command", "evidence_consistent"]
    assert "consistent_lockbox" in failed(card, "lockbox")
    report = assess(card)
    assert report.integrity == "sealed" and not report.replay_supported
    assert "cannot be reproduced" in report.replay_problem
    assert report.claim.status == "unchecked" and not report.claim.checked
    assert report.evidence_contradictions and report.contradicted
    assert report.to_dict()["prose_unchecked"] is True
    assert report.lockbox == "opened" and report.to_dict()["lockbox"]["self_reported"] is True
    # the same card under the legacy policy: what the review observed
    legacy = evaluate(card, policy=LEGACY_POLICY)
    assert legacy["verified"].earned and legacy["lockbox"].earned


@pytest.mark.parametrize(
    ("trials", "unmet"),
    [
        ({"n": 13, "budget": 12}, ["evidence_consistent"]),  # 13 > 12
        ({"n": 12, "budget": 12}, []),  # at the budget
        ({"n": 12, "budget": None}, []),  # no budget: nothing to compare
        ({"n": 1, "budget": 0}, ["evidence_consistent"]),  # a trial run on a budget of none
    ],
)
def test_more_trials_than_the_budget_is_a_contradiction(trials, unmet):
    assert failed(make_card(evidence=evidence(trials=trials))) == unmet
    # the legacy policy never compared them
    assert failed(make_card(evidence=evidence(trials=trials)), policy=LEGACY_POLICY) == []


@pytest.mark.parametrize(
    ("verdict", "eligibility", "unmet"),
    [
        ("supported", "blocked", ["evidence_consistent"]),
        ("supported", "limited", []),
        ("supported", "eligible_within_record", []),
        ("not_supported", "blocked", []),
        ("supported", "__drop__", []),  # no eligibility recorded: not checked
    ],
)
def test_a_supported_verdict_with_blocked_eligibility_is_a_contradiction(
    verdict, eligibility, unmet
):
    card = make_card(verdict=verdict, evidence=evidence(eligibility=eligibility))
    assert failed(card) == unmet
    reasons = evaluate(card)["verified"].reasons
    assert all("eligibility is blocked" in r for r in reasons)


def test_a_self_contradicting_card_earns_no_badge_even_when_reproduced():
    # the Sharpe metric of seed 7 is 0.72; a claim that writes 0.27 contradicts it
    card = make_card(claim="Sharpe 0.27 over 1,260 bars.", evidence=evidence(lockbox="opened"))
    badges = evaluate(card, reproductions=[repro(card, "bob")], added_by="alice")
    assert not any(badge.earned for badge in badges.values())
    assert "consistent_repro" in failed(
        card, "reproduced", reproductions=[repro(card, "bob")], added_by="alice"
    )
    assert failed(card, "lockbox") == ["consistent_lockbox"]
    blocked = make_card(verdict="supported", evidence=evidence(eligibility="blocked"))
    assert failed(blocked, "lockbox") == ["consistent_lockbox", "lockbox_opened"]
    # the same reproduction of a consistent card earns the badge
    good = make_card(evidence=evidence(lockbox="opened"))
    earned = evaluate(good, reproductions=[repro(good, "bob")], added_by="alice")
    assert all(badge.earned for badge in earned.values())


def test_a_valid_control_card_is_checked_without_running_its_command(monkeypatch):
    import vietquant.cli.card as card_cli
    import vietquant.recipes as recipes

    def never(*args, **kwargs):
        raise AssertionError("a badge or report ran the card's command")

    monkeypatch.setattr(card_cli, "_rerun", never)
    monkeypatch.setattr(recipes, "run_recipe", never)
    command = "vietquant recipes run monday-effect --seed 7"
    card = make_card(provenance={**make_card().provenance, "command": command})
    assert evaluate(card)["verified"].earned
    report = assess(card)
    assert report.integrity == "sealed" and report.replay_supported
    assert report.replay_problem == "" and report.claim.status == "partly_checked"


def test_the_report_keeps_integrity_replay_reproductions_claim_and_lockbox_apart():
    card = make_card(provenance={**make_card().provenance,
                                 "command": "vietquant lab backtest cfg.json"})  # fmt: skip
    report = assess(card, reproductions=[repro(card, "bob")], added_by="alice")
    data = report.to_dict()
    assert data["policy"] == POLICY and data["integrity"] == "sealed"
    assert data["replay_supported"] is True and data["replay_inputs"] == ["cfg.json"]
    assert data["reproductions"] == 1 and data["badges"]["reproduced"]["earned"] is True
    assert data["claim"]["status"] == "partly_checked" and data["claim"]["contradictions"] == []
    assert data["evidence"] == {"contradictions": []} and data["contradicted"] is False
    assert data["lockbox"] == {"state": "not_used", "self_reported": True}
    assert assess(replace(card, card_sha256="")).integrity == "unsealed"
    tampered = assess(replace(card, claim="The crossover beat the benchmark."))
    assert tampered.integrity == "tampered" and tampered.integrity_problems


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


def test_an_unsealed_card_does_not_earn_the_lockbox_badge():
    unsealed = replace(make_card(evidence=evidence(lockbox="opened")), card_sha256="")
    assert failed(unsealed, "lockbox") == ["sealed_lockbox"]
    edited = replace(make_card(evidence=evidence(lockbox="opened")), title="Edited after sealing")
    assert failed(edited, "lockbox") == ["sealed_lockbox"]
    # the legacy policy awarded it to an unsealed card (review probe P01)
    assert evaluate(unsealed, policy=LEGACY_POLICY)["lockbox"].earned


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
    assert "not checked" in off and "not checked" not in on
    assert "<path" in on and "<path" not in off  # the check mark
    assert re.search(r">checked<", on) and "verified" not in on
    assert "đã kiểm tra" in badge_svg("verified", lang="vi")
    assert "chưa tái lập" in badge_svg("reproduced", earned=False, lang="vi")
    assert "self-reported" in badge_svg("lockbox") and "tự báo" in badge_svg("lockbox", lang="vi")


def test_svg_rejects_unknown_level_and_language():
    with pytest.raises(ValueError, match="level"):
        badge_svg("gold")
    with pytest.raises(ValueError, match="lang"):
        badge_svg("verified", lang="fr")


# ---------------------------------------------------------------------------- the docs match


def test_docs_badges_embeds_the_generated_rule_tables():
    text = (ROOT / "docs" / "badges.md").read_text(encoding="utf-8")
    for marker, policy, rules in (
        ("rules", POLICY, RULES),
        ("legacy-rules", LEGACY_POLICY, LEGACY_RULES),
    ):
        match = re.search(rf"<!-- {marker}:start -->\n(.*?)<!-- {marker}:end -->", text, re.DOTALL)
        assert match is not None, marker
        assert match.group(1) == rules_markdown(policy)
        for rule in rules:
            assert f"`{rule.id}`" in match.group(1)
