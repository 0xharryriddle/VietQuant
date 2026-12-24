"""MCP ``ask`` tools: read-only planning, counted runs in the caller's session, card checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from vietquant.mcp import ask_tools
from vietquant.mcp.tools import ResearchSession, ToolError
from vietquant.research.study import Study


@pytest.fixture
def session(tmp_path: Path) -> ResearchSession:
    study = Study.open("ask-tools", path=tmp_path / "s.db")
    s = ResearchSession(study, roots=[tmp_path], max_trials=8)
    return s  # the ask tools are installed by the session itself


def call(session: ResearchSession, name: str, args: dict):
    out = session.tools[name].handler(args)
    return getattr(out, "payload", out)


def test_tools_are_registered_with_the_right_hints(session: ResearchSession):
    names = ["ask_plan", "ask_run", "recipes_list", "recipe_run", "card_verify"]
    assert all(n in session.tools for n in names)
    read_only = {n for n in names if session.tools[n].annotations["readOnlyHint"]}
    assert read_only == {"ask_plan", "recipes_list", "card_verify"}
    assert all(session.tools[n].annotations["openWorldHint"] is False for n in names)
    with pytest.raises(ValueError, match="duplicate"):
        ask_tools.install(session)


def test_ask_plan_runs_nothing(session: ResearchSession):
    plan = call(session, "ask_plan", {"question": "Does the 20/50 SMA crossover work?"})["plan"]
    assert plan["intent"] == "trend" and plan["rejection_rule"] and plan["budget"] == 3
    assert session.study.n_trials == 0 and not session.datasets
    with pytest.raises(ToolError, match="Closest questions"):
        call(session, "ask_plan", {"question": "blah blah"})
    wrong = {"question": "Does a 30/90 SMA crossover work?", "market": "us.nyse"}
    for tool in ("ask_plan", "ask_run"):
        with pytest.raises(ToolError, match=r"unknown market 'us\.nyse'; choose from \["):
            call(session, tool, wrong)
    assert session.study.n_trials == 0


def test_ask_run_counts_trials_in_the_session_and_obeys_its_budget(session: ResearchSession):
    first = call(session, "ask_run", {"question": "Does the 12/40 SMA crossover work?"})
    assert first["card"]["kind"] == "ask" and session.study.n_trials == 3
    assert first["card"]["evidence"]["trials"]["n"] == 3
    second = call(session, "ask_run", {"question": "Does the 15/45 SMA crossover work?", "seed": 9})
    # every trial of both questions is counted, and the session budget of 8 stops the next step
    assert session.study.n_trials == 6
    assert second["card"]["evidence"]["trials"] == {"n": 6, "budget": 8}
    third = call(session, "ask_run", {"question": "Does the 8/24 SMA crossover work?"})
    assert session.study.n_trials == 8
    assert third["verdict"] == "inconclusive" or third["card"]["evidence"]["trials"]["n"] == 8


def test_session_budget_cannot_override_a_tighter_plan_cap(session: ResearchSession):
    call(session, "ask_run", {"question": "Does the 15/45 SMA crossover work?", "max_trials": 1})
    assert session.study.n_trials == 1
    result = call(session, "ask_run", {"question": "Does volatility cluster?"})
    assert result["card"]["evidence"]["trials"] == {"n": 1, "budget": 8}
    assert result["card"]["evidence"]["deflated_sharpe"] is None


def test_ask_run_accepts_a_plan_but_not_both_forms(session: ResearchSession):
    plan = call(session, "ask_plan", {"question": "Is there a Monday effect?"})["plan"]
    result = call(session, "ask_run", {"plan": plan})
    assert result["card"]["verdict"] in ("supported", "not_supported")
    with pytest.raises(ToolError, match="either question or plan"):
        call(session, "ask_run", {"plan": plan, "question": "x"})
    with pytest.raises(ToolError, match="give question or plan"):
        call(session, "ask_run", {})
    forged = dict(plan, steps=[{"tool": "bash", "args": {"dataset": "$data"}}])
    with pytest.raises(ToolError, match="plan.steps"):
        call(session, "ask_run", {"plan": forged})


def test_advice_is_refused_through_the_tool_too(session: ResearchSession):
    result = call(session, "ask_run", {"question": "Should I buy VNM now?"})
    assert result["verdict"] == "refused" and session.study.n_trials == 0


def test_recipes_and_recipe_run(session: ResearchSession):
    listing = call(session, "recipes_list", {"category": "vietnam", "lang": "vi"})["recipes"]
    assert listing and {r["id"] for r in listing} >= {"vn-limit-up-continuation"}
    assert all(r["question"].endswith("?") for r in listing)
    with pytest.raises(ToolError, match="unknown category"):
        call(session, "recipes_list", {"category": "astrology"})
    result = call(session, "recipe_run", {"id": "vn-price-band-rule", "lang": "vi"})
    assert result["card"]["kind"] == "recipe" and "T+2" in result["claim"]
    with pytest.raises(ToolError, match="unknown recipe"):
        call(session, "recipe_run", {"id": "nope"})


def test_card_verify_detects_edits_and_reads_only_under_roots(
    session: ResearchSession, tmp_path: Path
):
    card = call(session, "ask_run", {"question": "Is there a Monday effect?"})["card"]
    ok = call(session, "card_verify", {"card": card})
    assert ok["ok"] and ok["problems"] == []
    tampered = {**card, "verdict": "supported"}
    bad = call(session, "card_verify", {"card": tampered})
    assert not bad["ok"] and bad["problems"]
    with pytest.raises(ToolError, match="not a valid card"):
        call(session, "card_verify", {"card": {"kind": "ask"}})
    path = tmp_path / "c.json"
    from vietquant.card import ResearchCard

    ResearchCard.from_dict(card).write(path)
    assert call(session, "card_verify", {"path": "c.json"})["ok"]
    with pytest.raises(ToolError):
        call(session, "card_verify", {"path": "/etc/passwd"})


def test_card_verify_reports_the_assessment_and_the_visible_text(
    session: ResearchSession, tmp_path: Path
):
    from vietquant.card import ResearchCard

    card = call(session, "ask_run", {"question": "Is there a Monday effect?"})["card"]
    result = call(session, "card_verify", {"card": card})
    assert set(result) >= {"ok", "problems", "id", "result_sha256", "verdict", "assessment"}
    assessment = result["assessment"]
    assert assessment["integrity"] == "sealed" and assessment["prose_unchecked"] is True
    assert assessment["replay_supported"] is True  # parsed, never run
    assert assessment["claim"]["status"] in ("partly_checked", "unchecked")
    assert assessment["lockbox"]["self_reported"] is True and "display" not in result
    sealed = ResearchCard.from_dict(card)
    page = sealed.write(tmp_path / "c.md")
    shown = call(session, "card_verify", {"path": "c.md"})
    assert shown["ok"] and shown["display"]["status"] == "matches"
    text = page.read_text(encoding="utf-8")
    page.write_text(text.replace(f"**{sealed.claim}**", "**Mondays pay.**"), encoding="utf-8")
    edited = call(session, "card_verify", {"path": "c.md"})
    assert not edited["ok"] and edited["display"]["status"] == "contradicted"
    assert edited["problems"] == ["the visible claim differs from the sealed claim"]
    assert edited["assessment"]["integrity"] == "sealed"  # the embedded JSON is intact
