"""``research-auto``: one study, one budget, every trial counted, early stop, deterministic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vietquant.ask import AskError
from vietquant.ask.auto import propose, research_auto
from vietquant.card import load_card, verify_card

Q = "Does the 20/50 SMA crossover work?"


def test_hypotheses_share_one_study_and_the_summary_counts_every_trial(tmp_path: Path):
    result = research_auto(Q, out=tmp_path, max_hypotheses=5, min_trials=50)
    summary = result.summary
    assert summary.kind == "study" and verify_card(summary) == []
    assert len(result.cards) == 5 and result.stopped == "completed"
    n = summary.evidence["trials"]["n"]
    assert n == 5 and summary.cost.trials == 5
    assert f"{n} trials counted" in summary.claim
    assert "deflated Sharpe probability" in summary.claim
    assert summary.metrics[1].key == "deflated_sharpe"
    # every hypothesis card verifies and sees the cumulative trial count
    counts = [c.evidence["trials"]["n"] for c in result.cards]
    assert counts == sorted(counts) and counts[-1] == n
    assert all(verify_card(c) == [] for c in result.cards)
    assert len({c.result_sha256 for c in result.cards}) == len(result.cards)
    assert [h["id"] for h in summary.evidence["hypotheses"]] == [c.id for c in result.cards]
    winner = max(result.cards, key=lambda c: next(m.value for m in c.metrics if m.key == "sharpe"))
    assert summary.hypothesis == winner.hypothesis
    assert summary.evidence["lookahead_checked"] == winner.evidence["lookahead_checked"]
    assert summary.evidence["lookahead_candidates"] == winner.evidence["lookahead_candidates"]


def test_auto_cost_summary_uses_both_commission_levels_in_the_final_study():
    result = research_auto(
        "Does the 20/50 SMA crossover survive 25 bps of costs?", max_hypotheses=1
    )
    (pair,) = result.cards
    assert result.summary.evidence["trials"]["n"] == 2
    assert result.summary.evidence["deflated_sharpe"] == pair.evidence["deflated_sharpe"]
    assert result.summary.verdict == pair.verdict


def test_files_are_written_and_load_back(tmp_path: Path):
    research_auto(Q, out=tmp_path, max_hypotheses=3, min_trials=50)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert "summary.json" in names and "summary.html" in names and "index.json" in names
    assert sum(n.startswith("h0") and n.endswith(".json") for n in names) == 3
    index = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert len(index["hypotheses"]) == 3
    assert verify_card(load_card(tmp_path / "summary.html")) == []
    assert (tmp_path / "study").is_dir()


def test_budget_stops_the_run_and_is_never_exceeded():
    result = research_auto(Q, budget=3, max_hypotheses=6, min_trials=50)
    assert result.stopped == "budget" and len(result.cards) == 3
    assert result.summary.evidence["trials"] == {"n": 3, "budget": 3}
    assert "budget" in result.summary.claim.lower()
    with pytest.raises(AskError, match="cannot pay"):
        research_auto("Does the 20/50 SMA crossover survive 25 bps of costs?", budget=1)


def test_early_stop_when_the_best_deflated_sharpe_stays_low():
    result = research_auto(
        "Does the 5-day reversal factor predict next-week returns?",
        min_trials=2,
        dsr_threshold=0.99,
        max_hypotheses=6,
    )
    assert result.stopped == "insufficient" and len(result.cards) < 6
    assert result.summary.verdict == "inconclusive"
    assert "evidence insufficient" in result.summary.claim


def test_same_inputs_give_the_same_hashes_and_a_new_seed_does_not():
    a = research_auto(Q, max_hypotheses=3, min_trials=50)
    b = research_auto(Q, max_hypotheses=3, min_trials=50)
    c = research_auto(Q, max_hypotheses=3, min_trials=50, seed=8)
    assert a.summary.result_sha256 == b.summary.result_sha256
    assert [x.result_sha256 for x in a.cards] == [x.result_sha256 for x in b.cards]
    assert a.summary.result_sha256 != c.summary.result_sha256


def test_other_families_are_proposed_from_the_question_intent():
    seasonal = research_auto("Is there a January effect?", max_hypotheses=3, min_trials=50)
    assert {c.tags[0] for c in seasonal.cards} == {"seasonality"}
    assert seasonal.summary.evidence["trials"]["n"] == 1 + 5 + 12
    factors = research_auto(
        "Does the momentum factor predict returns?", max_hypotheses=2, min_trials=50
    )
    assert [c.tags[0] for c in factors.cards] == ["factor", "factor"]
    portfolio = propose("portfolio", {"treat": "hrp", "base": "ew"})
    assert portfolio[0][1]["alias"] == "hrp" and portfolio[-1][1]["alias"] == "ew"


def test_summary_never_reports_a_best_result_without_trials_or_probability_context():
    result = research_auto(Q, max_hypotheses=4, min_trials=50)
    claim = result.summary.claim
    assert "4 related hypotheses" in claim and "4 trials counted" in claim
    assert result.summary.evidence["deflated_sharpe"] is not None


@pytest.mark.parametrize("pbo, verdict", [(None, "inconclusive"), (0.2, "supported")])
def test_summary_never_counts_a_pbo_that_was_not_computed_as_a_pass(
    monkeypatch: pytest.MonkeyPatch, pbo: float | None, verdict: str
) -> None:
    from vietquant.mcp.tools import ResearchSession

    real = ResearchSession._study_report

    def report(self: ResearchSession, args: dict) -> dict:
        return {**real(self, args), "deflated_sharpe": 0.99, "pbo": pbo, "eligibility": "limited"}

    monkeypatch.setattr(ResearchSession, "_study_report", report)
    result = research_auto("Is there a January effect?", max_hypotheses=2, min_trials=50)
    assert result.summary.verdict == verdict
    assert "a computed PBO of at most 0.5" in result.summary.evidence["rejection_rule"]


def test_unsuitable_and_invalid_requests_fail_clearly():
    with pytest.raises(AskError, match="single answer"):
        research_auto("What is the settlement cycle on HOSE?")
    with pytest.raises(AskError, match="refused"):
        research_auto("Should I buy VNM now?")
    with pytest.raises(AskError, match="budget"):
        research_auto(Q, budget=0)
    with pytest.raises(AskError, match="dsr_threshold"):
        research_auto(Q, dsr_threshold=2)
    with pytest.raises(AskError, match="could not tell"):
        research_auto("blah blah")
    with pytest.raises(AskError, match=r"unknown market 'us\.nyse'; choose from \[.*'vn\.hose'"):
        research_auto("Does a 30/90 SMA crossover work?", market="us.nyse")


def test_cli_refuses_an_unknown_market_before_any_trial(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from vietquant.cli.main import main

    out = tmp_path / "auto"
    assert main(["research-auto", Q, "--market", "us.nyse", "--out", str(out)]) == 2
    assert "unknown market 'us.nyse'; choose from [" in capsys.readouterr().err
    assert not out.exists()


def test_out_directory_with_an_old_study_is_refused(tmp_path: Path):
    research_auto(Q, out=tmp_path, max_hypotheses=2, min_trials=50)
    with pytest.raises(AskError, match="already holds a study"):
        research_auto(Q, out=tmp_path, max_hypotheses=2, min_trials=50)
