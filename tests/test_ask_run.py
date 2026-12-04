"""The ask executor: verdicts from the stated rule, evidence keys, determinism, budget, data."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from vietquant.ask import AskError, ask, plan_question, run_plan
from vietquant.card import verify_card
from vietquant.data.bars import synthetic_universe
from vietquant.studio.textcheck import compliance_issues

EVIDENCE_KEYS = {
    "trials",
    "deflated_sharpe",
    "pbo",
    "lookahead_audit",
    "lockbox",
    "findings",
    "n_obs",
}


def write_csv(path: Path, periods: int = 300) -> None:
    _, bars = synthetic_universe(
        ["AAA", "BBB", "CCC"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=periods, seed=5
    )
    lines = ["symbol,timestamp,open,high,low,close,volume"]
    for b in bars:
        stamp = datetime.fromtimestamp(b.ts_ns / 1e9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        lines.append(f"{b.symbol},{stamp},{b.open},{b.high},{b.low},{b.close},{b.volume}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_strategy_question_produces_a_sealed_card_with_contract_evidence():
    result = ask("Does the 10/30 SMA crossover work?", seed=7)
    card = result.card
    assert verify_card(card) == []
    assert EVIDENCE_KEYS <= set(card.evidence)
    ev = card.evidence
    assert ev["trials"] == {"n": 3, "budget": 3}
    assert ev["lookahead_audit"] in ("pass", "fail") and ev["lockbox"] == "not_used"
    assert 0 <= ev["deflated_sharpe"] <= 1
    assert card.verdict in ("supported", "not_supported", "inconclusive")
    assert len(card.headline) <= 4 and all(m.context for m in card.headline)
    prov = card.provenance
    assert prov["seed"] == 7 and prov["data"]["fingerprint"] and prov["config_hash"]
    assert prov["command"].startswith("vietquant ask ")
    assert set(prov["config"]) >= {"data", "strategy", "account", "costs"}
    assert prov["config"]["strategy"]["name"] == "sma_crossover"
    assert card.cost.trials == 3
    assert [t["tool"] for t in result.transcript].count("backtest") == 3
    series = [a for a in card.artifacts if a["kind"] == "series"]
    assert series and series[0]["points"][0][0].count("-") == 2


def test_verdict_follows_the_rejection_rule_mechanically():
    result = ask("Does the 20/50 SMA crossover work?")
    card, ev = result.card, result.card.evidence
    best_ok = ev["deflated_sharpe"] is not None and ev["deflated_sharpe"] >= 0.95
    pbo_ok = ev["pbo"] is None or ev["pbo"] <= 0.5
    if ev["lookahead_audit"] == "fail" or not (best_ok and pbo_ok):
        assert card.verdict != "supported"
    else:
        assert card.verdict == "supported"
    # a card whose rule passes is "supported": find one deterministically
    hits = [ask(f"Does the {f}/{s} SMA crossover work?").card for f, s in ((5, 20), (10, 30))]
    assert {c.verdict for c in hits} <= {"supported", "not_supported", "inconclusive"}
    assert any(c.verdict == "supported" for c in hits)


def test_same_question_and_seed_give_the_same_hash_everywhere(tmp_path: Path):
    a = ask("Is there a Monday effect?", seed=11, study_dir=tmp_path / "a").card
    b = ask("Is there a Monday effect?", seed=11, study_dir=tmp_path / "b").card
    c = ask("Is there a Monday effect?", seed=12).card
    assert a.result_sha256 == b.result_sha256
    assert a.result_sha256 != c.result_sha256


def test_study_dir_is_never_mixed_with_an_earlier_run(tmp_path: Path):
    ask("Is there a Monday effect?", study_dir=tmp_path)
    with pytest.raises(AskError, match="already holds a study"):
        ask("Is there a Monday effect?", study_dir=tmp_path)


@pytest.mark.parametrize(
    "question",
    ["Nên mua mã nào hôm nay?", "Should I buy VNM now?", "Which stocks will double next year?"],
)
def test_advice_questions_are_refused_without_running_anything(question: str):
    result = ask(question)
    card = result.card
    assert card.verdict == "refused" and verify_card(card) == []
    assert result.transcript == [] and card.cost.trials == 0
    assert card.metrics == () and card.hypothesis == ""
    assert "khuyến nghị" in card.claim or "recommendation" in card.claim


@pytest.mark.parametrize(
    "question",
    [
        "Does the 20/50 SMA crossover work?",
        "Chiến lược giao cắt EMA 12/26 có hiệu quả không?",
        "Does risk parity beat equal weight?",
        "Is there a January effect?",
        "Does the 5-day reversal factor predict next-week returns?",
        "Does a HOSE limit-up close continue the next day?",
        "What is the settlement cycle on HOSE?",
    ],
)
def test_generated_claims_use_the_language_and_never_advise(question: str):
    card = ask(question).card
    assert compliance_issues(card.claim, card.lang) == []
    assert card.claim.count(".") >= 1 and len(card.claim) <= 600
    assert all(compliance_issues(x, card.lang) == [] for x in card.limits)


def test_vietnamese_question_gets_a_vietnamese_card_with_diacritics():
    card = ask("Chiến lược giao cắt SMA 20/50 có hiệu quả không?").card
    assert card.lang == "vi"
    assert "Trên dữ liệu mô phỏng" in card.claim and "giả thuyết" in card.claim
    assert "0,95" in card.evidence["rejection_rule"]


def test_trial_budget_is_enforced_and_reported_as_inconclusive():
    result = ask("Does the 20/50 SMA crossover work?", max_trials=1)
    card = result.card
    assert card.evidence["trials"]["n"] == 1 and card.evidence["trials"]["budget"] == 1
    failed = [t for t in result.transcript if not t["ok"]]
    assert failed and "budget" in failed[0]["error"]
    assert card.verdict in ("inconclusive", "not_supported")


def test_zero_budget_cannot_run_a_backtest():
    result = ask("Does the 20/50 SMA crossover work?", max_trials=0)
    assert result.card.verdict == "inconclusive"
    assert result.card.evidence["findings"][0]["id"] == "step_failed"


def test_seasonality_is_decided_by_the_adjusted_p_value():
    card = ask("Does the month of the year matter for returns?").card
    p = next(m for m in card.metrics if m.key == "p_adjusted").value
    assert card.evidence["trials"]["n"] == 12
    assert card.verdict == ("supported" if p < 0.05 else "not_supported")


def test_price_band_events_are_counted_on_data_with_bands():
    card = ask("Does a HOSE limit-up close continue the next day?").card
    events = next(m for m in card.metrics if m.key == "n_events").value
    assert events >= 10 and card.verdict in ("supported", "not_supported")
    assert card.provenance["data"]["source"].startswith("synthetic")


def test_market_rules_answer_comes_from_the_rulebook():
    card = ask("What is the settlement cycle on HOSE?").card
    assert card.verdict == "descriptive"
    assert "T+2" in card.claim and "lot size 100" in card.claim
    assert next(m for m in card.metrics if m.key == "band").value == pytest.approx(0.07)
    assert card.evidence["trials"]["n"] == 0


def test_lookahead_question_runs_the_audit_only():
    result = ask("Does the 20/50 SMA crossover look ahead?")
    assert [t["tool"] for t in result.transcript] == ["audit_lookahead"]
    assert result.card.evidence["lookahead_audit"] == "pass"
    assert result.card.verdict == "supported"


def test_csv_data_is_read_only_from_allowed_roots(tmp_path: Path):
    root = tmp_path / "data"
    root.mkdir()
    write_csv(root / "bars.csv")
    card = ask("Does the 10/30 SMA crossover work?", csv="bars.csv", roots=[root]).card
    assert card.provenance["data"]["source"] == "csv:bars.csv"
    assert "supplied CSV" in card.claim
    with pytest.raises(AskError, match="allowed root|disabled"):
        ask("Does the 10/30 SMA crossover work?", csv="bars.csv", roots=[tmp_path / "other"])
    with pytest.raises(AskError, match="disabled"):
        ask("Does the 10/30 SMA crossover work?", csv="bars.csv")


def test_run_plan_overrides_seed_and_validates_the_plan():
    plan = plan_question("Is there a Monday effect?", seed=1)
    a = run_plan(plan, seed=2).card
    b = ask("Is there a Monday effect?", seed=2).card
    assert a.result_sha256 == b.result_sha256
    with pytest.raises(AskError):
        run_plan(plan.__class__(**{**plan.__dict__, "budget": 9999}))


def test_card_decided_by_pbo_says_so_in_its_claim_in_both_languages():
    en = ask("Does the 20/50 SMA crossover work?", seed=7).card
    vi = ask("Chiến lược giao cắt SMA 20/50 có hiệu quả không?", seed=7).card
    assert en.evidence["pbo"] > 0.5 and en.verdict == "not_supported"
    pbo = f"{en.evidence['pbo']:.0%}"
    assert f"the probability of backtest overfitting (PBO) is {pbo}, above the 50% bar" in en.claim
    assert f"xác suất quá khớp backtest (PBO) là {pbo}, vượt ngưỡng 50%" in vi.claim
    assert "Chi phí mô hình" not in " ".join(vi.limits)
    assert any("Mô hình chi phí: phí giao dịch 10 bps" in x for x in vi.limits)
    assert any("no slippage or market impact is modelled" in x for x in en.limits)


def test_source_urls_drop_trailing_punctuation_and_titles_survive_times():
    from vietquant.ask.run import _SOURCE_URL, _source_title

    for text in ("(see https://a.vn/x.pdf).", "https://a.vn/x, then", "https://a.vn/x;"):
        assert _SOURCE_URL.search(text).group(0) in ("https://a.vn/x.pdf", "https://a.vn/x")
    note = "No PLO on HOSE: unmatched orders expire at 14:45 (ACBS: https://a.vn/x)."
    match = _SOURCE_URL.search(note)
    assert match.group(0) == "https://a.vn/x"
    assert _source_title(note[: match.start()]) == "ACBS"
    assert _source_title("HOSE rulebook summary (Feb 2026): ") == "HOSE rulebook summary (Feb 2026)"
    assert _source_title("Venue notice at 14:30: ") == "Venue notice at 14:30"
