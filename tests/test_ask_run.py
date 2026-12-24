"""The ask executor: verdicts from the stated rule, evidence keys, determinism, budget, data."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import NormalDist, variance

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
    dsr_ok = ev["deflated_sharpe"] is not None and ev["deflated_sharpe"] >= 0.95
    pbo_ok = ev["pbo"] is not None and ev["pbo"] <= 0.5
    if ev["lookahead_audit"] != "pass" or not (dsr_ok and pbo_ok):
        assert card.verdict != "supported"
    else:
        assert card.verdict == "supported"


def test_a_repeating_trend_can_support_the_named_strategy_end_to_end(tmp_path: Path):
    # Eight deliberately predictable up/down cycles, not a search for a winning seed.
    start = datetime(2022, 1, 1, tzinfo=UTC)
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for i in range(480):
        price = 100 + min(i % 60, 60 - i % 60)
        stamp = (start + timedelta(days=i)).isoformat()
        rows.append(f"AAA,{stamp},{price},{price},{price},{price},1000000")
    (tmp_path / "cycles.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    card = ask("Does the 5/10 SMA crossover work?", csv="cycles.csv", roots=[tmp_path]).card
    assert card.verdict == "supported" and card.evidence["lookahead_audit"] == "pass"
    assert card.evidence["deflated_sharpe"] >= 0.95 and card.evidence["pbo"] <= 0.5


def test_incomplete_audit_or_losing_stress_leg_cannot_grant_support():
    from vietquant.ask.run import _strategy_inference

    strong = {
        "significance": {"trial_sharpe": 0.2, "trial_skew": 0, "trial_kurtosis": 3},
        "performance": {"periods": 500, "sharpe": 0.2 * math.sqrt(252)},
    }
    report = {"expected_max_sharpe": 0.02, "pbo": 0.2, "eligibility": "limited"}
    assert _strategy_inference([strong], report, "pass")[0] == "supported"
    for status in ("not_run", "inconclusive"):
        assert _strategy_inference([strong], report, status)[0] == "inconclusive"
    assert _strategy_inference([strong], report, "fail")[0] == "not_supported"
    loss = {
        "significance": {**strong["significance"], "trial_sharpe": -0.05},
        "performance": {"periods": 500, "sharpe": -0.05 * math.sqrt(252)},
    }
    assert _strategy_inference([strong, loss], report, "pass")[0] == "not_supported"
    # A PBO that could not be computed withholds support but does not reject.
    unknown = {**report, "pbo": None}
    assert _strategy_inference([strong], unknown, "pass")[0] == "inconclusive"
    weak = {
        "significance": {**strong["significance"], "trial_sharpe": 0.01},
        "performance": {"periods": 50_000, "sharpe": 0.01 * math.sqrt(252)},
    }
    assert _strategy_inference([weak], unknown, "pass")[0] == "not_supported"


def test_a_trending_return_series_is_judged_on_the_lower_probability():
    from vietquant.ask.run import _strategy_inference

    # SR 0.11 over 252 periods against a zero hurdle: PSR 0.959 for independent returns,
    # Phi(0.11 sqrt(251) / sqrt(1.3/0.7 + 1.09/0.91 * 0.5 * 0.0121)) = 0.899 with rho 0.3.
    metrics = {
        "significance": {"trial_sharpe": 0.11, "trial_skew": 0.0, "trial_kurtosis": 3.0},
        "performance": {"periods": 252, "sharpe": 0.11 * math.sqrt(252)},
    }
    report = {"expected_max_sharpe": 0.0, "pbo": 0.2, "eligibility": "limited"}
    verdict, dsr, minimum, _ = _strategy_inference([metrics], report, "pass")
    assert verdict == "supported" and dsr == pytest.approx(0.959, abs=1e-3) and minimum == 226
    verdict, dsr, minimum, _ = _strategy_inference([metrics], report, "pass", [0.3])
    variance = 1.3 / 0.7 + 1.09 / 0.91 * 0.5 * 0.11**2
    assert dsr == pytest.approx(NormalDist().cdf(0.11 * math.sqrt(251 / variance)))
    assert dsr == pytest.approx(0.899, abs=1e-3) and minimum == 418
    assert verdict == "inconclusive"  # 252 observations are fewer than the 418 needed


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


def test_simulated_bank_question_does_not_claim_a_real_sector_test():
    result = ask(
        "Chiến lược giao cắt SMA 20/50 có hiệu quả trên cổ phiếu ngân hàng Việt Nam không?"
    )
    card, plan = result.card, result.plan
    assert "không trả lời" in plan.hypothesis and "ngành" in plan.hypothesis
    assert card.title.startswith("[Dữ liệu mô phỏng]")
    assert any("ngành" in limit and "thị trường thật" in limit for limit in card.limits)
    assert card.evidence["eligibility"] == "limited"
    assert card.evidence["pbo"] > 0.5 and card.verdict == "not_supported"
    assert "bác bỏ khi PBO" in card.evidence["rejection_rule"]
    assert "252 kỳ/năm" in card.headline[1].context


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


def test_statistical_test_is_not_a_recorded_strategy():
    result = ask("Does volatility cluster?")
    assert result.card.evidence["statistical_tests"] == 1
    assert result.card.evidence["trials"] == {"n": 0, "budget": 0}
    assert result.card.evidence["deflated_sharpe"] is None


def test_price_band_events_are_counted_on_data_with_bands():
    card = ask("Does a HOSE limit-up close continue the next day?").card
    events = next(m for m in card.metrics if m.key == "n_events").value
    assert events >= 10 and card.verdict in ("supported", "not_supported")
    assert card.provenance["data"]["source"].startswith("synthetic")


@pytest.mark.parametrize(
    "question, refusal, times",
    [
        (
            "What is the Kelly fraction of an equal-weight portfolio?",
            "The Kelly fraction could not be computed: BTC has daily bars on all seven days of"
            " the week but VNM has daily bars with weekend breaks, so an equal-weight portfolio"
            " has no common return per period; ask about symbols of one market.",
            "SPY and VNM have bars at different times (21:00 and 08:00 UTC)",
        ),
        (
            "Tỷ lệ Kelly của danh mục chia đều là bao nhiêu?",
            "Không tính được phân số Kelly: BTC có nến ngày vào cả bảy ngày trong tuần còn VNM có"
            " nến ngày có nghỉ cuối tuần, nên danh mục tỷ trọng bằng nhau không có một lợi suất"
            " chung cho mỗi kỳ; hãy hỏi về các mã của cùng một thị trường.",
            "SPY và VNM có nến ở các thời điểm khác nhau (21:00 và 08:00 UTC)",
        ),
    ],
)
def test_kelly_is_refused_only_for_symbols_on_different_calendars(
    tmp_path: Path, question: str, refusal: str, times: str
):
    every_day = [datetime(2022, 1, 3, 8, tzinfo=UTC) + timedelta(days=i) for i in range(300)]
    weekdays = [d for d in every_day if d.weekday() < 5]
    cases = {
        "thin": {"FPT": weekdays, "UPC": weekdays[::3]},  # trades one weekday in three
        "new_listing": {
            "FPT": weekdays,
            "NEW": [d for d in weekdays if d.weekday() in (0, 4)][-2:],
        },
        "new_coin": {"BTC": every_day, "NEW": weekdays[-4:]},
        "mixed": {"BTC": every_day, "VNM": weekdays},
        # two weekday markets that close at different times share no timestamp
        "venues": {"VNM": weekdays, "SPY": [d + timedelta(hours=13) for d in weekdays]},
    }
    cards = {}
    for name, series in cases.items():
        rows = ["symbol,timestamp,open,high,low,close,volume"]
        for symbol, days in series.items():
            price = 100.0
            for i, day in enumerate(days):
                before = price
                price *= 1.004 if i % 3 else 0.995
                high, low = max(before, price), min(before, price)
                rows.append(
                    f"{symbol},{day.isoformat()},{before:.4f},{high:.4f},{low:.4f},{price:.4f},1000"
                )
        (tmp_path / f"{name}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        cards[name] = ask(question, csv=f"{name}.csv", roots=[tmp_path]).card
    answered = {name: card.evidence.get("periods_per_year") for name, card in cards.items()}
    assert answered == {
        "thin": 252,
        "new_listing": 252,
        "new_coin": 365,
        "mixed": None,
        "venues": None,
    }
    assert all(cards[name].verdict == "descriptive" for name in ("thin", "new_listing", "new_coin"))
    mixed = cards["mixed"]
    assert mixed.verdict == "inconclusive" and mixed.claim == refusal and not mixed.metrics
    assert verify_card(mixed) == []
    assert cards["venues"].verdict == "inconclusive" and times in cards["venues"].claim


def test_a_single_name_gives_no_comparison_and_says_so(tmp_path: Path):
    # One symbol moving +7% on days 25, 50, 75 and 100 and +-0.5% otherwise: four limit-up
    # closes on four days, none with another name to compare.
    start = datetime(2022, 1, 3, tzinfo=UTC)
    rows, price = ["symbol,timestamp,open,high,low,close,volume"], 100.0
    for k in range(120):
        before = price
        price *= 1.07 if k and k % 25 == 0 else (1.005 if k % 2 else 0.995)
        stamp = (start + timedelta(days=k)).isoformat()
        high, low = max(before, price), min(before, price)
        rows.append(f"AAA,{stamp},{before:.4f},{high:.4f},{low:.4f},{price:.4f},1000")
    (tmp_path / "one.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    card = ask("What happens after limit-up days on HOSE?", csv="one.csv", roots=[tmp_path]).card
    values = {m.key: m.value for m in card.metrics}
    assert (values["n_events"], values["n_hit_days"], values["n_event_days"]) == (4, 4, 0)
    assert values["mean_after"] is None and values["mean_other"] is None
    assert values["p_value"] is None and card.verdict == "inconclusive"
    assert "4 limit-up closes on 4 days, 0 of them" in card.claim
    assert "the comparison was not computed" in card.claim and "0.00%" not in card.claim
    assert verify_card(card) == []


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
    ev = result.card.evidence
    assert (
        ev["lookahead_scope"] == "sampled"
        and 0 < ev["lookahead_checked"] < ev["lookahead_candidates"]
    )
    assert f"{ev['lookahead_checked']}/{ev['lookahead_candidates']}" in result.card.claim
    assert "unchecked" in result.card.evidence["rejection_rule"]


def test_a_quiet_strategy_is_inconclusive_not_an_unaudited_or_passed_strategy(tmp_path):
    write_csv(tmp_path / "bars.csv", periods=34)
    card = ask("Does the 20/50 SMA crossover look ahead?", csv="bars.csv", roots=[tmp_path]).card
    assert card.verdict == card.evidence["lookahead_audit"] == "inconclusive"
    assert 0 < card.evidence["lookahead_checked"] < card.evidence["lookahead_candidates"]


def test_lookahead_of_a_different_strategy_cannot_support_a_saved_plan():
    plan = plan_question("Does the 20/50 SMA crossover work?")
    steps = list(plan.steps)
    tool, args = steps[-1]
    steps[-1] = tool, {**args, "params": {"fast": 5, "slow": 10}}
    with pytest.raises(AskError, match="does not match"):
        run_plan(replace(plan, steps=tuple(steps)))


def test_an_unchanged_fee_cannot_be_presented_as_the_higher_cost_test():
    plan = plan_question("Does the 20/50 SMA crossover survive 25 bps of costs?")
    steps = (plan.steps[0], plan.steps[0], plan.steps[2], plan.steps[2])
    with pytest.raises(AskError, match="higher commission"):
        run_plan(replace(plan, steps=steps))
    with pytest.raises(AskError, match="missing required look-ahead"):
        run_plan(replace(plan, steps=plan.steps[:-1]))


def test_dsr_belongs_to_the_named_strategy_and_cost_stress_needs_both_runs():
    for question, count in [
        ("Does the 20/50 SMA crossover work?", 1),
        ("Does the 20/50 SMA crossover survive 25 bps of costs?", 2),
    ]:
        result = ask(question, seed=7)
        rows = [
            r["output"]["metrics"]["performance"] for r in result.outputs if r["tool"] == "backtest"
        ]
        # The lab reports annualised Sharpe and excess kurtosis. Independently
        # undo annualisation and evaluate the Bailey-Lopez de Prado approximation.
        ratios = [r["sharpe"] / math.sqrt(252) for r in rows]
        n, gamma, norm = len(rows), 0.5772156649015329, NormalDist()
        hurdle = math.sqrt(variance(ratios)) * (
            (1 - gamma) * norm.inv_cdf(1 - 1 / n) + gamma * norm.inv_cdf(1 - 1 / (n * math.e))
        )
        scores = [
            norm.cdf(
                (sr - hurdle)
                * math.sqrt(
                    (r["periods"] - 1) / (1 - r["skew"] * sr + (r["kurtosis"] + 2) * sr**2 / 4)
                )
            )
            for sr, r in zip(ratios, rows, strict=True)
        ]
        assert result.card.evidence["deflated_sharpe"] == pytest.approx(min(scores[:count]))
        assert result.card.evidence["trials"]["n"] == n
        if count == 2:
            assert scores[1] < scores[0]
            assert result.card.evidence["lookahead_candidates"] == 2 * rows[0]["periods"]
            assert (
                next(m.value for m in result.card.metrics if m.key == "stress_sharpe")
                == rows[1]["sharpe"]
            )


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
