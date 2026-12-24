"""What the numbers of a question mean: windows, samples, holding periods, fees and targets.

Every row used to be answered about something else: the default window, a window taken as the
length of the data, a fee or a seed taken as a window.
"""

# ruff: noqa: E501  (one question per row)

from __future__ import annotations

from typing import Any

import pytest

from vietquant.ask import ask, plan_question
from vietquant.ask.auto import propose
from vietquant.ask.intents import fold, parse_question
from vietquant.ask.numbers import Numbers

Own = dict[str, Any]


def _own(params: Own) -> Own:
    """A step's strategy parameters without the wrapper of the framework strategies."""
    inner = params.get("alpha", params)
    keys = ("fast", "slow", "lookback", "skip", "window", "target_vol")
    return {k: inner[k] for k in keys if k in inner}


SINGLE: list[tuple[str, str, Own, int]] = [
    # question, strategy, its stated parameters, bars of data
    ("Phá vỡ 20 ngày có hiệu quả không?", "framework", {"lookback": 20}, 756),
    ("Phá vỡ 55 phiên có hiệu quả không?", "framework", {"lookback": 55}, 756),
    ("Does a 20 day breakout work over 500 days?", "framework", {"lookback": 20}, 500),
    ("Phá vỡ 20 phiên trong 500 phiên gần nhất có hiệu quả không?", "framework", {"lookback": 20}, 500),
    ("Does a breakout work on 500 days?", "framework", {"lookback": 55}, 500),
    ("Does a breakout work with seed 3?", "framework", {"lookback": 55}, 756),
    ("Does Donchian 20 work?", "framework", {"lookback": 20}, 756),
    ("Does the golden cross work?", "sma_crossover", {"fast": 50, "slow": 200}, 800),
    ("Does the 50-day and 200-day moving average cross work?", "sma_crossover", {"fast": 50, "slow": 200}, 800),
    ("MA50 cắt MA200 có hiệu quả không?", "sma_crossover", {"fast": 50, "slow": 200}, 800),
    ("Does the 200-day moving average work?", "sma_crossover", {"fast": 1, "slow": 200}, 800),
    ("Đường trung bình 50 ngày trong 3 năm có hiệu quả không?", "sma_crossover", {"fast": 1, "slow": 50}, 756),
    ("SMA 20/50 trên 500 phiên có hiệu quả không?", "sma_crossover", {"fast": 20, "slow": 50}, 500),
    ("Does a 3-month momentum strategy work?", "xs_momentum_ls", {"lookback": 63, "skip": 21}, 756),
    ("Động lượng 12 tháng có hiệu quả không?", "xs_momentum_ls", {"lookback": 252, "skip": 21}, 1008),
    ("Does 20-day momentum work?", "xs_momentum_ls", {"lookback": 20, "skip": 0}, 756),
    ("Do winners over the past 6 months keep winning?", "xs_momentum_ls", {"lookback": 126, "skip": 21}, 756),
    ("Does momentum work over 1,000 days?", "xs_momentum_ls", {"lookback": 126, "skip": 21}, 1000),
    ("Does 126-day time-series momentum work?", "tsmom", {"lookback": 126}, 756),
    ("Theo xu hướng 100 ngày có hiệu quả không?", "tsmom", {"lookback": 100}, 756),
    ("Đảo chiều 2 tuần có hiệu quả không?", "zscore_reversion", {"window": 10}, 756),
    ("Does a 3-month reversal work?", "zscore_reversion", {"window": 63}, 756),
    ("Đảo chiều một tháng trong 3 năm có hiệu quả không?", "zscore_reversion", {"window": 21}, 756),
    ("Hồi quy về trung bình 20 phiên có hiệu quả không?", "zscore_reversion", {"window": 20}, 756),
]  # fmt: skip


@pytest.mark.parametrize(("question", "strategy", "own", "days"), SINGLE)
def test_a_stated_window_is_the_one_tested_and_never_the_sample(question, strategy, own, days):
    plan = plan_question(question)
    first = plan.steps[0][1]
    assert first["strategy"] == strategy
    assert _own(first["params"]) == own
    assert plan.data.days == days
    assert "unused" not in plan.meta


PAIRS: list[tuple[str, Own, Own]] = [
    ("Does SMA 10/30 beat buy and hold?", {"fast": 10, "slow": 30}, {}),
    ("SMA 10/30 có tốt hơn mua và nắm giữ không?", {"fast": 10, "slow": 30}, {}),
    ("Is EMA 5/20 better than SMA 20/50?", {"fast": 5, "slow": 20}, {"fast": 20, "slow": 50}),
    ("EMA 5/20 so với phá vỡ 20 ngày, cái nào tốt hơn?", {"fast": 5, "slow": 20}, {"lookback": 20}),
    ("Is a 20-day breakout better than a 55-day one?", {"lookback": 20}, {"lookback": 55}),
    ("Phá vỡ 20 ngày có tốt hơn 55 ngày không?", {"lookback": 20}, {"lookback": 55}),
    ("Which is better: 3-month or 12-month momentum?", {"lookback": 63, "skip": 21}, {"lookback": 252, "skip": 21}),
    ("So sánh SMA 10/30 và SMA 20/50", {"fast": 10, "slow": 30}, {"fast": 20, "slow": 50}),
    ("Is SMA 50 better than SMA 200?", {"fast": 1, "slow": 50}, {"fast": 1, "slow": 200}),
]  # fmt: skip


@pytest.mark.parametrize(("question", "treat", "base"), PAIRS)
def test_each_side_of_a_comparison_keeps_its_own_windows(question, treat, base):
    plan = plan_question(question)
    assert plan.intent == "compare"
    assert _own(plan.steps[1][1]["params"]) == treat
    assert _own(plan.steps[0][1]["params"]) == base


COSTS: list[tuple[str, dict[str, Any]]] = [
    ("Does a breakout survive 15 bps of costs?", {"commission_bps": 15}),
    ("SMA 20/50 sau phí 0,15% còn lãi không?", {"commission_bps": 15}),
    ("SMA 20/50 với phí 5 bps có hiệu quả không?", {"commission_bps": 5}),
    ("SMA 20/50 sau phí 0,15% và thuế bán 0,1% còn lãi không?", {"commission_bps": 15, "sell_tax_bps": 10}),
    ("Is SMA 20/50 better than EMA 12/26 after 0.2% fees?", {"commission_bps": 20}),
]  # fmt: skip


@pytest.mark.parametrize(("question", "costs"), COSTS)
def test_a_stated_fee_is_charged_and_is_never_a_window(question, costs):
    plan = plan_question(question)
    assert plan.steps[0][1]["costs"] == costs
    if "breakout" in question:
        assert _own(plan.steps[0][1]["params"]) == {"lookback": 55}


@pytest.mark.parametrize(
    ("question", "tool", "expected"),
    [
        ("After a limit-up, do prices rise over the next 3 sessions?", "stat_limit_hits", {"horizon": 3}),
        ("Sau khi kịch trần, 5 phiên kế tiếp có tăng không?", "stat_limit_hits", {"horizon": 5}),
        ("Do returns autocorrelate at lag 5?", "stat_autocorr", {"lag": 5}),
        ("Lợi suất có tự tương quan ở độ trễ 3 không?", "stat_autocorr", {"lag": 3}),
        (
            "Yếu tố đảo chiều 10 ngày có dự báo lợi suất 20 ngày tới không?", "factor_eval",
            {"horizon": 20, "expressions": [f"-1*($close/Ref($close,{n})-1)" for n in (10, 5, 20)]},
        ),
        (
            "Does the momentum factor predict returns?", "factor_eval",
            {"horizon": 5, "expressions": [f"$close/Ref($close,{n})-1" for n in (126, 63, 252)]},
        ),
    ],
)  # fmt: skip
def test_holding_periods_lags_and_factor_windows_are_read(question, tool, expected):
    name, args = plan_question(question).steps[0]
    assert name == tool
    assert {k: args[k] for k in expected} == expected


def test_a_volatility_target_and_window_are_used_and_named():
    plan = plan_question("Mục tiêu biến động 15% với cửa sổ 60 phiên có giảm sụt giảm không?")
    assert _own(plan.steps[1][1]["params"]) == {"window": 60, "target_vol": 0.15}
    assert plan.meta["treat_label"] == "mục tiêu biến động (cửa sổ 60 phiên, mức 15%)"
    # the default target of a drawdown question is not the default of the strategy, so it is named
    plain = plan_question("Does volatility targeting reduce drawdowns?")
    assert plain.meta["treat_label"] == "volatility targeting (8% target)"


def test_a_length_that_describes_volatility_is_not_the_strategys_window():
    plan = plan_question("Does momentum crash when 60-day volatility is high?")
    assert plan.intent == "regime"
    assert _own(plan.steps[0][1]["params"]) == {"lookback": 126, "skip": 21}
    assert plan.meta["unused"] == ["60-day"]
    # days are split by the trailing 20-day volatility, so that length is honoured
    assert "unused" not in plan_question("Does momentum crash when 20-day volatility is high?").meta


def test_calendar_words_are_not_samples():
    assert plan_question("Trong 12 tháng, tháng nào có lợi suất cao nhất?").data.days == 1260
    assert plan_question("Hiệu ứng tháng 1 năm nào cũng có không?").data.days == 1260
    assert plan_question("Hiệu ứng thứ Hai trong 10 năm qua có tồn tại không?").data.days == 2520


def test_what_the_test_cannot_use_is_said_on_the_card():
    result = ask("Does SMA 20/50 with a 5% stop loss work?")
    note = "This part of the question was not used in the test: “5%”."
    assert result.plan.meta["unused"] == ["5%"]
    assert note in result.card.limits
    assert result.plan.hypothesis.endswith(note)  # the preview shows it before anything runs
    vi = ask("Rủi ro của danh mục tỷ trọng bằng nhau: VaR 10 ngày là bao nhiêu?")
    assert vi.plan.meta["unused"] == ["10 ngày"]
    assert "Phần sau của câu hỏi không được dùng trong phép thử: “10 ngày”." in vi.card.limits
    assert "unused" not in plan_question("Does the 20/50 SMA crossover work?").meta


def test_a_sample_length_is_not_claimed_for_data_that_is_used_whole():
    question = "Does the 20/50 SMA crossover work over 3 years?"
    assert "unused" not in plan_question(question).meta
    assert plan_question(question, csv="bars.csv").meta["unused"] == ["3 years"]
    assert plan_question(question, pack="pack.json").meta["unused"] == ["3 years"]


@pytest.mark.parametrize(
    ("question", "sharpe"),
    [
        ("Does a 20-day breakout survive 20 bps of costs?", "Sharpe ratio at the higher commission is"),
        ("Does short-term reversal work over 756 days?", "the Sharpe ratio is"),
    ],
)  # fmt: skip
def test_a_rejected_claim_names_the_sharpe_ratio_that_fails(question, sharpe):
    card = ask(question).card
    assert card.verdict == "not_supported"
    assert f"{sharpe} not positive, so the hypothesis is not supported" in card.claim


def test_related_hypotheses_keep_the_stated_numbers_of_the_asked_one():
    def proposals(question: str):
        parsed = parse_question(question)
        assert parsed is not None
        return propose(parsed.intent, parsed.params)

    first, *rest = proposals("Does the 20-day momentum factor predict the next 10-day return?")
    assert first[1] == {"presets": ["momentum"], "window": 20, "horizon": 10}
    assert all("window" not in p and p["horizon"] == 10 for _, p in rest)
    first, *rest = proposals("Does risk parity with a 60-day window beat equal weight?")
    assert first[1] == {"alias": "risk_parity", "lookback": 60, "solo": True}
    assert all("lookback" not in p for _, p in rest)


@pytest.mark.parametrize(
    ("text", "uses"),
    [
        ("mua sau 5 phiên tăng trong 60 ngày qua", ["next", "past"]),
        ("a 60-day signal on 60-day data for 60 days", ["", "sample", "sample"]),
        ("SMA 20/50 ngày, quý 4 năm 2025, tháng 1 năm nào", []),
        ("T+2 ngày, 12-1 month, 1.000 ngày", [""]),
        ("5 phiên sau phí, 5 phiên sau khi kịch trần", ["", "next"]),
    ],
)
def test_the_wording_around_a_length_decides_its_use(text, uses):
    assert [x.use for x in Numbers(fold(text)).lengths] == uses
