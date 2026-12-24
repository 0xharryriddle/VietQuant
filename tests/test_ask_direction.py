"""Questions about a direction: the test has to look the way the question looks."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from vietquant.ask import analyses, ask, plan_question
from vietquant.ask.auto import propose
from vietquant.ask.intents import parse_question
from vietquant.ask.llm import validate_proposal
from vietquant.ask.plan import AskError


def _step(question: str) -> dict:
    return dict(plan_question(question).steps[0][1])


@pytest.mark.parametrize(
    ("question", "effect", "value", "named", "side", "against", "hypothesis"),
    [
        ("Do stocks fall on Mondays?", "day_of_week", 0, True, "lower", None,
         "Mean daily return on Monday is lower than on all other days."),
        ("Is Friday better than Monday?", "day_of_week", 4, True, None, 0,
         "Mean daily return on Friday is higher than on Monday."),
        ("Is it better to buy on Monday or Friday?", "day_of_week", 0, False, None, 4,
         "Mean daily return on Monday differs from that on Friday."),
        ("Is there a Monday effect?", "day_of_week", 0, False, None, None,
         "Mean daily return on Monday differs from all other days."),
        ("Is there a January effect?", "month", 1, True, None, None,
         "Mean daily return in January is higher than on all other days."),
        ("Is September the worst month?", "month", 9, True, "lower", None,
         "Mean daily return in September is lower than on all other days."),
        ("Is there a May effect?", "month", 5, False, None, None,
         "Mean daily return in May differs from all other days."),
        ("Which month is the worst for stocks?", "month", None, False, "lower", None,
         "At least one bucket (some calendar month) has a lower mean return than all other days."),
        ("Do returns differ by month?", "month", None, False, None, None,
         "At least one bucket (some calendar month) has a mean return that differs from all other "
         "days."),
        ("Is the last session of the month weaker?", "turn_of_month", None, True, "lower", None,
         "Mean daily return at the turn of the month (last bar of a month and first three of the "
         "next) is lower than on all other days."),
        ("Tháng 5 có hay giảm không?", "month", 5, True, "lower", None,
         "Lợi suất trung bình mỗi phiên trong tháng 5 thấp hơn các phiên còn lại."),
        ("Lợi suất tháng 6 có cao hơn tháng 7 không?", "month", 6, True, None, 7,
         "Lợi suất trung bình mỗi phiên trong tháng 6 cao hơn tháng 7."),
        ("Thứ Hai có khác thứ Sáu không?", "day_of_week", 0, False, None, 4,
         "Lợi suất trung bình mỗi phiên trong thứ Hai khác thứ Sáu."),
        ("Tháng nào giảm mạnh nhất?", "month", None, False, "lower", None,
         "Có ít nhất một nhóm (một tháng nào đó trong năm) có lợi suất trung bình thấp hơn phần "
         "còn lại."),
    ],
)  # fmt: skip
def test_a_calendar_question_is_tested_the_way_it_is_asked(
    question, effect, value, named, side, against, hypothesis
):
    plan = plan_question(question)
    args = plan.steps[0][1]
    assert plan.hypothesis.startswith(hypothesis)
    assert (args["effect"], args["value"], args["named"]) == (effect, value, named)
    assert (args.get("side"), args.get("against")) == (side, against)
    assert not plan.meta.get("unused")


@pytest.mark.parametrize(
    ("question", "unused"),
    [
        ("Does the market fall in September and October?", ["October"]),
        ("Does 12-month momentum work in January?", ["12-month momentum"]),
        ("Chiến lược phá vỡ 20 ngày mỗi thứ Hai có lãi không?", ["phá vỡ 20 ngày"]),
        ("Does a 20/50 SMA beat buy and hold in May?", ["in May"]),
        ("SMA 20/50 từ tháng 6 đến tháng 9 có hiệu quả không?", ["tháng 6", "tháng 9"]),
    ],
)
def test_words_the_test_has_no_part_for_are_named(question, unused):
    assert plan_question(question).meta["unused"] == unused


def test_the_verb_may_and_a_dated_rule_are_not_calendar_questions():
    assert plan_question("May the trend continue?").intent == "trend"
    assert plan_question("Ký quỹ VN30F tháng 6/2023 là bao nhiêu?").intent == "market_rules"


@pytest.mark.parametrize(
    ("question", "side", "reversal"),
    [
        ("Do prices fall after a limit-up?", "up", True),
        ("Do limit-up stocks keep rising?", "up", False),
        ("Do stocks rebound after hitting the floor?", "down", True),
        ("Do limit-down stocks keep falling the next day?", "down", False),
        ("Cổ phiếu tăng trần hôm sau có giảm không?", "up", True),
        ("Mã kịch sàn có hồi lại không?", "down", True),
        ("Mã kịch trần có đảo chiều không?", "up", True),
        ("Mã giảm sàn có giảm tiếp không?", "down", False),
    ],
)
def test_a_price_band_question_tests_the_turn_or_the_continuation(question, side, reversal):
    plan = plan_question(question)
    args = plan.steps[0][1]
    assert args["side"] == side and bool(args.get("reversal")) == reversal
    higher = (side == "up") != reversal
    words = ("cao hơn", "thấp hơn") if plan.lang == "vi" else ("is higher", "is lower")
    assert words[0 if higher else 1] in plan.hypothesis


def test_losers_that_beat_winners_are_a_reversal():
    for question in ("Do past losers outperform past winners?", "Cổ phiếu giảm mạnh có hồi không?"):
        assert plan_question(question).intent == "reversal"
    assert plan_question("Do past winners keep winning?").intent == "momentum"


def _days(n: int) -> list[int]:
    start = datetime(2024, 1, 1, tzinfo=UTC)  # a Monday
    return [int((start + timedelta(days=i)).timestamp()) * 10**9 for i in range(n)]


def _season(rets, **kw):
    return analyses.seasonality(
        _days(len(rets)), rets, **({"effect": "day_of_week", "value": 0, "named": True} | kw)
    )


def test_seasonality_direction_and_comparison():
    # Mondays lose, Fridays gain, the rest is flat apart from a small alternation
    rets = [
        {0: -0.01, 4: 0.01}.get(i % 7, 0.0) + (0.002 if (i // 7) % 2 else -0.002)
        for i in range(700)
    ]
    assert _season(rets)["p_adjusted"] > 0.99 and _season(rets, side="lower")["p_adjusted"] < 0.01
    assert _season(rets, named=False)["p_adjusted"] < 0.01  # two-sided, one bucket
    wednesday = _season(rets, value=2, named=False)
    assert wednesday["p_adjusted"] > 0.05
    versus = _season(rets, value=2, against=4, side="lower")
    assert versus["best"]["n_rest"] == 100 and versus["p_adjusted"] < 0.01
    worst = _season(rets, value=None, named=False, side="lower")
    best = _season(rets, value=None, named=False, side="higher")
    assert (worst["best"]["bucket"], best["best"]["bucket"]) == ("Monday", "Friday")
    assert worst["p_adjusted"] == pytest.approx(min(1.0, 5 * worst["best"]["p_one_sided"]))
    with pytest.raises(ValueError, match="side"):
        _season(rets, side="down")
    with pytest.raises(ValueError, match="against"):
        _season(rets, against=0)


def test_returns_that_never_move_support_no_calendar_effect():
    for kw in ({}, {"side": "lower"}, {"named": False}, {"value": None, "named": False}):
        assert _season([0.0] * 700, **kw)["p_adjusted"] == 1.0


def _metric(card, key):
    return next(m.value for m in card.metrics if m.key == key)


def test_a_reversal_after_a_limit_hit_is_the_other_tail_of_the_same_events():
    on = ask("Do limit-up stocks keep rising the next day?").card
    back = ask("Do prices fall after a limit-up?").card
    assert _metric(on, "mean_after") == _metric(back, "mean_after")
    assert _metric(on, "p_value") + _metric(back, "p_value") == pytest.approx(1.0)


def test_a_factor_card_reports_the_factor_asked_about_not_the_best_variant():
    asked = ask("Does the 5-day reversal factor predict returns?", seed=3).card
    alone = ask("Does `-1*($close/Ref($close,5)-1)` predict returns?", seed=3).card
    assert (_metric(asked, "n_candidates"), _metric(alone, "n_candidates")) == (3, 1)
    assert _metric(asked, "ic_mean") == _metric(alone, "ic_mean")
    assert any("Ref($close,5)" in line for line in asked.limits)


def test_a_question_about_lower_returns_tests_a_negative_ic():
    up = ask("Does the volume surge factor predict higher returns?").card
    down = ask("Does the volume surge factor predict lower returns?").card
    assert _metric(down, "ic_mean") == pytest.approx(_metric(up, "ic_mean"))
    assert {up.verdict, down.verdict} != {"supported"}
    assert "negative rank IC" in down.hypothesis and "positive rank IC" in up.hypothesis


@pytest.mark.parametrize(
    ("question", "intent", "keys"),
    [
        ("Do stocks fall on Mondays?", "seasonality", {"side": "lower"}),
        ("Is Friday better than Monday?", "seasonality", {"against": 0}),
        ("Do prices fall after a limit-up?", "price_band", {"reversal": True}),
        ("Does the volume factor predict lower returns?", "factor", {"negative": True}),
    ],
)
def test_research_auto_starts_from_the_direction_asked(question, intent, keys):
    parsed = parse_question(question)
    first = propose(parsed.intent, parsed.params)[0]
    assert first[0] == intent and keys.items() <= first[1].items()


def test_a_model_proposal_states_directions_within_the_calendar():
    _, params, _ = validate_proposal(
        {"intent": "seasonality",
         "params": {"effect": "day_of_week", "value": 4, "against": 0, "side": "lower"}}
    )  # fmt: skip
    assert (params["named"], params["against"], params["side"]) == (True, 0, "lower")
    for bad, why in (
        ({"effect": "day_of_week", "value": 9}, "from 0 to 4"),
        ({"effect": "month", "value": 0}, "from 1 to 12"),
        ({"effect": "month", "value": 3, "against": 3}, "another weekday or month"),
        ({"effect": "month", "against": 3}, "another weekday or month"),
        ({"effect": "half_year", "value": 3}, "no weekday or month"),
        ({"effect": "month", "side": "down"}, "side"),
    ):
        with pytest.raises(AskError, match=why):
            validate_proposal({"intent": "seasonality", "params": bad})
