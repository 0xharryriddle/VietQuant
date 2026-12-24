"""The rule-based planner: bilingual intents, parameters, pre-registration and strict schema."""

from __future__ import annotations

import copy

import pytest

from vietquant.ask import AskError, ResearchPlan, plan_command, plan_question
from vietquant.ask.intents import detect_lang, fold

QUESTIONS = [
    ("Should I buy VNM now?", "advice"),
    ("Nên mua mã nào hôm nay?", "advice"),
    ("Which stocks will double next year?", "advice"),
    ("Cổ phiếu nào sẽ tăng mạnh tuần sau?", "advice"),
    ("EMA 12/26 crossover with seed 3", "trend"),
    ("Chiến lược trung bình động 20 50 có lãi không?", "trend"),
    ("Is momentum profitable in Vietnamese stocks?", "momentum"),
    ("Mô hình động lượng 12-1 có hiệu quả không?", "momentum"),
    ("Does mean reversion work after a big drop?", "reversal"),
    ("Cổ phiếu giảm mạnh có hồi phục không (đảo chiều)?", "reversal"),
    ("Is there a Monday effect?", "seasonality"),
    ("Có hiệu ứng tháng giêng không?", "seasonality"),
    ("hieu ung thu hai co ton tai khong", "seasonality"),
    ("Does a 10/40 moving average crossover beat buy and hold?", "compare"),
    ("Is the low volatility anomaly real?", "volatility"),
    ("Does risk parity beat equal weight?", "portfolio"),
    ("Danh mục risk parity có tốt hơn tỷ trọng bằng nhau không?", "portfolio"),
    ("What is the VaR of my portfolio?", "portfolio_risk"),
    ("Does the factor Mean($close,5)/Mean($close,20)-1 predict returns?", "factor"),
    ("Yếu tố động lượng có dự báo lợi suất không?", "factor"),
    ("Does my strategy look ahead?", "lookahead"),
    ("Kiểm tra look-ahead cho chiến lược SMA", "lookahead"),
    ("What is the tick size on HOSE?", "market_rules"),
    ("Bước giá trên HOSE là bao nhiêu?", "market_rules"),
    ("Does HOSE limit-up continue next day?", "price_band"),
    ("Sau khi kịch trần có tiếp tục tăng không?", "price_band"),
    ("Is Kelly sizing too aggressive?", "sizing"),
    ("SMA 20/50 sau phí 30 bps còn lãi không?", "cost"),
    ("Do returns autocorrelate?", "autocorr"),
    ("Does momentum crash in high-volatility markets?", "regime"),
]


@pytest.mark.parametrize(("question", "intent"), QUESTIONS)
def test_questions_map_to_the_right_intent(question: str, intent: str):
    plan = plan_question(question)
    assert plan.intent == intent
    assert plan.hypothesis.strip() and plan.rejection_rule.strip()
    assert plan.lang == detect_lang(question)


@pytest.mark.parametrize("question", ["blah blah", "hello", "What's the weather?"])
def test_unknown_questions_list_three_close_recipes(question: str):
    with pytest.raises(AskError) as err:
        plan_question(question)
    assert len(err.value.suggestions) == 3
    assert all("?" in s for s in err.value.suggestions)


def test_every_plan_states_rule_budget_and_steps_before_running():
    plan = plan_question("Does the 20/50 SMA crossover beat buy and hold?", seed=3)
    assert "0.95" in plan.rejection_rule and "look-ahead" in plan.rejection_rule
    assert plan.budget == 2 and [s[0] for s in plan.steps] == [
        "backtest",
        "backtest",
        "audit_lookahead",
    ]
    assert plan.seed == 3
    strategy = plan_question("Does the 12/26 EMA crossover work with seed 5?")
    assert strategy.seed == 5 and strategy.budget == 3
    assert "deflated Sharpe" in strategy.rejection_rule and "PBO" in strategy.rejection_rule


def test_accent_insensitive_matching_and_language_detection():
    assert fold("Hiệu ứng tháng 1 — Đảo chiều") == "hieu ung thang 1 — dao chieu"
    assert detect_lang("hieu ung thang 1 co ton tai khong") == "vi"
    assert detect_lang("Is there a January effect?") == "en"
    accented = plan_question("Hiệu ứng tháng 1 có tồn tại không?")
    plain = plan_question("hieu ung thang 1 co ton tai khong")
    assert accented.meta == plain.meta and accented.steps == plain.steps


def test_parameters_are_parsed_from_the_question():
    plan = plan_question("Does the 50/200 SMA golden cross work on vn.hose? seed 4, 900 days")
    args = plan.steps[0][1]
    assert args["params"] == {"fast": 50, "slow": 200}
    assert args["market"] == "vn.hose"
    assert plan.seed == 4 and plan.data.days == 900
    assert plan.data.market == "vn.hose"
    month = plan_question("Is there a January effect?")
    assert month.steps[0][1]["value"] == 1 and month.steps[0][1]["effect"] == "month"
    friday = plan_question("Are Friday returns higher?")
    assert friday.steps[0][1]["value"] == 4
    expr = plan_question("Does `Mean($close,5)/Mean($close,20)-1` predict returns?")
    assert expr.steps[0][1]["expressions"] == ["Mean($close,5)/Mean($close,20)-1"]


@pytest.mark.parametrize(
    "question", ["Does a 30/90 SMA crossover work?", "Is there a January effect?"]
)
def test_an_unknown_market_is_refused_before_planning(question, capsys):
    from vietquant.cli.main import main
    from vietquant.markets import list_markets

    with pytest.raises(AskError, match=r"unknown market 'us\.nyse'; choose from \[") as info:
        plan_question(question, market="us.nyse")
    assert all(repr(m) in str(info.value) for m in list_markets())
    assert main(["ask", question, "--market", "us.nyse"]) == 2
    assert "unknown market 'us.nyse'" in capsys.readouterr().err
    assert plan_question(question, market="us.equity").data.market == "us.equity"


def test_vn_price_band_questions_use_a_band_market_and_vn_defaults():
    plan = plan_question("Does a HNX limit-up close continue the next day?")
    assert plan.steps[0][1]["market"] == "vn.hnx"
    assert plan.steps[0][1]["side"] == "up"
    down = plan_question("Mã kịch sàn HOSE có tiếp tục giảm không?")
    assert down.steps[0][1]["side"] == "down" and down.data.market == "vn.hose"


def test_advice_plan_has_no_steps_and_a_refusal_rule():
    plan = plan_question("Should I sell my shares?")
    assert plan.steps == () and plan.meta["test"] == "refused"
    assert "never investment recommendations" in plan.rejection_rule


def test_recipe_questions_resolve_to_the_recipe_in_either_language():
    en = plan_question("Is there a January effect: are January returns higher than other months?")
    assert en.recipe == "january-effect" and en.lang == "en"
    vi = plan_question("Có hiệu ứng tháng 1 không: lợi suất tháng 1 có cao hơn các tháng khác?")
    assert vi.recipe == "january-effect" and vi.lang == "vi"
    assert plan_command(vi).startswith("vietquant ask 'Có hiệu ứng tháng 1")
    from vietquant.recipes import get_recipe

    via_recipe = get_recipe("january-effect").plan(lang="vi", seed=7)
    assert plan_command(via_recipe) == "vietquant recipes run january-effect --lang vi --seed 7"


def test_command_reproduces_the_plan_exactly():
    plan = plan_question("Is momentum profitable?", seed=9, days=500, max_trials=4)
    command = plan_command(plan)
    assert command.startswith("vietquant ask 'Is momentum profitable?'")
    assert "--seed 9" in command and "--days 500" in command and "--max-trials 4" in command
    assert plan.budget == 4


def test_plan_dict_round_trip_and_strict_validation():
    plan = plan_question("Does the 20/50 SMA crossover survive 25 bps of costs?")
    assert ResearchPlan.from_dict(plan.to_dict()).to_dict() == plan.to_dict()
    raw = plan.to_dict()

    def broken(**change):
        data = copy.deepcopy(raw)
        data.update(change)
        return data

    bad_steps = [{"tool": "shell", "args": {"dataset": "$data"}}]
    file_step = [
        {"tool": "backtest", "args": {"dataset": "$data", "params": {"x_file": "/etc/passwd"}}}
    ]
    wrong_ds = [{"tool": "backtest", "args": {"dataset": "ds_other", "strategy": "sma_crossover"}}]
    cases = [
        (broken(extra=1), "unknown field"),
        (broken(intent="oracle"), "plan.intent"),
        (broken(steps=bad_steps), "plan.steps"),
        (broken(steps=file_step), "would read a file"),
        (broken(steps=wrong_ds), r"\$data"),
        (broken(budget=-1), "plan.budget"),
        (broken(budget=10_000), "plan.budget"),
        (broken(seed=-5), "plan.seed"),
        (broken(rejection_rule=" "), "rejection_rule"),
        (broken(lang="fr"), "plan.lang"),
        (broken(data={**raw["data"], "kind": "sql"}), "data.kind"),
        (broken(data={**raw["data"], "days": 5}), "data.days"),
        (broken(data={**raw["data"], "symbols": ["A B"]}), "invalid symbol"),
    ]
    for data, message in cases:
        with pytest.raises(AskError, match=message):
            ResearchPlan.from_dict(data)


def test_planner_rejects_bad_input_naming_the_argument():
    with pytest.raises(AskError, match="question"):
        plan_question("   ")
    with pytest.raises(AskError, match="lang"):
        plan_question("Is there a January effect?", lang="de")
    with pytest.raises(AskError, match="question"):
        plan_question("x" * 501)
    with pytest.raises(AskError, match="max_trials"):
        plan_question("Is momentum profitable?", max_trials=-1)
