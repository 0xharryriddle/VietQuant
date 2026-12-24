"""Market-rule questions: the rule asked about, for the venue and the date asked about.

The answer used to list the same four rules of today whatever the question said: a question about
fees named no fee, one about 2018 got the rules of 2026, and one about FX the hours of HOSE.
"""

# ruff: noqa: E501  (one question per row)

from __future__ import annotations

from datetime import date

import pytest
from test_mcp_data import Harness

from vietquant import markets
from vietquant.ask import ask, plan_question
from vietquant.ask.intents import fold
from vietquant.ask.llm import validate_proposal
from vietquant.ask.numbers import Numbers
from vietquant.ask.plan import AskError
from vietquant.markets.rulebook import RulebookCoverageError, RulebookDateError
from vietquant.recipes import get_recipe


@pytest.mark.parametrize(
    ("question", "stated"),
    [
        (
            "What is the tick size on HOSE?",
            "tick size 10 VND below 10,000 VND, 50 VND from 10,000 VND, 100 VND from 50,000 VND",
        ),
        ("Bước giá trên HNX là bao nhiêu?", "bước giá 100 VND"),
        (
            "HOSE mở cửa lúc mấy giờ?",
            "khớp lệnh định kỳ mở cửa 09:00–09:15, khớp lệnh liên tục 09:15–11:30 và 13:00–14:30",
        ),
        (
            "What are the trading hours for fx.spot?",
            "continuous trading 00:00–24:00 (America/New_York time)",
        ),
        (
            "What are the trading fees and taxes on HOSE?",
            "commission 15 bps (brokers differ), sell tax 10 bps",
        ),
        ("Phí giao dịch và thuế của phái sinh VN30F là bao nhiêu?", "hoa hồng 0,85 bps"),
        (
            "What are the margin and the multiplier of VN30F?",
            "initial margin 17%; contract multiplier 100,000",
        ),
        ("What order types does HOSE accept?", "order types LO, ATO, ATC, MTL"),
        (
            "Khối lượng tối đa mỗi lệnh trên HOSE là bao nhiêu?",
            "khối lượng tối đa mỗi lệnh 500.000",
        ),
        ("Lô giao dịch của phái sinh VN30F là bao nhiêu?", "lô giao dịch 1 hợp đồng"),
        ("Lô giao dịch crypto là bao nhiêu?", "lô giao dịch 0,00001"),
    ],
)
def test_the_rule_asked_about_is_in_the_answer(question: str, stated: str):
    card = ask(question).card
    assert card.verdict == "descriptive"
    assert stated in card.claim
    assert not any("VietQuant knows" in limit or "Không nhận ra" in limit for limit in card.limits)


def test_the_fee_recipe_answers_with_fees_in_both_languages():
    for lang, word in (("en", "sell tax 10 bps"), ("vi", "thuế khi bán 10 bps")):
        plan = get_recipe("vn-fee-rules").plan(lang=lang, seed=7)
        assert plan.meta["topics"] == ["fees"]
        assert word in ask(plan.question, lang=lang).card.claim


def test_a_dated_question_gets_the_rules_of_that_date():
    card = ask("What was the settlement cycle on HOSE in 2018?").card
    assert "on 2018-12-31: lot size 10, settlement T+3" in card.claim
    assert any(
        limit.endswith("short selling. The values given come from another period.")
        for limit in card.limits
    )
    assert all(source["title"].split(":")[0] in source["url"] for source in card.sources)
    vi = ask("Chu kỳ thanh toán trên HOSE ngày 3/9/2022 là gì?")
    assert vi.plan.meta["on"] == "2022-09-03"
    assert "thanh toán T+2" in vi.card.claim
    today = ask("What is the settlement cycle on HOSE?")
    assert "on" not in today.plan.meta and "lot size 100, settlement T+2" in today.card.claim


def test_a_version_that_cannot_be_simulated_still_states_its_facts():
    book = markets.get_rulebook("vn.vn30f")
    day = date(2023, 6, 30)
    with pytest.raises(RulebookCoverageError):
        book.at(day)
    assert book.in_force(day).rules.margin is not None and not book.in_force(day).simulable
    card = ask("Ký quỹ VN30F tháng 6/2023 là bao nhiêu?").card
    assert "vào ngày 2023-06-30: ký quỹ ban đầu 17%" in card.claim
    assert any("exchange fee 2,700 VND" in limit for limit in card.limits)


def test_a_date_before_the_record_is_not_answered_with_todays_rules():
    result = ask("What was the lot size on HOSE in 2010?")
    assert result.card.verdict == "inconclusive"
    assert "the recorded rules of vn.hose start on 2016-09-12" in result.card.claim
    assert "simulated" not in " ".join(result.card.limits)
    with pytest.raises(RulebookDateError):
        markets.get_rulebook("vn.hose").in_force(date(2010, 12, 31))


def test_only_todays_rules_on_record_is_said_for_an_older_date():
    card = ask("What was the lot size of crypto spot in 2015?").card
    assert any("Only today's rules are recorded for this venue" in limit for limit in card.limits)


def test_an_unknown_venue_is_not_answered_in_silence():
    card = ask("What are the trading hours of the Tokyo exchange?").card
    assert (
        card.limits[0]
        == "The question names no venue VietQuant knows, so these are the rules of vn.hose."
    )


@pytest.mark.parametrize(
    ("text", "day_first", "expected"),
    [
        ("ngay 20/12/2026", True, "2026-12-20"),
        ("on 12/20/2026", False, "2026-12-20"),
        ("on 3/4/2019", False, None),
        ("ngay 3/4/2019", True, "2019-04-03"),
        ("on 2024-02-29", False, "2024-02-29"),
        ("on 2023-02-29", False, None),
        ("thang 2/2024", True, "2024-02-29"),
        ("in 2018", False, "2018-12-31"),
        ("from 2015-2020", False, None),
        ("over 2000 days with seed 2020", False, None),
    ],
)
def test_a_date_is_read_only_when_it_is_one_date(text: str, day_first: bool, expected: str | None):
    found = Numbers(fold(text)).date(day_first=day_first)
    assert (found.isoformat() if found else None) == expected


def test_a_period_named_for_simulated_data_is_said_to_be_unused():
    meta = plan_question("SMA 20/50 từ 2018 đến 2020 có hiệu quả không?").meta
    assert meta["unused"] == ["2018", "2020"]
    assert "unused" not in plan_question("Does the 20/50 SMA crossover work over 2000 days?").meta


def test_the_markets_tool_dates_the_rules_of_one_venue(tmp_path):
    h = Harness(tmp_path)
    (old,) = h.ok("markets", {"market": "vn.hose", "on": "2018-06-01"})["markets"]
    (now,) = h.ok("markets", {"market": "vn.hose"})["markets"]
    assert (old["lot_size"], old["settlement_days"]) == ("10", 3)
    assert (now["lot_size"], now["settlement_days"]) == ("100", 2)
    assert old["version"]["effective"] == "2016-09-12"
    assert "allow_short" in old["version"]["carried"] and "version" not in now
    for day, suspended in (("2026-12-23", False), ("2026-12-24", True)):
        (hnx,) = h.ok("markets", {"market": "vn.hnx", "on": day})["markets"]
        assert hnx["suspended"] is suspended
    assert "needs a market" in h.err("markets", {"on": "2018-06-01"})
    assert "no rules in force" in h.err("markets", {"market": "vn.hose", "on": "2010-01-01"})
    assert "isoformat" in h.err("markets", {"market": "vn.hose", "on": "yesterday"})


def test_a_model_can_name_topics_and_a_date_but_not_invent_them():
    _, params, _ = validate_proposal(
        {"intent": "market_rules", "params": {"market": "vn.hose", "topics": ["fees"], "on": "2020-01-02"}}
    )  # fmt: skip
    assert params == {"market": "vn.hose", "topics": ["fees"], "on": "2020-01-02"}
    for bad in ({"topics": ["prices"]}, {"on": "2020-13-01"}, {"on": 2020}):
        with pytest.raises(AskError, match=r"proposal\.params"):
            validate_proposal({"intent": "market_rules", "params": bad})
