"""The structured claim check: fixed phrasings agree with the card's own figures, or are reported.

Expected values are worked by hand from the numbers in each case, never taken from the code under
test: a NAV that goes from 100 to 80 returned (80 - 100) / 100 = -20%, which a ``pct`` metric
stores as -0.2 and the claim writes as "−20.0%".
"""

from __future__ import annotations

import pytest

from vietquant.card import Metric, ResearchCard
from vietquant.card.claims import VERDICT_PHRASES, check_claim, check_evidence

NAV_RETURN = (80 - 100) / 100  # -0.2, the hand oracle


def card(claim: str, *metrics: Metric, verdict: str = "descriptive", lang: str = "en"):
    return ResearchCard(
        kind="backtest", title="NAV", question="Did NAV grow?", claim=claim, verdict=verdict,
        lang=lang, metrics=metrics,
    ).sealed()  # fmt: skip


NET = Metric("net", "Net return", NAV_RETURN, "pct", 1)
NET_VI = Metric("net", "Lợi suất ròng", NAV_RETURN, "pct", 1)


def test_a_figure_written_as_the_metric_is_checked():
    result = check_claim(card("The fund had a net return of −20.0% over the year.", NET))
    assert result.status == "partly_checked" and result.contradictions == ()
    assert result.checked == ("'net return of −20.0%' agrees with metric net",)


@pytest.mark.parametrize(
    ("claim", "why"),
    [
        ("The fund had a net return of 20.0% over the year.", "sign"),
        ("The fund had a net return of −2.0% over the year.", "value"),
        ("The fund had a net return of −0.2 over the year.", "unit"),
        ("The fund had a net return of −20.0 bps over the year.", "unit"),
        ("The fund had a net return of −21% over the year.", "value at the precision written"),
    ],
)
def test_a_changed_sign_value_or_unit_is_a_contradiction(claim, why):
    result = check_claim(card(claim, NET))
    assert result.status == "contradicted", why
    assert "metric net" in result.contradictions[0]


def test_the_precision_written_decides_equality():
    # -20% at 0 decimals and -20.04% at 2 both round from -0.2004 (hand: -0.2004 * 100 = -20.04)
    near = Metric("net", "Net return", -0.2004, "pct", 2)
    assert check_claim(card("Net return of −20%.", near)).status == "partly_checked"
    assert check_claim(card("Net return of −20.04%.", near)).status == "partly_checked"
    assert check_claim(card("Net return of −20.10%.", near)).status == "contradicted"


def test_free_text_is_unchecked_not_confirmed():
    # review probe P01: the metric is -20%, the sentence says it grew; no phrasing matches
    result = check_claim(card("NAV increased by 20 percent.", NET, verdict="supported"))
    assert result.status == "unchecked" and result.checked == () and result.contradictions == ()


def test_only_linking_words_may_sit_between_label_and_figure():
    pods = Metric("pods", "Pods", 4, "int", 0)
    result = check_claim(card("The fund with 4 pods returned 12.3% net.", pods))
    assert result.status == "unchecked"  # "returned" is not a linking word; 12.3% is not pods
    later = Metric("treat", "hierarchical risk parity", 0.29, "number", 2)
    text = (
        "The Sharpe ratio of hierarchical risk parity was 0.29; the probability that "
        "hierarchical risk parity is better is 6%."
    )
    assert check_claim(card(text, later)).status == "partly_checked"  # first mention only


def test_vietnamese_numbers_and_signs():
    assert check_claim(card("Lợi suất ròng −20,0% trong năm.", NET_VI, lang="vi")).status == (
        "partly_checked"
    )
    assert check_claim(card("Lợi suất ròng là 20,0% trong năm.", NET_VI, lang="vi")).status == (
        "contradicted"
    )
    lots = Metric("lot", "Lô giao dịch", 1260, "int", 0)
    assert check_claim(card("Lô giao dịch 1.260 cổ phiếu.", lots, lang="vi")).checked
    assert check_claim(card("Lô giao dịch 1.250 cổ phiếu.", lots, lang="vi")).contradictions


def test_a_plus_minus_band_is_compared_by_magnitude():
    band = Metric("band", "Price band", 0.07, "pct", 0)
    assert check_claim(card("HOSE: daily price band ±7%.", band)).status == "partly_checked"
    assert check_claim(card("HOSE: daily price band ±10%.", band)).status == "contradicted"


DSR = Metric("deflated_sharpe", "Deflated Sharpe probability", 0.86, "pct", 0,
             "best of 2 trials; bar 95%")  # fmt: skip


@pytest.mark.parametrize(
    ("tail", "status"),
    [
        ("is 86%, below the 95% bar", "partly_checked"),
        ("is 86% (below the 95% bar)", "partly_checked"),
        ("is 86%, above the 95% bar", "contradicted"),  # 86 > 95 is false
        ("is 86%, below the 90% bar", "contradicted"),  # the card records the bar as 95%
        ("is 96%, meeting the 95% bar", "partly_checked"),  # 96 >= 95, but 96% is not the DSR
    ],
)
def test_a_figure_against_a_bar_must_hold_and_use_the_recorded_bar(tail, status):
    text = f"After 2 trials the deflated Sharpe probability of the best configuration {tail}."
    assert check_claim(card(text, DSR)).status == status


def test_a_bar_at_the_rounding_edge_is_not_a_contradiction():
    # 0.948 is written as 95% at 0 decimals and is still below the 95% bar
    edge = Metric("deflated_sharpe", "Deflated Sharpe probability", 0.948, "pct", 0, "bar 95%")
    text = "The deflated Sharpe probability of the best configuration is 95%, below the 95% bar."
    assert check_claim(card(text, edge)).contradictions == ()


def test_vietnamese_bars():
    vi = Metric("deflated_sharpe", "Xác suất Sharpe giảm phát", 0.86, "pct", 0,
                "tốt nhất trong 2 lần thử; ngưỡng 95%")  # fmt: skip
    ok = "xác suất Sharpe giảm phát của cấu hình tốt nhất là 86%, dưới ngưỡng 95%."
    assert check_claim(card(ok, vi, lang="vi")).status == "partly_checked"
    bad = "xác suất Sharpe giảm phát của cấu hình tốt nhất là 86%, vượt ngưỡng 95%."
    assert check_claim(card(bad, vi, lang="vi")).status == "contradicted"


@pytest.mark.parametrize(
    ("lang", "claim", "verdict", "status"),
    [
        ("en", "…, so the hypothesis is not supported.", "not_supported", "partly_checked"),
        ("en", "…, so the hypothesis is supported.", "not_supported", "contradicted"),
        ("en", "…, so the hypothesis is inconclusive.", "supported", "contradicted"),
        ("en", "…, so the hypothesis is not supported.", "descriptive", "contradicted"),
        ("vi", "…, nên giả thuyết không được ủng hộ.", "not_supported", "partly_checked"),
        ("vi", "…, nên giả thuyết được ủng hộ.", "not_supported", "contradicted"),
        ("vi", "…, nên giả thuyết chưa đủ bằng chứng.", "inconclusive", "partly_checked"),
    ],
)
def test_the_verdict_phrase_must_name_the_verdict(lang, claim, verdict, status):
    assert check_claim(card(claim, verdict=verdict, lang=lang)).status == status


def test_the_verdict_phrases_are_the_ones_the_ask_engine_writes():
    from vietquant.ask.run import _VERDICT_WORD

    assert VERDICT_PHRASES == _VERDICT_WORD


def with_evidence(verdict: str = "not_supported", **evidence):
    return ResearchCard(
        kind="study", title="Study", question="q", claim="c", verdict=verdict, evidence=evidence
    ).sealed()


@pytest.mark.parametrize(
    ("trials", "contradicts"),
    [
        ({"n": 4, "budget": 3}, True),  # 4 > 3
        ({"n": 3, "budget": 3}, False),
        ({"n": 1, "budget": 0}, True),
        ({"n": 4, "budget": None}, False),  # no budget recorded
        ({"n": True, "budget": 0}, False),  # not whole numbers: the trials rule reports those
        ({"n": 4.0, "budget": 3}, False),
        ("four", False),
    ],
)
def test_more_trials_than_the_budget(trials, contradicts):
    found = check_evidence(with_evidence(trials=trials))
    assert bool(found) is contradicts
    if contradicts:
        assert "more trials were counted than the budget allowed" in found[0]


@pytest.mark.parametrize(
    ("verdict", "eligibility", "contradicts"),
    [
        ("supported", "blocked", True),
        ("supported", "limited", False),
        ("supported", "eligible_within_record", False),
        ("inconclusive", "blocked", False),
        ("supported", None, False),
    ],
)
def test_a_supported_verdict_needs_an_eligibility_that_is_not_blocked(
    verdict, eligibility, contradicts
):
    fields = {} if eligibility is None else {"eligibility": eligibility}
    assert bool(check_evidence(with_evidence(verdict, **fields))) is contradicts


@pytest.mark.parametrize(
    "checked,total,scope",
    [(0, 0, "none"), (3, 20, "exhaustive"), (5, 4, "sampled"), (True, 1, "exhaustive")],
)
def test_a_seal_does_not_validate_impossible_audit_coverage(checked, total, scope):
    ev = dict(
        lookahead_audit="pass",
        lookahead_checked=checked,
        lookahead_candidates=total,
        lookahead_scope=scope,
    )
    assert check_evidence(with_evidence(**ev))
    assert not check_evidence(
        with_evidence(
            **{
                **ev,
                "lookahead_checked": 3,
                "lookahead_candidates": 20,
                "lookahead_scope": "sampled",
            }
        )
    )


def test_the_check_reads_only_the_card():
    one = card("The fund had a net return of 20.0% over the year.", NET)
    assert check_claim(one) == check_claim(one)
    assert one.claim == "The fund had a net return of 20.0% over the year."
