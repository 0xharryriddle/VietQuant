"""Financial-statement filing deadlines by rule version (Circulars 52/2012, 155/2015, 96/2020)."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from vietquant.data.vn_disclosure import (
    FILING_RULES,
    filing_rule,
    statement_available_at,
    statement_deadline,
)
from vietquant.features.fundamental_ratios import statement_available_at as features_available
from vietquant.markets.rulebook import RulebookDateError

TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def test_rule_in_force_changes_on_the_effective_dates() -> None:
    with pytest.raises(RulebookDateError):
        filing_rule(date(2012, 5, 31))
    assert filing_rule(date(2012, 6, 1)).circular == "52/2012/TT-BTC"
    assert filing_rule(date(2015, 12, 31)).circular == "52/2012/TT-BTC"
    assert filing_rule(date(2016, 1, 1)).circular == "155/2015/TT-BTC"
    # fiscal year 2020 stays under Circular 155/2015
    assert filing_rule(date(2020, 12, 31)).circular == "155/2015/TT-BTC"
    assert filing_rule(date(2021, 1, 1)).circular == "96/2020/TT-BTC"
    assert filing_rule(date(2026, 11, 27)).circular == "96/2020/TT-BTC"


def test_parent_quarterly_deadline_each_side_of_the_dates() -> None:
    # 2015 Q1 (Circular 52): 45 days; 2016 Q1 (155): 20 days; 2020 Q4 (155): 20; 2021 Q1 (96): 30
    assert statement_deadline(date(2015, 3, 31), parent=True) == date(2015, 5, 15)
    assert statement_deadline(date(2016, 3, 31), parent=True) == date(2016, 4, 20)
    assert statement_deadline(date(2020, 12, 31), parent=True) == date(2021, 1, 20)
    assert statement_deadline(date(2021, 3, 31), parent=True) == date(2021, 4, 30)


def test_values_from_circular_96_by_hand() -> None:
    q1 = date(2021, 3, 31)
    assert statement_deadline(q1) == date(2021, 4, 20)
    assert statement_deadline(q1, parent=True) == date(2021, 4, 30)
    assert statement_deadline(q1, "quarterly_reviewed") == date(2021, 5, 15)
    h1 = date(2021, 6, 30)
    assert statement_deadline(h1, "semiannual_reviewed") == date(2021, 8, 14)
    assert statement_deadline(h1, "semiannual_reviewed", parent=True) == date(2021, 8, 29)
    assert statement_deadline(date(2021, 12, 31), "annual_audited") == date(2022, 3, 31)
    assert statement_deadline(date(2020, 12, 31), "annual_audited") == date(2021, 3, 31)


def test_reviewed_quarter_has_no_day_figure_before_2021() -> None:
    assert statement_deadline(date(2020, 3, 31), "quarterly_reviewed") is None
    assert statement_deadline(date(2021, 3, 31), "quarterly_reviewed") is not None


def test_extension_of_circular_155() -> None:
    q = date(2016, 3, 31)
    assert statement_deadline(q) == date(2016, 4, 20)
    assert statement_deadline(q, extended=True) == date(2016, 4, 30)
    h = date(2016, 6, 30)
    assert statement_deadline(h, "semiannual_reviewed") == date(2016, 8, 14)
    assert statement_deadline(h, "semiannual_reviewed", extended=True) == date(2016, 8, 29)
    # no extension is encoded for the other circulars: the flag changes nothing
    assert statement_deadline(date(2021, 3, 31), extended=True) == date(2021, 4, 20)


def test_other_public_companies_owe_only_the_annual_statement() -> None:
    for kind in ("quarterly", "quarterly_reviewed", "semiannual_reviewed"):
        assert statement_deadline(date(2021, 6, 30), kind, full_disclosure=False) is None
        assert statement_available_at(date(2021, 6, 30), kind, full_disclosure=False) is None
    assert statement_deadline(date(2021, 12, 31), "annual_audited", full_disclosure=False) == date(
        2022, 3, 31
    )


def test_available_at_is_the_end_of_the_deadline_day() -> None:
    got = statement_available_at(date(2021, 3, 31))
    assert got == datetime(2021, 4, 20, 23, 59, 59, tzinfo=TZ)


def test_agrees_with_the_defaults_of_the_ratio_module_from_2021() -> None:
    for period_end, kind, parent, other in [
        (date(2022, 3, 31), "quarterly", False, "quarterly"),
        (date(2022, 3, 31), "quarterly", True, "quarterly"),
        (date(2022, 12, 31), "annual_audited", False, "annual_audited"),
        (date(2022, 6, 30), "semiannual_reviewed", False, "reviewed"),
        (date(2022, 3, 31), "quarterly_reviewed", False, "reviewed"),
    ]:
        assert statement_available_at(period_end, kind, parent=parent) == features_available(
            period_end, other, parent=parent
        )


def test_invalid_kind_and_sources() -> None:
    with pytest.raises(ValueError, match="kind must be one of"):
        statement_deadline(date(2021, 3, 31), "monthly")
    assert [r.effective for r in FILING_RULES] == sorted(r.effective for r in FILING_RULES)
    for rule in FILING_RULES:
        assert rule.sources and all(s.startswith("http") for s in rule.sources)
