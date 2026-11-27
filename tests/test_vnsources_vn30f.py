"""VN30F rules read in the VSDC decisions: position counting, alert levels, dated regimes."""

from __future__ import annotations

import random
from datetime import date
from decimal import Decimal

import pytest

from vietquant.markets.rulebook import RulebookDateError
from vietquant.markets.vn30f import (
    CLEARING_REGIMES,
    POSITION_LIMITS,
    SOURCES,
    check_position_limit,
    clearing_regime,
    margin_status,
    position_count,
    position_limit,
    position_limit_status,
)

D = Decimal


def test_position_count_hand_computed() -> None:
    book = {"2612": (10, 3), "2701": (2, 9), "2703": (5, 5)}
    # ordinary: months net to 7, 7 and 0
    assert position_count(book) == 14
    # omnibus: the larger side of each month, 10 + 9 + 5
    assert position_count(book, omnibus=True) == 24
    assert position_count({}) == 0


def test_position_count_properties() -> None:
    rng = random.Random(7)
    for _ in range(200):
        book = {m: (rng.randint(0, 50), rng.randint(0, 50)) for m in range(rng.randint(0, 5))}
        ordinary = position_count(book)
        omnibus = position_count(book, omnibus=True)
        assert 0 <= ordinary <= omnibus
        flat = {m: (max(a, b), 0) for m, (a, b) in book.items()}
        assert position_count(flat) == position_count(flat, omnibus=True) == omnibus


@pytest.mark.parametrize("bad", [(-1, 0), (0, -2), (True, 0), (1.5, 0)])
def test_position_count_rejects_bad_quantities(bad: tuple) -> None:
    with pytest.raises(ValueError, match="nonnegative integer"):
        position_count({"2612": bad})


@pytest.mark.parametrize("investor", sorted(POSITION_LIMITS))
def test_position_limit_status_levels_match_the_breach_rule(investor: str) -> None:
    limit = position_limit(investor)
    eighty, ninety = limit * 8 // 10, limit * 9 // 10
    cases = {
        eighty - 1: "ok",
        eighty: "warning1",
        ninety - 1: "warning1",
        ninety: "warning2",
        limit - 1: "warning2",
        limit: "breach",
        limit + 10: "breach",
    }
    for count, level in cases.items():
        assert position_limit_status(investor, count) == level
        # reaching the limit is the top alert level, and is refused by check_position_limit
        assert (check_position_limit(investor, count) is not None) == (level == "breach")


def test_position_limit_status_rejects_bad_counts() -> None:
    with pytest.raises(ValueError, match="nonnegative integer"):
        position_limit_status("individual", -1)
    with pytest.raises(ValueError, match="investor_type"):
        position_limit_status("fund", 1)


def test_clearing_regime_on_each_side_of_the_effective_dates() -> None:
    with pytest.raises(RulebookDateError):
        clearing_regime(date(2023, 8, 9))
    first = clearing_regime(date(2023, 8, 10))
    assert first.decision == "12/QD-HDTV"
    assert first.position_limit_notice == "30 days"
    assert "usage ratio" in first.margin_monitoring
    assert clearing_regime(date(2025, 5, 4)) is first
    krx = clearing_regime(date(2025, 5, 5))
    assert krx.decision == "26/QD-HDTV"
    assert krx.position_limit_notice == "2 working days"
    assert "required margin" in krx.margin_monitoring
    assert clearing_regime(date(2026, 11, 27)) is krx


def test_clearing_regimes_are_ordered_and_sourced() -> None:
    dates = [r.effective for r in CLEARING_REGIMES]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    for regime in CLEARING_REGIMES:
        assert regime.sources and all(s.startswith("https://") for s in regime.sources)


@pytest.mark.parametrize(
    ("usage", "status"),
    [
        ("0.7999", "safe"),
        ("0.80", "warning"),
        ("0.8999", "warning"),
        ("0.90", "top_up"),
        ("0.9999", "top_up"),
        ("1.00", "liquidate"),
        ("1.50", "liquidate"),
    ],
)
def test_margin_status_levels_are_reached_with_greater_or_equal(usage: str, status: str) -> None:
    assert margin_status(D(usage)) == status


def test_sources_are_links() -> None:
    for key in ("vsdc_qd26", "vsdc_qd12", "hnx_krx_derivatives", "hose_krx_notice"):
        assert SOURCES[key].startswith("http")
