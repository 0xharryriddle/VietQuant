"""Covered warrants: Decision 22 art. 30(2)(b) limits and the Circular 122/2025 settlement price."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.markets.vn_cw import (
    CW_SETTLEMENT_DAYS,
    cw_cash_settlement,
    cw_settlement_price,
    hose_cw,
    warrant_limits,
)

D = Decimal


def test_limits_by_hand_for_a_call() -> None:
    # underlying 20,050 (tick 50): band 7% -> ceiling 21,450, floor 18,650; N = 3
    # ceiling = 1000 + 1400/3 = 1466.67 -> 1460; floor = 1000 - 1400/3 = 533.33 -> 540
    assert warrant_limits(D(1000), D(20050), D(3)) == (D(540), D(1460))


def test_floor_at_or_below_zero_is_one_tick() -> None:
    # N = 1: floor = 10 - 1400 < 0 -> the smallest tick (10 VND); ceiling = 10 + 1400
    floor, ceiling = warrant_limits(D(10), D(20050), D(1))
    assert (floor, ceiling) == (D(10), D(1410))
    # exactly zero is also one tick
    floor, _ = warrant_limits(D(1400), D(20050), D(1))
    assert floor == D(10)


def test_no_wide_first_day_band_for_warrants() -> None:
    rules = hose_cw(3)
    assert rules.wide_band is None and rules.wide_band_after_days is None
    assert rules.ticks.tick(D(1)) == rules.ticks.tick(D(100000)) == D(10)
    assert rules.lot_size == D(100) and rules.max_order_quantity == D(500000)


def test_settlement_price_is_the_mean_of_five_closes() -> None:
    assert CW_SETTLEMENT_DAYS == 5
    assert cw_settlement_price([10, 11, 12, 13, 14]) == D(12)
    assert cw_settlement_price(["20050", "20100", 19950, 20000.5, D("20150")]) == D("20050.1")


@pytest.mark.parametrize("closes", [[], [1, 2, 3, 4], [1, 2, 3, 4, 5, 6]])
def test_settlement_price_needs_exactly_five_closes(closes: list) -> None:
    with pytest.raises(ValueError, match="5 closes"):
        cw_settlement_price(closes)


@pytest.mark.parametrize("bad", [0, -1, "NaN", "Infinity"])
def test_settlement_price_rejects_bad_closes(bad: object) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        cw_settlement_price([10, 10, 10, 10, bad])  # type: ignore[list-item]


def test_cash_settlement_uses_the_settlement_price() -> None:
    price = float(cw_settlement_price([24000, 24200, 24400, 24600, 24800]))
    assert price == 24400.0
    # call, strike 22,000, N = 4: (24,400 - 22,000) / 4 = 600 per warrant
    assert cw_cash_settlement(price, 22000.0, 4.0) == pytest.approx(600.0)
    assert cw_cash_settlement(price, 26000.0, 4.0) == 0.0
