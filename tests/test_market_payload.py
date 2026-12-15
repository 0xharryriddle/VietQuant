"""The order-book dashboard chart series."""

from __future__ import annotations

import pytest

from vietquant.market.payload import maker_decomposition, spread_histogram, volume_profile


def test_volume_profile_and_spread_histogram() -> None:
    trades = [
        {"price": 1.00, "qty": 2.0, "side": "buy"},
        {"price": 1.01, "qty": 3.0, "side": "sell"},
        {"price": 1.01, "qty": 1.0, "side": "buy"},
        {"price": 1.03, "qty": 4.0, "side": "sell"},
    ]
    profile = volume_profile(trades, 0.01)
    assert profile["price"] == pytest.approx([1.00, 1.01, 1.02, 1.03])
    assert profile["buy"] == [2.0, 1.0, 0.0, 0.0]
    assert profile["sell"] == [0.0, 3.0, 0.0, 4.0]
    wide = volume_profile(trades, 0.01, max_bins=2)
    assert len(wide["price"]) == 2 and sum(wide["buy"]) + sum(wide["sell"]) == 10.0
    assert volume_profile([], 0.01)["price"] == []
    with pytest.raises(ValueError):
        volume_profile(trades, 0.0)
    hist = spread_histogram([0.01, 0.01, 0.02, None, float("nan"), 5.0], 0.01)
    assert hist["ticks"][:2] == [1, 2] and hist["count"][:2] == [2, 1]
    assert hist["ticks"][-1] == 20 and hist["count"][-1] == 1
    assert spread_histogram([None], 0.01) == {"ticks": [], "count": []}


def test_maker_decomposition_splits_spread_capture_from_inventory() -> None:
    capture, inventory = maker_decomposition(
        [1, 2, 3],
        [0.0, 2.5, 1.0],
        [{"ts_ns": 2, "price": 99.0, "qty": 2.0, "side": "buy"}],
        [1, 2, 3],
        [100.0, 100.0, 99.5],
    )
    assert capture == [0.0, 2.0, 2.0]
    assert inventory == pytest.approx([0.0, 0.5, -1.0])
    sell, _ = maker_decomposition(
        [5], [0.0], [{"ts_ns": 4, "price": 101.0, "qty": 1.0, "side": "sell"}], [1], [100.0]
    )
    assert sell == [1.0]
    with pytest.raises(ValueError):
        maker_decomposition([1], [0.0, 1.0], [], [], [])
