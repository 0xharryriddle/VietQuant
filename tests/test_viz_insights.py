"""Chart-ready series, checked against hand-built inputs."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from vietquant.viz import insights

DAY_NS = 86_400 * 10**9


def ns(year: int, month: int, day: int) -> int:
    return int(datetime(year, month, day, tzinfo=UTC).timestamp()) * 10**9


def test_worst_drawdowns_depth_order_and_recovery() -> None:
    equity = [100.0, 110.0, 99.0, 105.0, 111.0, 120.0, 90.0, 95.0]
    stamps = [i * DAY_NS for i in range(len(equity))]
    first, second = insights.worst_drawdowns(stamps, equity)
    assert second["depth"] == pytest.approx(99 / 110 - 1)
    assert (second["start"], second["trough"], second["recovery"]) == (
        1 * 86_400_000,
        2 * 86_400_000,
        4 * 86_400_000,
    )
    assert second["length"] == 3
    assert first["depth"] == pytest.approx(-0.25)
    assert first["recovery"] is None and first["length"] == 2
    assert insights.worst_drawdowns(stamps, equity, n=1) == [first]
    assert insights.worst_drawdowns(stamps[:3], [1.0, 2.0, 3.0]) == []
    with pytest.raises(ValueError):
        insights.worst_drawdowns([1], [1.0, 2.0])


def test_annual_returns_chain_from_year_end_values() -> None:
    stamps = [ns(2020, 6, 30), ns(2020, 12, 31), ns(2021, 12, 31), ns(2022, 3, 1)]
    out = insights.annual_returns(stamps, [100.0, 120.0, 90.0, 99.0], [50.0, 50.0, 55.0, 55.0])
    assert out["years"] == [2020, 2021, 2022]
    assert out["strategy"] == pytest.approx([0.2, -0.25, 0.1])
    assert out["benchmark"] == pytest.approx([0.0, 0.1, 0.0])
    assert insights.annual_returns(stamps, [100.0, 120.0, 90.0, 99.0])["benchmark"] is None
    ruined = insights.annual_returns([ns(2020, 1, 1), ns(2021, 1, 1)], [0.0, 5.0])
    assert ruined["strategy"] == [None, None] or ruined["strategy"][1] is None
    with pytest.raises(ValueError):
        insights.annual_returns(stamps, [1.0])


def test_symbol_contribution_marks_open_quantity() -> None:
    fills = [
        {"symbol": "AAA", "side": "buy", "quantity": 10, "price": 10.0, "fee": 1.0},
        {"symbol": "AAA", "side": "sell", "quantity": 4, "price": 12.0, "fee": 1.0},
        {"symbol": "BBB", "side": "sell", "quantity": 5, "price": 20.0, "fee": 0.0},
    ]
    out = insights.symbol_contribution(fills, {"AAA": 11.0, "BBB": 18.0})
    assert out["symbols"] == ["AAA", "BBB"]
    assert out["pnl"] == pytest.approx([-54.0 + 66.0, 100.0 - 90.0])
    scaled = insights.symbol_contribution(
        [{**f, "multiplier": 2.0} for f in fills[:1]], {"AAA": 11.0}
    )
    assert scaled["pnl"] == pytest.approx([-200.0 - 1.0 + 220.0])


def test_trade_table_round_trips_and_limit() -> None:
    fills = [
        {"ts_ns": DAY_NS, "symbol": "A", "side": "buy", "quantity": 1, "price": 10.0, "fee": 0},
        {
            "ts_ns": 3 * DAY_NS,
            "symbol": "A",
            "side": "sell",
            "quantity": 1,
            "price": 11.0,
            "fee": 0,
        },
        {
            "ts_ns": 4 * DAY_NS,
            "symbol": "A",
            "side": "sell",
            "quantity": 1,
            "price": 11.0,
            "fee": 0,
        },
        {"ts_ns": 9 * DAY_NS, "symbol": "A", "side": "buy", "quantity": 1, "price": 10.0, "fee": 0},
    ]
    table = insights.trade_table(fills)
    assert table["direction"] == ["long", "short"]
    assert table["holding"] == pytest.approx([2.0, 5.0])
    assert table["ret"] == pytest.approx([0.1, 1 / 11])
    assert insights.trade_table(fills, limit=1)["direction"] == ["short"]
    assert insights.trade_table([])["symbol"] == []


def test_cost_series_buckets_fills_to_samples() -> None:
    stamps = [DAY_NS, 2 * DAY_NS, 3 * DAY_NS]
    fills = [
        {"ts_ns": 2 * DAY_NS, "quantity": 10, "price": 5.0, "fee": 0.5},
        {"ts_ns": 2 * DAY_NS + 1, "quantity": 2, "price": 5.0, "fee": 0.25},
        {"ts_ns": 9 * DAY_NS, "quantity": 1, "price": 100.0, "fee": 1.0},
    ]
    turnover, fees = insights.cost_series(stamps, [100.0, 100.0, 50.0], fills)
    assert turnover == pytest.approx([0.0, 0.5, 2.2])
    assert fees == pytest.approx([0.0, 0.5, 1.75])


def test_rolling_beta_and_correlation() -> None:
    bench = [0.01, -0.02, 0.015, 0.03, -0.01, 0.005]
    beta, corr = insights.rolling_beta_correlation([2 * b for b in bench], bench, 3)
    assert beta[:3] == [None, None, None] and len(beta) == len(bench) + 1
    assert beta[3:] == pytest.approx([2.0] * 4)
    assert corr[3:] == pytest.approx([1.0] * 4)
    flat = insights.rolling_beta_correlation([0.1] * 4, [0.0] * 4, 3)
    assert flat[0][3:] == [None, None] and flat[1][3:] == [None, None]
    with pytest.raises(ValueError):
        insights.rolling_beta_correlation([0.1], [0.1, 0.2], 3)
    with pytest.raises(ValueError):
        insights.rolling_beta_correlation([0.1], [0.1], 1)


def test_allocation_keeps_top_symbols_and_sums_the_rest() -> None:
    out = insights.allocation(
        [1, 2], ["A", "B", "C", "D"], [[0.5, 0.1, 0.2, 0.05], [0.4, -0.1, 0.3, 0.05]], top=2
    )
    assert out["symbols"] == ["A", "C", "Other"]
    assert out["values"] == [pytest.approx([0.5, 0.2, 0.15]), pytest.approx([0.4, 0.3, -0.05])]
    assert insights.allocation([1], ["A"], [[1.0]], top=3)["symbols"] == ["A"]
    with pytest.raises(ValueError):
        insights.allocation([1, 2], ["A"], [[1.0]])


def test_qq_points_are_standardised_and_symmetric() -> None:
    returns = [-0.03, -0.01, 0.0, 0.01, 0.03]
    qq = insights.qq_points(returns)
    assert qq is not None
    assert qq["theoretical"] == pytest.approx([-q for q in reversed(qq["theoretical"])])
    assert qq["sample"] == sorted(qq["sample"])
    assert sum(qq["sample"]) == pytest.approx(0.0)
    assert insights.qq_points([0.1, 0.1, 0.1]) is None
    assert insights.qq_points([0.1, 0.2]) is None
    assert len(insights.qq_points([i / 1000 for i in range(1000)], max_points=50)["sample"]) == 50  # type: ignore[index]


def test_volume_profile_and_spread_histogram() -> None:
    trades = [
        {"price": 1.00, "qty": 2.0, "side": "buy"},
        {"price": 1.01, "qty": 3.0, "side": "sell"},
        {"price": 1.01, "qty": 1.0, "side": "buy"},
        {"price": 1.03, "qty": 4.0, "side": "sell"},
    ]
    profile = insights.volume_profile(trades, 0.01)
    assert profile["price"] == pytest.approx([1.00, 1.01, 1.02, 1.03])
    assert profile["buy"] == [2.0, 1.0, 0.0, 0.0]
    assert profile["sell"] == [0.0, 3.0, 0.0, 4.0]
    wide = insights.volume_profile(trades, 0.01, max_bins=2)
    assert len(wide["price"]) == 2 and sum(wide["buy"]) + sum(wide["sell"]) == 10.0
    assert insights.volume_profile([], 0.01)["price"] == []
    with pytest.raises(ValueError):
        insights.volume_profile(trades, 0.0)
    hist = insights.spread_histogram([0.01, 0.01, 0.02, None, float("nan"), 5.0], 0.01)
    assert hist["ticks"][:2] == [1, 2] and hist["count"][:2] == [2, 1]
    assert hist["ticks"][-1] == 20 and hist["count"][-1] == 1
    assert insights.spread_histogram([None], 0.01) == {"ticks": [], "count": []}


def test_maker_decomposition_splits_spread_capture_from_inventory() -> None:
    capture, inventory = insights.maker_decomposition(
        [1, 2, 3],
        [0.0, 2.5, 1.0],
        [{"ts_ns": 2, "price": 99.0, "qty": 2.0, "side": "buy"}],
        [1, 2, 3],
        [100.0, 100.0, 99.5],
    )
    assert capture == [0.0, 2.0, 2.0]
    assert inventory == pytest.approx([0.0, 0.5, -1.0])
    sell, _ = insights.maker_decomposition(
        [5], [0.0], [{"ts_ns": 4, "price": 101.0, "qty": 1.0, "side": "sell"}], [1], [100.0]
    )
    assert sell == [1.0]
    with pytest.raises(ValueError):
        insights.maker_decomposition([1], [0.0, 1.0], [], [], [])
