from __future__ import annotations

import math
import random
from decimal import Decimal

import pytest

from vietquant.core.domain import Instrument, Side
from vietquant.market.book import BookLevel, BookSnapshot, Trade
from vietquant.market.flow import FlowParams, simulate_market
from vietquant.market.micro import (
    depth_imbalance,
    kyle_lambda,
    microprices,
    microstructure_summary,
    mid_changes,
    mid_prices,
    order_flow_imbalance,
    price_impact_curve,
    realized_volatility,
    spreads,
    trade_sign_autocorrelation,
    vwap,
)

D = Decimal


def snap(bid: tuple[str, int], ask: tuple[str, int], ts: int = 0) -> BookSnapshot:
    return BookSnapshot(
        ts,
        (BookLevel(D(bid[0]), D(bid[1]), 1),),
        (BookLevel(D(ask[0]), D(ask[1]), 1),),
    )


def trade(price: str, qty: int, side: Side) -> Trade:
    return Trade(0, D(price), D(qty), side, 1, 2)


def test_ofi_matches_hand_computed_cks_example() -> None:
    snapshots = [
        snap(("100", 10), ("101", 8)),
        snap(("100", 12), ("101", 5)),  # same prices: (12 - 10) + (8 - 5) = 5
        snap(("101", 4), ("102", 6)),  # bid up: +4; ask up: +5 (previous ask size)
        snap(("100", 7), ("101", 3)),  # bid down: -4 (previous bid size); ask down: -3
    ]
    assert order_flow_imbalance(snapshots) == [0.0, 5.0, 9.0, -7.0]
    assert order_flow_imbalance(snapshots[:1]) == [0.0]
    assert order_flow_imbalance([]) == []


def test_mid_microprice_spread_formulas() -> None:
    snapshots = [snap(("99.99", 6), ("100.01", 2)), snap(("100.00", 1), ("100.04", 1))]
    assert mid_prices(snapshots) == [pytest.approx(100.0), pytest.approx(100.02)]
    assert spreads(snapshots) == [pytest.approx(0.02), pytest.approx(0.04)]
    # Heavy bid queue pulls the microprice toward the ask.
    assert microprices(snapshots)[0] == pytest.approx((99.99 * 2 + 100.01 * 6) / 8)
    assert microprices(snapshots)[1] == pytest.approx(100.02)
    assert mid_changes(snapshots) == [pytest.approx(0.02)]


def test_one_sided_snapshot_is_rejected() -> None:
    one_sided = BookSnapshot(0, (BookLevel(D("1"), D("1"), 1),), ())
    for fn in (mid_prices, microprices, spreads, order_flow_imbalance):
        with pytest.raises(ValueError):
            fn([one_sided, one_sided])


def test_depth_imbalance_levels() -> None:
    s = BookSnapshot(
        0,
        (BookLevel(D("99"), D(3), 1), BookLevel(D("98"), D(7), 2)),
        (BookLevel(D("100"), D(1), 1), BookLevel(D("101"), D(1), 1)),
    )
    assert depth_imbalance(s, 1) == pytest.approx(0.5)
    assert depth_imbalance(s, 2) == pytest.approx(8 / 12)


def test_realized_volatility_and_vwap() -> None:
    prices = [100.0, 101.0, 100.0]
    expected = math.sqrt(math.log(1.01) ** 2 + math.log(100 / 101) ** 2)
    assert realized_volatility(prices) == pytest.approx(expected)
    assert realized_volatility(prices, periods_per_year=100) == pytest.approx(
        math.sqrt(expected**2 / 2 * 100)
    )
    with pytest.raises(ValueError):
        realized_volatility([100.0])
    with pytest.raises(ValueError):
        realized_volatility([100.0, 0.0])

    trades = [trade("10", 1, Side.BUY), trade("20", 3, Side.SELL)]
    assert vwap(trades) == pytest.approx(70 / 4)
    with pytest.raises(ValueError):
        vwap([])


def test_trade_sign_autocorrelation() -> None:
    alternating = [trade("1", 1, Side.BUY if i % 2 == 0 else Side.SELL) for i in range(6)]
    lag1, lag2, beyond = trade_sign_autocorrelation(alternating, [1, 2, 6])
    assert lag1 == pytest.approx(-5 / 6)
    assert lag2 == pytest.approx(4 / 6)
    assert beyond is None
    constant = [trade("1", 1, Side.BUY)] * 5
    assert trade_sign_autocorrelation(constant, [1]) == [None]
    with pytest.raises(ValueError):
        trade_sign_autocorrelation(alternating, [0])


def test_kyle_lambda_recovers_known_slope() -> None:
    x = [float(v) for v in range(-20, 21)]
    exact = [0.003 * v + 0.001 for v in x]
    slope, intercept, r2 = kyle_lambda(x, exact)
    assert slope == pytest.approx(0.003) and intercept == pytest.approx(0.001)
    assert r2 == pytest.approx(1.0)

    rng = random.Random(5)
    noisy = [0.003 * v + rng.gauss(0, 0.01) for v in x * 10]
    slope, _, r2 = kyle_lambda(x * 10, noisy)
    assert slope == pytest.approx(0.003, abs=5e-4)
    assert 0.0 < r2 < 1.0

    with pytest.raises(ValueError):
        kyle_lambda([1.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        kyle_lambda([1.0], [1.0])
    with pytest.raises(ValueError):
        kyle_lambda([1.0, 2.0], [1.0])


def test_price_impact_curve_is_monotone_for_linear_impact() -> None:
    x = [float(v) for v in range(-50, 50)]
    curve = price_impact_curve(x, [0.002 * v for v in x], bins=5)
    assert len(curve) == 5
    flows = [c[0] for c in curve]
    assert flows == sorted(flows)
    assert all(impact == pytest.approx(0.002 * flow) for flow, impact in curve)
    with pytest.raises(ValueError):
        price_impact_curve([1.0], [1.0], bins=2)


def test_summary_on_simulated_session() -> None:
    sim = simulate_market(Instrument("SIM"), FlowParams(), duration_s=30, seed=11)
    summary = microstructure_summary(sim.snapshots, sim.trades)
    assert summary["snapshots"] == len(sim.snapshots)
    assert summary["trades"] == len(sim.trades)
    assert summary["mean_spread"] is not None and summary["mean_spread"] > 0
    assert summary["vwap"] == pytest.approx(vwap(sim.trades))
    # Buy pressure at the touch must raise the mid: Kyle's lambda is positive and significant.
    assert summary["kyle_lambda"] is not None and summary["kyle_lambda"] > 0
    assert summary["kyle_r2"] is not None and summary["kyle_r2"] > 0.05
