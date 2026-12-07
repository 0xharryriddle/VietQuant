"""Liquidity-adjusted VaR: hand calculations, limits, Monte Carlo and the fund.risk profile."""

import math
import random

import pytest

from vietquant.fund.risk import Position, PositionBook, liquidity_profile
from vietquant.risk.liquidity import (
    LiquidityPosition,
    bangia_spread_cost,
    bangia_spread_cost_from_spreads,
    days_to_liquidate,
    liquidation_adjusted_var,
    liquidation_horizon_factor,
    lvar_table,
    relative_spreads,
    sqrt_impact_cost,
    sqrt_time_var,
)


def test_relative_spreads_hand_values():
    # (ask - bid) / mid: (100.5 - 99.5) / 100 = 0.01; (20.1 - 19.9) / 20 = 0.01; locked quote 0
    assert relative_spreads([99.5, 19.9, 50.0], [100.5, 20.1, 50.0]) == pytest.approx(
        [0.01, 0.01, 0.0], abs=1e-15
    )


def test_bangia_spread_cost_hand_calculation():
    # Bangia et al., eq. (4): cost = 0.5 * P * (mean + a * vol)
    # P = 1,000,000, mean = 20 bp, vol = 10 bp, a = 3: 0.5 * 1e6 * 0.005 = 2,500
    assert bangia_spread_cost(1_000_000.0, 0.002, 0.001, scaling=3.0) == pytest.approx(
        2500.0, abs=1e-9
    )
    # a short position pays the same half spread; a = 0 leaves half the mean spread
    assert bangia_spread_cost(-1_000_000.0, 0.002, 0.001) == pytest.approx(2500.0, abs=1e-9)
    assert bangia_spread_cost(1_000_000.0, 0.002, 0.001, scaling=0.0) == pytest.approx(
        1000.0, abs=1e-9
    )


def test_bangia_from_spreads_parametric_and_empirical():
    spreads = [0.001, 0.002, 0.003, 0.004, 0.010]
    # mean = 0.004; squared deviations 9 + 4 + 1 + 0 + 36 = 50 (x 1e-6); vol = sqrt(50e-6 / 4)
    vol = math.sqrt(50e-6 / 4)
    res = bangia_spread_cost_from_spreads(2_000_000.0, spreads, scaling=2.0)
    assert res.method == "parametric" and res.scaling == 2.0
    assert res.mean == pytest.approx(0.004, abs=1e-15)
    assert res.vol == pytest.approx(vol, abs=1e-15)
    assert res.stressed_spread == pytest.approx(0.004 + 2.0 * vol, abs=1e-15)
    assert res.cost == pytest.approx(1_000_000.0 * (0.004 + 2.0 * vol), abs=1e-9)
    assert res.cost == pytest.approx(
        bangia_spread_cost(2_000_000.0, res.mean, res.vol, scaling=2.0), abs=1e-9
    )
    # empirical 90th percentile, linear interpolation: position 0.9 * 4 = 3.6 between 0.004 and
    # 0.010 -> 0.004 + 0.6 * 0.006 = 0.0076 (numpy.quantile default gives the same number)
    emp = bangia_spread_cost_from_spreads(2_000_000.0, spreads, method="empirical", quantile=0.9)
    assert emp.stressed_spread == pytest.approx(0.0076, abs=1e-15)
    assert emp.cost == pytest.approx(7600.0, abs=1e-9)
    # the implied scaling factor reproduces the same cost through the parametric formula
    assert emp.scaling == pytest.approx((0.0076 - 0.004) / vol, abs=1e-12)
    assert bangia_spread_cost(2_000_000.0, emp.mean, emp.vol, scaling=emp.scaling) == pytest.approx(
        emp.cost, abs=1e-9
    )
    # constant spreads: no volatility, no implied factor
    flat = bangia_spread_cost_from_spreads(100.0, [0.002] * 5, method="empirical")
    assert flat.scaling is None and flat.cost == pytest.approx(0.1, abs=1e-15)


def test_liquidation_horizon_factor_limits_and_definition():
    assert liquidation_horizon_factor(1) == 1.0
    # definition: the fraction (n - i + 1) / n is exposed on day i
    for n in (2, 5, 10, 60):
        direct = math.sqrt(sum(((n - i + 1) / n) ** 2 for i in range(1, n + 1)))
        assert liquidation_horizon_factor(n) == pytest.approx(direct, abs=1e-12)
        assert liquidation_horizon_factor(n) < math.sqrt(n)
    # tends to sqrt(n / 3): the ratio is sqrt((1 + 1/n)(1 + 1/(2n))) = 1 + 0.75 / n + O(n^-2)
    for n in (100, 10_000, 1_000_000):
        ratio = liquidation_horizon_factor(n) / math.sqrt(n / 3.0)
        assert ratio == pytest.approx(1.0 + 0.75 / n, abs=1.0 / n**2)
    assert liquidation_adjusted_var(100.0, 5) == pytest.approx(100.0 * math.sqrt(2.2), abs=1e-12)
    assert liquidation_adjusted_var(100.0, 1) == 100.0


def test_liquidation_horizon_factor_against_monte_carlo():
    # simulate the P&L of a position sold in 5 equal daily parts with iid N(0, 1) daily returns
    # (arithmetic P&L on the initial value).  40,000 paths: the standard error of a sample
    # standard deviation is sd / sqrt(2 N) = 0.0052; tolerance 3 SE.
    rng = random.Random(4)
    n, paths = 5, 40_000
    pnl = [
        sum((n - i) / n * rng.gauss(0.0, 1.0) for i in range(n))  # i = 0: the whole position
        for _ in range(paths)
    ]
    mean = sum(pnl) / paths
    sd = math.sqrt(sum((x - mean) ** 2 for x in pnl) / (paths - 1))
    factor = liquidation_horizon_factor(n)
    assert sd == pytest.approx(factor, abs=3.0 * factor / math.sqrt(2 * paths))


def test_sqrt_time_var():
    assert sqrt_time_var(100.0, 10) == pytest.approx(100.0 * math.sqrt(10.0), abs=1e-12)
    assert sqrt_time_var(100.0, 1) == 100.0
    # two half-day steps compose to one day
    assert sqrt_time_var(sqrt_time_var(100.0, 0.5), 2.0) == pytest.approx(100.0, abs=1e-12)


def test_days_to_liquidate_and_impact_match_fund_liquidity_profile():
    # 500,000 shares, ADV 1,000,000, 20% participation: 500,000 / 200,000 = 2.5 days
    assert days_to_liquidate(500_000, 1_000_000) == pytest.approx(2.5, abs=1e-15)
    assert days_to_liquidate(-500_000, 1_000_000, participation=1.0) == pytest.approx(0.5)
    # impact: |value| * Y * sigma * sqrt(Q / V) = 1e6 * 1 * 0.02 * sqrt(0.25) = 10,000
    assert sqrt_impact_cost(1_000_000.0, 4_000_000.0, 0.02) == pytest.approx(10_000.0, abs=1e-9)
    assert sqrt_impact_cost(1_000_000.0, 4_000_000.0, 0.02, impact_y=0.5) == pytest.approx(
        5_000.0, abs=1e-9
    )
    # independent implementation in the repo: fund.risk.liquidity_profile on a position book
    # (ADV in shares there, in currency here: same ratio at a fixed price)
    price = 25_000.0
    book = PositionBook(
        (
            Position("AAA", price, quantity=400_000.0, adv=1_500_000.0, daily_vol=0.018),
            Position("BBB", 40_000.0, quantity=-90_000.0, adv=250_000.0, daily_vol=0.025),
        ),
        nav=2.0e10,
    )
    prof = liquidity_profile(book, participation=0.15, impact_y=0.8)
    for line, pos in zip(prof.lines, book.positions, strict=True):
        assert days_to_liquidate(pos.quantity, pos.adv, participation=0.15) == pytest.approx(
            line.days_to_liquidate, rel=1e-12
        )
        cost = sqrt_impact_cost(line.market_value, pos.adv * pos.price, pos.daily_vol, impact_y=0.8)
        assert cost == pytest.approx(line.cost, rel=1e-12)


def test_lvar_table_lines_and_totals():
    positions = [
        # 2 days to liquidate at 20% of ADV -> factor sqrt(3 * 5 / 12)
        LiquidityPosition("AAA", 4_000_000.0, 100_000.0, 10_000_000.0, 0.02, 0.002, 0.001),
        # 0.25 days -> one day, factor 1; short position
        LiquidityPosition("BBB", -1_000_000.0, 30_000.0, 20_000_000.0, 0.015, 0.001),
    ]
    table = lvar_table(positions, participation=0.2, scaling=3.0, impact_y=1.0)
    a, b = table.lines
    assert (a.days_to_liquidate, a.horizon_days) == (pytest.approx(2.0), 2)
    assert a.horizon_factor == pytest.approx(math.sqrt(1.25), abs=1e-12)
    assert a.scaled_var == pytest.approx(100_000.0 * math.sqrt(1.25), abs=1e-6)
    assert a.spread_cost == pytest.approx(0.5 * 4e6 * 0.005, abs=1e-6)  # 10,000
    assert a.impact_cost == pytest.approx(4e6 * 0.02 * math.sqrt(0.4), abs=1e-6)
    assert a.lvar == pytest.approx(a.scaled_var + a.spread_cost + a.impact_cost, abs=1e-6)
    assert (b.days_to_liquidate, b.horizon_days, b.horizon_factor) == (
        pytest.approx(0.25),
        1,
        1.0,
    )
    assert b.scaled_var == 30_000.0
    assert b.spread_cost == pytest.approx(0.5 * 1e6 * 0.001, abs=1e-9)  # spread_vol defaults to 0
    assert b.impact_cost == pytest.approx(1e6 * 0.015 * math.sqrt(0.05), abs=1e-6)
    assert table.var == pytest.approx(130_000.0)
    assert table.lvar == pytest.approx(a.lvar + b.lvar, abs=1e-6)
    assert table.portfolio_var is None and table.diversified_lvar is None
    rows = table.rows()
    assert [r[0] for r in rows] == ["AAA", "BBB", "TOTAL"]
    assert rows[-1][1] == pytest.approx(3_000_000.0)
    assert rows[-1][3:5] == (pytest.approx(2.0), 2)
    assert rows[-1][-1] == table.lvar
    # consistent with the single-purpose functions
    assert a.spread_cost == bangia_spread_cost(4_000_000.0, 0.002, 0.001, scaling=3.0)
    assert a.impact_cost == sqrt_impact_cost(4_000_000.0, 10_000_000.0, 0.02)
    assert a.scaled_var == liquidation_adjusted_var(100_000.0, 2)
    # a diversified one-day VaR is scaled by the VaR-weighted average factor
    div = lvar_table(positions, portfolio_var=90_000.0)
    expected = 90_000.0 * table.scaled_var / 130_000.0 + table.spread_cost + table.impact_cost
    assert div.diversified_lvar == pytest.approx(expected, abs=1e-6)
    assert div.diversified_lvar < div.lvar
    # no endogenous part, no spread volatility, full participation: only the mean half spread
    plain = lvar_table(positions, participation=1.0, scaling=0.0, impact_y=0.0)
    assert plain.impact_cost == 0.0
    assert plain.lvar == pytest.approx(130_000.0 + 0.5 * 4e6 * 0.002 + 0.5 * 1e6 * 0.001, abs=1e-6)


def test_liquidity_validation():
    with pytest.raises(ValueError, match="equal length"):
        relative_spreads([1.0, 2.0], [1.1])
    with pytest.raises(ValueError, match="bids must be positive"):
        relative_spreads([0.0], [1.0])
    with pytest.raises(ValueError, match="asks must be at least"):
        relative_spreads([1.0], [0.9])
    with pytest.raises(ValueError, match="spread_mean must be non-negative"):
        bangia_spread_cost(1.0, -0.001, 0.001)
    with pytest.raises(ValueError, match="spread_vol must be non-negative"):
        bangia_spread_cost(1.0, 0.001, -0.001)
    with pytest.raises(ValueError, match="scaling must be non-negative"):
        bangia_spread_cost(1.0, 0.001, 0.001, scaling=-1.0)
    with pytest.raises(ValueError, match="position_value must be a finite number"):
        bangia_spread_cost(math.nan, 0.001, 0.001)
    with pytest.raises(ValueError, match="spreads needs at least 2"):
        bangia_spread_cost_from_spreads(1.0, [0.001])
    with pytest.raises(ValueError, match="spreads must be non-negative"):
        bangia_spread_cost_from_spreads(1.0, [0.001, -0.001])
    with pytest.raises(ValueError, match="method must be"):
        bangia_spread_cost_from_spreads(1.0, [0.001, 0.002], method="other")
    with pytest.raises(ValueError, match="quantile must be"):
        bangia_spread_cost_from_spreads(1.0, [0.001, 0.002], method="empirical", quantile=1.0)
    for days in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="days must be"):
            liquidation_horizon_factor(days)
    with pytest.raises(ValueError, match="var must be non-negative"):
        liquidation_adjusted_var(-1.0, 5)
    with pytest.raises(ValueError, match="var must be non-negative"):
        sqrt_time_var(-1.0, 5)
    with pytest.raises(ValueError, match="horizon must be positive"):
        sqrt_time_var(1.0, 0.0)
    with pytest.raises(ValueError, match="adv must be positive"):
        days_to_liquidate(100.0, 0.0)
    for participation in (0.0, 1.5, math.inf):
        with pytest.raises(ValueError, match="participation must be"):
            days_to_liquidate(100.0, 1000.0, participation=participation)
    with pytest.raises(ValueError, match="adv_value must be positive"):
        sqrt_impact_cost(1.0, 0.0, 0.02)
    with pytest.raises(ValueError, match="daily_vol must be non-negative"):
        sqrt_impact_cost(1.0, 1.0, -0.02)
    with pytest.raises(ValueError, match="impact_y must be non-negative"):
        sqrt_impact_cost(1.0, 1.0, 0.02, impact_y=-1.0)
    pos = LiquidityPosition("AAA", 1e6, 1e4, 1e7, 0.02, 0.002)
    with pytest.raises(ValueError, match="positions must not be empty"):
        lvar_table([])
    with pytest.raises(ValueError, match="unique symbols"):
        lvar_table([pos, pos])
    with pytest.raises(ValueError, match="AAA: var must be non-negative"):
        lvar_table([LiquidityPosition("AAA", 1e6, -1e4, 1e7, 0.02, 0.002)])
    with pytest.raises(ValueError, match="portfolio_var must be non-negative"):
        lvar_table([pos], portfolio_var=-1.0)
    with pytest.raises(ValueError, match="positive total var"):
        lvar_table([LiquidityPosition("AAA", 1e6, 0.0, 1e7, 0.02, 0.002)], portfolio_var=1.0)
