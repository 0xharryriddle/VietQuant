"""Tests for vietquant.fund.sizing (oracles J2-J6 re-verified by hand; FundResearch section 10)."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.fund.sizing import (
    capacity_estimate,
    fundamental_law_ir,
    gz_floor,
    gz_risky_allocation,
    kelly_drawdown_probability,
    kelly_fraction,
    kelly_fraction_for_drawdown_probability,
    kelly_fraction_series,
    kelly_growth_rate,
    kelly_growth_ratio,
    kelly_multi,
    kelly_multi_growth,
    required_breadth,
    required_ic,
    transfer_coefficient,
    wealth_drawdown_probability,
)
from vietquant.optimal.impact import sqrt_impact

# ---- oracles


def test_j2_capacity_optimum():
    # a=0.005, Y=1, sigma=0.02, V=1e8: k = 0.02/sqrt(1e8) = 2e-6, Q* = (0.01/6e-6)^2
    c = capacity_estimate(0.005, 0.02, 1e8)
    assert c.k == pytest.approx(2e-6, rel=1e-12)
    assert c.q_star == pytest.approx((0.01 / 6e-6) ** 2, rel=1e-12)
    assert c.q_star == pytest.approx(2.7778e6, rel=1e-4)
    assert c.impact_cost == pytest.approx(0.005 * 2 / 3, rel=1e-12)
    assert c.net_profit == pytest.approx(c.q_star * 0.005 / 3, rel=1e-12)


def test_capacity_is_the_profit_maximiser_and_matches_sqrt_impact():
    a, s, v = 0.004, 0.015, 5e7
    c = capacity_estimate(a, s, v, y=0.8)

    def profit(q: float) -> float:
        return q * (a - sqrt_impact(q, v, s, 0.8))

    assert c.impact_cost == pytest.approx(sqrt_impact(c.q_star, v, s, 0.8))
    assert profit(c.q_star) == pytest.approx(c.net_profit, rel=1e-12)
    assert profit(c.q_star) > profit(c.q_star * 0.9)
    assert profit(c.q_star) > profit(c.q_star * 1.1)


def test_j3_kelly_and_half_kelly_growth():
    f = kelly_fraction(0.08, 0.16)
    assert f == pytest.approx(3.125, abs=1e-12)
    full = kelly_growth_rate(f, 0.08, 0.16)
    half = kelly_growth_rate(0.5 * f, 0.08, 0.16)
    assert full == pytest.approx(0.125, abs=1e-12)
    assert half == pytest.approx(0.09375, abs=1e-12)
    assert half / full == pytest.approx(0.75, abs=1e-12)
    assert kelly_growth_ratio(0.5) == pytest.approx(0.75, abs=1e-15)
    assert kelly_fraction(0.08, 0.16, fraction=0.5) == pytest.approx(1.5625, abs=1e-12)
    assert kelly_growth_ratio(2.0) == 0.0


def test_j4_kelly_drawdown_probability():
    assert kelly_drawdown_probability(0.5, 1.0) == pytest.approx(0.5, abs=1e-15)
    assert kelly_drawdown_probability(0.5, 0.5) == pytest.approx(0.125, abs=1e-15)
    assert kelly_drawdown_probability(0.5, 0.25) == pytest.approx(0.5**7, abs=1e-15)
    assert kelly_drawdown_probability(0.5, 0.25) == pytest.approx(0.0078125, abs=1e-12)
    assert kelly_drawdown_probability(0.5, 2.0) == 1.0


def test_drawdown_probability_from_gbm_parameters_matches_kelly_multiple():
    # half Kelly on mu=0.08, sigma=0.16, r=0: m = 0.09375, v^2 = 0.0625 -> exponent 3
    p = wealth_drawdown_probability(0.5, 1.5625, 0.08, 0.16)
    assert p == pytest.approx(0.125, abs=1e-12)
    # twice Kelly: zero log growth -> certain drawdown
    assert wealth_drawdown_probability(0.5, 6.25, 0.08, 0.16) == 1.0
    # a positive risk-free rate lowers the probability
    assert wealth_drawdown_probability(0.5, 1.5625, 0.08, 0.16, rf=0.02) < p


def test_kelly_fraction_for_target_drawdown_probability_inverts():
    assert kelly_fraction_for_drawdown_probability(0.5, 0.125) == pytest.approx(0.5, abs=1e-12)
    for c in (0.2, 0.5, 0.9):
        p = kelly_drawdown_probability(0.7, c)
        assert kelly_fraction_for_drawdown_probability(0.7, p) == pytest.approx(c, rel=1e-12)


def test_j5_grossman_zhou_cushion():
    # k = 0.08/0.16^2 = 3.125; floor 80
    assert gz_floor(100.0, 0.8) == pytest.approx(80.0)
    assert gz_risky_allocation(100.0, 100.0, 0.8, 0.08, 0.16) == pytest.approx(62.5, abs=1e-12)
    assert gz_risky_allocation(90.0, 100.0, 0.8, 0.08, 0.16) == pytest.approx(31.25, abs=1e-12)
    assert gz_risky_allocation(80.0, 100.0, 0.8, 0.08, 0.16) == 0.0
    assert gz_risky_allocation(75.0, 100.0, 0.8, 0.08, 0.16) == 0.0
    # fractional multiplier and leverage cap
    assert gz_risky_allocation(
        100.0, 100.0, 0.8, 0.08, 0.16, multiplier_scale=0.5
    ) == pytest.approx(31.25)
    assert gz_risky_allocation(100.0, 100.0, 0.8, 0.08, 0.16, max_leverage=0.5) == pytest.approx(
        50.0
    )


def test_j6_fundamental_law():
    assert fundamental_law_ir(0.05, 100) == pytest.approx(0.5, abs=1e-15)
    assert fundamental_law_ir(0.05, 100, 0.8) == pytest.approx(0.4, abs=1e-15)
    assert required_breadth(0.5, 0.05) == pytest.approx(100.0, rel=1e-12)
    assert required_ic(0.5, 100) == pytest.approx(0.05, rel=1e-12)


# ---- multi-asset Kelly and transfer coefficient


def test_multi_asset_kelly_hand_solution():
    cov = [[0.04, 0.012], [0.012, 0.09]]
    mu = [0.05, 0.03]
    f = kelly_multi(mu, cov)
    # det = 0.0036 - 0.000144 = 0.003456; f = Sigma^-1 mu
    assert f[0] == pytest.approx(0.00414 / 0.003456, rel=1e-12)
    assert f[1] == pytest.approx(0.0006 / 0.003456, rel=1e-12)
    # Sigma f = mu, so growth = f'mu / 2
    g = kelly_multi_growth(f, mu, cov)
    assert g == pytest.approx(0.5 * (f[0] * 0.05 + f[1] * 0.03), rel=1e-12)
    assert g == pytest.approx(0.0325520833, abs=1e-9)
    # the optimum beats nearby perturbations
    assert g > kelly_multi_growth([f[0] * 0.9, f[1]], mu, cov)
    assert g > kelly_multi_growth([f[0], f[1] * 1.1], mu, cov)
    # diagonal case reduces to the scalar rule
    d = kelly_multi([0.02, 0.03], [[0.04, 0.0], [0.0, 0.09]])
    assert d == pytest.approx([0.5, 1.0 / 3.0], rel=1e-12)


def test_kelly_multi_fraction_and_gross_cap():
    cov = [[0.04, 0.0], [0.0, 0.09]]
    half = kelly_multi([0.02, -0.03], cov, fraction=0.5)
    assert half == pytest.approx([0.25, -1.0 / 6.0], rel=1e-12)
    capped = kelly_multi([0.02, -0.03], cov, gross_cap=0.5)
    assert sum(abs(v) for v in capped) == pytest.approx(0.5, rel=1e-12)
    assert capped[0] / capped[1] == pytest.approx(0.5 / (-1.0 / 3.0), rel=1e-12)


def test_transfer_coefficient():
    cov = [[1.0, 0.0], [0.0, 4.0]]
    alpha = [1.0, 1.0]
    # optimal weights Sigma^-1 alpha = (1, 0.25) -> TC = 1
    assert transfer_coefficient(alpha, [1.0, 0.25], cov) == pytest.approx(1.0, rel=1e-12)
    assert transfer_coefficient(alpha, [3.0, 0.75], cov) == pytest.approx(1.0, rel=1e-12)
    # w = (1, 0): alpha'w = 1, w'Sigma w = 1, alpha'Sigma^-1 alpha = 1.25
    assert transfer_coefficient(alpha, [1.0, 0.0], cov) == pytest.approx(
        1.0 / math.sqrt(1.25), rel=1e-12
    )
    assert transfer_coefficient(alpha, [-1.0, -0.25], cov) == pytest.approx(-1.0, rel=1e-12)
    # IR with the realised TC equals alpha'w / sqrt(w'Sigma w)
    tc = transfer_coefficient(alpha, [1.0, 0.0], cov)
    assert fundamental_law_ir(math.sqrt(1.25) / 10.0, 100, tc) == pytest.approx(1.0, rel=1e-12)


# ---- Grossman-Zhou simulation


def _gz_path(alpha: float, steps: int, seed: int, jump_at: int | None = None, jump: float = 0.0):
    """Discretely rebalanced GZ strategy; returns min W/M over the path and max risky/W."""
    rng = random.Random(seed)
    mu, sigma, dt = 0.08, 0.16, 1.0 / 252.0
    w = m = 100.0
    worst, lev = 1.0, 0.0
    for i in range(steps):
        risky = gz_risky_allocation(w, m, alpha, mu, sigma)
        lev = max(lev, risky / w)
        r = mu * dt + sigma * math.sqrt(dt) * rng.gauss(0.0, 1.0)
        if i == jump_at:
            r = jump
        w += risky * r
        m = max(m, w)
        worst = min(worst, w / m)
    return worst, lev


def test_gz_floor_holds_under_daily_rebalancing_seeded():
    # multiplier 3.125: a one-step risky return below -1/3.125 = -32% is needed to breach
    for seed in (1, 2, 3):
        worst, lev = _gz_path(0.8, 756, seed)
        assert worst >= 0.8 - 1e-12
        assert lev > 0.3  # the strategy actually took risk


def test_gz_floor_breached_by_a_gap_and_not_by_a_small_one():
    # exposure 62.5 at W = M = 100: a -35% risky gap loses 21.875 -> 78.125 < 80 (breach)
    gap_worst, _ = _gz_path(0.8, 1, 5, jump_at=0, jump=-0.35)
    assert gap_worst == pytest.approx(0.78125, abs=1e-12)
    assert gap_worst < 0.8
    # a -30% gap loses 18.75 -> 81.25: the floor holds
    ok_worst, _ = _gz_path(0.8, 1, 5, jump_at=0, jump=-0.30)
    assert ok_worst == pytest.approx(0.8125, abs=1e-12)
    # same jump later in a seeded path, after the cushion has grown or shrunk
    later, _ = _gz_path(0.8, 400, 7, jump_at=200, jump=-0.45)
    assert later < 0.8
    # breach threshold is 1/multiplier independent of the cushion size
    assert 1.0 / (0.08 / 0.16**2) == pytest.approx(0.32)


# ---- causality


def test_kelly_series_is_causal():
    rng = random.Random(11)
    r = [0.0005 + 0.01 * rng.gauss(0, 1) for _ in range(150)]
    base = kelly_fraction_series(r, 40, fraction=0.5)
    assert base[38] is None and base[39] is not None
    t = 100
    bumped = r[: t + 1] + [x + 0.2 for x in r[t + 1 :]]
    other = kelly_fraction_series(bumped, 40, fraction=0.5)
    assert other[: t + 1] == base[: t + 1]
    assert other[t + 1] != base[t + 1]
    capped = kelly_fraction_series(r, 40, fraction=0.5, max_leverage=3.0)
    assert all(v is None or abs(v) <= 3.0 for v in capped)
    # hand check: window of 3 returns
    s = kelly_fraction_series([0.01, 0.02, 0.03], 3, fraction=1.0)
    assert s[2] == pytest.approx(0.02 / 0.0001, rel=1e-12)  # mean 0.02, var 1e-4


# ---- rejected inputs


@pytest.mark.parametrize(
    "call",
    [
        lambda: kelly_fraction(0.05, 0.0),
        lambda: kelly_fraction(0.05, 0.2, fraction=1.5),
        lambda: kelly_fraction(float("nan"), 0.2),
        lambda: kelly_multi([0.1], [[0.04, 0.0], [0.0, 0.04]]),
        lambda: kelly_multi([0.1, 0.1], [[0.04, 0.04], [0.04, 0.04]]),
        lambda: kelly_drawdown_probability(1.0, 0.5),
        lambda: kelly_fraction_for_drawdown_probability(0.5, 1.2),
        lambda: gz_floor(100.0, 1.0),
        lambda: gz_risky_allocation(120.0, 100.0, 0.8, 0.08, 0.16),
        lambda: fundamental_law_ir(0.05, -1),
        lambda: fundamental_law_ir(0.05, 100, 1.2),
        lambda: capacity_estimate(0.0, 0.02, 1e8),
        lambda: capacity_estimate(0.005, 0.02, 0.0),
        lambda: kelly_fraction_series([0.0] * 10, 2),
        lambda: transfer_coefficient([0.0, 0.0], [1.0, 1.0], [[1.0, 0.0], [0.0, 1.0]]),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()
