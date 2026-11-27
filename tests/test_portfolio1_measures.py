"""Risk measures: closed-form oracles, subgradients by finite differences, Euler identity."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.portfolio.riskmeasures import (
    MEASURES,
    average_drawdown,
    cdar,
    cvar,
    drawdown_path,
    euler_contributions,
    evar,
    flpm,
    gini_mean_difference,
    mad,
    max_drawdown,
    measure_value,
    omega_ratio,
    portfolio_risk,
    risk_gradient,
    semi_variance,
    slpm,
    sortino_ratio,
    ulcer_index,
    worst_realization,
)


def scenarios(t=50, n=4, seed=1):
    rng = random.Random(seed)
    return [[rng.gauss(0.001, 0.02) for _ in range(n)] for _ in range(t)]


def test_mad_of_symmetric_two_point_distribution():
    r = [0.02, -0.02] * 5
    assert mad(r) == pytest.approx(0.02)
    assert flpm(r) == pytest.approx(0.01)  # half of the mean absolute deviation
    assert gini_mean_difference([1.0, 3.0]) == pytest.approx(2.0)


def test_cvar_three_scenarios_closed_form():
    r = [-0.04, 0.01, 0.03]  # level 2/3: the worst third = the single worst scenario
    assert cvar(r, 2 / 3) == pytest.approx(0.04)
    # fractional boundary: level 0.5 on 3 scenarios -> mean of the worst 1.5 losses
    assert cvar(r, 0.5) == pytest.approx((0.04 + 0.5 * -0.01) / 1.5)
    assert worst_realization(r) == pytest.approx(0.04)


def test_lower_partial_moments_and_ratios_by_hand():
    r = [-0.02, 0.01, 0.03, -0.01]
    assert flpm(r, 0.0) == pytest.approx((0.02 + 0.01) / 4)
    assert semi_variance(r, 0.0) == pytest.approx((0.02**2 + 0.01**2) / 4)
    assert slpm(r, 0.0) == pytest.approx(math.sqrt((0.02**2 + 0.01**2) / 4))
    assert omega_ratio(r, 0.0) == pytest.approx(0.04 / 0.03)
    assert sortino_ratio(r, 0.0) == pytest.approx(0.0025 / slpm(r, 0.0))


def test_drawdown_path_hand_computed():
    r = [0.10, -0.05, -0.02, 0.04, -0.01]
    path = drawdown_path(r)
    assert path == pytest.approx([0.0, 0.05, 0.07, 0.03, 0.04])
    assert max_drawdown(r) == pytest.approx(0.07)
    assert average_drawdown(r) == pytest.approx(0.038)
    assert ulcer_index(r) == pytest.approx(math.sqrt((0.05**2 + 0.07**2 + 0.03**2 + 0.04**2) / 5))
    # peak includes the starting wealth: a series that only falls draws down from 0
    assert drawdown_path([-0.01, -0.02]) == pytest.approx([0.01, 0.03])
    # CDaR at level 0.8 on 5 periods = the single worst drawdown
    assert cdar(r, 0.8) == pytest.approx(0.07)
    comp = drawdown_path([0.1, -0.1], compounded=True)
    assert comp[1] == pytest.approx(0.1)


def test_evar_bounds_and_constant_series():
    r = scenarios()[0:40]
    series = [row[0] for row in r]
    lev = 0.9
    assert cvar(series, lev) <= evar(series, lev) + 1e-9
    assert evar(series, lev) <= worst_realization(series) + 1e-9
    assert evar([0.01] * 5, 0.9) == pytest.approx(-0.01)


@pytest.mark.parametrize("name", [m for m in MEASURES if m != "mdd"])
def test_subgradient_matches_finite_differences_and_euler_sums_to_value(name):
    rows = scenarios()
    w = [0.1, 0.4, 0.3, 0.2]
    g = risk_gradient(name, w, rows)
    for i in range(4):
        e = 1e-6
        wp, wm = list(w), list(w)
        wp[i] += e
        wm[i] -= e
        fd = (portfolio_risk(name, wp, rows) - portfolio_risk(name, wm, rows)) / (2 * e)
        assert g[i] == pytest.approx(fd, abs=1e-6)
    assert sum(euler_contributions(name, w, rows)) == pytest.approx(
        portfolio_risk(name, w, rows), rel=1e-9, abs=1e-12
    )


def test_max_drawdown_gradient_is_a_subgradient_and_euler():
    rows = scenarios()
    w = [0.25] * 4
    g = risk_gradient("mdd", w, rows)
    assert sum(a * b for a, b in zip(g, w, strict=True)) == pytest.approx(
        portfolio_risk("mdd", w, rows)
    )
    # subgradient inequality f(v) >= f(w) + g.(v - w) for random v
    rng = random.Random(0)
    for _ in range(20):
        v = [rng.uniform(0, 1) for _ in range(4)]
        lhs = portfolio_risk("mdd", v, rows)
        rhs = portfolio_risk("mdd", w, rows) + sum(
            gi * (vi - wi) for gi, vi, wi in zip(g, v, w, strict=True)
        )
        assert lhs >= rhs - 1e-12


def test_euler_rejects_non_homogeneous_target_and_bad_inputs():
    rows = scenarios()
    with pytest.raises(ValueError, match="homogeneous"):
        euler_contributions("flpm", [0.25] * 4, rows, target=0.001)
    assert sum(euler_contributions("flpm", [0.25] * 4, rows, target=0.0)) == pytest.approx(
        portfolio_risk("flpm", [0.25] * 4, rows, target=0.0)
    )
    with pytest.raises(ValueError, match="unknown risk measure"):
        measure_value("nope", [0.1, 0.2])
    with pytest.raises(ValueError, match="at least"):
        mad([0.1])
    with pytest.raises(ValueError, match="level"):
        cvar([0.1, 0.2, 0.3], 1.2)
    with pytest.raises(ValueError, match="rectangular"):
        portfolio_risk("mad", [1.0, 0.0], [[0.1, 0.2], [0.1]])
