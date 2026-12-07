"""Risk measures: closed-form oracles, subgradients by finite differences, Euler identity."""

from __future__ import annotations

import math
import random

import pytest

from vietquant import layers
from vietquant.plugins import PluginError
from vietquant.portfolio.meanrisk import mean_risk, risk_budgeting
from vietquant.portfolio.optimize import optimize
from vietquant.portfolio.riskmeasures import (
    CUT_MEASURES,
    LP_MEASURES,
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
    risk_measures,
    semi_variance,
    slpm,
    sortino_ratio,
    ulcer_index,
    worst_realization,
)
from vietquant.portfolio.strategy import OptimizedPortfolio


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


# --- slot: risk_measures ----------------------------------------------------------------


def test_risk_measure_slot_lists_the_builtin_table():
    assert layers.slot("risk_measures") is risk_measures
    assert risk_measures.names() == sorted(MEASURES)
    assert set(LP_MEASURES) | set(CUT_MEASURES) == set(MEASURES)
    assert all(row.source == "builtin" for row in risk_measures.describe())


def test_plugged_risk_measure_is_evaluated_and_refused_by_optimisers(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})

    def value_range(returns, *, level, target):
        return (max(returns) - min(returns)) * level

    rows = scenarios()
    w = [0.25] * 4
    series = [sum(a * b for a, b in zip(row, w, strict=True)) for row in rows]
    layers.plug("risk_measures", "range_test", value_range)
    try:
        assert "range_test" in risk_measures.names()
        want = (max(series) - min(series)) * 0.9
        assert measure_value("range_test", series, level=0.9) == pytest.approx(want)
        assert portfolio_risk("range_test", w, rows, level=0.9) == pytest.approx(want)
        for refuse in (
            lambda: risk_gradient("range_test", w, rows),
            lambda: euler_contributions("range_test", w, rows),
            lambda: mean_risk(rows, "range_test"),
            lambda: risk_budgeting(rows, "range_test"),
            lambda: optimize("mean_risk", returns=rows, measure="range_test"),
            lambda: OptimizedPortfolio(optimizer="mean_risk", risk_measure="range_test"),
        ):
            with pytest.raises(ValueError, match="plug-in without LP form or subgradient"):
                refuse()
    finally:
        layers.unplug("risk_measures", "range_test")
    with pytest.raises(ValueError, match="unknown risk measure 'range_test'"):
        portfolio_risk("range_test", w, rows)
    with pytest.raises(ValueError, match="risk_measure must be one of"):
        OptimizedPortfolio(optimizer="mean_risk", risk_measure="range_test")
    with pytest.raises(PluginError, match="is not a callable measure"):
        layers.plug("risk_measures", "not_callable", 0.5)


def test_switched_off_risk_measure_is_refused_everywhere(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    rows = scenarios()
    w = [0.25] * 4
    want = portfolio_risk("cvar", w, rows)
    layers.disable("risk_measures", "cvar")
    try:
        assert "cvar" not in risk_measures.names()
        for refuse in (
            lambda: measure_value("cvar", [0.01, -0.02, 0.03]),
            lambda: portfolio_risk("cvar", w, rows),
            lambda: risk_gradient("cvar", w, rows),
            lambda: mean_risk(rows, "cvar"),
            lambda: optimize("min_cvar", returns=rows),
            lambda: risk_budgeting(rows, "cvar"),
            lambda: OptimizedPortfolio(optimizer="mean_risk", risk_measure="cvar"),
        ):
            with pytest.raises(ValueError, match="risk measure 'cvar' is switched off"):
                refuse()
        assert portfolio_risk("mad", w, rows) > 0
    finally:
        layers.enable("risk_measures", "cvar")
    assert portfolio_risk("cvar", w, rows) == want
