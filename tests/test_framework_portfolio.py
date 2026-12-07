"""Portfolio construction and risk models against closed forms (numpy as the independent oracle)."""

from __future__ import annotations

import math
from decimal import Decimal
from types import SimpleNamespace

import pytest

from vietquant.backtest.framework import (
    BlackLitterman,
    Direction,
    EqualWeighting,
    Insight,
    InsightWeighting,
    MaxDrawdownPerSecurity,
    MeanVariance,
    SectorExposureCap,
    TrailingStop,
)

D = Decimal
UP, DOWN, FLAT = Direction.UP, Direction.DOWN, Direction.FLAT


def ins(symbol, direction, **kwargs):
    kwargs.setdefault("period", 5)
    return Insight(symbol, direction, **kwargs)


# -- equal and insight weighting --------------------------------------------------------------


def test_equal_weighting_long_only():
    out = EqualWeighting(gross=0.9).targets(
        None, [ins("A", UP), ins("B", UP), ins("C", DOWN), ins("D", FLAT)]
    )
    assert out == {"A": pytest.approx(0.45), "B": pytest.approx(0.45)}


def test_equal_weighting_with_shorts_and_cancelling_sources():
    insights = [
        ins("A", UP, source="x"),
        ins("B", UP),
        ins("C", DOWN),
        ins("D", UP, source="x"),
        ins("D", DOWN, source="y"),  # nets to zero: flat
    ]
    out = EqualWeighting(gross=0.9, allow_short=True).targets(None, insights)
    assert out == {"A": pytest.approx(0.3), "B": pytest.approx(0.3), "C": pytest.approx(-0.3)}


def test_equal_weighting_cap_and_empty():
    out = EqualWeighting(gross=1.0, max_weight=0.3).targets(None, [ins("A", UP), ins("B", UP)])
    assert out == {"A": pytest.approx(0.3), "B": pytest.approx(0.3)}
    assert EqualWeighting().targets(None, []) == {}
    assert EqualWeighting().targets(None, [ins("A", DOWN)]) == {}  # long-only drops shorts


def test_insight_weighting_proportional_to_weight_then_confidence_then_one():
    insights = [ins("A", UP, weight=3.0), ins("B", UP, weight=1.0), ins("C", UP, confidence=0.5)]
    out = InsightWeighting(gross=1.0).targets(None, insights)
    total = 3.0 + 1.0 + 0.5
    assert out == {
        "A": pytest.approx(3.0 / total),
        "B": pytest.approx(1.0 / total),
        "C": pytest.approx(0.5 / total),
    }
    capped = InsightWeighting(gross=1.0, max_weight=0.5).targets(None, insights)
    assert capped["A"] == pytest.approx(0.5)  # 0.667 clipped; the rest stays in cash
    assert capped["B"] == pytest.approx(1.0 / total)


def test_insight_weighting_with_shorts_scales_gross_over_absolute_scores():
    insights = [ins("A", UP, weight=2.0), ins("B", DOWN, weight=1.0)]
    out = InsightWeighting(gross=0.9, allow_short=True).targets(None, insights)
    assert out == {"A": pytest.approx(0.6), "B": pytest.approx(-0.3)}


# -- mean-variance and Black-Litterman against numpy ------------------------------------------


def closes_from_returns(rows, start=100.0):
    """Price columns that realise the given per-step return rows."""
    cols = []
    for j in range(len(rows[0])):
        px = [start]
        for r in rows:
            px.append(px[-1] * (1 + r[j]))
        cols.append(px)
    return cols


RETURNS = [
    [0.010, 0.004],
    [-0.006, 0.002],
    [0.004, -0.003],
    [0.012, 0.006],
    [-0.009, -0.004],
    [0.003, 0.001],
    [0.007, 0.005],
    [-0.002, -0.001],
    [0.005, 0.003],
    [-0.004, 0.000],
    [0.008, 0.004],
    [0.001, -0.002],
]


def fake_ctx():
    np = pytest.importorskip("numpy")
    cols = closes_from_returns(RETURNS)
    names = ["A", "B"]
    ctx = SimpleNamespace(
        history=lambda s, n, field="close": [D(repr(v)) for v in cols[names.index(s)][-n:]],
    )
    return ctx, np.array(RETURNS)


def sample_cov(np, rows):
    return np.cov(rows.T, ddof=1)


def test_mean_variance_matches_the_unconstrained_closed_form():
    ctx, rows = fake_ctx()
    import numpy as np

    insights = [ins("A", UP, magnitude=0.010, period=5), ins("B", UP, magnitude=0.005, period=5)]
    model = MeanVariance(lookback=60, risk_aversion=200.0, covariance="sample", gross=1.0)
    out = model.targets(ctx, insights)
    mu = np.array([0.010 / 5, 0.005 / 5])
    oracle = np.linalg.solve(200.0 * sample_cov(np, rows), mu)
    assert 0 < oracle.sum() < 1 and (oracle > 0).all()  # the constraints do not bind
    assert out["A"] == pytest.approx(oracle[0], rel=1e-5)
    assert out["B"] == pytest.approx(oracle[1], rel=1e-5)


def test_mean_variance_budget_binds_and_short_insights_get_no_long_weight():
    ctx, _ = fake_ctx()
    insights = [ins("A", UP, magnitude=0.5), ins("B", DOWN, magnitude=0.2)]
    out = MeanVariance(risk_aversion=1.0, covariance="sample", gross=0.8).targets(ctx, insights)
    assert out == {"A": pytest.approx(0.8)}  # B has negative mu: zero; budget caps A
    mild = [ins("A", UP, magnitude=0.01), ins("B", DOWN, magnitude=0.01)]
    shorts = MeanVariance(
        risk_aversion=50.0, covariance="sample", gross=0.8, allow_short=True
    ).targets(ctx, mild)
    assert shorts["B"] < 0 < shorts["A"]
    assert sum(abs(w) for w in shorts.values()) <= 0.8 + 1e-9


def test_mean_variance_needs_a_magnitude_or_default_and_enough_history():
    ctx, _ = fake_ctx()
    with pytest.raises(ValueError, match="magnitude"):
        MeanVariance(covariance="sample").targets(ctx, [ins("A", UP)])
    out = MeanVariance(covariance="sample", default_magnitude=0.01, risk_aversion=50.0).targets(
        ctx, [ins("A", UP), ins("B", UP)]
    )
    assert sum(out.values()) == pytest.approx(1.0)  # equal mu: the budget binds
    short_history = MeanVariance(covariance="sample", min_obs=50)
    assert short_history.targets(ctx, [ins("A", UP, magnitude=0.01)]) is None
    assert MeanVariance().targets(ctx, [ins("A", FLAT)]) == {}


def test_black_litterman_posterior_matches_the_formula():
    np = pytest.importorskip("numpy")
    ctx, rows = fake_ctx()
    cov = sample_cov(np, rows)
    tau, delta = 0.05, 2.5
    model = BlackLitterman(tau=tau, risk_aversion=delta, covariance="sample")
    views = [("A", 0.002, 0.8), ("B", -0.001, None)]
    post = model.posterior(["A", "B"], views, cov.tolist())
    w_mkt = np.array([0.5, 0.5])
    pi = delta * cov @ w_mkt
    p = np.eye(2)
    q = np.array([0.002, -0.001])
    omega = np.diag([(1 - 0.8) / 0.8 * tau * cov[0, 0], 1.0 * tau * cov[1, 1]])
    ts = tau * cov
    mu = pi + ts @ p.T @ np.linalg.solve(p @ ts @ p.T + omega, q - p @ pi)
    assert np.allclose(post.mu, mu, rtol=1e-9, atol=1e-12)
    assert np.allclose(post.equilibrium, pi)
    # a confident bullish view moves the posterior above the prior, a bearish one below
    assert post.mu[0] > post.equilibrium[0] and post.mu[1] < post.equilibrium[1]


def test_black_litterman_weights_are_the_mean_variance_solution_of_the_posterior():
    np = pytest.importorskip("numpy")
    ctx, rows = fake_ctx()
    cov = sample_cov(np, rows)
    delta, tau = 2.5, 0.05
    insights = [
        ins("A", UP, magnitude=0.0003, confidence=0.7, period=5),
        ins("B", UP, magnitude=0.00015, period=5),
    ]
    model = BlackLitterman(
        risk_aversion=delta, tau=tau, covariance="sample", gross=5.0, max_weight=5.0
    )
    out = model.targets(ctx, insights)
    pi = delta * cov @ np.array([0.5, 0.5])
    q = np.array([0.0003 / 5, 0.00015 / 5])
    omega = np.diag([(0.3 / 0.7) * tau * cov[0, 0], 1.0 * tau * cov[1, 1]])
    ts = tau * cov
    mu = pi + ts @ np.linalg.solve(ts + omega, q - pi)
    oracle = np.linalg.solve(delta * cov, mu)
    assert 0 < oracle.sum() < 5 and (oracle > 0).all()
    assert out["A"] == pytest.approx(oracle[0], rel=1e-5)
    assert out["B"] == pytest.approx(oracle[1], rel=1e-5)


def test_black_litterman_market_weights_must_cover_the_universe():
    ctx, _ = fake_ctx()
    model = BlackLitterman(covariance="sample", market_weights={"Z": 1.0})
    with pytest.raises(ValueError, match="market_weights"):
        model.targets(ctx, [ins("A", UP, magnitude=0.01), ins("B", UP, magnitude=0.01)])


@pytest.mark.parametrize(
    "factory",
    [
        lambda: EqualWeighting(gross=0.0),
        lambda: InsightWeighting(max_weight=-1.0),
        lambda: MeanVariance(covariance="nope"),
        lambda: MeanVariance(lookback=0),
        lambda: BlackLitterman(tau=0.0),
    ],
)
def test_portfolio_models_reject_bad_parameters(factory):
    with pytest.raises(ValueError):
        factory()


# -- risk models ------------------------------------------------------------------------------


class Pos(SimpleNamespace):
    pass


def risk_ctx(prices, positions):
    return SimpleNamespace(
        price=lambda s: None if prices.get(s) is None else D(str(prices[s])),
        portfolio=SimpleNamespace(positions=[Pos(**p) for p in positions]),
    )


def long_pos(symbol="A", qty=100, avg=100):
    return {"symbol": symbol, "quantity": D(qty), "avg_price": D(avg)}


def test_max_drawdown_liquidates_at_the_threshold_only():
    model = MaxDrawdownPerSecurity(max_drawdown=0.08)
    targets = {"A": 0.5, "B": 0.5}
    near = risk_ctx({"A": 92.01}, [long_pos()])
    assert model.manage(near, targets, 1) == targets
    hit = risk_ctx({"A": 92.0}, [long_pos()])
    assert model.manage(hit, targets, 2) == {"A": 0.0, "B": 0.5}


def test_max_drawdown_short_position_and_cooldown():
    model = MaxDrawdownPerSecurity(max_drawdown=0.1, cooldown=2)
    short = {"symbol": "A", "quantity": D(-100), "avg_price": D(100)}
    out = model.manage(risk_ctx({"A": 110}, [short]), {"A": -0.5}, 5)
    assert out == {"A": 0.0}
    flat = risk_ctx({"A": 105}, [])
    assert model.manage(flat, {"A": -0.5}, 6)["A"] == 0.0  # steps 5..7 are blocked
    assert model.manage(flat, {"A": -0.5}, 7)["A"] == 0.0
    assert model.manage(flat, {"A": -0.5}, 8) == {"A": -0.5}
    model.reset()
    assert model._blocked == {}


def test_trailing_stop_follows_the_high_and_ignores_flat_symbols():
    model = TrailingStop(trail=0.1)
    held = [long_pos()]
    targets = {"A": 0.5}
    # highest close 110 -> stop at 99
    assert model.manage(risk_ctx({"A": 100}, held), targets, 1) == targets
    assert model.manage(risk_ctx({"A": 110}, held), targets, 2) == targets
    assert model.manage(risk_ctx({"A": 99.01}, held), targets, 3) == targets
    assert model.manage(risk_ctx({"A": 99.0}, held), targets, 4) == {"A": 0.0}
    # once flat the extreme is forgotten: re-entry starts a fresh trail
    assert model.manage(risk_ctx({"A": 50}, []), targets, 5) == targets
    assert model._extreme == {}


def test_trailing_stop_for_a_short_trails_the_low():
    model = TrailingStop(trail=0.1)
    short = [{"symbol": "A", "quantity": D(-10), "avg_price": D(100)}]
    assert model.manage(risk_ctx({"A": 80}, short), {"A": -0.3}, 1) == {"A": -0.3}
    assert model.manage(risk_ctx({"A": 88}, short), {"A": -0.3}, 2) == {"A": 0.0}  # 80 * 1.1


def test_sector_cap_scales_only_the_breaching_sector():
    model = SectorExposureCap({"s1": ["A", "B"], "s2": ["C"]}, max_exposure=0.4)
    out = model.manage(None, {"A": 0.3, "B": 0.3, "C": 0.2, "D": 0.2}, 1)
    assert out == {"A": pytest.approx(0.2), "B": pytest.approx(0.2), "C": 0.2, "D": 0.2}
    within = {"A": 0.1, "B": 0.2}
    assert model.manage(None, within, 1) == within
    shorts = model.manage(None, {"A": 0.3, "B": -0.3}, 1)  # gross counts absolute weights
    assert shorts == {"A": pytest.approx(0.2), "B": pytest.approx(-0.2)}
    assert math.isclose(sum(abs(v) for v in shorts.values()), 0.4)


def test_sector_cap_rejects_a_symbol_in_two_sectors():
    with pytest.raises(ValueError, match="sectors"):
        SectorExposureCap({"s1": ["A"], "s2": ["A"]})


def test_portfolio_models_use_the_covariance_estimators_slot(monkeypatch):
    from vietquant import layers
    from vietquant.portfolio.covariance import estimate_covariance
    from vietquant.portfolio.estimators import estimate_covariance_ext

    monkeypatch.setattr(layers, "_session", {})
    cols = closes_from_returns(RETURNS)
    ctx = SimpleNamespace(
        history=lambda s, n, field="close": [D(repr(v)) for v in cols["AB".index(s)][-n:]]
    )
    insights = [ins("A", UP, magnitude=0.010, period=5), ins("B", UP, magnitude=0.005, period=5)]
    for name in ("sample", "ewma", "ledoit_wolf", "ledoit_wolf_identity"):
        assert estimate_covariance_ext(RETURNS, name) == estimate_covariance(RETURNS, name)
    assert MeanVariance(covariance="oas", risk_aversion=200.0).targets(ctx, insights)
    calls = []

    def identity(returns, **options):
        calls.append(len(returns))
        return [[1.0, 0.0], [0.0, 1.0]]

    layers.plug("covariance_estimators", "identity_test", identity)
    try:
        out = MeanVariance(covariance="identity_test", risk_aversion=1.0).targets(ctx, insights)
        assert calls == [len(RETURNS)]
        assert out["A"] == pytest.approx(0.010 / 5, rel=1e-5)
        assert out["B"] == pytest.approx(0.005 / 5, rel=1e-5)
        assert BlackLitterman(covariance="identity_test")
    finally:
        layers.unplug("covariance_estimators", "identity_test")
    with pytest.raises(ValueError, match="covariance must be one of"):
        MeanVariance(covariance="identity_test")
    layers.disable("covariance_estimators", "ewma")
    try:
        for model in (MeanVariance, BlackLitterman):
            with pytest.raises(ValueError, match="covariance estimator 'ewma' is switched off"):
                model(covariance="ewma")
    finally:
        layers.enable("covariance_estimators", "ewma")
    assert MeanVariance(covariance="ewma")
