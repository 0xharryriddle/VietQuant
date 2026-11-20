"""Risk analytics: contributions, VaR/CVaR, factor model and stress tests."""

from __future__ import annotations

import math
import random
from statistics import NormalDist

import pytest

from vietquant.portfolio import (
    fit_factor_model,
    historical_cvar,
    historical_var,
    marginal_risk,
    parametric_cvar,
    parametric_var,
    portfolio_returns,
    portfolio_variance,
    portfolio_volatility,
    risk_contributions,
    sample_covariance,
)
from vietquant.portfolio.risk import component_risk
from vietquant.tables import Table


def cov3():
    return [[0.04, 0.006, 0.0], [0.006, 0.09, -0.012], [0.0, -0.012, 0.0225]]


def test_volatility_and_euler_decomposition():
    cov, w = cov3(), [0.5, 0.3, 0.2]
    var = sum(w[i] * cov[i][j] * w[j] for i in range(3) for j in range(3))
    assert portfolio_variance(w, cov) == pytest.approx(var)
    vol = portfolio_volatility(w, cov)
    assert vol == pytest.approx(math.sqrt(var))
    comp = component_risk(w, cov)
    assert sum(comp) == pytest.approx(vol, rel=1e-12)  # Euler: components sum to volatility
    assert sum(risk_contributions(w, cov)) == pytest.approx(1.0)
    # marginal risk is the numerical gradient of volatility
    h = 1e-7
    for i, m in enumerate(marginal_risk(w, cov)):
        up = list(w)
        up[i] += h
        dn = list(w)
        dn[i] -= h
        num = (portfolio_volatility(up, cov) - portfolio_volatility(dn, cov)) / (2 * h)
        assert m == pytest.approx(num, rel=1e-6)
    # a hedge contributes negative risk
    hedge = risk_contributions([1.0, 0.0, -0.2], [[0.04, 0, 0.01], [0, 0.01, 0], [0.01, 0, 0.0225]])
    assert hedge[2] < 0
    with pytest.raises(ValueError, match="zero risk"):
        risk_contributions([0.0, 0.0, 0.0], cov)
    with pytest.raises(ValueError, match="weights"):
        portfolio_variance([1.0, 0.0], cov)


def test_historical_var_cvar_definitions():
    returns = [-(k + 1) / 1000 for k in range(100)]  # losses 0.001 .. 0.100
    random.Random(1).shuffle(returns)
    assert historical_var(returns, 0.95) == pytest.approx(0.095)  # 95th smallest loss
    assert historical_cvar(returns, 0.95) == pytest.approx(sum(range(96, 101)) / 5 / 1000)
    assert historical_cvar(returns, 0.99) == pytest.approx(0.100)
    # non-integer level*T: Rockafellar-Uryasev tail, CVaR >= VaR, both monotone in the level
    sample = [random.Random(2).gauss(0.0005, 0.01) for _ in range(1)] + [
        random.Random(i).gauss(0.0005, 0.01) for i in range(237)
    ]
    levels = [0.90, 0.95, 0.975, 0.99]
    var = [historical_var(sample, a) for a in levels]
    cvar = [historical_cvar(sample, a) for a in levels]
    assert var == sorted(var) and cvar == sorted(cvar)
    assert all(c >= v - 1e-15 for c, v in zip(cvar, var, strict=True))
    # profits only: VaR is negative (a gain), never silently clipped
    assert historical_var([0.01, 0.02, 0.03, 0.04], 0.5) < 0
    with pytest.raises(ValueError, match="level"):
        historical_var(returns, 1.0)
    with pytest.raises(ValueError, match="two finite"):
        historical_var([0.01])
    with pytest.raises(ValueError, match="two finite"):
        historical_cvar([0.01, float("inf")])


def test_parametric_var_cvar_and_agreement_with_normal_samples():
    cov, w = cov3(), [0.4, 0.4, 0.2]
    sigma = portfolio_volatility(w, cov)
    nd = NormalDist()
    z = nd.inv_cdf(0.99)
    assert parametric_var(w, cov, level=0.99) == pytest.approx(z * sigma)
    assert parametric_cvar(w, cov, level=0.99) == pytest.approx(sigma * nd.pdf(z) / 0.01)
    assert parametric_var(w, cov, mean=[0.001] * 3, level=0.99) == pytest.approx(z * sigma - 0.001)
    assert parametric_var(w, cov, level=0.99, horizon=10) == pytest.approx(
        z * sigma * math.sqrt(10)
    )
    assert parametric_cvar(w, cov, level=0.99) > parametric_var(w, cov, level=0.99)
    rng = random.Random(7)
    draws = [rng.gauss(0.0, sigma) for _ in range(40000)]
    assert historical_var(draws, 0.99) == pytest.approx(
        parametric_var(w, cov, level=0.99), rel=0.05
    )
    assert historical_cvar(draws, 0.99) == pytest.approx(
        parametric_cvar(w, cov, level=0.99), rel=0.05
    )
    with pytest.raises(ValueError, match="horizon"):
        parametric_var(w, cov, horizon=0.0)


def test_portfolio_returns():
    rows = [[0.01, 0.02], [-0.03, 0.01]]
    assert portfolio_returns([0.5, 0.5], rows) == pytest.approx([0.015, -0.01])
    with pytest.raises(ValueError, match="weights"):
        portfolio_returns([1.0], rows)


# --- factor model --------------------------------------------------------------------

LOADINGS = [[1.0, 0.5, 0.0], [0.8, -0.2, 0.3], [1.2, 0.0, 0.9], [0.5, 0.7, -0.4], [0.9, 0.1, 0.1]]
ALPHA = [0.0001, -0.0002, 0.0, 0.0003, 0.0001]


def make_world(t=400, noise=0.0, seed=0):
    rng = random.Random(seed)
    factors = [
        [rng.gauss(0, 0.01), rng.gauss(0, 0.006) + 0.3 * 0, rng.gauss(0, 0.004)] for _ in range(t)
    ]
    for f in factors:  # correlate factors 0 and 1
        f[1] += 0.5 * f[0]
    assets = [
        [
            ALPHA[i] + sum(LOADINGS[i][k] * f[k] for k in range(3)) + rng.gauss(0, noise)
            for i in range(5)
        ]
        for f in factors
    ]
    return assets, factors


def test_exact_factor_world_recovers_exposures_and_reconstructs_covariance():
    assets, factors = make_world(noise=0.0)
    model = fit_factor_model(assets, factors)
    for i in range(5):
        assert model.alpha[i] == pytest.approx(ALPHA[i], abs=1e-12)
        assert model.exposures[i] == pytest.approx(LOADINGS[i], abs=1e-9)
        assert model.specific_var[i] < 1e-24
        assert model.r_squared[i] == pytest.approx(1.0, abs=1e-12)
    sample = sample_covariance(assets)
    rebuilt = model.covariance()
    for i in range(5):
        for j in range(5):
            assert rebuilt[i][j] == pytest.approx(sample[i][j], abs=1e-12)
    w = [0.3, 0.2, 0.1, 0.25, 0.15]
    dec = model.decompose(w)
    assert dec.specific_variance < 1e-22
    assert dec.total_variance == pytest.approx(portfolio_variance(w, sample), rel=1e-9)
    assert dec.factor_share == pytest.approx(1.0)
    assert sum(dec.factor_contributions.values()) == pytest.approx(dec.factor_variance, rel=1e-12)


def test_noisy_world_regression_and_decomposition_identities():
    assets, factors = make_world(t=3000, noise=0.01, seed=5)
    model = fit_factor_model(assets, factors)
    for i in range(5):
        assert model.exposures[i] == pytest.approx(LOADINGS[i], abs=0.15)
        assert model.specific_var[i] == pytest.approx(1e-4, rel=0.1)
        assert 0 < model.r_squared[i] < 1
    w = [0.2] * 5
    dec = model.decompose(w)
    assert dec.total_variance == pytest.approx(dec.factor_variance + dec.specific_variance)
    assert dec.specific_variance == pytest.approx(sum(0.04 * v for v in model.specific_var))
    # portfolio factor exposure is the weighted sum of asset exposures
    for k, name in enumerate(model.factors):
        assert dec.exposures[name] == pytest.approx(
            sum(w[i] * model.exposures[i][k] for i in range(5))
        )
    # the model variance of the portfolio equals the one from the reconstructed covariance
    assert dec.total_variance == pytest.approx(portfolio_variance(w, model.covariance()), rel=1e-12)
    # portfolio return variance is close to the model's (idiosyncratic noise is independent)
    realised = sample_covariance([[r] for r in portfolio_returns(w, assets)])[0][0]
    assert realised == pytest.approx(dec.total_variance, rel=0.06)


def test_table_input_names_and_no_intercept():
    assets, factors = make_world(t=120, noise=0.0)
    names = list("ABCDE")
    a = Table({n: [row[i] for row in assets] for i, n in enumerate(names)})
    f = Table(
        {
            "mkt": [r[0] for r in factors],
            "size": [r[1] for r in factors],
            "val": [r[2] for r in factors],
        }
    )
    model = fit_factor_model(a, f)
    assert model.assets == tuple(names) and model.factors == ("mkt", "size", "val")
    nointercept = fit_factor_model(a, f, intercept=False)
    assert nointercept.alpha == (0.0,) * 5
    # alpha is absorbed into the residual variance when the intercept is dropped
    assert max(nointercept.specific_var) > max(model.specific_var)


def test_factor_stress_test():
    assets, factors = make_world(noise=0.0)
    model = fit_factor_model(assets, factors)
    w = [0.3, 0.2, 0.1, 0.25, 0.15]
    out = model.stress(w, {"x0": -0.10})
    assert out.factor_moves == {"x0": -0.10, "x1": 0.0, "x2": 0.0}
    expected = -0.10 * sum(w[i] * LOADINGS[i][0] for i in range(5))
    assert out.portfolio_return == pytest.approx(expected, abs=1e-8)
    assert out.asset_returns["x1"] == pytest.approx(-0.10 * LOADINGS[1][0], abs=1e-8)
    # conditional: unshocked correlated factors co-move with the Gaussian conditional mean
    cond = model.stress(w, {"x0": -0.10}, conditional=True)
    f = model.factor_cov
    assert cond.factor_moves["x1"] == pytest.approx(-0.10 * f[1][0] / f[0][0], rel=1e-9)
    assert cond.factor_moves["x1"] < 0
    assert cond.portfolio_return < out.portfolio_return  # the correlated factor adds loss
    # shocking every factor: conditional has nothing left to infer
    allf = model.stress(w, {"x0": -0.1, "x1": 0.05, "x2": 0.02}, conditional=True)
    assert allf.factor_moves == {"x0": -0.1, "x1": 0.05, "x2": 0.02}
    # linear: stress of a sum is the sum of stresses
    both = model.stress(w, {"x0": -0.1, "x2": 0.02}).portfolio_return
    parts = (
        model.stress(w, {"x0": -0.1}).portfolio_return
        + model.stress(w, {"x2": 0.02}).portfolio_return
    )
    assert both == pytest.approx(parts, abs=1e-12)
    with pytest.raises(ValueError, match="unknown factors"):
        model.stress(w, {"nope": 0.1})
    with pytest.raises(ValueError, match="at least one"):
        model.stress(w, {})
    with pytest.raises(ValueError, match="finite"):
        model.stress(w, {"x0": float("nan")})


def test_factor_model_rejects_bad_input():
    assets, factors = make_world(t=50)
    with pytest.raises(ValueError, match="differ in length"):
        fit_factor_model(assets, factors[:-1])
    with pytest.raises(ValueError, match="more than"):
        fit_factor_model(assets[:4], factors[:4])
    collinear = [[f[0], 2 * f[0], f[2]] for f in factors]
    with pytest.raises(ValueError, match="collinear"):
        fit_factor_model(assets, collinear)
    with pytest.raises(ValueError, match="non-finite"):
        fit_factor_model([[float("nan")] * 5] + assets[1:], factors)
