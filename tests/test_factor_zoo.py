"""LASSO coordinate descent and the Feng–Giglio–Xiu double-selection factor test."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.portfolio import double_selection
from vietquant.stats.lasso import lambda_grid, lasso, lasso_cv, lasso_path


def test_zero_penalty_is_least_squares() -> None:
    rng = random.Random(1)
    X = [[rng.gauss(0, 1), rng.gauss(0, 2)] for _ in range(50)]
    y = [1.0 + 2.0 * a - 0.5 * b for a, b in X]
    fit = lasso(X, y, 0.0)
    assert fit.intercept == pytest.approx(1.0, abs=1e-6)
    assert fit.coef == pytest.approx((2.0, -0.5), abs=1e-6)


def test_orthonormal_design_gives_soft_thresholded_least_squares() -> None:
    # columns with mean 0 and population std 1, mutually orthogonal
    X = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]
    y = [3.0, 1.0, -1.0, -3.0]  # OLS coefficients: 2 and 1
    fit = lasso(X, y, 1.5)
    assert fit.coef == pytest.approx((0.5, 0.0))
    assert fit.selected == (0,)


def test_lambda_max_zeroes_everything_and_path_is_monotone_in_support() -> None:
    rng = random.Random(2)
    X = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(80)]
    y = [x[0] - 0.5 * x[1] + rng.gauss(0, 0.3) for x in X]
    grid = lambda_grid(X, y, n=20)
    path = lasso_path(X, y, grid)
    assert path[0].selected == ()
    assert len(path[-1].selected) >= len(path[len(path) // 2].selected) >= 1
    assert lasso_cv(X, y, seed=3) == lasso_cv(X, y, seed=3)
    sparse = lasso_cv(X, y, rule="1se", seed=3)
    assert set(sparse.selected) >= {0, 1} and sparse.penalty >= lasso_cv(X, y, seed=3).penalty


def zoo(seed: int, priced: bool, t: int = 800, n: int = 60, p: int = 8):
    """Assets priced by controls h0, h1; candidate g = h0 + u is priced only if ``priced``."""
    rng = random.Random(seed)
    sd = 0.03
    h = [[rng.gauss(0, sd) for _ in range(p)] for _ in range(t)]
    u = [rng.gauss(0, sd) for _ in range(t)]
    g = [h[s][0] + u[s] for s in range(t)]
    bh = [[rng.gauss(1, 1) for _ in range(p)] for _ in range(n)]
    bu = [rng.gauss(0, 1) for _ in range(n)]
    lam_h = [3.0, 2.0] + [0.0] * (p - 2)
    lam_g = 3.0 if priced else 0.0
    mean = [
        0.001
        + sd**2 * sum(bh[i][k] * lam_h[k] for k in range(p))
        + lam_g * sd**2 * (bh[i][0] + bu[i])
        for i in range(n)
    ]
    returns = [
        [
            mean[i] + sum(bh[i][k] * h[s][k] for k in range(p)) + bu[i] * u[s] + rng.gauss(0, 0.02)
            for i in range(n)
        ]
        for s in range(t)
    ]
    return returns, {"g": g}, {f"h{k}": [row[k] for row in h] for k in range(p)}


def test_redundant_factor_is_not_priced_once_its_twin_control_is_selected() -> None:
    returns, cand, controls = zoo(2, priced=False)
    result = double_selection(returns, cand, controls, inference="bootstrap", n_boot=40, seed=1)
    row = next(result.table.rows())
    assert "h0" in str(row["selected"]).split(";")
    assert row["naive_risk_price"] > 1.5  # the naive slope picks up h0's price
    assert abs(row["risk_price"]) < 0.5
    assert row["pvalue"] is not None and row["pvalue"] > 0.05
    assert result.n_boot_ok["g"] == 40 and result.to_dict()["n_assets"] == 60


def test_priced_factor_keeps_its_risk_price() -> None:
    returns, cand, controls = zoo(2, priced=True)
    result = double_selection(returns, cand, controls, inference="bootstrap", n_boot=40, seed=1)
    row = next(result.table.rows())
    assert row["risk_price"] == pytest.approx(3.0, abs=1.5)
    assert row["ci_low"] <= row["risk_price"] <= row["ci_high"]


def test_a_control_constant_up_to_rounding_changes_nothing() -> None:
    # A risk-free rate as a control: 101 copies of 0.05/252 average to a value one ulp off, so
    # its deviations were rounding noise; standardised in the LASSO it was selected and made the
    # OLS step singular.  The daily returns of a deposit index (spread 4e-16) did the same.
    # Oracle: a constant control has no covariance with anything, so the result must equal the
    # run without it.
    t = 101
    returns, cand, controls = zoo(4, priced=True, t=t, n=30, p=4)
    index = [100.0 * (1 + 0.05 / 252) ** s for s in range(t + 1)]
    deposit = [b / a - 1 for a, b in zip(index[:-1], index[1:], strict=True)]
    plain = next(double_selection(returns, cand, controls).table.rows())
    for name, flat in (("rf", [0.05 / 252] * t), ("deposit", deposit)):
        row = next(double_selection(returns, cand, {**controls, name: flat}).table.rows())
        assert name not in str(row["selected"]).split(";")
        for key in ("risk_price", "se", "pvalue", "selected"):
            assert row[key] == plain[key], (name, key)


def test_double_selection_validates_its_input() -> None:
    returns, cand, controls = zoo(3, priced=False, t=60, n=12)
    with pytest.raises(ValueError, match="same periods"):
        double_selection(returns[:-1], cand, controls, n_boot=0)
    with pytest.raises(ValueError, match="cannot also be a control"):
        double_selection(returns, {"h0": controls["h0"]}, controls, n_boot=0)
    with pytest.raises(ValueError, match="test assets"):
        double_selection([r[:4] for r in returns], cand, controls, n_boot=0)
    with pytest.raises(ValueError, match="inference"):
        double_selection(returns, cand, controls, inference="hac")
    no_inference = double_selection(returns, cand, controls, inference="none")
    assert next(no_inference.table.rows())["se"] is None
    assert math.isfinite(next(no_inference.table.rows())["risk_price"])


def test_asymptotic_standard_error_matches_the_block_bootstrap() -> None:
    returns, cand, controls = zoo(2, priced=True)
    asym = double_selection(returns, cand, controls, seed=1)
    boot = double_selection(returns, cand, controls, inference="bootstrap", n_boot=100, seed=1)
    a, b = next(asym.table.rows()), next(boot.table.rows())
    assert asym.inference == "asymptotic" and asym.lags == 6 and asym.n_boot_ok == {}
    assert a["risk_price"] == b["risk_price"]
    # Two different estimators of one standard error, the second from 100 random block draws:
    # their ratio over seeds 1-3 is 1.00-1.15 and 400 draws still leave 1.01-1.10, so the margin
    # is the estimators' real disagreement, not slack.  The exact check of the asymptotic value
    # is the hand-formula test below.
    assert a["se"] == pytest.approx(b["se"], rel=0.25)
    assert a["ci_low"] < a["risk_price"] < a["ci_high"] and a["pvalue"] < 0.05
    assert a["n_selected_series"] >= 1  # g = h0 + u, so the time-series LASSO keeps h0


@pytest.mark.parametrize("lags", [0, 4])
def test_asymptotic_variance_without_controls_is_the_hand_formula(lags: int) -> None:
    # no control selected in either step: with u = 1 − λ g and e = u g (g demeaned),
    # Π = [mean(e²) + 2 Σ_k (1 − k/(q+1)) Σ_t e_t e_{t−k} / T] / mean(g²)²
    rng = random.Random(5)
    t, n = 300, 12
    g = [rng.gauss(0, 0.03) for _ in range(t)]
    noise = {"h0": [rng.gauss(0, 0.03) for _ in range(t)]}
    beta = [rng.gauss(1, 1) for _ in range(n)]
    returns = [[beta[i] * g[s] + rng.gauss(0, 0.02) for i in range(n)] for s in range(t)]
    result = double_selection(
        returns,
        {"g": g},
        noise,
        penalty_returns=1e3,
        penalty_factor=1e3,
        penalty_series=1e3,
        lags=lags,
        folds=2,
    )
    row = next(result.table.rows())
    assert row["n_selected"] == 0 and row["n_selected_series"] == 0
    mean = sum(g) / t
    dev = [v - mean for v in g]
    lam = row["risk_price"]
    sigma = sum(v * v for v in dev) / t
    e = [(1 - lam * v) * v for v in dev]
    pi = sum(v * v for v in e) / t
    for k in range(1, lags + 1):
        pi += 2 * (1 - k / (lags + 1)) * sum(e[s] * e[s - k] for s in range(k, t)) / t
    assert row["se"] == pytest.approx(math.sqrt(pi / sigma**2 / t), rel=1e-9)
    assert result.lags == lags


def test_series_penalty_is_cross_validated_over_contiguous_blocks_of_periods() -> None:
    # Persistent factors (AR(1), phi = 0.9): shuffled folds put each held-out period next to
    # its neighbours in the training set and favour a small penalty.  The penalty must come
    # from K-fold CV over contiguous blocks of periods; the oracle below runs that CV by
    # brute force, one cold-started LASSO per penalty and fold.
    rng = random.Random(7)
    t, n, p, folds = 200, 12, 6, 5

    def ar1() -> list[float]:
        x, out = 0.0, []
        for _ in range(t + 50):
            x = 0.9 * x + rng.gauss(0, 0.01)
            out.append(x)
        return out[50:]

    h = [ar1() for _ in range(p)]
    resid = ar1()
    g = [0.5 * h[0][s] + resid[s] for s in range(t)]
    beta = [rng.gauss(1, 1) for _ in range(n)]
    returns = [[beta[i] * g[s] + rng.gauss(0, 0.02) for i in range(n)] for s in range(t)]
    controls = {f"h{k}": h[k] for k in range(p)}
    result = double_selection(
        returns, {"g": g}, controls, penalty_returns=1.0, penalty_factor=1.0, folds=folds
    )
    rows = [[h[k][s] for k in range(p)] for s in range(t)]
    grid = lambda_grid(rows, g)
    bounds = [t * k // folds for k in range(folds + 1)]
    cv = []
    for lam in grid:
        errors = []
        for k in range(folds):
            held = range(bounds[k], bounds[k + 1])
            train = [s for s in range(t) if not bounds[k] <= s < bounds[k + 1]]
            fit = lasso([rows[s] for s in train], [g[s] for s in train], lam)
            residuals = [
                g[s] - fit.intercept - sum(map(float.__mul__, fit.coef, rows[s])) for s in held
            ]
            errors.append(sum(e * e for e in residuals) / len(held))
        cv.append(sum(errors) / folds)
    best = min(range(len(grid)), key=lambda i: (cv[i], -grid[i]))
    assert next(result.table.rows())["penalty_series"] == pytest.approx(grid[best], rel=1e-12)
