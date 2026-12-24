"""Covariance estimators, optimisers and the ``optimized_portfolio`` strategy."""

from __future__ import annotations

import json
import math
import random
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant import layers
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.core.domain import Bar
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.numerics.linalg import (
    LinAlgError,
    cho_solve,
    cholesky,
    eigh,
    inv_spd,
    matmul,
    matvec,
    solve,
)
from vietquant.plugins import PluginError
from vietquant.portfolio import (
    COVARIANCE_METHODS_EXT,
    OPTIMIZERS,
    SCENARIO_OPTIMIZERS,
    Allocation,
    Constraints,
    black_litterman,
    cov_to_corr,
    equal_weight,
    estimate_covariance,
    ewma_covariance,
    hierarchical_risk_parity,
    inverse_volatility,
    ledoit_wolf,
    max_sharpe,
    mean_variance,
    minimum_variance,
    optimize,
    risk_contributions,
    risk_parity,
    sample_covariance,
)
from vietquant.portfolio.estimators import covariance_estimators, estimate_covariance_ext
from vietquant.portfolio.optimize import optimizers
from vietquant.portfolio.strategy import OptimizedPortfolio
from vietquant.tables import Table


def factor_returns(n: int, t: int, seed: int, k: int = 3) -> list[list[float]]:
    rng = random.Random(seed)
    load = [[rng.gauss(0, 1) for _ in range(k)] for _ in range(n)]
    rows = []
    for _ in range(t):
        f = [rng.gauss(0, 0.01) for _ in range(k)]
        rows.append([sum(a * b for a, b in zip(load[i], f, strict=True)) + rng.gauss(0, 0.01)
                     for i in range(n)])  # fmt: skip
    return rows


def spd(n: int, seed: int) -> list[list[float]]:
    return sample_covariance(factor_returns(n, 4 * n + 20, seed))


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


# --- linear algebra ----------------------------------------------------------------


def test_linalg_solve_inverse_and_eigh():
    a = spd(6, 1)
    b = [1.0, -2.0, 0.5, 3.0, 0.0, 1.0]
    x = cho_solve(cholesky(a), b)
    assert close(matvec(a, x), b, 1e-9)
    assert close(solve(a, b), x, 1e-8)
    eye = matmul(a, inv_spd(a))
    assert all(abs(eye[i][j] - (i == j)) < 1e-8 for i in range(6) for j in range(6))
    vals, vecs = eigh(a)
    assert vals == sorted(vals) and vals[0] > 0
    for k in range(6):
        v = [vecs[r][k] for r in range(6)]
        av = matvec(a, v)
        assert close(av, [vals[k] * c for c in v], 1e-10)


def test_rank_deficient_covariance_raises_instead_of_returning_huge_values():
    # more assets than observations: the sample covariance has rank T - 1 = 2 < 6
    cov = sample_covariance(factor_returns(6, 3, 7))
    ones = [1.0] * 6
    with pytest.raises(LinAlgError):
        solve(cov, ones)
    with pytest.raises(LinAlgError):
        inv_spd(cov)
    # the Jacobi eigensolver refuses to return unconverged eigenpairs
    with pytest.raises(LinAlgError):
        eigh(spd(6, 3), max_sweeps=1)


# --- covariance --------------------------------------------------------------------


def test_sample_and_ewma_covariance_match_definitions():
    import statistics

    rows = factor_returns(3, 40, 5)
    s = sample_covariance(rows)
    for i in range(3):
        for j in range(3):
            ref = statistics.covariance([r[i] for r in rows], [r[j] for r in rows])
            assert s[i][j] == pytest.approx(ref, rel=1e-12)
    two = [[0.01, -0.02], [0.03, 0.01]]
    lam = 0.9
    e = ewma_covariance(two, lam)
    w_old, w_new = lam / (1 + lam), 1 / (1 + lam)  # newest row last
    assert e[0][0] == pytest.approx(w_old * 0.01**2 + w_new * 0.03**2)
    assert e[0][1] == pytest.approx(w_old * 0.01 * -0.02 + w_new * 0.03 * 0.01)
    # the weights sum to one: constant returns give back the second moment
    assert ewma_covariance([[0.02, 0.01]] * 30, 0.94)[0][1] == pytest.approx(0.02 * 0.01)
    # newest observations dominate: a late shock raises EWMA variance more than sample variance
    calm = [[0.001 * ((-1) ** t)] for t in range(60)] + [[0.05]]
    assert ewma_covariance(calm, 0.94)[0][0] > sample_covariance(calm)[0][0]


def test_ledoit_wolf_identity_matches_sklearn():
    covariance = pytest.importorskip("sklearn.covariance")
    rows = factor_returns(8, 30, 11)
    ours, delta = ledoit_wolf(rows, "identity")
    ref = covariance.LedoitWolf().fit(rows)
    assert delta == pytest.approx(ref.shrinkage_, rel=1e-9)
    for i in range(8):
        for j in range(8):
            assert ours[i][j] == pytest.approx(ref.covariance_[i][j], rel=1e-9, abs=1e-15)


def test_ledoit_wolf_constant_correlation_matches_reference_formula():
    np = pytest.importorskip("numpy")
    rows = factor_returns(7, 45, 3)
    ours, delta = ledoit_wolf(rows, "constant_correlation")
    # Ledoit & Wolf (2003) reference code (covCor.m), vectorised
    x = np.array(rows)
    t, n = x.shape
    x = x - x.mean(axis=0)
    sample = x.T @ x / t
    var = np.diag(sample).copy()
    sd = np.sqrt(var)
    rbar = (np.sum(sample / np.outer(sd, sd)) - n) / (n * (n - 1))
    prior = rbar * np.outer(sd, sd)
    np.fill_diagonal(prior, var)
    y = x**2
    phi_mat = y.T @ y / t - sample**2
    phi = phi_mat.sum()
    theta = (x**3).T @ x / t - var[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    rho = np.trace(phi_mat) + rbar * np.sum(np.outer(1 / sd, sd) * theta)
    gamma = np.linalg.norm(sample - prior, "fro") ** 2
    kappa = (phi - rho) / gamma
    shrink = max(0.0, min(1.0, kappa / t))
    ref = shrink * prior + (1 - shrink) * sample
    assert 0.0 < delta < 1.0
    assert delta == pytest.approx(shrink, rel=1e-9)
    assert np.allclose(np.array(ours), ref, rtol=1e-9, atol=1e-18)


@pytest.mark.parametrize("target", ["identity", "constant_correlation"])
def test_ledoit_wolf_is_better_conditioned_and_sane(target):
    rows = factor_returns(20, 24, 2)  # fewer observations than 2*assets
    sample = sample_covariance(rows)
    shrunk, delta = ledoit_wolf(rows, target)
    assert 0.0 <= delta <= 1.0
    low = min(eigh(sample)[0])
    assert min(eigh(shrunk)[0]) > low
    assert all(abs(shrunk[i][j] - shrunk[j][i]) < 1e-18 for i in range(20) for j in range(20))
    # many observations: almost no shrinkage
    big, d_big = ledoit_wolf(factor_returns(4, 4000, 1), target)
    assert d_big < delta


def test_correlation_helpers_roundtrip_and_table_input():
    from vietquant.portfolio import as_returns, corr_to_cov

    rows = factor_returns(4, 50, 8)
    cov = sample_covariance(rows)
    corr, vols = cov_to_corr(cov)
    assert all(
        corr[i][i] == 1.0 and abs(corr[i][j]) <= 1 + 1e-12 for i in range(4) for j in range(4)
    )
    back = corr_to_cov(corr, vols)
    assert all(
        back[i][j] == pytest.approx(cov[i][j], rel=1e-12) for i in range(4) for j in range(4)
    )
    table = Table({"ts": list(range(50)), "A": [r[0] for r in rows], "B": [r[1] for r in rows],
                   "tag": ["x"] * 50})  # fmt: skip
    names, got = as_returns(table)
    assert names == ("ts", "A", "B")  # ints count as numeric: caller selects columns explicitly
    names, got = as_returns(table, ["A", "B"])
    assert names == ("A", "B") and got[3] == [rows[3][0], rows[3][1]]
    assert estimate_covariance(got, "ledoit_wolf")[0][0] > 0


def test_covariance_rejects_bad_input():
    from vietquant.portfolio import as_returns

    with pytest.raises(ValueError, match="at least 2"):
        sample_covariance([[0.1, 0.2]])
    with pytest.raises(ValueError, match="non-finite"):
        sample_covariance([[0.1, float("nan")], [0.2, 0.1]])
    with pytest.raises(ValueError, match="lam"):
        ewma_covariance([[0.1], [0.2]], lam=1.0)
    with pytest.raises(ValueError, match="rectangular"):
        sample_covariance([[0.1, 0.2], [0.3]])
    with pytest.raises(ValueError, match="positive variance"):
        ledoit_wolf([[0.0, 0.1], [0.0, 0.2], [0.0, 0.1]], "constant_correlation")
    # a cash asset: daily returns of a 5% deposit index, constant up to rounding; its noise
    # correlations used to move the average correlation of the target
    deposit = [(1 + 0.05 / 252) ** (i + 1) / (1 + 0.05 / 252) ** i - 1 for i in range(10)]
    stock = [0.01, -0.02, 0.005, 0.03, -0.01, 0.02, -0.015, 0.0, 0.012, -0.004]
    with pytest.raises(ValueError, match="positive variance"):
        ledoit_wolf([[d, r] for d, r in zip(deposit, stock, strict=True)], "constant_correlation")
    with pytest.raises(ValueError, match="target"):
        ledoit_wolf([[0.1, 0.2], [0.2, 0.1]], "nope")
    with pytest.raises(ValueError, match="unknown covariance"):
        estimate_covariance([[0.1], [0.2]], "garch")
    with pytest.raises(ValueError, match="missing"):
        as_returns({"A": [0.1, None, 0.2]})


# --- closed-form optimisers ----------------------------------------------------------


def two_asset(s1, s2, rho):
    return [[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]]


def test_two_asset_minimum_variance_closed_form_and_corner():
    s1, s2, rho = 0.2, 0.3, 0.25
    cov = two_asset(s1, s2, rho)
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    free = minimum_variance(cov, Constraints(long_only=False, lower=-5, upper=5))
    assert free.weights == pytest.approx((w1, 1 - w1), abs=1e-10)
    assert free.converged and free.kkt < 1e-9
    # strongly correlated: unconstrained optimum shorts asset 2; long-only sits at the corner
    cov = two_asset(0.1, 0.2, 0.9)
    assert (0.04 - 0.018) / (0.01 + 0.04 - 0.036) > 1
    corner = minimum_variance(cov)
    assert corner.weights == pytest.approx((1.0, 0.0), abs=1e-10)


def test_unconstrained_mean_variance_matches_analytic_solution():
    cov = spd(4, 7)
    mu = [0.0004, 0.0010, -0.0002, 0.0006]
    gamma = 6.0
    ones = [1.0] * 4
    a = solve(cov, mu)
    b = solve(cov, ones)
    nu = (sum(a) - gamma) / sum(b)  # budget multiplier
    expected = [(x - nu * y) / gamma for x, y in zip(a, b, strict=True)]
    wide = Constraints(long_only=False, lower=-1e4, upper=1e4)
    got = mean_variance(cov, mu, risk_aversion=gamma, constraints=wide)
    assert got.weights == pytest.approx(expected, abs=1e-9)
    assert sum(got.weights) == pytest.approx(1.0, abs=1e-12)
    # no budget: w = Σ^-1 μ / γ (cash absorbs the rest; the budget is slack)
    free = mean_variance(
        cov, mu, risk_aversion=gamma,
        constraints=Constraints(long_only=False, lower=-1e4, upper=1e4, budget=1e3, cash=True),
    )  # fmt: skip
    assert free.weights == pytest.approx([x / gamma for x in a], abs=1e-9)


def test_target_return_matches_two_constraint_kkt_system():
    cov = spd(3, 4)
    mu = [0.0003, 0.0008, 0.0015]
    target = 0.0009
    kkt = [[*cov[i], mu[i], 1.0] for i in range(3)]
    kkt += [[*mu, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0, 0.0]]
    ref = solve(kkt, [0.0, 0.0, 0.0, target, 1.0])[:3]
    got = mean_variance(
        cov, mu, target_return=target, constraints=Constraints(long_only=False, lower=-50, upper=50)
    )
    assert got.weights == pytest.approx(ref, abs=1e-8)
    assert sum(w * m for w, m in zip(got.weights, mu, strict=True)) == pytest.approx(
        target, abs=1e-11
    )
    with pytest.raises(ValueError, match="not attainable"):
        mean_variance(cov, mu, target_return=0.01, constraints=Constraints(upper=1.0))
    with pytest.raises(ValueError, match="not both"):
        mean_variance(cov, mu, target_return=0.001, risk_aversion=2.0)


def test_max_sharpe_unconstrained_is_tangency_and_transform_matches_frontier():
    cov = spd(4, 9)
    mu = [0.0006, 0.0009, 0.0004, 0.0012]
    rf = 0.0001
    tang = solve(cov, [m - rf for m in mu])
    expected = [v / sum(tang) for v in tang]
    assert min(expected) > 0, "test premise: interior long-only tangency"
    cone = max_sharpe(cov, mu, risk_free=rf)
    assert cone.weights == pytest.approx(expected, abs=1e-8)
    # a never-binding max_gross forces the general (Charnes–Cooper) path: same optimum
    general = max_sharpe(cov, mu, risk_free=rf, constraints=Constraints(max_gross=1.0))
    assert general.weights == pytest.approx(expected, abs=1e-5)
    rng = random.Random(0)
    best = cone.info["sharpe"]
    for _ in range(200):
        w = [rng.random() for _ in range(4)]
        w = [v / sum(w) for v in w]
        var = sum(w[i] * cov[i][j] * w[j] for i in range(4) for j in range(4))
        sr = sum(wi * (m - rf) for wi, m in zip(w, mu, strict=True)) / math.sqrt(var)
        assert sr <= best + 1e-12
    with pytest.raises(ValueError, match="positive excess"):
        max_sharpe(cov, [-0.001] * 4)


def test_max_sharpe_with_position_cap_beats_random_feasible_portfolios():
    cov = spd(10, 12)
    mu = [0.0002 * (i + 1) for i in range(10)]
    cap = 0.2
    res = max_sharpe(cov, mu, constraints=Constraints(upper=cap))
    assert max(res.weights) <= cap + 1e-12 and sum(res.weights) == pytest.approx(1.0)
    rng = random.Random(1)

    def sharpe(w):
        var = sum(w[i] * cov[i][j] * w[j] for i in range(10) for j in range(10))
        return sum(a * b for a, b in zip(w, mu, strict=True)) / math.sqrt(var)

    for _ in range(300):
        w = [rng.random() for _ in range(10)]
        w = [v / sum(w) for v in w]
        for _ in range(20):  # push into the feasible set by clip-and-renormalise
            w = [min(v, cap) for v in w]
            w = [v + (1 - sum(w)) / 10 for v in w]
        if max(w) <= cap + 1e-12 and min(w) >= 0:
            assert sharpe(w) <= sharpe(res.weights) + 1e-9


# optimum of min y'Σy s.t. (μ−rf)'y = 1, 0 ≤ y ≤ 0.6κ, Σy = κ, 0.3κ ≤ y_0+…+y_3 ≤ 0.7κ (the
# homogenised maximum-Sharpe problem), from cvxpy 1.10 with Clarabel at tolerance 1e-12
@pytest.mark.parametrize(("seed", "best"), [(28, 0.0763367953132978), (35, 0.01618016967924532)])
def test_max_sharpe_with_a_group_bound_reaches_the_optimum(seed, best):
    n, rf = 7, 2e-4
    cov = sample_covariance(factor_returns(n, 4 * n + 20, seed))
    rng = random.Random(100 + seed)
    mu = [rng.gauss(0.0005, 0.0008) for _ in range(n)]
    names = [f"a{i}" for i in range(n)]
    c = Constraints(groups={"g": names[:4]}, group_bounds={"g": (0.3, 0.7)}, upper=0.6)
    a = max_sharpe(cov, mu, risk_free=rf, constraints=c, names=names)
    w = a.weights
    var = sum(w[i] * cov[i][j] * w[j] for i in range(n) for j in range(n))
    sharpe = sum((m - rf) * x for m, x in zip(mu, w, strict=True)) / math.sqrt(var)
    assert sum(w) == pytest.approx(1.0, abs=1e-12)
    assert 0.3 - 1e-12 <= sum(w[:4]) <= 0.7 + 1e-12
    assert max(w) <= 0.6 + 1e-12 and min(w) >= -1e-12
    assert sharpe == pytest.approx(best, rel=1e-9)
    assert a.converged and a.info["sharpe"] == pytest.approx(sharpe, rel=1e-12)


def test_unattainable_tracking_error_limit_raises_instead_of_breaking_a_group_bound():
    # the benchmark is all in asset 0 but the group caps asset 0 at 0.5: every allowed portfolio
    # is at least 0.5·(volatility of asset 0 against the rest) away, far above 1e-6
    rng = random.Random(0)
    cov = sample_covariance([[rng.gauss(0, 0.01) for _ in range(5)] for _ in range(60)])
    c = Constraints(benchmark=[1, 0, 0, 0, 0], tracking_error=1e-6, groups={"g": [0]},
                    group_bounds={"g": (None, 0.5)})  # fmt: skip
    mu = [0.001 * (i + 1) for i in range(5)]
    with pytest.raises(ValueError, match="not attainable"):
        minimum_variance(cov, c)
    with pytest.raises(ValueError, match="not attainable"):
        mean_variance(cov, mu, risk_aversion=2.0, constraints=c)
    with pytest.raises(ValueError, match="not attainable"):
        max_sharpe(cov, mu, constraints=c)


def test_tracking_error_with_a_group_on_a_singular_covariance_converges():
    # 5 assets, 3 observations: the covariance has rank 2, so the tracking-error penalty and the
    # active-set steps meet a flat Hessian (this cycled to the iteration limit before)
    rng = random.Random(29)
    n = rng.randint(5, 8)
    vols = [0.005 + 0.025 * rng.random() for _ in range(n)]
    load = [0.5 + rng.random() for _ in range(n)]
    rows = []
    for _ in range(n - 2):
        f = rng.gauss(0, 0.01)
        rows.append([vols[i] * rng.gauss(0, 1) + load[i] * f for i in range(n)])
    cov = sample_covariance(rows)
    cur = [rng.random() for _ in range(n)]
    bench = [v / sum(cur) for v in cur]
    names = [f"a{i}" for i in range(n)]
    c = Constraints(benchmark=bench, tracking_error=0.002, groups={"a": names[: n // 2]},
                    group_bounds={"a": (0.1, 0.6)})  # fmt: skip
    a = minimum_variance(cov, c, names)
    w = a.weights
    d = [x - y for x, y in zip(w, bench, strict=True)]
    te = math.sqrt(sum(d[i] * cov[i][j] * d[j] for i in range(n) for j in range(n)))
    assert n == 5 and a.converged and a.kkt < 1e-9
    assert te <= 0.002 * (1 + 1e-9) and 0.1 - 1e-12 <= sum(w[:2]) <= 0.6 + 1e-12
    assert sum(w) == pytest.approx(1.0, abs=1e-12) and min(w) >= -1e-12
    # cvxpy 1.10 (Clarabel) minimum of ½w'Σw under the same constraints
    half_var = 0.5 * sum(w[i] * cov[i][j] * w[j] for i in range(n) for j in range(n))
    assert half_var == pytest.approx(7.707403106902772e-05, rel=1e-6)


def test_group_bound_with_nearly_identical_assets_converges():
    # eight assets that differ by 1e-5 of noise around one factor: the covariance is badly
    # conditioned and the optimum is a large long-short book
    rng = random.Random(2)
    rows = []
    for _ in range(250):
        f = rng.gauss(0, 0.01)
        rows.append([f * (1 + 0.1 * i / 8) + rng.gauss(0, 0.00001) for i in range(8)])
    cov = sample_covariance(rows)
    names = [f"a{i}" for i in range(8)]
    c = Constraints(long_only=False, lower=-100.0, upper=100.0, groups={"g": names[:4]},
                    group_bounds={"g": (0.1, 0.9)})  # fmt: skip
    a = minimum_variance(cov, c, names)
    w = a.weights
    assert a.converged and sum(w) == pytest.approx(1.0, abs=1e-9)
    assert sum(w[:4]) == pytest.approx(0.9, abs=1e-9)  # the upper group bound binds
    var = sum(w[i] * cov[i][j] * w[j] for i in range(8) for j in range(8))
    # the KKT system of the binding face solved with numpy.linalg.solve
    assert var == pytest.approx(6.850851844711295e-08, rel=1e-8)


def test_general_qp_kkt_includes_stationarity():
    # a loose multiplier tolerance (0.05) stops the active-set method at a point where a
    # variable at its lower bound still has a negative gradient: kkt must show that error
    from vietquant.portfolio._qp import solve_qp_general

    rng = random.Random(20)
    a = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(3)]
    h = [[sum(a[k][i] * a[k][j] for k in range(3)) + (0.1 if i == j else 0.0) for j in range(3)]
         for i in range(3)]  # fmt: skip
    q = [rng.uniform(-1, 1) * 0.2 for _ in range(3)]
    res = solve_qp_general(h, q, lower=[0.0] * 3, upper=[1.0] * 3, tol=0.05)
    x = res.x
    g = [sum(h[i][j] * x[j] for j in range(3)) + q[i] for i in range(3)]
    # projected-gradient residual of a box-constrained QP (every |g_i| < 1, so unscaled)
    residual = max(
        -gi if xi <= 0.0 else gi if xi >= 1.0 else abs(gi) for xi, gi in zip(x, g, strict=True)
    )
    assert res.converged and residual > 1e-3
    assert res.kkt == pytest.approx(residual, rel=1e-9)


def test_general_qp_holds_dependent_rows_when_multipliers_are_large():
    # the budget row twice, and a linear term of a million: the multiplier is as large, and a
    # regularised solve leaves the rows by its 1e-12.  min ½|x|² + q'x on sum x = 1 has
    # x = 1/3 + mean(q) − q
    from vietquant.portfolio._qp import solve_qp_general

    identity = [[float(i == j) for j in range(3)] for i in range(3)]
    res = solve_qp_general(
        identity, [-1e6, -1e6 + 1, -1e6 + 2], lower=[-10.0] * 3, upper=[10.0] * 3,
        a_eq=[[1.0] * 3] * 2, b_eq=[1.0, 1.0],
    )  # fmt: skip
    assert sum(res.x) == pytest.approx(1.0, abs=1e-12)
    assert res.x == pytest.approx([4 / 3, 1 / 3, -2 / 3], abs=1e-8)


@pytest.mark.parametrize(
    ("seed", "largest", "limit"),
    [
        (3, 4, "turnover"),
        (7, 4, "gross"),
        (1178, 8, "turnover"),
        (4463, 8, "turnover"),
        (11469, 8, "turnover"),
    ],
)
def test_mean_variance_accepts_the_highest_return_the_constraints_allow(seed, largest, limit):
    rng = random.Random(seed)
    n = rng.randint(3, largest)
    rows = [[rng.gauss(0.0004 * (i % 3 - 1), 0.01 + 0.002 * i) for i in range(n)]
            for _ in range(60)]  # fmt: skip
    mu = [sum(col) / 60 for col in zip(*rows, strict=True)]
    order = sorted(range(n), key=mu.__getitem__, reverse=True)
    if limit == "turnover":  # from equal weights, 0.4 of turnover: 0.2 from the worst to the best
        constraints = Constraints(long_only=False, lower=-0.4, upper=0.6,
                                  current=[1 / n] * n, max_turnover=0.4)  # fmt: skip
        best = [1 / n] * n
        best[order[0]] += 0.2
        best[order[-1]] -= 0.2
    else:  # gross 1.6 at budget 1: 1.3 long in order of return, 0.3 short in the worst
        constraints = Constraints(long_only=False, lower=-0.4, upper=0.6, max_gross=1.6)
        best = [0.0] * n
        best[order[0]] = best[order[1]] = 0.6
        best[order[2]], best[order[-1]] = 0.1, -0.3
    top = sum(w * m for w, m in zip(best, mu, strict=True))
    alloc = mean_variance(sample_covariance(rows), mu, target_return=top, constraints=constraints)
    assert alloc.converged
    assert alloc.weights == pytest.approx(best, abs=1e-7)


@pytest.mark.parametrize("seed", [1, 2])
def test_capped_max_sharpe_with_near_twins_and_a_tiny_excess_return_converges(seed):
    # two nearly identical assets and a best capped excess return barely above zero: the
    # multipliers are huge; the expected ratios are cvxpy's (Clarabel)
    rng = random.Random(seed)
    n = rng.choice([8, 12, 16])
    f = [rng.gauss(0, 1) for _ in range(40)]
    rows = [[0.02 * (0.7 * f[t] + 0.7 * rng.gauss(0, 1)) for _ in range(n)] for t in range(40)]
    for row in rows:
        row[1] = row[0] * (1 + 1e-4 * rng.gauss(0, 1))
    mean = [sum(col) / 40 for col in zip(*rows, strict=True)]
    cap, left, best = 1.5 / n, 0.95, 0.0
    for value in sorted(mean, reverse=True):
        best, left = best + min(cap, left) * value, left - min(cap, left)
    mu = [v - best / 0.95 + 2e-6 for v in mean]
    alloc = max_sharpe(sample_covariance(rows), mu, constraints=Constraints(upper=cap, budget=0.95))
    expected = {1: 1.3185602e-4, 2: 1.1445842e-4}[seed]
    assert alloc.info["sharpe"] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(("seed", "best"), [(1, 3.52100385), (295, 6.02057004), (376, 1.13747501)])
def test_net_bounded_max_sharpe_goes_on_along_a_nearly_flat_direction(seed, best):
    # two share classes and a money-market fund: moving between them hardly changes the variance,
    # so each solve goes only a part of the way; the expected ratios are cvxpy's (Clarabel)
    rng = random.Random(seed)
    n = 5
    load = [[rng.gauss(0, 0.01) for _ in range(2)] for _ in range(n)]
    cov = [[sum(a * b for a, b in zip(x, y, strict=True)) for y in load] for x in load]
    for i in range(n):
        cov[i][i] += rng.uniform(2e-5, 3e-4)
    mu = [rng.uniform(-2e-4, 1e-3) for _ in range(n)]
    for j in range(n):
        cov[1][j] = cov[j][1] = cov[0][j]
        cov[4][j] = cov[j][4] = 0.0
    cov[1][1], mu[1] = cov[0][0] + 1e-10, mu[0] + 1e-6
    cov[4][4], mu[4] = 1e-12, rng.uniform(1e-6, 1e-4)
    alloc = max_sharpe(cov, mu, constraints=Constraints(net_bounds=(0.2, 0.5), upper=0.3))
    assert alloc.converged and alloc.info["sharpe"] == pytest.approx(best, rel=1e-6)


def test_mean_variance_fills_the_rest_with_a_riskless_asset_under_a_cap():
    # 5e-4 - 5 * 1e-4 * w = 1e-4 at w = 0.8: the cap binds and the deposit takes what is left
    alloc = mean_variance(
        [[1e-4, 0.0], [0.0, 0.0]],
        [5e-4, 1e-4],
        risk_aversion=5.0,
        constraints=Constraints(upper=0.6),
    )
    assert alloc.converged and alloc.weights == pytest.approx((0.6, 0.4), abs=1e-9)


@pytest.mark.parametrize("size", [0.3, 0.0645])  # 0.5 % daily volatility and 1-minute bars
def test_constrained_optimisers_do_not_depend_on_the_size_of_the_variance(size):
    cov = sample_covariance(factor_returns(6, 120, 5))
    mu = [0.001 * (i + 1) for i in range(6)]

    def solve_all(c, m):
        turnover = Constraints(current=[1 / 6] * 6, max_turnover=0.3)
        shorts = Constraints(long_only=False, max_long=1.3, max_short=0.3)
        three = Constraints(long_only=False, max_gross=1.6, max_assets=3)
        return (
            minimum_variance(c, turnover),
            max_sharpe(c, m, constraints=shorts),
            max_sharpe(c, m, constraints=three),
        )

    small = solve_all([[v * size * size for v in r] for r in cov], [m * size for m in mu])
    for got, ref in zip(small, solve_all(cov, mu), strict=True):
        assert got.converged
        assert got.weights == pytest.approx(ref.weights, abs=1e-8)


def test_a_cardinality_node_that_fails_is_not_taken_for_an_empty_one():
    from vietquant.portfolio._cardinality import solve_cardinality

    def relaxation(lower, upper):
        if upper == [1.0, 1.0, 1.0]:
            return 0.0, [1 / 3] * 3, None
        raise ValueError("the solver did not converge")

    with pytest.raises(ValueError, match="did not converge"):
        solve_cardinality(relaxation, [0.0] * 3, [1.0] * 3, max_assets=1, min_weight=None)


def test_a_return_target_beyond_the_caps_is_reported_as_unattainable():
    rng = random.Random(0)
    rows = [[rng.gauss(0.0004 * i, 0.01 + 0.002 * i) for i in range(4)] for _ in range(60)]
    mu = [sum(col) / 60 for col in zip(*rows, strict=True)]
    first, second = sorted(mu, reverse=True)[:2]
    top = 0.6 * first + 0.4 * second  # the most a 60 % cap reaches
    with pytest.raises(ValueError, match="target_return is not attainable"):
        mean_variance(sample_covariance(rows), mu, target_return=top + 0.1 * abs(top),
                      constraints=Constraints(upper=0.6))  # fmt: skip


# --- KKT / constraints ---------------------------------------------------------------


def kkt_check(cov, mu, gamma, w, lower, upper, tol=1e-8):
    """Independent KKT test for ``min ½γ w'Σw − μ'w`` s.t. box and Σw = 1."""
    g = [gamma * v - m for v, m in zip(matvec(cov, w), mu, strict=True)]
    free = [i for i in range(len(w)) if lower[i] + 1e-10 < w[i] < upper[i] - 1e-10]
    assert sum(w) == pytest.approx(1.0, abs=1e-10)
    assert all(lower[i] - 1e-12 <= w[i] <= upper[i] + 1e-12 for i in range(len(w)))
    assert free, "premise: some free variable pins the multiplier"
    nu = -sum(g[i] for i in free) / len(free)
    assert max(abs(g[i] + nu) for i in free) < tol
    for i in range(len(w)):
        if w[i] <= lower[i] + 1e-10:
            assert g[i] + nu >= -tol
        elif w[i] >= upper[i] - 1e-10:
            assert g[i] + nu <= tol


@pytest.mark.parametrize("n,cap", [(12, 0.15), (30, 0.08)])
def test_long_only_capped_solution_satisfies_kkt(n, cap):
    cov = spd(n, n)
    mu = [0.0003 * math.sin(i) + 0.0004 for i in range(n)]
    c = Constraints(upper=cap)
    res = mean_variance(cov, mu, risk_aversion=4.0, constraints=c)
    assert res.converged and res.kkt < 1e-9
    kkt_check(cov, mu, 4.0, res.weights, [0.0] * n, [cap] * n)
    assert any(w >= cap - 1e-12 for w in res.weights) and any(w <= 1e-12 for w in res.weights)


def test_per_asset_bounds_and_infeasible_budget():
    cov = spd(5, 2)
    lo = [0.05, 0.0, 0.1, 0.0, 0.0]
    up = [0.3, 0.3, 0.3, 0.3, 0.3]
    res = minimum_variance(cov, Constraints(lower=lo, upper=up))
    kkt_check(cov, [0.0] * 5, 1.0, res.weights, lo, up)
    with pytest.raises(ValueError, match="upper bounds sum below"):
        minimum_variance(cov, Constraints(upper=0.1))
    with pytest.raises(ValueError, match="lower bounds sum above"):
        minimum_variance(cov, Constraints(lower=0.3))


def test_cash_leaves_unused_budget():
    cov = [[0.04, 0.0], [0.0, 0.09]]
    res = mean_variance(cov, [0.01, -0.02], risk_aversion=2.0, constraints=Constraints(cash=True))
    assert res.weights == pytest.approx(
        (0.01 / 0.08, 0.0), abs=1e-10
    )  # asset 2 has a negative mean
    assert res.cash == pytest.approx(1 - 0.125, abs=1e-10)
    full = mean_variance(cov, [0.5, 0.4], risk_aversion=2.0, constraints=Constraints(cash=True))
    assert sum(full.weights) == pytest.approx(1.0) and full.cash == pytest.approx(0.0, abs=1e-12)


def objective(cov, mu, gamma, w, tau=0.0, w0=None):
    value = 0.5 * gamma * sum(w[i] * cov[i][j] * w[j] for i in range(len(w)) for j in range(len(w)))
    value -= sum(a * b for a, b in zip(mu, w, strict=True))
    if tau:
        value += tau * sum(abs(a - b) for a, b in zip(w, w0, strict=True))
    return value


def test_turnover_penalty_shrinks_trades_and_matches_scipy_oracle():
    scipy_opt = pytest.importorskip("scipy.optimize")
    n = 6
    cov = spd(n, 21)
    mu = [0.0006, 0.0002, 0.0009, 0.0001, 0.0007, 0.0004]
    w0 = [1 / n] * n
    free = mean_variance(cov, mu, risk_aversion=30.0, constraints=Constraints(upper=0.4))
    tau = 1.5e-4
    c = Constraints(upper=0.4, current=w0, turnover_penalty=tau)
    res = mean_variance(cov, mu, risk_aversion=30.0, constraints=c)
    t_free = sum(abs(a - b) for a, b in zip(free.weights, w0, strict=True))
    t_pen = sum(abs(a - b) for a, b in zip(res.weights, w0, strict=True))
    assert t_pen < t_free
    assert res.converged and res.kkt < 1e-9
    # some assets stay exactly at their current weight (the |.| kink)
    assert any(abs(a - b) < 1e-12 for a, b in zip(res.weights, w0, strict=True))
    cons_all = Constraints(upper=0.4, current=w0, turnover_penalty=1.0)
    huge = mean_variance(cov, mu, risk_aversion=30.0, constraints=cons_all)
    assert huge.weights == pytest.approx(w0, abs=1e-12)

    # oracle: SLSQP on w = w0 + p - q, p, q >= 0 (smooth reformulation of the L1 term)
    def f(z):
        w = [w0[i] + z[i] - z[n + i] for i in range(n)]
        return objective(cov, mu, 30.0, w) + tau * sum(z)

    cons = [{"type": "eq", "fun": lambda z: sum(z[:n]) - sum(z[n:])}]
    bounds = [(0, 0.4 - w0[i]) for i in range(n)] + [(0, w0[i]) for i in range(n)]
    ref = scipy_opt.minimize(f, [0.0] * (2 * n), bounds=bounds, constraints=cons,
                             method="SLSQP", options={"ftol": 1e-15, "maxiter": 1000})  # fmt: skip
    assert objective(cov, mu, 30.0, res.weights, tau, w0) <= ref.fun + 1e-10


def test_gross_leverage_constraint_long_short_matches_scipy_oracle():
    scipy_opt = pytest.importorskip("scipy.optimize")
    n = 5
    cov = spd(n, 8)
    mu = [0.004, -0.003, 0.002, -0.001, 0.0035]
    gamma = 8.0
    loose = Constraints(long_only=False, lower=-1, upper=1, budget=1.0)
    capped = Constraints(long_only=False, lower=-1, upper=1, budget=1.0, max_gross=1.6)
    base = mean_variance(cov, mu, risk_aversion=gamma, constraints=loose)
    assert sum(map(abs, base.weights)) > 1.6 + 1e-6, "premise: the cap binds"
    res = mean_variance(cov, mu, risk_aversion=gamma, constraints=capped)
    assert sum(map(abs, res.weights)) <= 1.6 + 1e-9
    assert sum(res.weights) == pytest.approx(1.0, abs=1e-9)
    assert res.kkt < 1e-6

    def f(z):  # w = u - v with u, v >= 0
        return objective(cov, mu, gamma, [z[i] - z[n + i] for i in range(n)])

    cons = [
        {"type": "eq", "fun": lambda z: sum(z[:n]) - sum(z[n:]) - 1.0},
        {"type": "ineq", "fun": lambda z: 1.6 - sum(z)},
    ]
    opts = {"ftol": 1e-15, "maxiter": 500}
    ref = scipy_opt.minimize(
        f,
        [0.5] * n + [0.0] * n,
        bounds=[(0, 1)] * (2 * n),
        constraints=cons,
        method="SLSQP",
        options=opts,
    )
    assert ref.success
    assert objective(cov, mu, gamma, res.weights) <= ref.fun + 1e-8
    assert objective(cov, mu, gamma, res.weights) == pytest.approx(ref.fun, abs=1e-7)
    with pytest.raises(ValueError, match="max_gross"):
        mean_variance(cov, mu, constraints=Constraints(long_only=False, lower=0.0, upper=1,
                                                       budget=1.0, max_gross=0.5))  # fmt: skip


# --- heuristics ----------------------------------------------------------------------


def test_risk_parity_equal_and_budgeted_contributions():
    cov = spd(8, 3)
    res = risk_parity(cov)
    assert res.converged and sum(res.weights) == pytest.approx(1.0, abs=1e-12)
    assert risk_contributions(res.weights, cov) == pytest.approx([1 / 8] * 8, abs=1e-10)
    budgets = [1, 2, 1, 3, 1, 1, 2, 1]
    res_b = risk_parity(cov, budgets=budgets)
    assert risk_contributions(res_b.weights, cov) == pytest.approx(
        [b / 12 for b in budgets], abs=1e-9
    )
    diag = [[0.04, 0, 0], [0, 0.09, 0], [0, 0, 0.16]]  # uncorrelated: w ∝ 1/σ
    inv = [1 / 0.2, 1 / 0.3, 1 / 0.4]
    assert risk_parity(diag).weights == pytest.approx([v / sum(inv) for v in inv], abs=1e-10)
    assert inverse_volatility(diag).weights == pytest.approx([v / sum(inv) for v in inv])
    assert risk_parity(spd(3, 1), constraints=Constraints(budget=0.8)).weights[0] > 0
    with pytest.raises(ValueError, match="long-only, fully invested"):
        risk_parity(cov, constraints=Constraints(upper=0.2))
    with pytest.raises(ValueError, match="budgets"):
        risk_parity(cov, budgets=[1] * 7)


def test_equal_weight_and_inverse_volatility_water_filling():
    cov = [[0.01, 0, 0, 0], [0, 0.02, 0, 0], [0, 0, 0.04, 0], [0, 0, 0, 0.0001]]
    plain = inverse_volatility(cov)
    assert plain.weights[3] > 0.5
    capped = inverse_volatility(cov, Constraints(upper=0.4))
    assert max(capped.weights) == pytest.approx(0.4) and sum(capped.weights) == pytest.approx(1.0)
    # the excess goes to the others in proportion to their inverse volatilities
    rest = [capped.weights[i] / plain.weights[i] for i in range(3)]
    assert rest[0] == pytest.approx(rest[1]) == pytest.approx(rest[2])
    assert equal_weight(["a", "b", "c", "d"], Constraints(budget=0.8)).weights == pytest.approx(
        [0.2] * 4
    )
    assert equal_weight(4, Constraints(lower=[0.4, 0, 0, 0], upper=1.0)).weights[
        0
    ] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="turnover"):
        equal_weight(3, Constraints(current=[0.3] * 3, turnover_penalty=0.1))
    with pytest.raises(ValueError, match="sum to the budget"):
        equal_weight(3, Constraints(upper=0.2))


def block_cov(blocks, rho, vols):
    n = sum(blocks)
    group = [g for g, size in enumerate(blocks) for _ in range(size)]
    return [[vols[i] * vols[j] * (1.0 if i == j else rho if group[i] == group[j] else 0.0)
             for j in range(n)] for i in range(n)]  # fmt: skip


def test_hrp_on_block_diagonal_correlation_is_analytic():
    vols = [0.1, 0.1, 0.2, 0.2]
    cov = block_cov([2, 2], 0.8, vols)
    res = hierarchical_risk_parity(cov)
    # cluster variances 0.01*(1+0.8)/2 and 0.04*(1+0.8)/2 -> split 80/20; equal inside a block
    assert res.weights == pytest.approx([0.4, 0.4, 0.1, 0.1], abs=1e-12)
    # asset order must not matter: interleave the blocks
    order = [0, 2, 1, 3]
    perm = [[cov[i][j] for j in order] for i in order]
    got = hierarchical_risk_parity(perm)
    assert got.weights == pytest.approx([0.4, 0.1, 0.4, 0.1], abs=1e-12)
    # four blocks of two: assets inside a block are exchangeable, so they get equal weight
    big = block_cov([2, 2, 2, 2], 0.6, [0.1, 0.1, 0.3, 0.3, 0.2, 0.2, 0.15, 0.15])
    w = hierarchical_risk_parity(big).weights
    assert sum(w) == pytest.approx(1.0) and min(w) > 0
    assert all(w[2 * k] == pytest.approx(w[2 * k + 1], abs=1e-15) for k in range(4))
    assert w[2] < w[0]  # the high-volatility block gets less


def ldp_reference(cov):
    """López de Prado's published HRP code (scipy linkage), independent of ours."""
    np = pytest.importorskip("numpy")
    sch = pytest.importorskip("scipy.cluster.hierarchy")
    cov = np.array(cov)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    dist = np.sqrt(np.clip((1 - corr) / 2.0, 0.0, None))
    link = sch.linkage(dist, "single")  # rows of the distance matrix as observations
    sort_ix = sch.leaves_list(link).tolist()

    def cvar(items):
        sub = cov[np.ix_(items, items)]
        ivp = 1.0 / np.diag(sub)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    w = dict.fromkeys(sort_ix, 1.0)
    clusters = [sort_ix]
    while clusters:
        clusters = [c[i:j] for c in clusters for i, j in ((0, len(c) // 2), (len(c) // 2, len(c)))
                    if len(c) > 1]  # fmt: skip
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            a = 1 - cvar(c0) / (cvar(c0) + cvar(c1))
            for k in c0:
                w[k] *= a
            for k in c1:
                w[k] *= 1 - a
    return [w[i] for i in range(len(cov))]


@pytest.mark.filterwarnings("ignore:.*uncondensed distance matrix:UserWarning")
def test_hrp_matches_reference_implementation_on_random_covariances():
    for seed in (1, 2, 3):
        cov = spd(9, seed)
        ours = hierarchical_risk_parity(cov).weights
        assert ours == pytest.approx(ldp_reference(cov), abs=1e-12)
        assert sum(ours) == pytest.approx(1.0)
    assert hierarchical_risk_parity(spd(5, 1), linkage="average").weights
    with pytest.raises(ValueError, match="linkage"):
        hierarchical_risk_parity(spd(3, 1), linkage="ward")


# --- Black–Litterman -----------------------------------------------------------------


def test_black_litterman_without_views_is_equilibrium_and_reverse_optimises():
    cov = spd(4, 6)
    mkt = [0.4, 0.3, 0.2, 0.1]
    delta = 3.0
    bl = black_litterman(cov, mkt, risk_aversion=delta)
    pi = [delta * v for v in matvec(cov, mkt)]
    assert bl.mu == pytest.approx(pi, abs=1e-15) and bl.equilibrium == bl.mu
    # feeding the equilibrium returns back into mean-variance recovers the market weights
    wide = Constraints(long_only=False, lower=-5, upper=5)
    back = mean_variance(cov, bl.mu, risk_aversion=delta, constraints=wide)
    assert back.weights == pytest.approx(mkt, abs=1e-9)


def test_black_litterman_posterior_matches_precision_form():
    cov = spd(4, 6)
    mkt = [0.25] * 4
    tau, delta = 0.05, 2.5
    p = [[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]]
    q = [0.004, 0.002]
    omega = [[2e-6, 0.0], [0.0, 5e-6]]
    bl = black_litterman(cov, mkt, risk_aversion=delta, tau=tau, views_p=p, views_q=q, omega=omega)
    ts = [[tau * v for v in r] for r in cov]
    pi = bl.equilibrium
    # master formula: [ (τΣ)^-1 + P'Ω^-1 P ]^-1 [ (τΣ)^-1 π + P'Ω^-1 Q ]
    ts_inv = inv_spd(ts)
    om_inv = inv_spd(omega)
    pt = [list(c) for c in zip(*p, strict=True)]
    prec = [
        [ts_inv[i][j] + matmul(pt, matmul(om_inv, p))[i][j] for j in range(4)] for i in range(4)
    ]
    rhs = [a + b for a, b in zip(matvec(ts_inv, pi), matvec(pt, matvec(om_inv, q)), strict=True)]
    assert bl.mu == pytest.approx(solve(prec, rhs), abs=1e-12)
    # posterior mean covariance equals the inverse precision; predictive cov adds Σ
    post = inv_spd(prec)
    for i in range(4):
        for j in range(4):
            assert bl.cov[i][j] == pytest.approx(cov[i][j] + post[i][j], abs=1e-12)
    # a very confident view pins P μ to Q; a vague one leaves it at equilibrium
    sure = black_litterman(cov, mkt, tau=tau, views_p=p[:1], views_q=q[:1], omega=[1e-14])
    assert sum(a * b for a, b in zip(p[0], sure.mu, strict=True)) == pytest.approx(q[0], abs=1e-6)
    vague = black_litterman(cov, mkt, tau=tau, views_p=p[:1], views_q=q[:1], omega=[1.0])
    assert vague.mu == pytest.approx(vague.equilibrium, abs=1e-6)
    default = black_litterman(cov, mkt, views_p=p[:1], views_q=q[:1])
    assert default.omega[0][0] > 0


def test_black_litterman_rejects_bad_input():
    cov = spd(3, 1)
    with pytest.raises(ValueError, match="together"):
        black_litterman(cov, [0.3, 0.3, 0.4], views_p=[[1, 0, 0]])
    with pytest.raises(ValueError, match="k×n"):
        black_litterman(cov, [0.3, 0.3, 0.4], views_p=[[1, 0]], views_q=[0.01])
    with pytest.raises(ValueError, match="omega"):
        black_litterman(cov, [0.3, 0.3, 0.4], views_p=[[1, 0, 0]], views_q=[0.01], omega=[0.0])
    with pytest.raises(ValueError, match="market_weights"):
        black_litterman(cov, [0.5, 0.5])
    with pytest.raises(ValueError, match="tau"):
        black_litterman(cov, [0.3, 0.3, 0.4], tau=0.0)


# --- API validation ------------------------------------------------------------------


def test_dynamic_policy_rejects_a_boolean_cost():
    from vietquant.portfolio.dynamic import gp_policy

    with pytest.raises(ValueError, match="number or a matrix"):
        gp_policy([[0.04, 0.01], [0.01, 0.09]], [[0.02, 0.01], [0.015, 0.03]], [0.05, 0.5],
                  risk_aversion=2.0, cost=True, rho=0.02)  # fmt: skip


def test_rejected_inputs():
    cov = spd(3, 1)
    with pytest.raises(ValueError, match="not symmetric"):
        minimum_variance([[1.0, 0.5, 0], [0.0, 1.0, 0], [0, 0, 1.0]])
    with pytest.raises(ValueError, match="square"):
        minimum_variance([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="non-finite"):
        minimum_variance([[float("nan"), 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="negative variance"):
        minimum_variance([[-1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="needs current"):
        Constraints(turnover_penalty=0.1)
    with pytest.raises(ValueError, match="long_only"):
        Constraints(lower=-0.1)
    with pytest.raises(ValueError, match="one bound per asset"):
        minimum_variance(cov, Constraints(upper=[0.5, 0.5]))
    with pytest.raises(ValueError, match="lower bound exceeds"):
        minimum_variance(cov, Constraints(lower=[0.5, 0, 0], upper=[0.4, 1, 1]))
    with pytest.raises(ValueError, match="one finite expected return"):
        mean_variance(cov, [0.1, 0.2])
    with pytest.raises(ValueError, match="risk_aversion"):
        mean_variance(cov, [0.1, 0.2, 0.3], risk_aversion=-1.0)
    with pytest.raises(ValueError, match="unknown optimizer"):
        optimize("magic", cov)
    with pytest.raises(ValueError, match="needs expected returns"):
        optimize("max_sharpe", cov)
    with pytest.raises(ValueError, match="unique"):
        minimum_variance(cov, names=["a", "a", "b"])
    with pytest.raises(ValueError, match="max_gross"):
        hierarchical_risk_parity(cov, constraints=Constraints(max_gross=2.0))


def test_optimize_dispatch_covers_every_method():
    cov = spd(6, 4)
    mu = [0.0004 * (i + 1) for i in range(6)]
    names = list("abcdef")
    for method in OPTIMIZERS:
        out = optimize(method, cov, mu=mu, names=names)
        assert out.method in (method, "mean_variance") or out.method == method
        assert sum(out.weights) == pytest.approx(1.0, abs=1e-9)
        assert min(out.weights) >= -1e-12 and set(out.as_dict()) == set(names)


@pytest.mark.parametrize("n", [50, 200])
def test_solver_accuracy_at_scale(n):
    cov = ledoit_wolf(factor_returns(n, 260, 5))[0]
    res = minimum_variance(cov, Constraints(upper=0.1))
    assert res.converged and res.kkt < 1e-9
    assert sum(res.weights) == pytest.approx(1.0, abs=1e-12)
    assert max(res.weights) <= 0.1 + 1e-12 and min(res.weights) >= 0.0
    rp = risk_parity(cov)
    assert rp.converged
    assert max(abs(c - 1 / n) for c in risk_contributions(rp.weights, cov)) < 1e-9


# --- strategy ------------------------------------------------------------------------

D = Decimal


def universe(periods=170, symbols=5, seed=3):
    start = datetime(2020, 1, 1, tzinfo=UTC)
    return synthetic_universe(
        [f"S{i}" for i in range(symbols)], start=start, periods=periods, seed=seed
    )


def corrupt_after(bars, cutoff):
    return [
        Bar(b.symbol, b.ts_ns, b.open * 3, b.high * 3, b.low * 3, b.close * 3, b.volume + 7)
        if b.ts_ns > cutoff
        else b
        for b in bars
    ]


STRATEGY_CASES = [
    {"optimizer": "min_variance", "covariance": "ledoit_wolf", "lookback": 40,
     "rebalance_every": 9},
    {"optimizer": "risk_parity", "covariance": "ewma", "lookback": 30, "rebalance_every": 7},
    {"optimizer": "hrp", "covariance": "sample", "lookback": 50, "rebalance_every": 11,
     "max_weight": 0.4},
    {"optimizer": "mean_variance", "covariance": "ledoit_wolf_identity", "lookback": 60,
     "rebalance_every": 10, "risk_aversion": 5.0, "turnover_penalty": 1e-6},
]  # fmt: skip


@pytest.mark.parametrize("params", STRATEGY_CASES, ids=lambda p: p["optimizer"])
def test_optimized_portfolio_is_causal(params):
    instruments, bars = universe()
    cutoff = MarketData.from_bars(bars).timeline[110]
    config = BacktestConfig(initial_cash=D(1_000_000))
    base = run_backtest(
        MarketData.from_bars(bars), instruments, OptimizedPortfolio(**params), config
    )
    altered = run_backtest(
        MarketData.from_bars(corrupt_after(bars, cutoff)),
        instruments,
        OptimizedPortfolio(**params),
        config,
    )
    past = [i for i, t in enumerate(base.timestamps) if t <= cutoff]
    assert [base.equity[i] for i in past] == [altered.equity[i] for i in past]
    fills = [f for f in base.fills if f.ts_ns <= cutoff]
    assert fills and fills == [f for f in altered.fills if f.ts_ns <= cutoff]
    assert base.equity != altered.equity


TRUNCATION_CASES = [
    *({"optimizer": "min_variance", "covariance": c} for c in COVARIANCE_METHODS_EXT),
    *({"optimizer": o} for o in (*OPTIMIZERS, *SCENARIO_OPTIMIZERS)),
]


@pytest.mark.parametrize("params", TRUNCATION_CASES, ids=lambda p: "-".join(p.values()))
def test_optimized_portfolio_does_not_depend_on_later_bars(params):
    # every estimator and optimiser: the run on bars cut off at a date is the full run up to it
    instruments, bars = universe(periods=140)
    cutoff = MarketData.from_bars(bars).timeline[100]
    config = BacktestConfig(initial_cash=D(1_000_000))
    full, cut = (
        run_backtest(
            MarketData.from_bars(data),
            instruments,
            OptimizedPortfolio(lookback=40, rebalance_every=9, **params),
            config,
        )
        for data in (bars, [b for b in bars if b.ts_ns <= cutoff])
    )
    assert cut.fills and list(cut.fills) == [f for f in full.fills if f.ts_ns <= cutoff]
    assert list(cut.equity) == list(full.equity[: len(cut.equity)])


def test_risk_parity_converges_when_the_last_decrease_is_below_rounding():
    rng = random.Random(7)
    rows = [[rng.gauss(0, 0.01 * (i + 1)) for i in range(4)] for _ in range(30)]
    cov = sample_covariance(rows)
    a = risk_parity(cov)
    rc = [w * sum(c * v for c, v in zip(row, a.weights, strict=True))
          for w, row in zip(a.weights, cov, strict=True)]  # fmt: skip
    assert a.converged
    assert [v / sum(rc) for v in rc] == pytest.approx([0.25] * 4, abs=1e-12)


def test_optimized_portfolio_schedule_weights_and_json_params():
    instruments, bars = universe(periods=120)

    class Probe(OptimizedPortfolio):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.calls = []

        def _target(self, ctx):
            out = super()._target(ctx)
            if out is not None:
                self.calls.append((len(ctx.history("S0", 10_000)) - 1, out))
            return out

    strat = Probe(
        optimizer="min_variance", lookback=30, rebalance_every=10, gross=0.9, max_weight=0.35
    )
    run_backtest(
        MarketData.from_bars(bars), instruments, strat, BacktestConfig(initial_cash=D(1_000_000))
    )
    assert [i for i, _ in strat.calls] == [30 + 10 * k for k in range(9)]
    for _, weights in strat.calls:
        assert sum(weights.values()) == pytest.approx(0.9, abs=1e-9)
        assert max(weights.values()) <= 0.35 + 1e-9 and min(weights.values()) >= -1e-12
    assert OptimizedPortfolio(**json.loads(json.dumps(strat.params))).params == strat.params
    # reachable through the generic strategy factory once registered by the parent
    assert OptimizedPortfolio.name == "optimized_portfolio"


def test_optimized_portfolio_long_short_and_rejections():
    instruments, bars = universe(periods=100)
    strat = OptimizedPortfolio(optimizer="min_variance", lookback=30, long_only=False, gross=0.5,
                               max_weight=0.6, max_gross=1.2)  # fmt: skip
    result = run_backtest(MarketData.from_bars(bars), instruments, strat,
                          BacktestConfig(initial_cash=D(1_000_000), max_leverage=D(2)))  # fmt: skip
    assert result.fills
    bad = [
        {"optimizer": "nope"},
        {"covariance": "garch"},
        {"lookback": 1},
        {"rebalance_every": 0},
        {"gross": 0.0},
        {"max_weight": -0.1},
        {"ewma_lambda": 1.0},
        {"optimizer": "hrp", "turnover_penalty": 0.1},
        {"optimizer": "risk_parity", "max_weight": 0.5},
        {"symbols": "AAA"},
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            OptimizedPortfolio(**kw)
    with pytest.raises(ValueError, match="max_weight times"):
        run_backtest(MarketData.from_bars(bars), instruments,
                     OptimizedPortfolio(max_weight=0.1, gross=0.95), BacktestConfig())  # fmt: skip
    with pytest.raises(ValueError, match="unknown symbols"):
        run_backtest(MarketData.from_bars(bars), instruments,
                     OptimizedPortfolio(symbols=["ZZZ"]), BacktestConfig())  # fmt: skip


class _Targets(OptimizedPortfolio):
    """Records (previous targets, new targets) of every rebalance."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = []

    def _target(self, ctx):
        before = dict(self._last)
        out = super()._target(ctx)
        if out is not None:
            self.calls.append((before, out))
        return out


@pytest.mark.parametrize("optimizer", ["min_variance", "inverse_volatility", "hrp", "min_cvar"])
def test_late_listing_under_max_weight_keeps_the_rest_in_cash(optimizer):
    instruments, bars = universe(periods=170)
    listed = sorted({b.ts_ns for b in bars})[100]
    late = [b for b in bars if b.symbol != "S4" or b.ts_ns >= listed]
    strat = _Targets(optimizer=optimizer, lookback=30, rebalance_every=10, max_weight=0.22,
                     gross=0.95)  # fmt: skip
    result = run_backtest(MarketData.from_bars(late), instruments, strat,
                          BacktestConfig(initial_cash=D(1_000_000)))  # fmt: skip
    early = [w for _, w in strat.calls if "S4" not in w]
    later = [w for _, w in strat.calls if "S4" in w]
    assert early and later
    for w in early:  # four symbols at most 0.22 each: 0.88 invested, 0.07 kept in cash
        assert sum(w.values()) == pytest.approx(0.88, abs=1e-9)
        assert max(w.values()) <= 0.22 + 1e-9
    assert all(sum(w.values()) == pytest.approx(0.95, abs=1e-9) for w in later)
    cash = [v for _, v in result.records["cash_from_caps"]]
    assert cash == pytest.approx([0.07] * len(early), abs=1e-12)


@pytest.mark.parametrize(
    ("params", "early_total"),
    [
        ({"long_only": False, "max_weight": 0.22, "max_gross": 1.6}, 0.88),
        (
            {
                "groups": {"a": ["S0", "S1", "S2", "S3"], "b": ["S4"]},
                "group_bounds": {"a": [None, 0.6], "b": [None, 0.4]},
            },
            0.6,
        ),
    ],
    ids=["long-short", "group-caps"],
)
def test_late_listing_keeps_what_the_caps_cannot_hold_in_cash(params, early_total):
    instruments, bars = universe(periods=170)
    listed = sorted({b.ts_ns for b in bars})[100]
    late = [b for b in bars if b.symbol != "S4" or b.ts_ns >= listed]
    strat = _Targets(lookback=30, rebalance_every=10, gross=0.95, **params)
    result = run_backtest(MarketData.from_bars(late), instruments, strat,
                          BacktestConfig(initial_cash=D(1_000_000)))  # fmt: skip
    early = [w for _, w in strat.calls if "S4" not in w]
    later = [w for _, w in strat.calls if "S4" in w]
    assert early and later
    assert all(sum(w.values()) == pytest.approx(early_total, abs=1e-8) for w in early)
    assert all(sum(w.values()) == pytest.approx(0.95, abs=1e-8) for w in later)
    cash = [v for _, v in result.records["cash_from_caps"]]
    assert cash == pytest.approx([0.95 - early_total] * len(early), abs=1e-9)


def test_caps_that_hold_gross_only_to_rounding_record_no_cash():
    instruments, bars = universe(periods=80, symbols=3)  # 3 * 0.3 < 0.9 in floating point
    result = run_backtest(MarketData.from_bars(bars), instruments,
                          OptimizedPortfolio(lookback=30, max_weight=0.3, gross=0.9),
                          BacktestConfig(initial_cash=D(1_000_000)))  # fmt: skip
    assert "cash_from_caps" not in result.records


def test_group_caps_that_can_never_hold_gross_are_refused_at_the_start():
    instruments, bars = universe(periods=80)
    strat = OptimizedPortfolio(
        lookback=30, groups={"all": [f"S{i}" for i in range(5)]},
        group_bounds={"all": [None, 0.5]},
    )  # fmt: skip
    with pytest.raises(ValueError, match="position caps allow 0.5 of the gross target 0.95"):
        run_backtest(MarketData.from_bars(bars), instruments, strat, BacktestConfig())


def test_risk_budget_strategy_uses_the_risk_measure_it_is_given():
    # equal contributions to the standard deviation are risk parity on the sample covariance
    instruments, bars = universe(periods=80)
    data = MarketData.from_bars(bars)
    targets = []
    for params in (
        {"optimizer": "risk_budget", "risk_measure": "std"},
        {"optimizer": "risk_parity", "covariance": "sample"},
    ):
        strat = _Targets(lookback=30, rebalance_every=100, **params)
        run_backtest(data, instruments, strat, BacktestConfig(initial_cash=D(1_000_000)))
        targets.append(strat.calls[0][1])
    assert targets[0] == pytest.approx(targets[1], abs=1e-9)


def test_max_turnover_allows_selling_a_symbol_that_left():
    from dataclasses import replace

    instruments, bars = universe(periods=170)
    stamps = sorted({b.ts_ns for b in bars})
    frozen = {}
    halted = []
    for b in bars:  # S3 trades at one price for 60 bars: no returns, left out of the rebalance
        if b.symbol == "S3" and stamps[60] <= b.ts_ns <= stamps[120]:
            px = frozen.setdefault("S3", b.close)
            b = replace(b, open=px, high=px, low=px, close=px, volume=Decimal(0))
        halted.append(b)
    strat = _Targets(optimizer="min_variance", lookback=30, rebalance_every=10, max_turnover=0.05)
    run_backtest(MarketData.from_bars(halted), instruments, strat,
                 BacktestConfig(initial_cash=D(1_000_000)))  # fmt: skip
    dropped = [(prev, w) for prev, w in strat.calls if prev and "S3" in prev and "S3" not in w]
    assert dropped
    for prev, w in strat.calls[1:]:
        assert sum(w.values()) == pytest.approx(0.95, abs=1e-9)
        forced = abs(0.95 - sum(prev.get(s, 0.0) for s in w))  # weight of symbols that left
        traded = sum(abs(w[s] - prev.get(s, 0.0)) for s in w)
        assert traded <= 0.05 + forced + 1e-9


def test_failed_optimisation_stops_the_run_with_its_date():
    instruments, bars = universe(periods=100)
    strat = OptimizedPortfolio(
        optimizer="min_variance",
        lookback=30,
        max_weight=0.3,
        groups={"big": ["S0"]},
        group_bounds={"big": [0.5, 0.6]},
    )
    with pytest.raises(
        ValueError, match=r"no target weights at 2020-\d\d-\d\d \d\d:\d\d UTC: infeasible"
    ):
        run_backtest(MarketData.from_bars(bars), instruments, strat,
                     BacktestConfig(initial_cash=D(1_000_000)))  # fmt: skip


# ----------------------------------------------------------------------------------------
# Slots: covariance_estimators and optimizers
# ----------------------------------------------------------------------------------------


def _run_strategy(**params):
    instruments, bars = universe(periods=100)
    strat = OptimizedPortfolio(lookback=30, rebalance_every=20, **params)
    return run_backtest(
        MarketData.from_bars(bars), instruments, strat, BacktestConfig(initial_cash=D(1_000_000))
    )


def test_slot_registries_list_the_builtin_tables():
    assert layers.slot("covariance_estimators") is covariance_estimators
    assert layers.slot("optimizers") is optimizers
    assert covariance_estimators.names() == sorted(COVARIANCE_METHODS_EXT)
    assert optimizers.names() == sorted(OPTIMIZERS + SCENARIO_OPTIMIZERS)
    assert all(row.source == "builtin" for row in optimizers.describe())


def test_plugged_covariance_estimator_is_used_by_function_and_strategy(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    calls = []

    def diagonal(returns, scale=1.0):
        calls.append(len(returns))
        cov = sample_covariance(returns)
        return [[scale * v if i == j else 0.0 for j, v in enumerate(r)] for i, r in enumerate(cov)]

    rows = factor_returns(4, 60, 1)
    layers.plug("covariance_estimators", "diagonal_test", diagonal)
    try:
        assert "diagonal_test" in covariance_estimators.names()
        got = estimate_covariance_ext(rows, method="diagonal_test", scale=2.0)
        assert got[0][0] == pytest.approx(2.0 * sample_covariance(rows)[0][0]) and got[0][1] == 0.0
        calls.clear()
        result = _run_strategy(optimizer="min_variance", covariance="diagonal_test")
        assert result.fills and calls and set(calls) == {30}
    finally:
        layers.unplug("covariance_estimators", "diagonal_test")
    with pytest.raises(ValueError, match="unknown covariance method 'diagonal_test'"):
        estimate_covariance_ext(rows, "diagonal_test")
    with pytest.raises(ValueError, match="covariance must be one of"):
        OptimizedPortfolio(covariance="diagonal_test")
    with pytest.raises(PluginError, match="is not a callable estimator"):
        layers.plug("covariance_estimators", "not_callable", [[1.0]])
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("covariance_estimators", "oas", diagonal)


def test_switched_off_covariance_estimator_is_refused_everywhere(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    rows = factor_returns(3, 40, 2)
    want = estimate_covariance_ext(rows, "ledoit_wolf")
    layers.disable("covariance_estimators", "ledoit_wolf")
    try:
        assert "ledoit_wolf" not in covariance_estimators.names()
        with pytest.raises(ValueError, match="switched off"):
            estimate_covariance_ext(rows, "ledoit_wolf")
        with pytest.raises(ValueError, match="switched off"):
            estimate_covariance(rows, "ledoit_wolf")
        with pytest.raises(ValueError, match="switched off"):
            OptimizedPortfolio(covariance="ledoit_wolf")
        assert estimate_covariance_ext(rows, "oas")[0][0] > 0
    finally:
        layers.enable("covariance_estimators", "ledoit_wolf")
    assert estimate_covariance_ext(rows, "ledoit_wolf") == want
    assert OptimizedPortfolio(covariance="ledoit_wolf")


def test_plugged_optimizer_is_used_by_optimize_and_strategy(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    seen = []

    def first_asset(cov, *, mu=None, constraints=None, names=None, returns=None, **options):
        seen.append((mu is not None, returns is not None, options))
        n = len(cov)
        labels = tuple(names) if names is not None else tuple(str(i) for i in range(n))
        budget = constraints.budget if constraints is not None else 1.0
        return Allocation((budget,) + (0.0,) * (n - 1), labels, "first_asset_test", budget)

    cov = spd(4, 2)
    layers.plug("optimizers", "first_asset_test", first_asset)
    try:
        out = optimize("first_asset_test", cov, names=list("abcd"), tilt=3)
        assert out.as_dict() == {"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0}
        assert seen == [(False, False, {"tilt": 3})]
        seen.clear()
        result = _run_strategy(optimizer="first_asset_test", covariance="sample", gross=0.8)
        assert seen and all(s == (True, True, {}) for s in seen)
        assert result.fills and {f.symbol for f in result.fills} == {"S0"}
    finally:
        layers.unplug("optimizers", "first_asset_test")
    with pytest.raises(ValueError, match="unknown optimizer 'first_asset_test'"):
        optimize("first_asset_test", cov)
    with pytest.raises(ValueError, match="optimizer must be one of"):
        OptimizedPortfolio(optimizer="first_asset_test")
    with pytest.raises(PluginError, match="is not a callable optimizer"):
        layers.plug("optimizers", "not_callable", "min_variance")


def test_switched_off_optimizer_is_refused_everywhere(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    cov = spd(4, 3)
    rows = factor_returns(4, 40, 3)
    want = optimize("hrp", cov).weights
    layers.disable("optimizers", "hrp")
    layers.disable("optimizers", "min_cvar")
    try:
        with pytest.raises(ValueError, match="optimizer 'hrp' is switched off"):
            optimize("hrp", cov)
        with pytest.raises(ValueError, match="switched off"):
            optimize("min_cvar", returns=rows)
        with pytest.raises(ValueError, match="switched off"):
            OptimizedPortfolio(optimizer="hrp")
        assert sum(optimize("min_variance", cov).weights) == pytest.approx(1.0)
    finally:
        layers.enable("optimizers", "hrp")
        layers.enable("optimizers", "min_cvar")
    assert optimize("hrp", cov).weights == want
    assert sum(optimize("min_cvar", returns=rows).weights) == pytest.approx(1.0)
