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
    # a never-binding max_gross forces the general (frontier) path: same optimum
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
