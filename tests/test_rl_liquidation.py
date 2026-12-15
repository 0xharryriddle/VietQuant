from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant.numerics.linalg import eigh
from vietquant.rl.core import check_env
from vietquant.rl.liquidation import (
    LiquidationEnv,
    ac_cost_variance,
    ac_frontier,
    ac_multi_cost_variance,
    ac_multi_trajectory,
    ac_trajectory,
    baseline_policies,
)

PAPER = dict(shares=1e6, steps=10, horizon=5.0, sigma=0.95, eta=2.5e-6, gamma=2.5e-7)


def run(env: LiquidationEnv, policy, seed: int) -> dict[str, float]:
    obs, info = env.reset(seed=seed)
    total = det = timing = 0.0
    done = False
    while not done:
        obs, reward, done, _, info = env.step(policy(obs, info))
        total += reward
        det += info["perm_cost"] + info["spread_cost"] + info["temp_cost"]
        timing += info["timing_cost"]
    return {
        "return": total,
        "det": det,
        "timing": timing,
        "shortfall": info["shortfall"],
        "risk": info["risk_cost"],
    }


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"actions": "discrete"},
        {"liquidity_vol": 0.4, "volatility_vol": 0.3},
        {
            "shares": [1e5, 2e5],
            "s0": [40, 60],
            "sigma": [0.5, 0.8],
            "gamma": [1e-7, 2e-7],
            "eta": [2e-6, 3e-6],
            "epsilon": 0.02,
            "correlation": [[1, 0.5], [0.5, 1]],
            "steps": 6,
        },
    ],
)
def test_check_env(config):
    env = LiquidationEnv.from_config(config)
    check_env(env, steps=50)
    assert env.describe()["id"] == "vietquant/Liquidation-v0"


@pytest.mark.parametrize(
    "config, field",
    [
        ({"bogus": 1}, "bogus"),
        ({"shares": -1}, "shares"),
        ({"steps": 0}, "steps"),
        ({"steps": 2.5}, "steps"),
        ({"eta": 1e-9, "gamma": 1e-3}, "eta"),
        ({"actions": "x"}, "actions"),
        ({"persistence": 1.0}, "persistence"),
        ({"correlation": [[1, 2], [2, 1]], "shares": [1, 1]}, "correlation"),
        ({"correlation": [[1, 0.1], [0.2, 1]], "shares": [1, 1]}, "symmetric"),
        ({"sigma": [1, 2], "shares": [1, 1, 1]}, "sigma"),
        ({"actions": "discrete", "grid": [0.2, 1.0]}, "grid"),
        ({"actions": "discrete", "shares": [1, 1]}, "discrete"),
    ],
)
def test_config_errors_name_the_field(config, field):
    with pytest.raises(ValueError, match=field):
        LiquidationEnv.from_config(config)


def test_trajectory_shape_and_limits():
    twap = ac_trajectory(risk_aversion=0.0, **PAPER)
    assert twap == pytest.approx([1e6 * (10 - j) / 10 for j in range(11)])
    x = ac_trajectory(risk_aversion=2e-6, **PAPER)
    assert x[0] == 1e6 and x[-1] == 0.0
    assert all(a > b for a, b in zip(x, x[1:], strict=False))
    assert x[3] < twap[3]  # front-loaded
    urgent = ac_trajectory(risk_aversion=1e-3, **PAPER)
    assert urgent[1] < 0.05 * 1e6  # nearly immediate
    # tiny risk aversion does not overflow even with a huge kappa T
    assert math.isfinite(ac_trajectory(risk_aversion=1e6, **PAPER)[1])


def test_trajectory_is_the_discrete_minimiser():
    lam = 2e-6
    x = ac_trajectory(risk_aversion=lam, **PAPER)

    def utility(path):
        e, v = ac_cost_variance(path, 5.0, 0.95, 2.5e-6, 2.5e-7, 0.0625)
        return e + lam * v

    best = utility(x)
    rng = random.Random(3)
    for _ in range(200):
        y = list(x)
        for j in range(1, 10):
            y[j] = x[j] * (1 + rng.uniform(-0.1, 0.1))
        y = [min(max(v, 0.0), 1e6) for v in y]
        y[0], y[-1] = 1e6, 0.0
        if all(a >= b for a, b in zip(y, y[1:], strict=False)):
            assert utility(y) >= best - 1e-6
    # stationarity of the recursion x_{k+1} - 2 x_k + x_{k-1} = tau^2 lam sigma^2 / eta~ x_k
    tau, eta_t = 0.5, 2.5e-6 - 0.5 * 2.5e-7 * 0.5
    for k in range(1, 10):
        lhs = x[k + 1] - 2 * x[k] + x[k - 1]
        assert lhs == pytest.approx(tau**2 * lam * 0.95**2 / eta_t * x[k], rel=1e-9)


def test_frontier_monotone_and_dominates_twap():
    lams = [0.0, 1e-7, 1e-6, 1e-5, 1e-4]
    rows = ac_frontier(1e6, 10, 5.0, 0.95, 2.5e-6, 2.5e-7, 0.0625, lams)
    costs = [r["expected_cost"] for r in rows]
    variances = [r["variance"] for r in rows]
    assert costs == sorted(costs) and variances == sorted(variances, reverse=True)
    # TWAP has the lambda = 0 point's cost... it IS the lambda = 0 frontier point
    assert rows[0]["expected_cost"] == pytest.approx(675000.0)
    # any other schedule (here: linear front-loaded in two blocks) lies above the frontier
    other = [1e6, 7e5, 5e5, 4e5, 3e5, 2.5e5, 2e5, 1.5e5, 1e5, 5e4, 0.0]
    e, v = ac_cost_variance(other, 5.0, 0.95, 2.5e-6, 2.5e-7, 0.0625)
    lo, hi = 0.0, 1.0
    for _ in range(200):  # lambda whose frontier variance equals v
        mid = math.sqrt(max(lo, 1e-12) * hi) if lo > 0 else hi / 2
        row = ac_frontier(1e6, 10, 5.0, 0.95, 2.5e-6, 2.5e-7, 0.0625, [mid])[0]
        if row["variance"] > v:
            lo = mid
        else:
            hi = mid
        if lo == 0.0:
            lo = 1e-12
    frontier_e = ac_frontier(1e6, 10, 5.0, 0.95, 2.5e-6, 2.5e-7, 0.0625, [hi])[0]["expected_cost"]
    assert frontier_e < e


@pytest.mark.parametrize("name", ["ac", "twap", "immediate"])
def test_simulation_matches_analytic_moments(name):
    env = LiquidationEnv()
    policy = baseline_policies(env)[name]
    holdings = {
        "ac": env.ac_holdings(),
        "twap": env.twap_holdings(),
        "immediate": env.immediate_holdings(),
    }[name]
    exact = env.schedule_cost(holdings)
    n = 2500
    runs = [run(env, policy, seed) for seed in range(n)]
    # perm + spread + temp costs are deterministic given the trades: exact
    assert all(r["det"] == pytest.approx(exact["expected_cost"], rel=1e-9) for r in runs)
    timing = [r["timing"] for r in runs]
    sd = math.sqrt(exact["variance"]) if exact["variance"] > 0 else 0.0
    assert abs(statistics.fmean(timing)) <= 4 * sd / math.sqrt(n) + 1e-9
    if sd > 0:
        assert statistics.pvariance(timing) == pytest.approx(
            exact["variance"], rel=4 * math.sqrt(2 / n)
        )
    shortfalls = [r["shortfall"] for r in runs]
    assert statistics.fmean(shortfalls) == pytest.approx(
        exact["expected_cost"], abs=4 * sd / math.sqrt(n) + 1e-6
    )
    # the risk charge equals lambda times the analytic variance, and rewards add up
    assert all(r["risk"] == pytest.approx(env.risk_aversion * exact["variance"]) for r in runs)
    for r in runs[:5]:
        assert r["return"] * env.notional / 1e4 == pytest.approx(-(r["shortfall"] + r["risk"]))


def test_ac_has_best_expected_return_among_baselines():
    env = LiquidationEnv()
    utilities = {
        name: env.schedule_cost(h)["utility"]
        for name, h in {
            "ac": env.ac_holdings(),
            "twap": env.twap_holdings(),
            "immediate": env.immediate_holdings(),
        }.items()
    }
    assert utilities["ac"] < utilities["twap"] < utilities["immediate"]
    policies = baseline_policies(env)
    means = {
        name: statistics.fmean(run(env, p, s)["return"] for s in range(400))
        for name, p in policies.items()
    }
    assert means["ac"] > means["twap"] > means["immediate"]


def test_discrete_actions_map_to_grid_and_last_step_is_forced():
    env = LiquidationEnv(actions="discrete", steps=4)
    obs, _ = env.reset(seed=0)
    for _ in range(3):
        obs, _, done, _, info = env.step(0)  # never sell
        assert not done and info["remaining_frac"] == 1.0 and not info["forced"]
    obs, _, done, _, info = env.step(0)
    assert done and info["forced"] and info["remaining_frac"] == 0.0
    with pytest.raises(RuntimeError):
        env.step(0)
    policy = baseline_policies(env)["ac"]
    assert isinstance(policy(obs, None), int)


def test_determinism_and_episode_sequence():
    env = LiquidationEnv(liquidity_vol=0.3, volatility_vol=0.3)
    policy = baseline_policies(env)["twap"]
    a = [run(env, policy, 5)["shortfall"] for _ in range(1)]
    b = [run(env, policy, 5)["shortfall"] for _ in range(1)]
    assert a == b
    env.reset(seed=9)
    first = env.reset()[0]
    env.reset(seed=9)
    assert env.reset()[0] == first


def test_stochastic_liquidity_scales_temporary_impact_and_is_mean_one():
    env = LiquidationEnv(liquidity_vol=0.5, volatility_vol=0.4, persistence=0.5)
    mults = []
    for seed in range(1500):
        obs, _ = env.reset(seed=seed)
        mults.append((obs[-2], obs[-1]))
    assert statistics.fmean(m[0] for m in mults) == pytest.approx(1.0, abs=0.06)
    assert statistics.fmean(m[1] for m in mults) == pytest.approx(1.0, abs=0.06)
    obs, _ = env.reset(seed=4)
    mult = obs[-2]
    _, _, _, _, info = env.step((0.5,))
    n = 0.5e6
    assert info["temp_cost"] == pytest.approx(2.5e-6 * mult * n * n / 0.5, rel=1e-9)
    assert info["eta_mult"] == pytest.approx(mult)


# ---------------------------------------------------------------- multi-asset
def test_eigh_reconstructs():
    rng = random.Random(1)
    m = 5
    b = [[rng.gauss(0, 1) for _ in range(m)] for _ in range(m)]
    a = [[sum(b[i][k] * b[j][k] for k in range(m)) for j in range(m)] for i in range(m)]
    values, v = eigh(a)
    for i in range(m):
        for j in range(m):
            rebuilt = sum(v[i][k] * values[k] * v[j][k] for k in range(m))
            assert rebuilt == pytest.approx(a[i][j], abs=1e-9)
    assert min(values) > 0


def test_multi_asset_diagonal_equals_single_asset_formula():
    cov = [[0.95**2, 0.0], [0.0, 0.5**2]]
    path = ac_multi_trajectory([1e6, 5e5], 10, 5.0, cov, [2.5e-6, 4e-6], [2.5e-7, 1e-7], 2e-6)
    one = ac_trajectory(1e6, 10, 5.0, 0.95, 2.5e-6, 2.5e-7, 2e-6)
    two = ac_trajectory(5e5, 10, 5.0, 0.5, 4e-6, 1e-7, 2e-6)
    for k in range(11):
        assert path[k][0] == pytest.approx(one[k], rel=1e-9, abs=1e-6)
        assert path[k][1] == pytest.approx(two[k], rel=1e-9, abs=1e-6)


def test_multi_asset_correlated_is_stationary_and_optimal():
    sig, rho = [0.9, 0.6], 0.6
    cov = [[sig[0] ** 2, rho * sig[0] * sig[1]], [rho * sig[0] * sig[1], sig[1] ** 2]]
    shares, eta, gamma, eps, lam, n, horizon = (
        [1e6, 8e5],
        [2.5e-6, 3e-6],
        [2e-7, 2e-7],
        [0.05, 0.05],
        1e-6,
        8,
        4.0,
    )
    path = ac_multi_trajectory(shares, n, horizon, cov, eta, gamma, lam)
    tau = horizon / n
    for k in range(1, n):
        for i in range(2):
            eta_t = eta[i] - 0.5 * gamma[i] * tau
            lhs = eta_t * (path[k + 1][i] - 2 * path[k][i] + path[k - 1][i]) / tau**2
            rhs = lam * sum(cov[i][j] * path[k][j] for j in range(2))
            assert lhs == pytest.approx(rhs, rel=1e-8)
    assert path[0] == pytest.approx(shares) and path[-1] == [0.0, 0.0]
    e0, v0 = ac_multi_cost_variance(path, horizon, cov, eta, gamma, eps)
    best = e0 + lam * v0
    rng = random.Random(0)
    for _ in range(100):
        y = [list(row) for row in path]
        for k in range(1, n):
            for i in range(2):
                y[k][i] *= 1 + rng.uniform(-0.05, 0.05)
        if all(y[k - 1][i] >= y[k][i] >= 0 for k in range(1, n + 1) for i in range(2)):
            e, v = ac_multi_cost_variance(y, horizon, cov, eta, gamma, eps)
            assert e + lam * v >= best - 1e-6
    # correlation matters: ignoring it changes the optimum
    ind = ac_multi_trajectory(shares, n, horizon, [[cov[0][0], 0], [0, cov[1][1]]], eta, gamma, lam)
    assert abs(ind[3][0] - path[3][0]) > 1.0


def test_multi_asset_env_matches_closed_form_with_correlation():
    env = LiquidationEnv(
        shares=[1e6, 8e5],
        s0=[50, 30],
        sigma=[0.9, 0.6],
        gamma=2e-7,
        eta=[2.5e-6, 3e-6],
        epsilon=0.05,
        correlation=[[1, 0.6], [0.6, 1]],
        steps=8,
        horizon=4.0,
        risk_aversion=1e-6,
    )
    policy = baseline_policies(env)["ac"]
    exact = env.schedule_cost(env.ac_holdings())
    n = 2000
    runs = [run(env, policy, s) for s in range(n)]
    assert all(r["det"] == pytest.approx(exact["expected_cost"], rel=1e-8) for r in runs)
    timing = [r["timing"] for r in runs]
    assert statistics.pvariance(timing) == pytest.approx(
        exact["variance"], rel=4 * math.sqrt(2 / n)
    )
    assert all(r["risk"] == pytest.approx(env.risk_aversion * exact["variance"]) for r in runs)
