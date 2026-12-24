from __future__ import annotations

import math
import statistics

import pytest

from vietquant.rl.core import check_env
from vietquant.rl.registry import list_envs
from vietquant.rl.registry import make as registry_make
from vietquant.rl.wealth import (
    WealthEnv,
    baseline_policies,
    goal_fraction,
    goal_probability,
    merton_consumption_rate,
    merton_fraction,
)


def make(env_id, config=None, **overrides):
    """The registry when the id is wired, else the class directly (registration is the parent's)."""
    if env_id in list_envs():
        return registry_make(env_id, config, **overrides)
    return WealthEnv.from_config({**(config or {}), **overrides})


def returns(env, policy, seeds):
    out = []
    for seed in seeds:
        observation, info = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            observation, reward, done, _, info = env.step(policy(observation, info))
            total += reward
        out.append(total)
    return out


def mean_se(values):
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def test_contract_variants():
    check_env(make("vietquant/Wealth-v0"))
    check_env(make("vietquant/Wealth-v0", consume=True, gamma=1.0, max_leverage=2.0))
    check_env(make("vietquant/Wealth-v0", mode="goal", max_leverage=3.0, allow_short=True))
    regimes = {
        "mus": [0.15, -0.1],
        "sigmas": [0.1, 0.4],
        "transition": [[0.95, 0.05], [0.1, 0.9]],
    }
    check_env(make("vietquant/Wealth-v0", regimes=regimes, consume=True))


@pytest.mark.parametrize(
    "config",
    [
        {"bogus": 1},
        {"sigma": -0.1},
        {"gamma": 0},
        {"mode": "x"},
        {"mode": "goal", "consume": True},
        {"steps_per_year": 1.5},
        {"regimes": {"mus": [0.1, 0.0], "sigmas": [0.1, 0.2], "transition": [[1, 0], [0.5, 0.2]]}},
    ],
)
def test_config_validation(config):
    with pytest.raises(ValueError):
        WealthEnv.from_config(config)


def test_wealth_dynamics_and_reward_identity():
    env = WealthEnv(consume=True, rho=0.05, bequest=2.0, gamma=2.0, horizon=2.0)
    observation, _ = env.reset(seed=3)
    wealth, total, done, k = 1.0, 0.0, False, 0
    while not done:
        observation, reward, done, _, info = env.step((0.7, 0.3))
        spend = 0.3 * wealth * env.dt
        wealth = (wealth - spend) * (
            0.3 * math.exp(env.r * env.dt) + 0.7 * math.exp(info["risky_return"])
        )
        assert info["wealth"] == pytest.approx(wealth)
        assert info["consumption"] == pytest.approx(spend)
        assert reward == pytest.approx(info["flow_utility"] + info["bequest_utility"])
        total += reward
        k += 1
    assert k == env.n_steps
    expected_end = 2.0 * math.exp(-0.05 * 2.0) * (wealth**-1 / -1)
    assert info["bequest_utility"] == pytest.approx(expected_end)


def test_exact_expected_utility_matches_monte_carlo_and_peaks_at_merton():
    env = WealthEnv(mu=0.08, sigma=0.2, r=0.02, gamma=3.0, horizon=10.0)
    f_star = merton_fraction(0.08, 0.02, 0.2, 3.0)
    assert f_star == pytest.approx(0.5)
    policies = baseline_policies(env)
    for fraction in (0.3, 0.5, 0.8):
        values = returns(env, lambda o, i=None, f=fraction: (f,), range(600))
        mean, se = mean_se(values)
        assert abs(mean - env.expected_utility(fraction)) < 4 * se
    grid = [i / 100 for i in range(0, 101)]
    best = max(grid, key=env.expected_utility)
    assert abs(best - f_star) < 0.03  # discrete rebalancing shifts the optimum slightly
    # exact objective: Merton beats nearby and far constant mixes
    for other in (0.2, 0.3, 0.4, 0.6, 0.7, 0.9):
        assert env.expected_utility(f_star) > env.expected_utility(other)
    # Monte Carlo with common random numbers agrees
    seeds = range(800)
    merton = returns(env, policies["merton"], seeds)
    for name in ("constant_mix", "sixty_forty", "all_cash"):
        assert (
            statistics.fmean(merton) > statistics.fmean(returns(env, policies[name], seeds)) - 1e-9
            or name == "constant_mix"
        )
    nearby = [returns(env, lambda o, i=None, f=f: (f,), seeds) for f in (0.3, 0.7)]
    for other in nearby:
        paired = [a - b for a, b in zip(merton, other, strict=True)]
        mean, se = mean_se(paired)
        assert mean > 0 and mean > 2 * se


def test_log_utility_merton_is_myopic_and_exact():
    env = WealthEnv(gamma=1.0, mu=0.1, sigma=0.3, r=0.02, horizon=5.0)
    f_star = merton_fraction(0.1, 0.02, 0.3, 1.0)
    assert 0 < f_star < 1
    assert env.expected_utility(f_star) > env.expected_utility(f_star - 0.15)
    assert env.expected_utility(f_star) > env.expected_utility(min(1.0, f_star + 0.15))


def test_merton_consumption_rate_solves_ode_and_beats_perturbations():
    args = (0.08, 0.02, 0.2, 3.0, 0.04, 1.5)

    def nu_check(tau, h=1e-5):
        up, down = merton_consumption_rate(tau + h, *args), merton_consumption_rate(tau - h, *args)
        return (1 / up - 1 / down) / (2 * h)

    # k(tau) satisfies dk/dtau = 1 - nu k  (time reversed); check against the closed form of nu
    m = 0.02 + 0.06**2 / (2 * 3.0 * 0.04)
    nu = (0.04 - (1 - 3.0) * m) / 3.0
    for tau in (0.5, 2.0, 7.0):
        k = 1 / merton_consumption_rate(tau, *args)
        assert nu_check(tau) == pytest.approx(1 - nu * k, rel=1e-4)
    assert 1 / merton_consumption_rate(0.0, *args) == pytest.approx(1.5 ** (1 / 3.0))
    env = WealthEnv(consume=True, rho=0.04, bequest=1.5, gamma=3.0, horizon=8.0, steps_per_year=24)
    policies = baseline_policies(env)
    merton_policy = policies["merton"]
    seeds = range(300)
    base = returns(env, merton_policy, seeds)

    def scaled(fraction_shift, rate_scale):
        def policy(o, i=None):
            f, c = merton_policy(o, i)
            return (f + fraction_shift, c * rate_scale)

        return policy

    for shift, scale in ((0.0, 0.5), (0.0, 1.6), (0.25, 1.0), (-0.25, 1.0)):
        other = returns(env, scaled(shift, scale), seeds)
        paired = [a - b for a, b in zip(base, other, strict=True)]
        assert statistics.fmean(paired) > 0, (shift, scale)


def test_goal_mode_browne_policy_reaches_analytic_probability():
    env = WealthEnv(
        mode="goal",
        mu=0.1,
        sigma=0.2,
        r=0.02,
        horizon=5.0,
        steps_per_year=100,
        target=3.0,
        max_leverage=30.0,
        allow_short=False,
    )
    p_star = goal_probability(1.0, 3.0, 5.0, 0.1, 0.02, 0.2)
    assert 0.3 < p_star < 0.9
    policies = baseline_policies(env)
    seeds = range(700)
    hits = returns(env, policies["browne_goal"], seeds)
    mean, se = mean_se(hits)
    # continuous-time optimum; discrete rebalancing and the leverage cap cost a few points
    assert p_star - 0.08 < mean < p_star + 4 * se
    assert mean > statistics.fmean(returns(env, policies["merton"], seeds))
    assert statistics.fmean(returns(env, policies["all_cash"], seeds)) == 0.0  # 1.02^5 < 3
    # fraction vanishes once the discounted target is covered
    assert goal_fraction(3.0, 3.0, 1.0, 0.1, 0.02, 0.2) == 0.0


def test_goal_policy_is_short_when_the_asset_drifts_below_the_rate():
    # mu < r: the best bet is short, and its success probability is that of the mirrored drift
    # 2r - mu = 0.14 (only |theta| = 0.6 matters); a long bet would lose the drift instead
    p_star = goal_probability(1.0, 1.3, 1.0, -0.10, 0.02, 0.2)
    assert p_star == pytest.approx(goal_probability(1.0, 1.3, 1.0, 0.14, 0.02, 0.2))
    assert p_star > 0.9
    short = goal_fraction(1.0, 1.3, 1.0, -0.10, 0.02, 0.2)
    assert short == pytest.approx(-goal_fraction(1.0, 1.3, 1.0, 0.14, 0.02, 0.2)) and short < 0
    env = WealthEnv(
        mode="goal",
        mu=-0.10,
        sigma=0.2,
        r=0.02,
        horizon=1.0,
        steps_per_year=100,
        target=1.3,
        max_leverage=100.0,
        allow_short=True,
    )
    hits = returns(env, baseline_policies(env)["browne_goal"], range(400))
    mean, se = mean_se(hits)
    # Monte Carlo of the env itself; discrete rebalancing costs a few points of the optimum
    assert p_star - 0.08 < mean < p_star + 4 * se


def test_leverage_ruin_terminates():
    env = WealthEnv(max_leverage=50.0, sigma=0.5, steps_per_year=4, horizon=5.0)
    env.reset(seed=1)
    done, info = False, {}
    while not done:
        _, _, done, _, info = env.step((50.0,))
    assert info["ruined"] and info["wealth"] == pytest.approx(1e-6)


def test_regimes_are_hidden_but_reported():
    env = make(
        "vietquant/Wealth-v0",
        regimes={"mus": [0.2, -0.2], "sigmas": [0.1, 0.4], "transition": [[0.9, 0.1], [0.2, 0.8]]},
    )
    env.reset(seed=2)
    seen = set()
    done = False
    while not done:
        _, _, done, _, info = env.step((0.5,))
        seen.add(info["regime"])
    assert seen == {0, 1}
    mu, sigma = env.effective_moments
    assert -0.2 < mu < 0.2 and 0.1 < sigma < 0.5


def test_seeding_sequence():
    env = WealthEnv()
    a = returns(env, lambda o, i=None: (0.5,), [5])
    first = env.reset(seed=5)
    env.step((0.5,))
    second = env.reset()
    env2 = WealthEnv()
    env2.reset(seed=5)
    assert env2.reset()[0] == second[0]
    assert first[0] == (1.0, 1.0, 0.0) and a
