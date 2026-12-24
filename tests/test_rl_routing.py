from __future__ import annotations

import math
import statistics

import pytest

from vietquant.rl.core import check_env
from vietquant.rl.routing import DEFAULT_VENUES, OrderRoutingEnv, baseline_policies


def play(env: OrderRoutingEnv, policy, seed: int) -> tuple[float, dict, list]:
    obs, info = env.reset(seed=seed)
    total, done, infos = 0.0, False, []
    while not done:
        obs, reward, done, _, info = env.step(policy(obs, info))
        total += reward
        infos.append(info)
    return total, info, infos


@pytest.mark.parametrize("actions", ["venue", "split"])
def test_check_env(actions):
    env = OrderRoutingEnv(actions=actions, n_orders=20)
    check_env(env, steps=40)
    assert env.describe()["id"] == "vietquant/OrderRouting-v0"


@pytest.mark.parametrize(
    "config, field",
    [
        ({"bogus": 1}, "bogus"),
        ({"n_orders": 0}, "n_orders"),
        ({"child_size": 0}, "child_size"),
        ({"actions": "x"}, "actions"),
        ({"drift": -1}, "drift"),
        ({"venues": [DEFAULT_VENUES[0]]}, "venues"),
        ({"venues": [DEFAULT_VENUES[0], DEFAULT_VENUES[0]]}, "unique"),
        ({"venues": [{"fill_prob": 0.5}, {"fill_prob": 1.5}]}, "fill_prob"),
        ({"venues": [{"name": "a", "oops": 1}, {"name": "b"}]}, "oops"),
        ({"venues": [{"name": "a", "depth": 0}, {"name": "b"}]}, "depth"),
    ],
)
def test_config_errors_name_the_field(config, field):
    with pytest.raises(ValueError, match=field):
        OrderRoutingEnv.from_config(config)


def test_cost_components_sum_and_reward_is_negative_cost():
    env = OrderRoutingEnv(n_orders=15)
    _, _, infos = play(env, baseline_policies(env)["round_robin"], 3)
    for info in infos:
        parts = sum(
            info[k]
            for k in ("fee_cost", "adverse_cost", "impact_cost", "latency_cost", "miss_cost")
        )
        assert parts == pytest.approx(info["cost_bps"])
        assert info["filled"] + info["missed"] == pytest.approx(env.child_size)
    obs, _ = env.reset(seed=3)
    _, reward, *_ = env.step(0)
    assert reward < 0


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_expected_cost_matches_simulation_when_stationary(index):
    env = OrderRoutingEnv(drift=0.0, n_orders=3000, actions="venue")
    env.reset(seed=11)
    costs = []
    done = False
    while not done:
        _, _, done, _, info = env.step(index)
        costs.append(info["cost_bps"])
    expected = env.expected_cost_bps([env.child_size if i == index else 0.0 for i in range(4)])
    se = statistics.stdev(costs) / math.sqrt(len(costs))
    assert statistics.fmean(costs) == pytest.approx(expected, abs=4.5 * se)
    assert info["expected_cost_bps"] == pytest.approx(expected)


def test_oracle_has_zero_regret_and_baselines_have_positive_regret():
    env = OrderRoutingEnv(n_orders=40)
    policies = baseline_policies(env)
    regrets = {}
    returns = {}
    for name, policy in policies.items():
        rs, gs = [], []
        for seed in range(25):
            total, info, infos = play(env, policy, seed)
            assert all(i["regret_step"] >= -1e-9 for i in infos)
            rs.append(total)
            gs.append(info["regret"])
        regrets[name], returns[name] = statistics.fmean(gs), statistics.fmean(rs)
    assert regrets["oracle"] == pytest.approx(0.0, abs=1e-9)
    for name in ("cheapest_fee", "round_robin", "greedy"):
        assert regrets[name] > 1.0
    # the naive rebate chaser loses to learning from fills
    assert regrets["greedy"] < regrets["cheapest_fee"]
    assert returns["oracle"] > returns["greedy"] > returns["cheapest_fee"]


def test_split_mode_oracle_and_uniform():
    env = OrderRoutingEnv(actions="split", n_orders=30)
    policies = baseline_policies(env)
    assert "uniform" in policies
    results = {}
    for name in ("oracle", "uniform", "cheapest_fee"):
        gs = [play(env, policies[name], s)[1]["regret"] for s in range(15)]
        results[name] = statistics.fmean(gs)
    assert results["oracle"] == pytest.approx(0.0, abs=1e-6)
    assert results["oracle"] < results["uniform"] < results["cheapest_fee"]
    env.reset(seed=0)
    _, reward, *_, info = env.step((0.0, 0.0, 0.0, 0.0))  # send nothing
    assert info["missed"] == env.child_size and info["filled"] == 0
    assert info["cost_bps"] == pytest.approx(env.miss_penalty)


def test_split_mode_oracle_is_an_action_the_agent_can_take():
    # split weights are normalised, so an action sends the whole child or nothing; with drifting
    # venues a partial send can be cheaper than both, but no action can play it
    env = OrderRoutingEnv(actions="split", drift=0.3)
    oracle = baseline_policies(env)["oracle"]
    for seed in range(10):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            sent = sum(env.oracle_sizes())
            assert sent == 0.0 or sent == pytest.approx(env.child_size, rel=1e-12)
            obs, _, done, _, info = env.step(oracle(obs, info))
            assert info["expected_cost_bps"] == pytest.approx(info["oracle_cost_bps"], abs=1e-9)
        assert info["regret"] == pytest.approx(0.0, abs=1e-9)


def test_venue_parameters_drift_hidden_from_agent():
    env = OrderRoutingEnv(drift=0.4, n_orders=60)
    obs, info = env.reset(seed=1)
    start = [v["fill_prob"] for v in env.venue_state()]
    best = []
    oracle = baseline_policies(env)["oracle"]
    done = False
    while not done:
        best.append(oracle(obs, info))
        obs, _, done, _, info = env.step(0)
    end = [v["fill_prob"] for v in env.venue_state()]
    assert start != end
    assert len(set(best)) > 1  # the best venue changes over the episode
    assert not any("prob" in k or "adverse_bps" in k for k in info)
    names = " ".join(env.observation_names)
    assert "fill_prob" not in names and "adverse" not in names
    frozen = OrderRoutingEnv(drift=0.0)
    frozen.reset(seed=1)
    before = frozen.venue_state()
    frozen.step(0)
    assert frozen.venue_state() == before


def test_estimates_only_update_for_used_venue_and_determinism():
    env = OrderRoutingEnv()
    obs, _ = env.reset(seed=2)
    obs2, *_ = env.step(1)
    changed = [i for i in range(4) if obs[4 * i + 2 : 4 * i + 4] != obs2[4 * i + 2 : 4 * i + 4]]
    assert changed == [1]
    policy = baseline_policies(env)["greedy"]
    assert play(env, policy, 7)[0] == play(env, policy, 7)[0]
    env.reset(seed=5)
    first = env.reset()[0]
    env.reset(seed=5)
    assert env.reset()[0] == first
