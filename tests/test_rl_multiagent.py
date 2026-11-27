"""``vietquant/MultiAgentMarket-v0``: contract, accounting, rule enforcement, parallel API."""

from __future__ import annotations

import json
import random

import pytest

from vietquant.rl import check_env, list_envs, make
from vietquant.rl.evaluate import compare_policies, evaluate_policy
from vietquant.rl.multiagent import (
    OBSERVATION_NAMES,
    MultiAgentMarketEnv,
    ParallelMarketEnv,
    baseline_policies,
)

SHORT = {"horizon_s": 12, "warmup_s": 8}


def _env(role: str = "market_maker", **config) -> MultiAgentMarketEnv:
    env = make("vietquant/MultiAgentMarket-v0", {"role": role, **SHORT, **config})
    assert isinstance(env, MultiAgentMarketEnv)
    return env


def _play(env, actions, seed=0):
    obs, info = env.reset(seed=seed)
    trace = [(obs, info)]
    for action in actions:
        result = env.step(action)
        trace.append(result)
        if result[2] or result[3]:
            break
    return trace


# ----------------------------------------------------------------------------- contract
@pytest.mark.parametrize("role", ["market_maker", "trader"])
def test_environment_keeps_the_env_contract(role):
    check_env(_env(role), steps=30)


def test_registered_and_described():
    assert "vietquant/MultiAgentMarket-v0" in list_envs()
    description = _env().describe()
    assert description["id"] == "vietquant/MultiAgentMarket-v0"
    assert description["observation"]["names"] == list(OBSERVATION_NAMES)
    assert description["action"]["n"] == 16 and description["role"] == "market_maker"
    assert _env("trader").describe()["action"]["names"] == ["short", "flat", "long"]


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"role": "whale"}, "role"),
        ({"bogus": 1}, "unknown config keys"),
        ({"order_size": 0}, "order_size"),
        ({"order_size": 20, "max_inventory": 10}, "max_inventory must be at least"),
        ({"horizon_s": 0.1, "decision_ms": 1000}, "shorter than one decision"),
        ({"decision_ms": 0}, "decision_ms"),
        ({"population": {"noise": {"count": -3}}}, "noise.count"),
        ({"population": {"alien": {}}}, "population.alien"),
        ({"fundamental": {"jump_rate": -1}}, "jump_rate"),
        ({"initial_price": "abc"}, "initial_price"),
        ({"initial_price": True}, "initial_price"),
    ],
)
def test_invalid_configs_are_rejected_with_the_field_name(config, message):
    with pytest.raises(ValueError, match=message):
        make("vietquant/MultiAgentMarket-v0", config)


def test_step_validation():
    env = _env()
    with pytest.raises(ValueError, match="reset"):
        env.step(0)
    with pytest.raises(ValueError, match="reset"):
        env.action_mask()
    env.reset(seed=1)
    for bad in (16, -1, 1.0, True, "0"):
        with pytest.raises(ValueError, match="action must be an int"):
            env.step(bad)
    with pytest.raises(ValueError, match="options"):
        env.reset(options={"x": 1})
    for _ in range(env.n_steps):
        done = env.step(0)[2]
    assert done
    with pytest.raises(ValueError, match="episode is over"):
        env.step(0)


# ----------------------------------------------------------------------------- determinism
def test_equal_seeds_and_actions_give_equal_trajectories():
    actions = [5, 10, 15, 6, 9, 0, 3, 12, 5, 5, 10, 10]
    first, second, other = (_play(_env(), actions, s) for s in (3, 3, 4))
    assert first == second and first != other
    env = _env()
    one = _play(env, actions, 3)
    two = [env.reset()[0]]  # later resets advance to episode 1, 2, ...
    assert one[0][0] != two[0]


def test_observations_depend_only_on_past_actions():
    same = _play(_env(), [5, 6, 7, 8, 9, 10], seed=2)
    other = _play(_env(), [5, 6, 7, 0, 15, 3], seed=2)
    assert same[:4] == other[:4]  # reset and the three steps taken with equal actions
    assert same[4] != other[4]


# ----------------------------------------------------------------------------- accounting
def test_maker_reward_reconciles_with_mark_to_mid_pnl():
    env = _env(inventory_penalty=0.3, order_size=4, max_inventory=40)
    rng = random.Random(0)
    obs, info = env.reset(seed=5)
    total, penalties, last = 0.0, 0.0, None
    while True:
        mask = env.action_mask()
        action = env.action_space.sample(rng, mask)
        obs, reward, terminated, truncated, last = env.step(action)
        total += reward
        penalties += 0.3 * (last["inventory"] / 40) ** 2
        if terminated:
            break
    pnl_ticks = last["pnl"] / 0.01
    assert (total + penalties) * 4 == pytest.approx(pnl_ticks, abs=1e-6)
    assert last["step"] == env.n_steps and isinstance(last["fills"], int)


def test_trader_reward_reconciles_and_flat_never_trades():
    env = _env("trader", max_inventory=20)
    rng = random.Random(1)
    env.reset(seed=6)
    total = 0.0
    while True:
        obs, reward, terminated, _, info = env.step(rng.randrange(3))
        total += reward
        if terminated:
            break
    assert total * 20 == pytest.approx(info["pnl"] / 0.01, abs=1e-6)
    flat = _play(_env("trader"), [1] * 12, seed=6)
    assert all(step[1] == 0.0 and step[4]["inventory"] == 0 for step in flat[1:])


def test_trader_going_long_pays_the_spread_and_holds_the_target():
    env = _env("trader", max_inventory=10)
    env.reset(seed=2)
    _, _, _, _, info = env.step(2)  # long
    assert info["inventory"] == 10 and info["fills"] == 10
    _, _, _, _, info = env.step(2)
    assert info["inventory"] == 10 and info["fills"] == 0  # already at target: no trade
    _, _, _, _, info = env.step(0)  # short: from +10 to -10
    assert info["inventory"] == -10 and info["fills"] == 20


# ----------------------------------------------------------------------------- rules
def test_maker_inventory_limit_holds_under_aggressive_quoting_and_masks_hide_sides():
    env = _env(order_size=5, max_inventory=10, horizon_s=40)
    env.reset(seed=3)
    aggressive = 1 * 4 + 1  # improve both sides
    saw_mask = False
    for _ in range(env.n_steps):
        _, _, done, _, info = env.step(aggressive)  # masked or not, the limit must hold
        assert abs(info["inventory"]) <= 10
        mask = env.action_mask()
        if not all(mask):
            saw_mask = True
            assert mask[0]  # withdrawing is always possible
            if info["inventory"] >= 6:
                assert not any(mask[4 * b + a] for b in range(1, 4) for a in range(4))
        if done:
            break
    assert saw_mask


def test_pause_withdraws_and_never_fills():
    trace = _play(_env(), [0] * 12, seed=4)
    assert all(step[1] == 0.0 and step[4]["fills"] == 0 for step in trace[1:])


def test_masked_actions_are_executed_as_a_withdrawal():
    env = _env(order_size=5, max_inventory=5, horizon_s=30)
    env.reset(seed=3)
    for _ in range(env.n_steps):
        _, _, _, _, info = env.step(1 * 4 + 1)
        if info["inventory"] != 0:
            break
    before = info["inventory"]
    assert before != 0 and not env.action_mask()[1 * 4 + 1]  # one side has no capacity left
    _, _, _, _, after = env.step(1 * 4 + 1)  # the masked side is withdrawn, not quoted
    assert abs(after["inventory"]) <= 5 and (after["inventory"] - before) * before <= 0


def test_observation_is_finite_bounded_and_hides_the_fundamental():
    env = _env()
    obs, info = env.reset(seed=1)
    assert set(info) == {"pnl", "inventory", "fills", "spread_ticks", "mid", "step"}
    assert all(isinstance(v, float) for v in obs)
    names = list(env.observation_names)
    assert (
        obs[names.index("time_remaining")] == 1.0 and obs[names.index("inventory_fraction")] == 0.0
    )
    assert not any("fundamental" in n for n in names)
    assert not any("fundamental" in k for k in info)


# ----------------------------------------------------------------------------- policies
def test_baselines_run_through_compare_policies_and_pause_earns_nothing():
    env = _env()
    policies = baseline_policies(env)
    assert set(policies) == {"quote_touch", "quote_back", "inventory_skew", "pause"}
    assert set(baseline_policies(env, analytic=True)) == set(policies) | {"avellaneda_stoikov"}
    table = compare_policies(env, policies, episodes=3, seed=11, baseline="pause", n_boot=200)
    rows = {r["policy"]: r for r in table.rows()}
    assert rows["pause"]["mean_return"] == 0.0
    assert all(rows[n]["mean_steps"] == env.n_steps for n in rows)
    trader = baseline_policies(_env("trader"))
    assert set(trader) == {"flat", "long", "short", "imbalance"}
    result = evaluate_policy(_env("trader"), trader["imbalance"], episodes=2, seed=3)
    assert len(result["returns"]) == 2


def test_gymnasium_adapter_exposes_masks():
    pytest.importorskip("gymnasium")
    from vietquant.rl.gym import to_gymnasium

    gym_env = to_gymnasium("vietquant/MultiAgentMarket-v0", {**SHORT, "max_inventory": 5})
    obs, info = gym_env.reset(seed=1)
    assert obs.shape == (9,) and info["action_mask"].shape == (16,)
    assert gym_env.action_masks().dtype == bool and gym_env.action_masks()[0]
    obs, reward, terminated, truncated, info = gym_env.step(5)
    assert obs.shape == (9,) and isinstance(reward, float)


def test_deep_agent_trains_against_the_population():
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("sb3_contrib")
    from vietquant.rl.sb3 import train_sb3

    env = _env(horizon_s=10)
    agent = train_sb3(
        env,
        "maskable_ppo",
        240,
        seed=0,
        algo_kwargs={"n_steps": 40, "batch_size": 40, "n_epochs": 2},
    )
    result = evaluate_policy(_env(horizon_s=10), agent.policy(), episodes=3, seed=77)
    assert result["mean_steps"] == 10


# ----------------------------------------------------------------------------- parallel API
def _parallel(**config) -> ParallelMarketEnv:
    agents = {"mm": {"role": "market_maker"}, "tr": {"role": "trader"}}
    return ParallelMarketEnv(agents, **{**SHORT, "max_inventory": 10, **config})


def test_parallel_env_runs_two_learners_in_one_market():
    env = _parallel()
    obs, infos = env.reset(seed=2)
    assert set(obs) == set(infos) == {"mm", "tr"} == set(env.agents)
    assert env.action_spaces["mm"].n == 16 and env.action_spaces["tr"].n == 3
    assert infos["tr"]["action_mask"] is None and len(infos["mm"]["action_mask"]) == 16
    steps = 0
    while env.agents:
        obs, rewards, terminations, truncations, infos = env.step({"mm": 6, "tr": 2})
        steps += 1
        assert set(rewards) == {"mm", "tr"} and all(isinstance(r, float) for r in rewards.values())
        assert set(terminations) == set(truncations) == {"mm", "tr"}
    assert steps == 12 and all(terminations.values()) and not any(truncations.values())
    assert infos["tr"]["inventory"] == 10  # the trader went long inside the shared book
    with pytest.raises(ValueError, match="reset"):
        env.step({"mm": 0, "tr": 0})


def test_parallel_env_is_deterministic_and_validates_actions():
    def trace(seed):
        env = _parallel()
        env.reset(seed=seed)
        return [env.step({"mm": 5, "tr": i % 3}) for i in range(12)]

    assert trace(1) == trace(1) and trace(1) != trace(2)
    env = _parallel()
    env.reset(seed=1)
    with pytest.raises(ValueError, match="exactly the agents"):
        env.step({"mm": 0})
    with pytest.raises(ValueError, match="action of 'tr'"):
        env.step({"mm": 0, "tr": 5})
    with pytest.raises(ValueError, match="non-empty mapping"):
        ParallelMarketEnv({})
    with pytest.raises(ValueError, match="role"):
        ParallelMarketEnv({"x": {"role": "king"}})


def test_learners_have_separate_books_of_their_own_accounts():
    env = _parallel()
    env.reset(seed=3)
    _, _, _, _, infos = env.step({"mm": 0, "tr": 2})
    assert infos["mm"]["inventory"] == 0 and infos["tr"]["inventory"] == 10
    json.dumps(
        {k: {i: v for i, v in info.items() if i != "action_mask"} for k, info in infos.items()}
    )
