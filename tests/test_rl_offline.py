"""Offline RL: datasets, recordings, FQI / CQL / BC on an exactly solvable MDP."""

from __future__ import annotations

import json
from importlib.util import find_spec

import pytest

from vietquant.rl.agents import Agent
from vietquant.rl.core import check_env
from vietquant.rl.offline import (
    BehaviourCloningAgent,
    CQLAgent,
    EpsilonGreedyPolicy,
    FiniteMDP,
    FittedQAgent,
    StochasticPolicyBase,
    TransitionDataset,
    UniformPolicy,
    baseline_policies,
    collect,
    from_runtime_recording,
)
from vietquant.rl.spaces import Box, Discrete
from vietquant.runtime.events import LogEvent

GAMMA = 0.95


def chain(horizon: int = 30) -> FiniteMDP:
    """States 0..2 then terminal 3.  Actions: advance (0.8, cost 1), wait (cost 1), trap (cost 5).

    All rewards are negative, so an action that was never tried looks free to FQI.
    """
    rows = []
    for s in range(4):
        rows.append(
            [
                [(0.8, min(s + 1, 3), -1.0), (0.2, s, -1.0)],
                [(1.0, s, -1.0)],
                [(1.0, s, -5.0)],
            ]
        )
    return FiniteMDP(rows, start=[1, 0, 0, 0], terminal=[3], horizon=horizon)


class Mixture(StochasticPolicyBase):
    """State-dependent action probabilities (``table[state]``)."""

    n_actions = 3

    def __init__(self, table, seed=0):
        super().__init__(seed)
        self.table = table

    def probs(self, observation, mask=None):
        return list(self.table[int(observation[0])])


COVER = Mixture([[0.4, 0.45, 0.15]] * 4)
#: the trap is (almost) never logged outside state 0
POOR = Mixture([[0.45, 0.45, 0.10]] + [[0.5, 0.5, 0.0]] * 3)


def steps_chain() -> FiniteMDP:
    """State = step index 0..4 (4 is terminal); action 0 pays 1, action 1 pays 0."""
    return FiniteMDP(
        [[[(1.0, min(s + 1, 4), 1.0)], [(1.0, min(s + 1, 4), 0.0)]] for s in range(5)],
        start=[1.0, 0.0, 0.0, 0.0, 0.0],
        terminal=[4],
    )


class FirstStepZero:
    """Stateful policy: action 0 on the first step after ``reset_state()``, then action 1.

    Reset at every episode start it earns exactly 1 per episode on :func:`steps_chain`."""

    def __init__(self) -> None:
        self.first = False

    def reset_state(self) -> None:
        self.first = True

    def __call__(self, observation, info=None):
        first, self.first = self.first, False
        return 0 if first else 1


def greedy_matrix(agent, env):
    out = []
    for s in range(env.n_states):
        row = [0.0] * env.n_actions
        row[agent.act((float(s),))] = 1.0
        out.append(row)
    return out


def value(env, agent):
    return env.policy_value(greedy_matrix(agent, env), GAMMA, horizon=env.horizon)


def behaviour_value(env, mixture):
    return env.policy_value(mixture.table, GAMMA, horizon=env.horizon)


# ----------------------------------------------------------------------------- FiniteMDP
def test_finite_mdp_contract_and_exact_solutions():
    env = chain()
    check_env(env)
    q = env.optimal_q(GAMMA)
    # state 2: advance succeeds w.p. 0.8 -> Q = -1 + 0.2 * 0.95 * V(2) => V = -1 / (1 - 0.19)
    assert q[2][0] == pytest.approx(-1.0 / (1 - 0.2 * GAMMA))
    assert max(q[2]) == q[2][0]
    # Q^pi of the optimal policy equals Q* on its own actions
    pi = [[1.0, 0.0, 0.0]] * 4
    qpi = env.policy_q(pi, GAMMA)
    assert all(qpi[s][0] == pytest.approx(q[s][0]) for s in range(3))
    # the finite-horizon value converges to the stationary value as the horizon grows
    long_env = chain(horizon=400)
    assert long_env.policy_value(pi, GAMMA, horizon=400) == pytest.approx(
        long_env.policy_value(pi, GAMMA), abs=1e-9
    )
    # exact value agrees with simulation
    sim = 0.0
    n = 4000
    pol = baseline_policies(env, GAMMA)["optimal"]
    for i in range(n):
        obs, _ = env.reset(seed=i)
        g, d = 0.0, 1.0
        while True:
            obs, r, te, tr, _ = env.step(pol(obs))
            g, d = g + d * r, d * GAMMA
            if te or tr:
                break
        sim += g / n
    assert sim == pytest.approx(env.policy_value(pi, GAMMA, horizon=env.horizon), abs=0.15)


def test_finite_mdp_validation():
    with pytest.raises(ValueError, match="sum to 1"):
        FiniteMDP([[[(0.5, 0, 0.0)]], [[(1.0, 0, 0.0)]]])
    with pytest.raises(ValueError, match="unknown config keys"):
        FiniteMDP.from_config({"transitions": [], "bogus": 1})
    cfg = {
        "transitions": [[[[1.0, 1, 1.0]]], [[[1.0, 1, 0.0]]]],
        "terminal": [1],
        "start": [1, 0],
        "horizon": 5,
    }
    env = FiniteMDP.from_config(cfg)
    assert env.describe()["action"]["n"] == 1


# ----------------------------------------------------------------------------- dataset
def test_collect_is_deterministic_and_stores_probabilities():
    env = chain()
    a = collect(env, COVER, 20, seed=3)
    b = collect(env, COVER, 20, seed=3)
    assert a.to_table() == b.to_table()
    assert a.n_episodes == 20 and a.n_actions == 3
    assert all(
        p == COVER.table[int(o[0])][act]
        for o, act, p in zip(a.observations, a.actions, a.behaviour_probs, strict=True)
    )
    # every episode ends exactly once; terminated rows enter the goal state
    for lo, hi in a.episode_bounds:
        assert a.terminated[hi - 1] or a.truncated[hi - 1]
        assert not any(a.terminated[lo : hi - 1])
    assert all(a.next_observations[i] == (3.0,) for i in range(len(a)) if a.terminated[i])


def test_collect_and_monte_carlo_reset_stateful_policies():
    from vietquant.rl.ope import monte_carlo_value

    data = collect(steps_chain(), FirstStepZero(), 5, seed=0, behaviour_probs=False)
    assert data.returns(1.0) == [1.0] * 5
    explored = EpsilonGreedyPolicy(FirstStepZero(), 2, 0.0)  # the wrapper keeps the reset
    assert collect(steps_chain(), explored, 5, seed=0).returns(1.0) == [1.0] * 5
    assert monte_carlo_value(steps_chain(), FirstStepZero(), 5, seed=0)[0] == 1.0


def test_collect_rejects_deterministic_callable_for_probabilities():
    env = chain()
    with pytest.raises(ValueError, match="EpsilonGreedyPolicy"):
        collect(env, lambda o, i=None: 0, 3, seed=0)
    data = collect(env, lambda o, i=None: 0, 3, seed=0, behaviour_probs=False)
    assert data.behaviour_probs is None and set(data.actions) == {0}


def test_epsilon_greedy_probabilities():
    pol = EpsilonGreedyPolicy(lambda o, i=None: 1, 3, 0.3)
    assert pol.probs((0.0,)) == pytest.approx([0.1, 0.8, 0.1])
    assert pol.probs((0.0,), (True, True, True)) == pytest.approx([0.1, 0.8, 0.1])
    with pytest.raises(ValueError, match="not allowed"):
        pol.probs((0.0,), (True, False, True))
    uni = UniformPolicy(3)
    assert uni.probs((0.0,), (True, False, True)) == [0.5, 0.0, 0.5]


def test_dataset_validation():
    base = dict(
        observations=[(0.0,), (1.0,)],
        actions=[0, 1],
        rewards=[0.0, 1.0],
        next_observations=[(1.0,), (1.0,)],
        terminated=[False, True],
        truncated=[False, False],
        episodes=[0, 0],
        steps=[0, 1],
    )
    TransitionDataset(**base)
    with pytest.raises(ValueError, match="exactly the last row"):
        TransitionDataset(**{**base, "terminated": [False, False]})
    with pytest.raises(ValueError, match="steps must increase"):
        TransitionDataset(**{**base, "steps": [0, 2]})
    with pytest.raises(ValueError, match="behaviour_probs"):
        TransitionDataset(**base, behaviour_probs=[0.0, 0.5])


def test_table_and_jsonl_round_trip(tmp_path):
    env = chain()
    data = collect(env, POOR, 15, seed=1)
    assert TransitionDataset.from_table(data.to_table()).to_table() == data.to_table()
    path = data.save(tmp_path / "d.jsonl")
    again = TransitionDataset.load(path)
    assert again.to_table() == data.to_table() and again.n_actions == 3
    json.loads(path.read_text().splitlines()[0])  # header line
    with pytest.raises(ValueError, match="jsonl or .parquet"):
        data.save(tmp_path / "d.csv")


@pytest.mark.skipif(find_spec("pyarrow") is None, reason="needs pyarrow")
def test_parquet_round_trip_keeps_masks_and_n_actions(tmp_path):
    env = chain()
    data = collect(env, COVER, 10, seed=2)
    again = TransitionDataset.load(data.save(tmp_path / "d.parquet"))
    assert again.n_actions == 3
    assert again.to_table() == data.to_table()


def test_box_dataset_round_trip(tmp_path):
    data = TransitionDataset(
        [(0.0,), (1.0,)],
        [(0.5, -1.0), (0.2, 0.0)],
        [0.0, 1.0],
        [(1.0,), (2.0,)],
        [False, False],
        [False, True],
        [0, 0],
        [0, 1],
    )
    assert not data.discrete
    assert TransitionDataset.load(data.save(tmp_path / "b.jsonl")).to_table() == data.to_table()
    assert TransitionDataset.from_table(data.to_table()).actions == data.actions


def test_from_runtime_recording_events_and_jsonl(tmp_path):
    def event(i, ep, obs, action, reward, **extra):
        data = {
            "episode": ep,
            "observation": json.dumps(obs),
            "action": json.dumps(action),
            "reward": json.dumps(reward),
            "behaviour_prob": "0.5",
            **extra,
        }
        return LogEvent(
            ts_event=i, ts_init=i, level="info", message="rl_decision", source="strat", data=data
        )

    events = [
        event(1, "a", [0.0], 1, 0.5, mask="011"),
        event(2, "a", [1.0], 0, -0.25, mask="111"),
        event(3, "a", [2.0], 2, 1.0, terminal="1", mask="111"),
        event(4, "b", [0.0], 0, 0.0, mask="111"),
        event(5, "b", [1.0], 1, 2.0, next_observation="[5.0]"),
        event(6, "c", [9.0], 1, 1.0),  # lone decision without terminal: dropped
        LogEvent(ts_event=7, ts_init=7, level="info", message="other", data={}),
        event(8, "d", [0.0], 1, 1.0),
        event(9, "d", [3.0], 0, 4.0),  # last decision without terminal: d ends truncated
    ]
    data = from_runtime_recording(events, n_actions=3)
    assert data.n_episodes == 3 and len(data) == 6
    assert data.truncated[5] and not data.terminated[5] and data.next_observations[5] == (3.0,)
    assert data.rewards[5] == 1.0
    assert data.next_observations[1] == (2.0,) and data.terminated[2]
    assert data.truncated[4] and not data.terminated[4]
    assert data.next_observations[4] == (5.0,)
    assert data.masks[0] == (False, True, True) and data.next_masks[0] == (True, True, True)
    assert data.behaviour_probs == (0.5,) * 6
    path = tmp_path / "log.jsonl"
    path.write_text("".join(json.dumps(e.to_dict()) + "\n" for e in events))
    assert from_runtime_recording(path, n_actions=3).to_table() == data.to_table()
    with pytest.raises(ValueError, match="no usable"):
        from_runtime_recording(events, message="nope")
    with pytest.raises(ValueError, match="no 'reward'"):
        from_runtime_recording(
            [
                LogEvent(
                    ts_event=1,
                    ts_init=1,
                    level="info",
                    message="rl_decision",
                    data={"observation": "[0]", "action": "0"},
                )
            ]
        )


# ----------------------------------------------------------------------------- learners
def test_fqi_and_cql_beat_a_covering_suboptimal_behaviour():
    env = chain()
    data = collect(env, COVER, 300, seed=1)
    behave = behaviour_value(env, COVER)
    optimum = env.policy_value([[1.0, 0.0, 0.0]] * 4, GAMMA, horizon=env.horizon)
    assert optimum - behave > 5  # a lot to gain
    fqi = FittedQAgent(env.observation_space, env.action_space, bins=4, gamma=GAMMA)
    fqi.fit(data)
    cql = CQLAgent(env.observation_space, env.action_space, bins=4, gamma=GAMMA, alpha=1.0)
    cql.fit(data, seed=0)
    assert value(env, fqi) == pytest.approx(optimum, abs=1e-9)  # exactly the optimal policy
    assert value(env, cql) > behave + 0.8 * (optimum - behave)
    # FQI's tabular Q matches the true optimum up to sampling error
    q = env.optimal_q(GAMMA)
    for s in range(3):
        assert fqi.q_values((float(s),))[0] == pytest.approx(q[s][0], abs=0.25)


def test_cql_is_less_over_optimistic_than_fqi_on_unseen_actions():
    env = chain()
    data = collect(env, POOR, 300, seed=1)
    q_star = env.optimal_q(GAMMA)
    fqi = FittedQAgent(env.observation_space, env.action_space, bins=4, gamma=GAMMA)
    fqi.fit(data)
    cql = CQLAgent(env.observation_space, env.action_space, bins=4, gamma=GAMMA, alpha=1.0)
    cql.fit(data, seed=0)
    unseen = [(s, 2) for s in (1, 2)]  # trap never logged there
    assert data.action_counts()[2] > 0  # state 0 logs some traps

    def over(agent):
        return sum(agent.q_values((float(s),))[a] - q_star[s][a] for s, a in unseen) / len(unseen)

    assert over(fqi) > 5.0  # FQI thinks the 5-unit trap is free: Q = initial_q = 0
    assert over(cql) < over(fqi) - 4.0
    # the consequence: FQI walks into the trap, CQL stays out of it
    assert fqi.act((1.0,)) == 2 and cql.act((1.0,)) != 2
    behave = behaviour_value(env, POOR)
    assert value(env, cql) > behave
    assert value(env, fqi) < behave


def test_bcq_filter_blocks_unsupported_actions():
    env = chain()
    data = collect(env, POOR, 300, seed=1)
    agent = FittedQAgent(
        env.observation_space, env.action_space, bins=4, gamma=GAMMA, bcq_threshold=0.3
    )
    agent.fit(data)
    assert [agent.act((float(s),)) for s in (1, 2)] == [0, 0]
    assert agent.act((0.0,)) == 0


def test_linear_fqi_matches_tabular_when_features_are_rich_enough():
    env = chain()
    data = collect(env, COVER, 300, seed=1)
    tab = FittedQAgent(env.observation_space, env.action_space, bins=4, gamma=GAMMA)
    lin = FittedQAgent(
        env.observation_space,
        env.action_space,
        features="linear",
        degree=3,
        gamma=GAMMA,
        ridge=1e-8,
    )
    tab.fit(data)
    lin.fit(data)
    for s in range(3):
        assert lin.q_values((float(s),)) == pytest.approx(tab.q_values((float(s),)), abs=0.05)


def test_cql_linear_features_run_and_learn():
    env = chain()
    data = collect(env, COVER, 200, seed=1)
    cql = CQLAgent(
        env.observation_space,
        env.action_space,
        features="linear",
        degree=3,
        gamma=GAMMA,
        alpha=0.5,
        iterations=20,
        lr=0.3,
    )
    cql.fit(data, seed=0)
    assert value(env, cql) > behaviour_value(env, COVER) + 5


def test_agents_round_trip_through_json():
    env = chain()
    data = collect(env, POOR, 60, seed=1)
    for agent in (
        FittedQAgent(env.observation_space, env.action_space, bins=4, bcq_threshold=0.2),
        FittedQAgent(env.observation_space, env.action_space, features="linear", degree=2),
        CQLAgent(env.observation_space, env.action_space, bins=4, iterations=5),
        CQLAgent(env.observation_space, env.action_space, features="linear", iterations=5),
        BehaviourCloningAgent(env.observation_space, env.action_space, bins=4),
        BehaviourCloningAgent(env.observation_space, env.action_space, features="linear"),
    ):
        agent.fit(data)
        clone = Agent.from_dict(json.loads(json.dumps(agent.to_dict())))
        assert type(clone) is type(agent)
        for s in range(4):
            assert clone.act((float(s),)) == agent.act((float(s),))
            if hasattr(agent, "q_values"):
                assert clone.q_values((float(s),)) == agent.q_values((float(s),))


def test_offline_agents_are_deterministic_and_validate():
    env = chain()
    data = collect(env, COVER, 50, seed=1)

    def make():
        a = CQLAgent(env.observation_space, env.action_space, bins=4, iterations=4)
        a.fit(data, seed=5)
        return a.to_dict()

    assert make() == make()
    with pytest.raises(ValueError, match="gamma"):
        FittedQAgent(env.observation_space, env.action_space, gamma=1.5)
    with pytest.raises(ValueError, match="features"):
        CQLAgent(env.observation_space, env.action_space, features="kernel")
    with pytest.raises(ValueError, match="bins must be an int"):
        FittedQAgent(env.observation_space, env.action_space, bins=True)
    with pytest.raises(ValueError, match="n_actions"):
        FittedQAgent(env.observation_space, Discrete(5)).fit(data)
    with pytest.raises(ValueError, match="needs a Discrete"):
        FittedQAgent(env.observation_space, Box((0.0,), (1.0,)))


def test_learn_collects_random_data_and_fits():
    env = chain()
    agent = FittedQAgent(env.observation_space, env.action_space, bins=4, gamma=GAMMA)
    records = agent.learn(env, 150, seed=3)
    assert len(records) == 150 and agent.episodes_done == 150
    assert {"episode", "reward", "steps"} <= set(records[0])
    assert agent.act((2.0,)) == 0  # advancing is clearly best near the goal


# ----------------------------------------------------------------------------- BC
def test_bc_recovers_an_expert_and_probs_sum_to_one():
    env = chain()
    expert = lambda o, i=None: 0 if o[0] < 2 else 1  # noqa: E731
    data = collect(env, expert, 40, seed=0, behaviour_probs=False)
    for kw in ({}, {"features": "linear", "degree": 3, "epochs": 60}):
        bc = BehaviourCloningAgent(env.observation_space, env.action_space, bins=4, **kw)
        bc.fit(data)
        assert [bc.act((float(s),)) for s in range(3)] == [0, 0, 1]
        assert sum(bc.probs((0.0,))) == pytest.approx(1.0)
    masked = bc.probs((0.0,), (False, True, True))
    assert masked[0] == 0.0 and sum(masked) == pytest.approx(1.0)


def test_bc_box_actions_regress_linear_expert():
    space = Box((-1.0,), (1.0,))
    obs = [(i / 10.0 - 1.0,) for i in range(21)]
    acts = [(0.5 * o[0],) for o in obs]
    bc = BehaviourCloningAgent(space, Box((-1.0,), (1.0,)), features="linear", degree=1, ridge=1e-9)
    bc.fit_arrays(obs, acts)
    assert bc.act((0.6,))[0] == pytest.approx(0.3, abs=1e-4)
    tab = BehaviourCloningAgent(space, Box((-1.0,), (1.0,)), bins=40, smoothing=0.0)
    tab.fit_arrays(obs, acts)
    assert tab.act((0.6,))[0] == pytest.approx(0.3, abs=0.03)
    with pytest.raises(ValueError, match="demonstrations"):
        bc.learn(chain(), 3, seed=0)
