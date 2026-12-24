"""Behaviour cloning vs DAgger under compounding error."""

from __future__ import annotations

import random
import statistics as st
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_rl_offline import FirstStepZero, steps_chain

from vietquant.rl.core import Env, check_env
from vietquant.rl.imitation import behaviour_cloning, dagger, expert_dataset
from vietquant.rl.offline import BehaviourCloningAgent
from vietquant.rl.spaces import Box, Discrete


class Drift(Env):
    """Hold position 4 on a line 0..8: actions left / stay / right, reward ``-|p - 4|``.

    Every step a random kick of +-1 (probability ``kick``) is added after the action, so a
    learner that misses the demonstrated states can wander far away.  Always starts at 4.
    """

    id = "test/Drift-v0"
    observation_space = Box((0.0,), (8.0,))
    action_space = Discrete(3)
    observation_names = ("position",)
    action_names = ("left", "stay", "right")

    def __init__(self, kick: float = 0.35, horizon: int = 40) -> None:
        self.kick, self.horizon = kick, horizon
        self._rng = random.Random(0)
        self.p, self.t = 4, 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        self.p, self.t = 4, 0
        return (4.0,), {}

    def step(self, action):
        self.p += action - 1
        if self._rng.random() < self.kick:
            self.p += self._rng.choice((-1, 1))
        self.p = min(8, max(0, self.p))
        self.t += 1
        return (float(self.p),), -abs(self.p - 4.0), False, self.t >= self.horizon, {}


def expert(observation, info=None):
    return 0 if observation[0] > 4 else 2 if observation[0] < 4 else 1


def make_agent(env, bins=3):
    return BehaviourCloningAgent(env.observation_space, env.action_space, bins=bins)


def score(env, agent, episodes=60, seed=900):
    total = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        g = 0.0
        while True:
            obs, r, te, tr, _ = env.step(agent.act(obs, None))
            g += r
            if te or tr:
                break
        total.append(g)
    return st.fmean(total)


def test_env_contract():
    check_env(Drift())


def test_dagger_beats_bc_under_compounding_error():
    """A 3-bin learner cannot represent the expert, so it errs; plain BC then trains on the
    expert's states only, while DAgger trains on the states the learner reaches."""
    env = Drift()
    expert_return = st.fmean(
        sum(expert_dataset(env, expert, 1, seed=900 + i).rewards) for i in range(60)
    )
    bc_scores, dagger_scores = [], []
    for trial in range(8):
        # the same number of expert-labelled episodes for both (8)
        bc = behaviour_cloning(env, expert, make_agent(env), episodes=8, seed=100 * trial)
        dg = dagger(env, expert, make_agent(env), rounds=4, episodes_per_round=2, seed=100 * trial)
        bc_scores.append(score(env, bc.agent))
        dagger_scores.append(score(env, dg.agent))
        assert bc.samples == dg.samples == 8 * env.horizon
    wins = sum(d > b for b, d in zip(bc_scores, dagger_scores, strict=True))
    assert wins >= 7
    assert st.fmean(dagger_scores) > st.fmean(bc_scores) + 20
    assert expert_return > st.fmean(dagger_scores)  # the expert stays the ceiling


def test_dagger_history_and_determinism():
    env = Drift()
    kwargs = {"rounds": 3, "episodes_per_round": 2, "seed": 4, "eval_episodes": 5}
    a = dagger(env, expert, make_agent(env), **kwargs)
    b = dagger(env, expert, make_agent(env), **kwargs)
    assert a.history == b.history and a.agent.to_dict() == b.agent.to_dict()
    rows = list(a.history.rows())
    assert [r["beta"] for r in rows] == [1.0, 0.5, 0.25]
    assert rows[0]["agreement"] is None and 0.0 <= rows[1]["agreement"] <= 1.0
    assert [r["total_samples"] for r in rows] == [80, 160, 240]
    assert all(r["learner_return"] is not None for r in rows)
    best = dagger(env, expert, make_agent(env), keep_best=True, **kwargs)
    assert score(env, best.agent, 5, seed=4 + 10**6) == pytest.approx(
        max(r["learner_return"] for r in best.history.rows())
    )
    with pytest.raises(ValueError, match="eval_episodes"):
        dagger(env, expert, make_agent(env), keep_best=True)
    with pytest.raises(ValueError, match="beta_decay"):
        dagger(env, expert, make_agent(env), beta_decay=2.0)


def test_expert_dataset_is_a_valid_transition_log():
    env = Drift()
    data = expert_dataset(env, expert, 3, seed=1)
    assert data.n_episodes == 3 and data.behaviour_probs is None
    assert set(data.actions) <= {0, 1, 2}


class Ramp(Env):
    """Continuous control: ``x += action`` towards 0; the expert is the linear law ``-0.5 x``."""

    id = "test/Ramp-v0"
    observation_space = Box((-10.0,), (10.0,))
    action_space = Box((-2.0,), (2.0,))
    observation_names = ("x",)
    action_names = ("push",)

    def __init__(self):
        self._rng = random.Random(0)
        self.x, self.t = 0.0, 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        self.x, self.t = self._rng.uniform(-3.5, 3.5), 0
        return (self.x,), {}

    def step(self, action):
        self.x = min(10.0, max(-10.0, self.x + action[0]))
        self.t += 1
        return (self.x,), -abs(self.x), False, self.t >= 20, {}


def test_dagger_with_box_actions_clones_a_linear_expert():
    env = Ramp()
    law = lambda obs, info=None: (max(-2.0, min(2.0, -0.5 * obs[0])),)  # noqa: E731
    agent = BehaviourCloningAgent(
        env.observation_space, env.action_space, features="linear", degree=1, ridge=1e-9
    )
    result = dagger(env, law, agent, rounds=2, episodes_per_round=5, seed=0)
    for x in (-6.0, -1.0, 0.5, 3.0):
        assert result.agent.act((x,))[0] == pytest.approx(law((x,))[0], abs=1e-6)
    assert list(result.history["agreement"])[1] == pytest.approx(1.0)


def test_dagger_resets_a_stateful_expert_every_episode():
    env = steps_chain()
    result = dagger(env, FirstStepZero(), make_agent(env), rounds=1, episodes_per_round=3, seed=0)
    assert list(result.history["mixture_return"]) == [1.0]  # the first round follows the expert
