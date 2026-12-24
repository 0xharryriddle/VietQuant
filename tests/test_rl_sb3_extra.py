"""sb3-contrib agents (QR-DQN, RecurrentPPO, TRPO, ARS, TQC) behind the SB3Agent interface."""

from __future__ import annotations

import importlib.util
import json
import random
from typing import Any

import pytest

from vietquant.rl import Env
from vietquant.rl.agents import SB3_AGENTS, Agent
from vietquant.rl.evaluate import evaluate_policy
from vietquant.rl.spaces import Box, Discrete

_HAVE = all(
    importlib.util.find_spec(m)
    for m in ("torch", "stable_baselines3", "sb3_contrib", "gymnasium", "numpy")
)
needs_drl = pytest.mark.skipif(not _HAVE, reason="the [drl] extra is not installed")

from vietquant.rl import sb3, sb3_extra  # noqa: E402
from vietquant.rl.sb3_extra import (  # noqa: E402
    AGENT_CLASSES,
    EXTRA_ALGOS,
    SB3ARS,
    SB3QRDQN,
    SB3TQC,
    SB3TRPO,
    SB3RecurrentPPO,
)


class MaskedEnv(Env):
    """Ten steps; action 1 pays 1.  Action 2 is invalid on even steps, action 0 on odd ones."""

    id = "test/MaskedX-v0"
    observation_space = Box.uniform(-1.0, 1.0, 2)
    action_space = Discrete(3)
    observation_names = ("parity", "progress")
    action_names = ("a", "b", "c")

    def __init__(self) -> None:
        self.t = 0
        self.violations = 0

    def reset(self, seed=None, options=None):
        self.t = 0
        return self._obs(), {}

    def _obs(self):
        return (float(self.t % 2), self.t / 10.0)

    def action_mask(self):
        return (self.t % 2 == 1, True, self.t % 2 == 1)

    def step(self, action):
        if not self.action_mask()[action]:
            self.violations += 1
        self.t += 1
        return self._obs(), float(action == 1), self.t >= 10, False, {}


class TrackEnv(Env):
    """Continuous action in [-1, 1] should match the target shown in the observation."""

    id = "test/TrackX-v0"
    observation_space = Box.uniform(-1.0, 1.0, 1)
    action_space = Box.uniform(-1.0, 1.0, 1)
    observation_names = ("target",)
    action_names = ("a",)

    def __init__(self) -> None:
        self.t, self.rng, self.target = 0, random.Random(0), 0.0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.t = 0
        self.target = self.rng.uniform(-1, 1)
        return (self.target,), {}

    def step(self, action):
        self.t += 1
        reward = -abs(action[0] - self.target)
        self.target = self.rng.uniform(-1, 1)
        return (self.target,), reward, self.t >= 10, False, {}


class CueEnv(Env):
    """Partially observed: the cue (+-1) is shown only at step 0; every step pays 1 for
    the action matching it.  Optimum 6; a memoryless policy cannot beat about 3."""

    id = "test/Cue-v0"
    observation_space = Box.uniform(-1.0, 1.0, 2)
    action_space = Discrete(2)
    observation_names = ("cue", "first")
    action_names = ("neg", "pos")

    def __init__(self) -> None:
        self.rng, self.t, self.cue = random.Random(0), 0, 1

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.cue, self.t = self.rng.choice([-1, 1]), 0
        return (float(self.cue), 1.0), {}

    def step(self, action):
        self.t += 1
        return (0.0, 0.0), float(action == (self.cue > 0)), self.t >= 6, False, {}


@pytest.fixture(autouse=True)
def _restore_sb3_tables():
    """Registration mutates vietquant.rl.sb3's tables; leave them as found for other tests."""
    tables = (sb3.ALGOS, sb3._DEFAULTS, sb3.AGENT_CLASSES)
    saved = [dict(t) for t in tables]
    yield
    for table, original in zip(tables, saved, strict=True):
        table.clear()
        table.update(original)


def _roundtrip(agent: Any) -> Any:
    """Rebuild through JSON like ``Agent.from_dict`` (which the parent wires by name)."""
    data = json.loads(json.dumps(agent.to_dict()))
    assert data["type"] == agent.name
    if agent.name in SB3_AGENTS:
        return Agent.from_dict(data)
    clone = type(agent)(agent.observation_space, agent.action_space, **data["params"])
    clone._load_state(data["state"])
    return clone


def test_registration_extends_the_sb3_tables_without_loading_torch() -> None:
    sb3_extra.register()
    sb3_extra.register()  # idempotent
    assert set(EXTRA_ALGOS) <= set(sb3.ALGOS)
    assert {cls.name for cls in AGENT_CLASSES.values()} <= set(sb3.AGENT_CLASSES)
    assert set(sb3_extra.EXTRA_DEFAULTS) == set(EXTRA_ALGOS)
    assert sb3_extra.available("nope") is False
    assert sb3_extra.available() == _HAVE
    assert sorted(AGENT_CLASSES) == [
        "sb3:ars",
        "sb3:qrdqn",
        "sb3:recurrent_ppo",
        "sb3:tqc",
        "sb3:trpo",
    ]
    assert SB3QRDQN.algo == "qrdqn" and SB3TQC.action_kinds is not None


def test_missing_extra_is_reported_with_the_extra_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sb3_extra, "available", lambda algo=None: False)
    with pytest.raises(ValueError, match=r"\[drl\]"):
        SB3QRDQN(MaskedEnv.observation_space, MaskedEnv.action_space)


@needs_drl
def test_action_space_kinds_are_enforced() -> None:
    with pytest.raises(ValueError, match="Box"):
        SB3TQC(MaskedEnv.observation_space, MaskedEnv.action_space)
    with pytest.raises(ValueError, match="Discrete"):
        SB3QRDQN(TrackEnv.observation_space, TrackEnv.action_space)
    with pytest.raises(ValueError, match="normalize_reward"):
        SB3ARS(MaskedEnv.observation_space, MaskedEnv.action_space, normalize_reward=True)
    with pytest.raises(ValueError, match="managed by the agent"):
        SB3TRPO(MaskedEnv.observation_space, MaskedEnv.action_space, algo_kwargs={"seed": 1})


OFF = {"learning_starts": 20, "batch_size": 32, "buffer_size": 1000}
ON = {"n_steps": 32, "batch_size": 32}


@needs_drl
@pytest.mark.parametrize(
    ("cls", "env_cls", "kwargs"),
    [
        (SB3QRDQN, MaskedEnv, {"algo_kwargs": {**OFF, "target_update_interval": 50}}),
        (SB3TRPO, MaskedEnv, {"algo_kwargs": ON}),
        (SB3TRPO, TrackEnv, {"algo_kwargs": ON}),
        (SB3TQC, TrackEnv, {"algo_kwargs": OFF}),
        (SB3ARS, MaskedEnv, {}),
        (SB3ARS, TrackEnv, {}),
        (SB3RecurrentPPO, MaskedEnv, {"algo_kwargs": {**ON, "n_epochs": 2}}),
        (SB3RecurrentPPO, TrackEnv, {"algo_kwargs": {**ON, "n_epochs": 2}}),
    ],
)
def test_agent_trains_acts_and_round_trips(cls: type, env_cls: type[Env], kwargs: dict) -> None:
    env = env_cls()
    agent = cls(env.observation_space, env.action_space, seed=3, **kwargs)
    records = agent.learn(env, 12, seed=3)
    assert len(records) >= 12 and agent.episodes_done == len(records)
    assert all(r["steps"] == 10 for r in records)
    assert agent.timesteps_done >= 120
    clone = _roundtrip(agent)
    discrete = isinstance(env.action_space, Discrete)
    for step_agent in (agent, clone):
        if hasattr(step_agent, "reset_state"):
            step_agent.reset_state()
    obs, _ = env.reset(seed=1)
    for _ in range(10):
        mask = env.action_mask() if discrete else None
        a, b = agent.act(obs, mask), clone.act(obs, mask)
        assert a == b  # the reloaded agent acts identically
        if discrete:
            assert mask[a]
        else:
            assert env.action_space.contains(a)
        obs, _, done, _, _ = env.step(a)
        if done:
            break
    if discrete:  # sampling also respects the mask
        env.reset(seed=2)
        for _ in range(10):
            assert env.action_mask()[agent.act((0.0, 0.0), env.action_mask(), explore=True)]
            env.step(1)


@needs_drl
@pytest.mark.parametrize(
    ("cls", "kwargs", "steps"),
    [
        (SB3QRDQN, {"algo_kwargs": {**OFF, "target_update_interval": 50}}, 800),
        (SB3TRPO, {"algo_kwargs": ON}, 800),
        (SB3ARS, {}, 800),
    ],
)
def test_discrete_algorithms_learn_the_masked_task(cls: type, kwargs: dict, steps: int) -> None:
    env = MaskedEnv()
    agent = cls(env.observation_space, env.action_space, seed=0, **kwargs)
    agent.train_timesteps(env, steps, seed=0)
    env.violations = 0  # training cannot mask these algorithms; acting always does
    result = evaluate_policy(env, agent.policy(), episodes=5, seed=0)
    assert result["mean_return"] >= 8.0  # optimum 10; a random valid policy earns about 4
    assert env.violations == 0


@needs_drl
def test_qrdqn_exposes_return_quantiles() -> None:
    env = MaskedEnv()
    agent = SB3QRDQN(
        env.observation_space,
        env.action_space,
        seed=0,
        policy_kwargs={"n_quantiles": 12},
        algo_kwargs=OFF,
    )
    agent.train_timesteps(env, 200, seed=0)
    quantiles = agent.quantiles((0.0, 0.0))
    assert sorted(quantiles) == [0, 1, 2]
    assert all(len(q) == 12 for q in quantiles.values())
    # the mean over quantiles is what the greedy action maximises
    means = [sum(q) / 12 for q in (quantiles[a] for a in range(3))]
    assert agent.act((0.0, 0.0), (True, True, True)) == max(range(3), key=means.__getitem__)


@needs_drl
def test_ars_uses_a_linear_policy_unless_asked_for_a_network() -> None:
    env = MaskedEnv()
    linear = SB3ARS(env.observation_space, env.action_space, seed=0)
    linear.train_timesteps(env, 20, seed=0)
    assert type(linear._model.policy).__name__ == "ARSLinearPolicy"
    deep = SB3ARS(
        env.observation_space,
        env.action_space,
        seed=0,
        policy_kwargs={"net_arch": [8]},
    )
    deep.train_timesteps(env, 20, seed=0)
    assert type(deep._model.policy).__name__ == "ARSPolicy"
    # one ARS update evaluates 2 * n_delta episodes: records come in whole updates
    assert len(linear.last_records) % 16 == 0


@needs_drl
def test_training_is_deterministic_for_a_seed() -> None:
    def weights(seed: int) -> list[float]:
        env = MaskedEnv()
        agent = SB3TRPO(env.observation_space, env.action_space, seed=seed, algo_kwargs=ON)
        agent.train_timesteps(env, 128, seed=seed)
        return [float(p.detach().sum()) for p in agent._model.policy.parameters()]

    assert weights(1) == weights(1)
    assert weights(1) != weights(2)


@needs_drl
def test_recurrent_ppo_uses_memory_and_needs_episode_resets() -> None:
    env = CueEnv()
    agent = SB3RecurrentPPO(
        env.observation_space,
        env.action_space,
        seed=0,
        algo_kwargs={
            "n_steps": 128,
            "batch_size": 128,
            "n_epochs": 4,
            "learning_rate": 5e-3,
        },
    )
    agent.train_timesteps(env, 6000, seed=0)
    # evaluate_policy resets the policy's memory after every env.reset
    aware = evaluate_policy(CueEnv(), agent.policy(), episodes=40, seed=100)
    assert aware["mean_return"] >= 5.5  # memory of the first-step cue: optimum 6
    # a wrapper that drops reset_state would leak memory across episodes: it fails instead
    policy = agent.policy()
    with pytest.raises(ValueError, match="reset_state"):
        evaluate_policy(CueEnv(), lambda obs, info=None: policy(obs, info), episodes=2, seed=100)


@needs_drl
def test_recurrent_state_resets_and_survives_nothing_else() -> None:
    env = CueEnv()
    agent = SB3RecurrentPPO(
        env.observation_space, env.action_space, seed=0, algo_kwargs={**ON, "n_epochs": 1}
    )
    agent.train_timesteps(env, 64, seed=0)
    agent.reset_state()
    first = agent.act((1.0, 1.0))
    state = agent._lstm
    agent.act((0.0, 0.0))
    assert agent._lstm is not state  # advanced
    agent.reset_state()
    assert agent.act((1.0, 1.0)) == first and agent._lstm[0].equal(state[0])
    policy = agent.policy()
    with pytest.raises(ValueError, match="reset_state"):
        policy((1.0, 1.0))  # never told that an episode started
    policy.reset_state()
    assert policy((1.0, 1.0)) == first and agent._lstm[0].equal(state[0])
