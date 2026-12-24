"""Reference learners: they learn toy tasks, never pick masked actions, and save/load exactly."""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from typing import Any

import pytest

from vietquant import layers
from vietquant.plugins import PluginError
from vietquant.rl.agents import (
    AGENTS,
    EXTRA_AGENTS,
    SB3_AGENTS,
    TORCH_AGENTS,
    Agent,
    CEMAgent,
    LinearQAgent,
    QLearningAgent,
    RandomAgent,
    ReinforceAgent,
    SarsaAgent,
    agent_class,
    agent_names,
    agents,
    make_agent,
)
from vietquant.rl.core import Env
from vietquant.rl.evaluate import evaluate_policy
from vietquant.rl.spaces import Box, Discrete


class Corridor(Env):
    """Walk 0..5 from a random start in 1..3: right end +1, left end -1, -0.01 per step.

    Actions: 0 left, 1 right, 2 stay.  With ``masked`` the stay action is invalid (the
    environment raises if it is taken), so a learner that ignores the mask fails.
    """

    id = "test/Corridor-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Discrete(3)
    observation_names = ("position",)
    action_names = ("left", "right", "stay")

    def __init__(self, masked: bool = False, max_steps: int = 40) -> None:
        self.masked, self.max_steps = masked, max_steps
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        self._pos, self._t = 1 + self._rng.randrange(3), 0
        return (self._pos / 5.0,), {}

    def action_mask(self):
        return (True, True, False) if self.masked else None

    def step(self, action):
        if self.masked and action == 2:
            raise ValueError("masked action was taken")
        self._pos += (-1, 1, 0)[action]
        self._t += 1
        reward, terminated = -0.01, False
        if self._pos == 0:
            reward, terminated = reward - 1.0, True
        elif self._pos == 5:
            reward, terminated = reward + 1.0, True
        return (self._pos / 5.0,), reward, terminated, self._t >= self.max_steps, {}


class Bandit(Env):
    """One-step contextual bandit: reward +1 for action 1 iff the context is positive."""

    id = "test/Bandit-v0"
    observation_space = Box((-1.0,), (1.0,))
    action_space = Discrete(2)
    observation_names = ("context",)
    action_names = ("neg", "pos")

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        self._c = self._rng.uniform(-1.0, 1.0)
        return (self._c,), {}

    def step(self, action):
        reward = 1.0 if (action == 1) == (self._c > 0) else -1.0
        return (self._c,), reward, True, False, {}


class Tracking(Env):
    """Keep a noisy 1-D position near 0 for 10 steps; reward ``-x**2``; action is a nudge."""

    id = "test/Tracking-v0"
    observation_space = Box((-2.0,), (2.0,))
    action_space = Box((-1.0,), (1.0,))
    observation_names = ("x",)
    action_names = ("nudge",)

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        self._x, self._t = self._rng.uniform(-1.0, 1.0), 0
        return (self._x,), {}

    def step(self, action):
        if not self.action_space.contains(tuple(action)):
            raise ValueError("action outside the box")
        self._x = min(max(self._x + 0.5 * action[0] + self._rng.gauss(0.0, 0.05), -2.0), 2.0)
        self._t += 1
        return (self._x,), -self._x * self._x, self._t >= 10, False, {}


class OneStep(Env):
    """Constant observation, reward 1, ends after one step as terminated or truncated."""

    id = "test/OneStep-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Discrete(2)
    observation_names = ("o",)
    action_names = ("a", "b")

    def __init__(self, truncate: bool) -> None:
        self.truncate = truncate

    def reset(self, seed=None, options=None):
        return (0.5,), {}

    def step(self, action):
        return (0.5,), 1.0, not self.truncate, self.truncate, {}


class Unbounded(Corridor):
    observation_space = Box((-math.inf,), (math.inf,))


def mean_return(env: Env, agent: Agent, episodes: int = 60) -> float:
    return evaluate_policy(env, agent.policy(), episodes=episodes, seed=1000)["mean_return"]


def random_return(env: Env, episodes: int = 60) -> float:
    agent = RandomAgent(env.observation_space, env.action_space, seed=5)
    return evaluate_policy(
        env,
        lambda o, i=None: agent.act(o, (i or {}).get("action_mask")),
        episodes=episodes,
        seed=1000,
    )["mean_return"]


# ------------------------------------------------------------------------------- learning
def test_tabular_agents_solve_corridor():
    env = Corridor()
    base = random_return(env)
    assert base < 0.3
    for cls in (QLearningAgent, SarsaAgent):
        agent = cls(env.observation_space, env.action_space, bins=6, alpha=0.3, epsilon_decay=0.97)
        records = agent.learn(env, 150, seed=3)
        assert len(records) == 150
        assert {"episode", "reward", "steps", "epsilon", "mean_abs_td"} <= set(records[0])
        assert records[-1]["epsilon"] < records[0]["epsilon"]
        assert mean_return(env, agent) > 0.85, cls.__name__


def test_q_learning_with_coarse_bins_solves_bandit():
    env = Bandit()
    agent = QLearningAgent(env.observation_space, env.action_space, bins=8, alpha=0.2)
    agent.learn(env, 600, seed=1)
    # eight bins put a bin edge at context 0, so the tabular policy can be exact
    assert mean_return(env, agent, 200) > 0.9
    assert random_return(env, 200) < 0.3


def test_linear_q_learns_bandit_and_corridor():
    bandit = Bandit()
    agent = LinearQAgent(bandit.observation_space, bandit.action_space, alpha=0.5)
    agent.learn(bandit, 400, seed=2)
    assert mean_return(bandit, agent, 200) > 0.8
    corridor = Corridor()
    agent = LinearQAgent(corridor.observation_space, corridor.action_space, alpha=0.3, degree=2)
    agent.learn(corridor, 300, seed=2)
    assert mean_return(corridor, agent) > 0.8


def test_reinforce_learns_discrete_and_continuous_tasks():
    bandit = Bandit()
    agent = ReinforceAgent(bandit.observation_space, bandit.action_space, alpha=0.3)
    records = agent.learn(bandit, 600, seed=4)
    assert "entropy" in records[0]
    assert mean_return(bandit, agent, 200) > 0.8
    tracking = Tracking()
    agent = ReinforceAgent(tracking.observation_space, tracking.action_space, alpha=0.3)
    records = agent.learn(tracking, 500, seed=4)
    assert "mean_std" in records[0]
    trained, base = mean_return(tracking, agent), random_return(tracking)
    assert base < -5.0 and trained > -2.0


def test_cem_learns_discrete_and_continuous_tasks():
    corridor = Corridor()
    agent = CEMAgent(corridor.observation_space, corridor.action_space, population=20, degree=2)
    records = agent.learn(corridor, 20 * 12, seed=6)
    assert len(records) == 240 and agent.generations_done == 12
    assert "generation_mean" in records[19] and "generation_mean" not in records[0]
    assert mean_return(corridor, agent) > 0.8
    tracking = Tracking()
    agent = CEMAgent(tracking.observation_space, tracking.action_space, population=20)
    agent.learn(tracking, 20 * 10, seed=6)
    assert mean_return(tracking, agent) > -2.5


def test_cem_generation_scores_improve():
    # generation scores improve as the sampling distribution concentrates on good weights
    env = Bandit()
    agent = CEMAgent(
        env.observation_space, env.action_space, population=16, rollouts_per_candidate=8
    )
    records = agent.learn(env, 16 * 8 * 6, seed=0)
    elites = [r["elite_mean"] for r in records if "elite_mean" in r]
    assert len(elites) == 6 and elites[-1] >= elites[0]


def test_termination_does_not_bootstrap_but_truncation_does():
    for truncate, expected in ((False, 1.0), (True, 2.0)):
        env = OneStep(truncate)
        agent = QLearningAgent(
            env.observation_space, env.action_space, bins=1, alpha=1.0, gamma=0.5, epsilon_start=0.5
        )
        agent.learn(env, 40, seed=0)
        best = max(agent.to_dict()["state"]["q"][0][1])
        assert best == pytest.approx(expected, abs=1e-6)


def test_observed_bounds_calibrate_on_the_environment():
    env = Corridor()
    agent = QLearningAgent(env.observation_space, env.action_space, bounds="observed", bins=6)
    with pytest.raises(ValueError, match="calibrate"):
        agent.act((0.2,))
    agent.calibrate(env, seed=1)
    state = agent.to_dict()["state"]
    assert 0.0 <= state["low"][0] < state["high"][0] <= 1.0
    unbounded = Unbounded()
    agent = QLearningAgent(
        unbounded.observation_space, unbounded.action_space, bounds="observed", bins=6, alpha=0.3
    )
    agent.learn(unbounded, 150, seed=3)
    assert mean_return(unbounded, agent) > 0.8


# ------------------------------------------------------------------------------- masks
DISCRETE_AGENTS = ["random", "q_learning", "sarsa", "linear_q", "reinforce", "cem"]


@pytest.mark.parametrize("name", DISCRETE_AGENTS)
def test_agents_never_choose_masked_actions(name):
    env = Corridor(masked=True)
    kwargs: dict[str, Any] = {"population": 8} if name == "cem" else {}
    agent = make_agent(name, env, **kwargs)
    # the environment raises if the masked 'stay' action is ever taken during learning
    agent.learn(env, 16 if name == "cem" else 25, seed=0)
    rng = random.Random(1)
    for _ in range(300):
        mask = tuple(rng.random() < 0.5 for _ in range(3))
        if not any(mask):
            continue
        obs = (rng.random(),)
        for explore in (False, True):
            assert mask[agent.act(obs, mask, explore=explore)]
        assert mask[agent.policy()(obs, {"action_mask": mask})]


def test_mask_overrides_optimistic_values_of_forbidden_actions():
    env = Corridor(masked=True)
    agent = QLearningAgent(env.observation_space, env.action_space, initial_q=50.0, bins=6)
    agent.learn(env, 10, seed=0)  # 'stay' keeps Q=50 forever; only the mask keeps it away
    state = agent.to_dict()["state"]["q"]
    assert all(row[2] == 50.0 for _, row in state)
    assert agent.act((0.4,), (True, True, False)) in (0, 1)


@pytest.mark.parametrize("name", DISCRETE_AGENTS)
def test_bad_masks_are_rejected(name):
    agent = make_agent(name, Corridor(), bounds=[(0.0, 1.0)])
    for bad in ((False, False, False), (True, True)):
        with pytest.raises(ValueError, match="mask"):
            agent.act((0.5,), bad)


# ------------------------------------------------------------------------------- determinism
def _build(name: str, env: Env) -> Agent:
    kwargs: dict[str, Any] = {"population": 6} if name == "cem" else {}
    return make_agent(name, env, **kwargs)


@pytest.mark.parametrize("name", list(AGENTS))
def test_learning_is_deterministic_given_the_seed(name):
    env = Tracking() if name in ("reinforce", "cem", "random") else Corridor()
    episodes = 12 if name == "cem" else 15
    runs = []
    for seed in (7, 7, 8):
        agent = _build(name, env)
        runs.append((agent.learn(env, episodes, seed=seed), agent.to_dict()))
    assert runs[0] == runs[1]
    assert runs[0][0] != runs[2][0]


@pytest.mark.parametrize("name", list(AGENTS))
def test_save_load_round_trip_is_exact_and_resumable(name):
    env = Tracking() if name in ("reinforce", "cem") else Corridor()
    agent = _build(name, env)
    agent.learn(env, 12 if name == "cem" else 20, seed=2)
    data = json.loads(json.dumps(agent.to_dict()))
    clone = Agent.from_dict(data)
    assert type(clone) is type(agent) and clone.to_dict() == agent.to_dict()
    rng = random.Random(0)
    for _ in range(40):
        obs = (rng.uniform(-1, 1),) if isinstance(env, Tracking) else (rng.random(),)
        assert clone.act(obs) == agent.act(obs)
        assert clone.act(obs, explore=True) == agent.act(obs, explore=True)
    more = 12 if name == "cem" else 10
    assert clone.learn(env, more, seed=9) == agent.learn(env, more, seed=9)
    assert clone.to_dict() == agent.to_dict()
    assert type(agent).from_dict(data).name == name


def test_from_dict_rejects_bad_data():
    env = Corridor()
    data = make_agent("q_learning", env).to_dict()
    for broken in (
        {**data, "type": "nope"},
        {**data, "version": 99},
        {k: v for k, v in data.items() if k != "state"},
        {**data, "action_space": {"type": "weird"}},
    ):
        with pytest.raises(ValueError):
            Agent.from_dict(broken)
    with pytest.raises(ValueError, match="not"):
        CEMAgent.from_dict(data)
    short = json.loads(json.dumps(make_agent("linear_q", env).to_dict()))
    short["state"]["w"][0] = [0.0]
    with pytest.raises(ValueError, match="malformed"):
        Agent.from_dict(short)


# ------------------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("q_learning", {"alpha": 0.0}),
        ("q_learning", {"alpha": 1.5}),
        ("q_learning", {"gamma": 1.2}),
        ("q_learning", {"epsilon_start": 0.1, "epsilon_end": 0.5}),
        ("q_learning", {"epsilon_decay": 0.0}),
        ("q_learning", {"bins": 0}),
        ("q_learning", {"bins": [3, 3]}),
        ("q_learning", {"bins": True}),  # a JSON true, not a bin count
        ("q_learning", {"initial_q": float("nan")}),
        ("sarsa", {"bounds": "nonsense"}),
        ("sarsa", {"bounds": [(1.0, 0.0)]}),
        ("linear_q", {"degree": 0}),
        ("linear_q", {"alpha": True}),
        ("reinforce", {"alpha": -1.0}),
        ("reinforce", {"init_std": 10.0}),
        ("reinforce", {"learn_std": 1}),
        ("cem", {"population": 2}),
        ("cem", {"elite_fraction": 0.0}),
        ("cem", {"rollouts_per_candidate": 0}),
        ("random", {"seed": 1.5}),
        ("random", {"calibration": 0}),
    ],
)
def test_invalid_parameters_raise_value_error(name, params):
    with pytest.raises(ValueError):
        make_agent(name, Corridor(), **params)


def test_make_agent_checks_name_parameters_and_action_space():
    with pytest.raises(ValueError, match="unknown agent"):
        make_agent("nope", Corridor())
    with pytest.raises(ValueError, match="unknown parameters.*bogus"):
        make_agent("cem", Corridor(), bogus=1)
    for name in ("q_learning", "sarsa", "linear_q"):
        with pytest.raises(ValueError, match="Discrete action space"):
            make_agent(name, Tracking())
    with pytest.raises(ValueError, match="bounds"):
        make_agent("q_learning", Unbounded())
    assert isinstance(make_agent("reinforce", Tracking()), ReinforceAgent)
    assert set(AGENTS) == {"random", "q_learning", "sarsa", "linear_q", "reinforce", "cem"}


def test_learn_rejects_bad_arguments_and_mismatched_envs():
    env = Corridor()
    agent = make_agent("q_learning", env)
    for episodes in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="episodes"):
            agent.learn(env, episodes, seed=0)
    with pytest.raises(ValueError, match="seed"):
        agent.learn(env, 1, seed=1.5)
    with pytest.raises(ValueError, match="action space"):
        agent.learn(Bandit(), 1, seed=0)
    with pytest.raises(ValueError, match="observation"):
        agent.act((0.1, 0.2))
    cem = make_agent("cem", env, population=6)
    with pytest.raises(ValueError, match="multiple"):
        cem.learn(env, 7, seed=0)
    with pytest.raises(ValueError, match="finite"):
        agent.act((float("nan"),))


def test_callback_sees_every_record_and_random_agent_stays_in_the_box():
    env = Tracking()
    seen: list[dict[str, Any]] = []
    agent = RandomAgent(env.observation_space, env.action_space, seed=1)
    records = agent.learn(env, 5, seed=0, callback=seen.append)
    assert seen == records and all(r["steps"] == 10 for r in records)
    assert all(env.action_space.contains(agent.act((0.0,))) for _ in range(50))


# ----------------------------------------------------------------------------------- slot
class PluggedAgent(RandomAgent):
    """A third-party agent: an ``Agent`` subclass with keyword-only parameters."""


def test_agent_slot_lists_the_old_tables_without_importing_deep_learning():
    assert agents.slot == "rl_agents"
    assert agents.names() == sorted([*AGENTS, *EXTRA_AGENTS, *SB3_AGENTS, *TORCH_AGENTS])
    assert (len(AGENTS), len(EXTRA_AGENTS), len(SB3_AGENTS), len(TORCH_AGENTS)) == (6, 17, 11, 13)
    assert {*AGENTS, *EXTRA_AGENTS} <= set(agent_names()) <= set(agents.names())
    code = (
        "import sys; from vietquant.rl.agents import agents, agent_names; "
        "agents.names(); list(agents.describe()); agent_names(); "
        "heavy = ('numpy', 'torch', 'gymnasium', 'stable_baselines3', 'vietquant.rl.bandits'); "
        "print([m for m in heavy if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
    assert agent_class("ppo").__name__ == "PPOAgent"


def test_plugged_agent_is_built_by_make_agent(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("rl_agents", "plugged_random", PluggedAgent)
    try:
        assert "plugged_random" in agent_names()
        agent = make_agent("plugged_random", Corridor(), seed=3)
        assert type(agent) is PluggedAgent
        assert len(agent.learn(Corridor(), 2, seed=0)) == 2
        with pytest.raises(ValueError, match="unknown parameters.*bogus"):
            make_agent("plugged_random", Corridor(), bogus=1)
    finally:
        layers.unplug("rl_agents", "plugged_random")
    with pytest.raises(ValueError, match="unknown agent"):
        make_agent("plugged_random", Corridor())


@pytest.mark.parametrize("name", ["cem", "ppo", "sb3:ppo", "torch:dqn"])
def test_switched_off_agent_is_refused(monkeypatch, name):
    monkeypatch.setattr(layers, "_session", {})
    layers.disable("rl_agents", name)
    try:
        with pytest.raises(ValueError, match="switched off"):
            make_agent(name, Corridor())
        assert name not in agent_names()
    finally:
        layers.enable("rl_agents", name)
    assert name in agents.names()
    assert agent_class("cem") is CEMAgent


def test_agent_slot_refuses_wrong_objects_and_builtin_names():
    with pytest.raises(PluginError, match="Agent subclass"):
        layers.plug("rl_agents", "not_an_agent", dict)
    with pytest.raises(PluginError, match="Agent subclass"):
        layers.plug("rl_agents", "a_function", lambda *a, **k: None)
    for taken in ("cem", "ppo", "sb3:ppo", "torch:dqn"):
        with pytest.raises(PluginError, match="already defined"):
            layers.plug("rl_agents", taken, PluggedAgent)
    with pytest.raises(PluginError, match="names must match"):
        layers.plug("rl_agents", "Bad Name", PluggedAgent)
