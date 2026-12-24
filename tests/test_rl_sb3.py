"""stable-baselines3 / sb3-contrib agents behind the VietQuant agent interface."""

from __future__ import annotations

import importlib.util
import json
import random
from typing import Any

import pytest

from vietquant.lab import LabConfigError
from vietquant.rl import Env, book_policies, make, sb3
from vietquant.rl.agents import SB3_AGENTS, Agent, agent_names, make_agent
from vietquant.rl.evaluate import compare_policies, evaluate_policy
from vietquant.rl.experiment import run_rl_experiment
from vietquant.rl.offline import FiniteMDP
from vietquant.rl.sb3 import SB3Agent, load_sb3, train_sb3
from vietquant.rl.spaces import Box, Discrete

_HAVE_DRL = all(
    importlib.util.find_spec(m) for m in ("torch", "stable_baselines3", "sb3_contrib", "gymnasium")
)
needs_drl = pytest.mark.skipif(not _HAVE_DRL, reason="the [drl] extra is not installed")

FAST = {"n_steps": 32, "batch_size": 32, "n_epochs": 2}
OFF_POLICY = {"learning_starts": 20, "batch_size": 32, "buffer_size": 1000}


class MaskedEnv(Env):
    """Ten steps; action 1 pays 1.  Action 2 is invalid on even steps, action 0 on odd ones."""

    id = "test/Masked-v0"
    observation_space = Box.uniform(-1.0, 1.0, 2)
    action_space = Discrete(3)
    observation_names = ("parity", "progress")
    action_names = ("a", "b", "c")

    def __init__(self) -> None:
        self.t = 0
        self.rng = random.Random(0)
        self.violations = 0

    def _obs(self) -> tuple[float, float]:
        return (float(self.t % 2), self.t / 10.0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.t = 0
        return self._obs(), {}

    def action_mask(self):
        return (self.t % 2 == 1, True, self.t % 2 == 1)

    def step(self, action):
        if not self.action_mask()[action]:
            self.violations += 1
        self.t += 1
        return self._obs(), float(action == 1), self.t >= 10, False, {}


class TrackEnv(Env):
    """Continuous action in [-1, 1] should match a random target shown in the observation."""

    id = "test/Track-v0"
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
        reward = -((action[0] - self.target) ** 2)
        self.t += 1
        self.target = self.rng.uniform(-1, 1)
        return (self.target,), float(reward), self.t >= 8, False, {}


def _execution(**over: Any) -> Env:
    return make("vietquant/Execution-v0", {"quantity": 20, "horizon_s": 6, **over})


def _observations(env: Env, n: int = 25) -> list[tuple[float, ...]]:
    rng = random.Random(1)
    low, high = env.observation_space.low, env.observation_space.high
    return [
        tuple(rng.uniform(max(lo, -2.0), min(hi, 2.0)) for lo, hi in zip(low, high, strict=True))
        for _ in range(n)
    ]


# ----------------------------------------------------------------------------- plumbing
def test_train_policy_evaluate_pipeline_on_execution():
    env = _execution()
    agent = train_sb3(env, "ppo", 256, seed=1, algo_kwargs=FAST, normalize_obs=True)
    assert isinstance(agent, SB3Agent) and agent.name == "sb3:ppo"
    assert agent.timesteps_done >= 256 and agent.last_records
    assert {"episode", "reward", "steps", "timesteps"} <= set(agent.last_records[0])
    twap = book_policies.twap(env)
    table = compare_policies(
        _execution(), {"twap": twap, "sb3": agent.policy()}, episodes=4, seed=500, baseline="twap"
    )
    assert list(table["policy"]) == ["twap", "sb3"] and table["diff_mean"][0] is None
    assert table["episodes"] == (4, 4)
    summary = evaluate_policy(_execution(), agent.policy(), episodes=3, seed=500)
    assert len(summary["returns"]) == 3 and all(s >= 1 for s in summary["steps"])


def test_training_is_deterministic_given_the_seed():
    env = _execution()
    runs = []
    for seed in (4, 4, 5):
        agent = train_sb3(env, "ppo", 192, seed=seed, algo_kwargs=FAST)
        weights = {k: v.clone() for k, v in agent._model.policy.state_dict().items()}
        runs.append((agent.last_records, weights))
    assert runs[0][0] == runs[1][0]
    assert all((runs[0][1][k] == runs[1][1][k]).all() for k in runs[0][1])
    assert any((runs[0][1][k] != runs[2][1][k]).any() for k in runs[0][1])


@pytest.mark.parametrize("algo", ["ppo", "a2c", "dqn", "maskable_ppo"])
def test_discrete_algorithms_never_return_a_masked_action(algo):
    env = MaskedEnv()
    kwargs = OFF_POLICY if algo == "dqn" else ({"n_steps": 16} if algo == "a2c" else FAST)
    agent = train_sb3(env, algo, 160, seed=2, algo_kwargs=kwargs)
    rng = random.Random(0)
    for obs in _observations(env):
        for _ in range(4):
            mask = tuple(rng.random() < 0.5 for _ in range(3))
            if not any(mask):
                continue
            assert mask[agent.act(obs, mask)]
            assert mask[agent.act(obs, mask, explore=True)]
        assert agent.act(obs, (False, False, True)) == 2
    with pytest.raises(ValueError, match="mask allows no action"):
        agent.act((0.0, 0.0), (False, False, False))
    with pytest.raises(ValueError, match="mask must have 3 entries"):
        agent.act((0.0, 0.0), (True, True))


def test_maskable_ppo_trains_with_the_environment_mask():
    env = MaskedEnv()
    agent = train_sb3(env, "maskable_ppo", 640, seed=0, algo_kwargs=FAST)
    assert env.violations == 0  # the training rollouts only ever sampled valid actions
    policy = agent.policy()
    result = evaluate_policy(env, policy, episodes=3, seed=9)
    assert env.violations == 0 and result["mean_return"] >= 0.0
    plain = MaskedEnv()
    train_sb3(plain, "ppo", 320, seed=0, algo_kwargs=FAST)
    assert plain.violations > 0  # an unmasked learner does hit invalid actions while exploring


def test_continuous_algorithms_act_inside_the_box():
    env = TrackEnv()
    for algo, kwargs in (("sac", OFF_POLICY), ("td3", OFF_POLICY), ("ppo", FAST), ("a2c", {})):
        agent = train_sb3(env, algo, 120, seed=1, algo_kwargs=kwargs)
        for obs in _observations(env, 8):
            action = agent.act(obs)
            assert isinstance(action, tuple) and len(action) == 1 and -1.0 <= action[0] <= 1.0
        assert env.action_space.contains(agent.act((0.3,), explore=True))
        with pytest.raises(ValueError, match="discrete"):
            agent.act((0.3,), (True,))


# ----------------------------------------------------------------------------- persistence
@pytest.mark.parametrize(
    ("algo", "env_factory", "kwargs", "normalize"),
    [
        ("ppo", _execution, FAST, True),
        ("dqn", MaskedEnv, OFF_POLICY, False),
        ("sac", TrackEnv, OFF_POLICY, True),
    ],
)
def test_json_round_trip_gives_identical_actions_and_resumes(
    algo, env_factory, kwargs, normalize, tmp_path
):
    env = env_factory()
    agent = train_sb3(env, algo, 128, seed=3, algo_kwargs=kwargs, normalize_obs=normalize)
    data = json.loads(json.dumps(agent.to_dict()))
    clone = Agent.from_dict(data)
    assert type(clone) is type(agent)
    for obs in _observations(env):
        assert clone.act(obs) == agent.act(obs)
    path = agent.save(tmp_path / "agent.json")
    assert [load_sb3(path).act(o) for o in _observations(env, 5)] == [
        agent.act(o) for o in _observations(env, 5)
    ]
    # the reloaded agent keeps training; frozen statistics only move while training
    before = clone.timesteps_done
    clone.train_timesteps(env, 64, seed=3)
    assert clone.timesteps_done > before


def test_frozen_observation_statistics_do_not_change_while_acting():
    env = _execution()
    agent = train_sb3(env, "ppo", 128, seed=1, algo_kwargs=FAST, normalize_obs=True)
    snapshot = json.dumps(agent.to_dict()["state"]["obs_rms"])
    evaluate_policy(_execution(), agent.policy(), episodes=2, seed=7)
    assert json.dumps(agent.to_dict()["state"]["obs_rms"]) == snapshot
    assert json.dumps(agent.to_dict()["state"]["obs_rms"]) != json.dumps(
        {"mean": [0.0] * 10, "var": [1.0] * 10, "count": 1e-4}
    )


def test_malformed_snapshots_are_rejected():
    agent = train_sb3(MaskedEnv(), "dqn", 100, seed=0, algo_kwargs=OFF_POLICY)
    data = agent.to_dict()
    bad = json.loads(json.dumps(data))
    bad["state"]["model_zip_b64"] = "not base64!!"
    with pytest.raises(ValueError, match="base64"):
        Agent.from_dict(bad)
    bad = json.loads(json.dumps(data))
    bad["state"]["sb3_version"] = 99
    with pytest.raises(ValueError, match="version"):
        Agent.from_dict(bad)
    bad = json.loads(json.dumps(data))
    bad["type"] = "sb3:nope"
    with pytest.raises(ValueError, match="unknown agent type"):
        Agent.from_dict(bad)


# ----------------------------------------------------------------------------- Agent.learn
def test_learn_runs_until_the_requested_number_of_episodes():
    env = MaskedEnv()
    agent = make_agent("sb3:ppo", env, algo_kwargs=FAST)
    seen: list[int] = []
    records = agent.learn(env, 6, seed=1, callback=lambda r: seen.append(r["episode"]))
    assert len(records) >= 6 and seen == list(range(len(records)))
    assert agent.episodes_done == len(records)
    assert all(r["steps"] == 10 and r["reward"] <= 10.0 for r in records)
    more = agent.learn(env, 3, seed=2)
    assert len(more) >= 3 and agent.episodes_done == len(records) + len(more)


def test_learn_finishes_the_episodes_when_they_outgrow_the_probe():
    # action 0 ends the episode at once, action 1 pays 1 and continues (up to 50 steps): the
    # agent learns to continue, so episodes grow far longer than the probe that sized the budget
    moves = [[[(1.0, 1, 0.0)], [(1.0, 0, 1.0)]], [[(1.0, 1, 0.0)], [(1.0, 1, 0.0)]]]
    env = FiniteMDP(moves, terminal={1}, start=[1.0, 0.0], horizon=50)
    agent = make_agent("sb3:dqn", env, seed=0)
    records = agent.learn(env, 100, seed=0)
    assert len(records) >= 100 and agent.episodes_done == len(records)


class _LongAfterProbe(Env):
    """The first episode (the step-budget probe) ends at once, later ones after 1000 steps."""

    id = "test/LongAfterProbe-v0"
    observation_space = Box.uniform(0.0, 1.0, 1)
    action_space = Discrete(2)
    observation_names = ("x",)
    action_names = ("a", "b")

    def __init__(self) -> None:
        self.episodes = self.t = 0

    def reset(self, seed=None, options=None):
        self.episodes, self.t = self.episodes + 1, 0
        return (0.0,), {}

    def step(self, action):
        self.t += 1
        return (0.0,), 0.0, self.episodes == 1 or self.t >= 1000, False, {}


def test_learn_refuses_episodes_longer_than_the_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sb3, "_MAX_PROBE_STEPS", 100)
    env = _LongAfterProbe()
    agent = make_agent("sb3:ppo", env, algo_kwargs=FAST)
    with pytest.raises(ValueError, match="TimeLimit"):
        agent.learn(env, 2, seed=0)
    assert agent.timesteps_done > 0  # what was trained before the error is counted


def test_invalid_use_raises_clear_errors():
    env = MaskedEnv()
    with pytest.raises(ValueError, match="untrained"):
        make_agent("sb3:ppo", env).act((0.0, 0.0))
    with pytest.raises(ValueError, match="Box action space"):
        make_agent("sb3:sac", env)
    with pytest.raises(ValueError, match="Discrete action space"):
        make_agent("sb3:dqn", TrackEnv())
    with pytest.raises(ValueError, match="algo_kwargs must not set"):
        make_agent("sb3:ppo", env, algo_kwargs={"seed": 3})
    with pytest.raises(ValueError, match="normalize_reward needs normalize_obs"):
        make_agent("sb3:ppo", env, normalize_reward=True)
    with pytest.raises(ValueError, match="JSON"):
        make_agent("sb3:ppo", env, policy_kwargs={"activation_fn": object()})
    with pytest.raises(ValueError, match="unknown algo"):
        train_sb3(env, "nope", 100)
    with pytest.raises(ValueError, match="config only applies"):
        train_sb3(env, "ppo", 100, config={})
    with pytest.raises(ValueError, match="total_timesteps"):
        train_sb3(env, "ppo", 0)
    agent = make_agent("sb3:ppo", env, algo_kwargs=FAST)
    with pytest.raises(ValueError, match="observation size"):
        agent.learn(TrackEnv(), 2, seed=0)


def test_missing_extra_gives_a_clear_error(monkeypatch):
    from vietquant.rl import sb3

    monkeypatch.setattr(sb3, "available", lambda algo=None: False)
    with pytest.raises(ValueError, match=r"\[drl\] extra"):
        make_agent("sb3:ppo", MaskedEnv())
    assert agent_names() == sorted(agent_names())  # still lists the pure-Python agents
    assert not set(SB3_AGENTS) & set(agent_names())
    config = {"env": {"id": "vietquant/Execution-v0"}, "agent": {"name": "sb3:ppo"}}
    with pytest.raises(LabConfigError, match=r"\[drl\] extra"):
        run_rl_experiment(config)


# ----------------------------------------------------------------------------- experiment runner
def test_run_rl_experiment_trains_and_evaluates_a_deep_agent():
    config = {
        "seed": 2,
        "env": {"id": "vietquant/Execution-v0", "config": {"quantity": 20, "horizon_s": 6}},
        "agent": {"name": "sb3:ppo", "params": {"algo_kwargs": FAST, "normalize_obs": True}},
        "train": {"episodes": 12, "eval_every": 6, "eval_episodes": 2},
        "evaluate": {"episodes": 4, "baselines": ["twap", "random"], "n_boot": 100},
    }
    experiment = run_rl_experiment(config)
    assert isinstance(experiment.agent, SB3Agent)
    assert experiment.summary["agent"]["name"] == "sb3:ppo"
    assert experiment.summary["agent"]["params"]["normalize_obs"] is True
    assert experiment.summary["train"]["episodes"] >= 12
    assert {"agent", "twap", "random"} <= set(experiment.summary["test"]["policies"])
    json.dumps(experiment.summary)
    # the stored agent round-trips through the normal agent JSON
    clone = Agent.from_dict(json.loads(json.dumps(experiment.agent.to_dict())))
    assert isinstance(clone, SB3Agent)


def test_agent_names_list_the_deep_agents_when_installed():
    names = agent_names()
    assert set(SB3_AGENTS) <= set(names) and "q_learning" in names


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm not installed")
def test_training_and_reload_survive_lightgbm_loaded_first():
    # LightGBM bundles its own OpenMP runtime; loaded before torch, multi-threaded LAPACK in the
    # policy's orthogonal init crashed the interpreter on macOS.  Run in a fresh process.
    import subprocess
    import sys

    code = (
        "import lightgbm\n"
        "from vietquant.rl import make\n"
        "from vietquant.rl.agents import Agent\n"
        "from vietquant.rl.sb3 import train_sb3\n"
        "agent = train_sb3(make('vietquant/Execution-v0'), 'maskable_ppo', 64, seed=1,\n"
        "                  algo_kwargs={'n_steps': 32, 'batch_size': 32, 'n_epochs': 1})\n"
        "Agent.from_dict(agent.to_dict())\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok")


# Everything except the missing-extra check needs the optional packages.
for _name in [n for n in list(globals()) if n.startswith("test_")]:
    if _name != "test_missing_extra_gives_a_clear_error":
        globals()[_name] = needs_drl(globals()[_name])
