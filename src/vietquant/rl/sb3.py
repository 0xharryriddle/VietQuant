"""Deep RL for VietQuant environments with stable-baselines3 / sb3-contrib (``[drl]`` extra).

``train_sb3`` trains PPO, A2C, DQN, SAC, TD3 or MaskablePPO on any :class:`vietquant.rl.Env`
through :func:`vietquant.rl.gym.to_gymnasium` and returns an :class:`SB3Agent`, a regular
:class:`vietquant.rl.agents.Agent`: ``act``, ``policy()``, ``learn``, ``to_dict`` and
``Agent.from_dict`` work, so :func:`vietquant.rl.evaluate.compare_policies` and
:func:`vietquant.rl.experiment.run_rl_experiment` (agent names ``sb3:ppo``, ``sb3:a2c``,
``sb3:dqn``, ``sb3:sac``, ``sb3:td3``, ``sb3:maskable_ppo``) use it like the pure-Python agents.

Choices worth knowing:

* **Importing this module needs no extra**; torch, SB3 and NumPy load when an agent is built,
  trained or run, and a missing package raises ``ValueError`` naming the ``[drl]`` extra.
* **Action masks.**  ``sb3:maskable_ppo`` trains and acts with the environment's mask (the
  ``action_masks()`` of the Gymnasium adapter).  For the other discrete algorithms the mask is
  not seen during training (SB3 has no masking there; the environment decides what an invalid
  action does) but ``act`` never returns a masked action: it takes the best *allowed* action by
  policy logits (PPO/A2C) or Q-values (DQN).
* **Observation normalisation** (``normalize_obs``) uses SB3's ``VecNormalize`` while training;
  the running mean/variance are then frozen inside the agent and applied identically by ``act``.
  ``normalize_reward`` only affects training; reported episode returns are always the raw ones.
* **Persistence.**  ``to_dict`` embeds the SB3 ``.zip`` as base64 plus the frozen observation
  statistics, so the JSON snapshot is self-contained (a few hundred kB for small nets);
  ``save`` / ``load`` write and read that JSON.  A reloaded agent acts identically and can keep
  training (an off-policy replay buffer is not saved, so continued DQN/SAC/TD3 training starts
  with an empty one).
* **Determinism.**  Training runs on CPU with ``torch.use_deterministic_algorithms(True)``, one
  torch thread, a seeded policy, seeded environment and seeded NumPy/torch generators: equal
  config and seed give equal weights on one machine and library version.  Bit-equality across
  machines or library versions is not promised.  The single thread also avoids a crash on macOS
  when LightGBM's bundled OpenMP runtime was loaded before torch; the previous thread count is
  restored afterwards.
* ``Agent.learn(env, episodes, seed=...)`` trains until ``episodes`` episodes have finished
  (on-policy algorithms stop at the next rollout boundary, so the last, partial rollout is not
  used; off-policy ones within ``train_freq`` steps).  The step budget that drives SB3's
  schedules (DQN exploration, learning-rate decay) is ``episodes`` times the length of one
  probe episode played with random valid actions.

The environments are simulations: results say nothing about tradable performance.
"""

from __future__ import annotations

import base64
import importlib
import importlib.util
import io
import json
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from vietquant.distribution import extra_install_command
from vietquant.rl.agents import Agent, Record, _int
from vietquant.rl.core import Env
from vietquant.rl.spaces import Box, Discrete

__all__ = [
    "ALGOS",
    "SB3Agent",
    "available",
    "load_sb3",
    "train_sb3",
]

#: algorithm -> (module, class, action kinds)
ALGOS: dict[str, tuple[str, str, tuple[type, ...]]] = {
    "ppo": ("stable_baselines3", "PPO", (Discrete, Box)),
    "a2c": ("stable_baselines3", "A2C", (Discrete, Box)),
    "dqn": ("stable_baselines3", "DQN", (Discrete,)),
    "sac": ("stable_baselines3", "SAC", (Box,)),
    "td3": ("stable_baselines3", "TD3", (Box,)),
    "maskable_ppo": ("sb3_contrib", "MaskablePPO", (Discrete,)),
}
#: Small, fast defaults (override with ``algo_kwargs``); chosen for the tiny VietQuant envs.
_DEFAULTS: dict[str, dict[str, Any]] = {
    "ppo": {"n_steps": 128, "batch_size": 64, "n_epochs": 4},
    "maskable_ppo": {"n_steps": 128, "batch_size": 64, "n_epochs": 4},
    "a2c": {"n_steps": 16},
    "dqn": {
        "learning_starts": 200,
        "buffer_size": 50_000,
        "batch_size": 64,
        "train_freq": 4,
        "target_update_interval": 250,
        "exploration_fraction": 0.4,
    },
    "sac": {"learning_starts": 200, "buffer_size": 50_000, "batch_size": 64},
    "td3": {"learning_starts": 200, "buffer_size": 50_000, "batch_size": 64},
}
_RESERVED = {"policy", "env", "seed", "device", "verbose", "policy_kwargs", "tensorboard_log"}
_MAX_PROBE_STEPS = 100_000
_SNAPSHOT_VERSION = 1


def available(algo: str | None = None) -> bool:
    """Whether the packages for ``algo`` (any algorithm when ``None``) are installed."""
    needs = ["torch", "gymnasium", "numpy", "stable_baselines3"]
    if algo == "maskable_ppo":
        needs.append("sb3_contrib")
    elif algo is not None and algo not in ALGOS:
        return False
    return all(importlib.util.find_spec(name) is not None for name in needs)


def _require(algo: str) -> Any:
    """The SB3 algorithm class, or ``ValueError`` naming the missing extra."""
    if algo not in ALGOS:
        raise ValueError(f"unknown algo {algo!r}; choose from {sorted(ALGOS)}")
    if not available(algo):
        raise ValueError(
            f"deep-RL algorithm {algo!r} needs packages that are missing; "
            f"{extra_install_command('drl')}"
        )
    module, cls, _ = ALGOS[algo]
    return getattr(importlib.import_module(module), cls)


def _json_dict(name: str, value: object) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    out = dict(value)
    try:
        json.dumps(out)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must hold JSON values only (numbers, strings, lists)") from None
    return out


def _flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


class _Stop(Exception):
    """Raised from a callback at a safe boundary to end training after enough episodes."""


class SB3Agent(Agent):
    """One SB3 algorithm behind the VietQuant agent interface (see the module docstring).

    Subclasses (``sb3:ppo`` ...) fix ``algo``.  Parameters: ``policy_kwargs`` (JSON values,
    e.g. ``{"net_arch": [32, 32]}``), ``algo_kwargs`` (any SB3 constructor hyper-parameter, e.g.
    ``{"learning_rate": 3e-4, "gamma": 0.99}``), ``normalize_obs``, ``normalize_reward``.
    ``act`` needs a trained (or loaded) model.  ``last_records`` holds the records of the most
    recent training call.
    """

    algo: ClassVar[str] = ""

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        seed: int = 0,
        policy_kwargs: Mapping[str, Any] | None = None,
        algo_kwargs: Mapping[str, Any] | None = None,
        normalize_obs: bool = False,
        normalize_reward: bool = False,
    ) -> None:
        if not self.algo:
            raise ValueError("use a concrete subclass such as SB3PPO, or train_sb3()")
        _require(self.algo)
        self.action_kinds = ALGOS[self.algo][2]
        super().__init__(observation_space, action_space, bounds="observed", seed=seed)
        self.policy_kwargs = _json_dict("policy_kwargs", policy_kwargs)
        self.algo_kwargs = _json_dict("algo_kwargs", algo_kwargs)
        reserved = sorted(set(self.algo_kwargs) & _RESERVED)
        if reserved:
            raise ValueError(f"algo_kwargs must not set {reserved}; they are managed by the agent")
        self.normalize_obs = _flag("normalize_obs", normalize_obs)
        self.normalize_reward = _flag("normalize_reward", normalize_reward)
        if self.normalize_reward and not self.normalize_obs:
            raise ValueError("normalize_reward needs normalize_obs=True")
        self.timesteps_done = 0
        self.last_records: list[Record] = []
        self._model: Any = None
        self._rms: Any = None  # stable_baselines3 RunningMeanStd when normalising

    # ------------------------------------------------------------------ training
    def learn(
        self,
        env: Env,
        episodes: int,
        *,
        seed: int,
        callback: Callable[[Record], None] | None = None,
    ) -> list[Record]:
        """Train until ``episodes`` episodes finished; one record per episode.

        Records hold ``episode``, ``reward`` (raw undiscounted return), ``steps`` and
        ``timesteps`` (total steps trained so far).  ``callback`` runs as each episode ends,
        while training, so a validation inside it sees the current policy.
        """
        _int("episodes", episodes)
        _int("seed", seed, minimum=-(2**63))
        self._check_env(env)
        budget = max(1, episodes * _probe_length(env, seed))
        return self._train(env, seed, budget, episodes, callback)

    def train_timesteps(
        self,
        env: Env,
        total_timesteps: int,
        *,
        seed: int,
        callback: Callable[[Record], None] | None = None,
    ) -> list[Record]:
        """Train for ``total_timesteps`` environment steps (whole episodes are not enforced)."""
        _int("total_timesteps", total_timesteps)
        _int("seed", seed, minimum=-(2**63))
        self._check_env(env)
        return self._train(env, seed, total_timesteps, None, callback)

    def _train(
        self,
        env: Env,
        seed: int,
        total_timesteps: int,
        max_episodes: int | None,
        callback: Callable[[Record], None] | None,
    ) -> list[Record]:
        import torch
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        from vietquant.rl.gym import to_gymnasium

        algo_cls = _require(self.algo)
        records: list[Record] = []
        agent = self

        venv: Any = DummyVecEnv([lambda: to_gymnasium(env)])
        venv.seed(seed)
        vecnorm: Any = None
        if self.normalize_obs:
            gamma = float(self.algo_kwargs.get("gamma", 0.99))
            vecnorm = VecNormalize(
                venv, norm_obs=True, norm_reward=self.normalize_reward, gamma=gamma
            )
            if self._rms is not None:
                vecnorm.obs_rms = self._rms
            venv = vecnorm

        class _Collector(BaseCallback):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.total = 0.0
                self.steps = 0

            def _on_rollout_start(self) -> None:
                if max_episodes is not None and len(records) >= max_episodes:
                    raise _Stop

            def _on_step(self) -> bool:
                reward = (
                    float(vecnorm.get_original_reward()[0])
                    if vecnorm is not None
                    else float(self.locals["rewards"][0])
                )
                self.total += reward
                self.steps += 1
                done = bool(self.locals["dones"][0])
                if not done and max_episodes is not None and self.steps >= _MAX_PROBE_STEPS:
                    raise _endless()  # whole episodes were asked for, this one does not end
                if done:
                    record: Record = {
                        "episode": len(records),
                        "reward": self.total,
                        "steps": self.steps,
                        "timesteps": int(self.num_timesteps),
                    }
                    records.append(record)
                    agent.episodes_done += 1
                    self.total, self.steps = 0.0, 0
                    if callback is not None:
                        callback(record)
                return True

        previous = torch.are_deterministic_algorithms_enabled()
        previous_threads = torch.get_num_threads()
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        try:
            if self._model is None:
                kwargs = {**_DEFAULTS[self.algo], **self.algo_kwargs}
                self._model = algo_cls(
                    "MlpPolicy",
                    venv,
                    seed=seed,
                    device="cpu",
                    policy_kwargs=dict(self.policy_kwargs) or None,
                    verbose=0,
                    **kwargs,
                )
            else:
                self._model.set_env(venv)
                self._model._last_obs = None  # the old environment's observation is stale
                self._model.set_random_seed(seed)
            if vecnorm is not None:
                self._rms = vecnorm.obs_rms
            start = int(self._model.num_timesteps)
            collector = _Collector()
            try:
                # the step budget is an estimate from one probe episode: continue (the episode
                # in progress carries over) until the requested episodes have finished
                while True:
                    self._model.learn(
                        total_timesteps=total_timesteps,
                        callback=collector,
                        reset_num_timesteps=False,
                        progress_bar=False,
                    )
                    if max_episodes is None or len(records) >= max_episodes:
                        break
            except _Stop:
                pass
            finally:
                self.timesteps_done += int(self._model.num_timesteps) - start
        finally:
            torch.use_deterministic_algorithms(previous)
            torch.set_num_threads(previous_threads)
            if vecnorm is not None:
                vecnorm.training = False
        self.last_records = records
        return records

    # ------------------------------------------------------------------ acting
    def _need_model(self) -> Any:
        if self._model is None:
            raise ValueError(f"agent {self.name!r} is untrained: call learn() or train_sb3() first")
        return self._model

    def _prepare(self, observation: Sequence[float]) -> Any:
        import numpy as np

        space = self._need_model().observation_space
        raw = np.asarray(observation, dtype=np.float64)
        if raw.shape != space.shape:
            raise ValueError(f"observation must have {space.shape[0]} values")
        if not np.isfinite(raw).all():
            raise ValueError("observation values must be finite")
        obs = np.clip(raw.astype(np.float32), space.low, space.high)
        if self._rms is not None:
            obs = np.clip(
                (obs - self._rms.mean) / np.sqrt(self._rms.var + 1e-8), -10.0, 10.0
            ).astype(np.float32)
        return obs

    def _scores(self, obs: Any) -> Any:
        """Per-action preference (policy logits for PPO/A2C, Q-values for DQN)."""
        import torch

        policy = self._model.policy
        tensor, _ = policy.obs_to_tensor(obs)
        with torch.no_grad():
            if self.algo == "dqn":
                values = policy.q_net(tensor)
            else:
                values = policy.get_distribution(tensor).distribution.logits
        return values[0].double().cpu().numpy()

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        """Greedy action (``explore=False``); a masked action is never returned.

        ``explore=True`` samples: from the softmax of the allowed policy logits / Q-values for
        discrete actions (using the agent's seeded generator) and from the stochastic policy for
        continuous ones (SAC samples; PPO/A2C sample; TD3 stays deterministic).
        """
        import numpy as np

        model = self._need_model()
        obs = self._prepare(observation)
        space = self.action_space
        if isinstance(space, Box):
            if mask is not None:
                raise ValueError("action masks apply to discrete actions only")
            action, _ = model.predict(obs, deterministic=not explore)
            return space.clip([float(v) for v in np.asarray(action).reshape(-1)])
        allowed = None
        if mask is not None:
            if len(mask) != space.n:
                raise ValueError(f"mask must have {space.n} entries")
            allowed = np.asarray([bool(m) for m in mask], dtype=bool)
            if not allowed.any():
                raise ValueError("mask allows no action")
            if allowed.all():
                allowed = None
        if self.algo == "maskable_ppo":
            if explore:
                scores = self._scores(obs)
                return self._sample(scores, allowed)
            action, _ = model.predict(obs, deterministic=True, action_masks=allowed)
            return int(action)
        if allowed is None and not explore:
            action, _ = model.predict(obs, deterministic=True)
            return int(action)
        scores = self._scores(obs)
        if explore:
            return self._sample(scores, allowed)
        scores = np.where(allowed, scores, -np.inf)
        return int(np.argmax(scores))

    def _sample(self, scores: Any, allowed: Any) -> int:
        import numpy as np

        if allowed is not None:
            scores = np.where(allowed, scores, -np.inf)
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        draw, acc = self._rng.random(), 0.0
        pick = int(np.flatnonzero(weights > 0)[-1])
        for index, weight in enumerate(weights):
            acc += float(weight)
            if weight > 0 and draw < acc:
                pick = index
                break
        return pick

    # ------------------------------------------------------------------ persistence
    def _params(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "policy_kwargs": self.policy_kwargs,
            "algo_kwargs": self.algo_kwargs,
            "normalize_obs": self.normalize_obs,
            "normalize_reward": self.normalize_reward,
        }

    def _state(self) -> dict[str, Any]:
        model = None
        if self._model is not None:
            buffer = io.BytesIO()
            self._model.save(buffer)
            model = base64.b64encode(buffer.getvalue()).decode("ascii")
        rms = None
        if self._rms is not None:
            rms = {
                "mean": [float(v) for v in self._rms.mean],
                "var": [float(v) for v in self._rms.var],
                "count": float(self._rms.count),
            }
        return {
            "sb3_version": _SNAPSHOT_VERSION,
            "model_zip_b64": model,
            "obs_rms": rms,
            "timesteps_done": self.timesteps_done,
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        import numpy as np

        if state["sb3_version"] != _SNAPSHOT_VERSION:
            raise ValueError(f"unsupported sb3 snapshot version {state['sb3_version']!r}")
        self.timesteps_done = _int("timesteps_done", state["timesteps_done"], 0)
        encoded = state["model_zip_b64"]
        if encoded is not None:
            algo_cls = _require(self.algo)
            try:
                raw = base64.b64decode(encoded, validate=True)
            except ValueError:
                raise ValueError("model_zip_b64 is not valid base64") from None
            import torch

            previous_threads = torch.get_num_threads()
            torch.set_num_threads(1)  # policy construction calls LAPACK; see "Determinism"
            try:
                self._model = algo_cls.load(io.BytesIO(raw), device="cpu")
            finally:
                torch.set_num_threads(previous_threads)
        rms = state["obs_rms"]
        if rms is not None:
            from stable_baselines3.common.running_mean_std import RunningMeanStd

            mean = np.asarray(rms["mean"], dtype=np.float64)
            var = np.asarray(rms["var"], dtype=np.float64)
            if mean.shape != var.shape or mean.shape != self.observation_space.shape:
                raise ValueError("obs_rms does not match the observation space")
            self._rms = RunningMeanStd(shape=mean.shape)
            self._rms.mean, self._rms.var, self._rms.count = mean, var, float(rms["count"])

    def save(self, path: str | Path) -> Path:
        """Write ``to_dict()`` as JSON; read it back with :func:`load_sb3`."""
        target = Path(path)
        target.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return target


def _probe_length(env: Env, seed: int) -> int:
    """Steps of one random-valid-action episode (``reset(seed)``); sizes the step budget."""
    rng = random.Random(seed)
    env.reset(seed=seed)
    steps = 0
    while steps < _MAX_PROBE_STEPS:
        space = env.action_space
        if isinstance(space, Discrete):
            action: Any = space.sample(rng, env.action_mask())
        elif space.bounded:
            action = space.sample(rng)
        else:
            action = tuple(rng.gauss(0.0, 1.0) for _ in range(space.shape[0]))
        _, _, terminated, truncated, _ = env.step(action)
        steps += 1
        if terminated or truncated:
            return steps
    raise _endless()


def _endless() -> ValueError:
    return ValueError(
        f"an episode did not end within {_MAX_PROBE_STEPS} steps; wrap the environment in TimeLimit"
    )


class SB3PPO(SB3Agent):
    """Proximal policy optimisation (``sb3:ppo``)."""

    name = "sb3:ppo"
    algo = "ppo"


class SB3A2C(SB3Agent):
    """Advantage actor-critic (``sb3:a2c``)."""

    name = "sb3:a2c"
    algo = "a2c"


class SB3DQN(SB3Agent):
    """Deep Q-network (``sb3:dqn``); discrete actions."""

    name = "sb3:dqn"
    algo = "dqn"


class SB3SAC(SB3Agent):
    """Soft actor-critic (``sb3:sac``); continuous actions with finite bounds."""

    name = "sb3:sac"
    algo = "sac"


class SB3TD3(SB3Agent):
    """Twin delayed DDPG (``sb3:td3``); continuous actions with finite bounds."""

    name = "sb3:td3"
    algo = "td3"


class SB3MaskablePPO(SB3Agent):
    """PPO with invalid-action masking from sb3-contrib (``sb3:maskable_ppo``)."""

    name = "sb3:maskable_ppo"
    algo = "maskable_ppo"


AGENT_CLASSES: dict[str, type[SB3Agent]] = {
    cls.name: cls for cls in (SB3PPO, SB3A2C, SB3DQN, SB3SAC, SB3TD3, SB3MaskablePPO)
}


def train_sb3(
    env_id_or_env: Env | str,
    algo: str = "ppo",
    total_timesteps: int = 10_000,
    *,
    config: Mapping[str, Any] | None = None,
    policy_kwargs: Mapping[str, Any] | None = None,
    algo_kwargs: Mapping[str, Any] | None = None,
    seed: int = 0,
    normalize_obs: bool = False,
    normalize_reward: bool = False,
) -> SB3Agent:
    """Train ``algo`` for ``total_timesteps`` steps and return the :class:`SB3Agent`.

    ``env_id_or_env`` is a registry id (``"vietquant/Execution-v0"``, with optional JSON-ready
    ``config``) or a ``vietquant.rl.Env`` (or its Gymnasium adapter).  ``algo`` is one of
    :data:`ALGOS` (a ``"sb3:"`` prefix is accepted).  Episodes must end on their own.  The
    training records are in ``agent.last_records``.
    """
    from vietquant.rl.gym import GymnasiumEnv
    from vietquant.rl.registry import make

    name = algo.removeprefix("sb3:") if isinstance(algo, str) else algo
    if name not in ALGOS:
        raise ValueError(f"unknown algo {algo!r}; choose from {sorted(ALGOS)}")
    if isinstance(env_id_or_env, str):
        env = make(env_id_or_env, config)
    else:
        if config is not None:
            raise ValueError("config only applies when building from an environment id")
        env = env_id_or_env.vq_env if isinstance(env_id_or_env, GymnasiumEnv) else env_id_or_env
    if not isinstance(env, Env):
        raise ValueError("env_id_or_env must be a registry id or a vietquant.rl.Env")
    agent = AGENT_CLASSES[f"sb3:{name}"](
        env.observation_space,
        env.action_space,
        seed=seed,
        policy_kwargs=policy_kwargs,
        algo_kwargs=algo_kwargs,
        normalize_obs=normalize_obs,
        normalize_reward=normalize_reward,
    )
    agent.train_timesteps(env, total_timesteps, seed=seed)
    return agent


def load_sb3(path: str | Path) -> SB3Agent:
    """Read an agent written by :meth:`SB3Agent.save`."""
    agent = Agent.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    if not isinstance(agent, SB3Agent):
        raise ValueError("file does not hold an sb3 agent")
    return agent
