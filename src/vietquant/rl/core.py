"""The environment contract shared by every VietQuant RL environment.

It is the Gymnasium ``reset``/``step`` API on plain Python values, so environments run with
no dependency: observations are tuples of floats, discrete actions are ints and continuous
actions are sequences of floats.  ``vietquant.rl.gym.GymnasiumEnv`` adapts any ``Env`` to
``gymnasium.Env`` with NumPy arrays.

Contract every environment keeps:

* **Causal.**  The observation returned at step *t* uses only information available at the
  decision time of *t*.  The action taken on it is executed afterwards (next bar or next
  decision interval), never at a price the agent has already seen.
* **Deterministic.**  ``reset(seed=s)`` starts episode 0 of a reproducible sequence;
  later ``reset()`` calls without a seed advance to episodes 1, 2, ... of that sequence.
  Equal seeds and equal actions give equal trajectories.
* **Honest accounting.**  ``info`` reports costs and the quantities needed to recompute the
  reward, with JSON-ready values (``float``, ``int``, ``str``, ``bool`` or ``None``).
* ``terminated`` means the episode reached a terminal state of the task (data exhausted,
  horizon reached, ruin); ``truncated`` means an outside limit cut it short.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any, ClassVar

from vietquant.rl.spaces import Box, Discrete

Observation = tuple[float, ...]
Action = int | Sequence[float]
Info = dict[str, Any]
StepResult = tuple[Observation, float, bool, bool, Info]

#: While :mod:`vietquant.rl.experiment` runs an experiment, the bars and files its environments
#: read (the inputs of its data fingerprint), each once in the order first read; ``None``
#: outside an experiment.
_READ: ContextVar[dict[object, object] | None] = ContextVar("vietquant_rl_read", default=None)


def _note_read(*inputs: object) -> None:
    """Record what an environment read (``MarketData`` or a file ``Path``) for the experiment
    that is running; outside an experiment this does nothing."""
    read = _READ.get()
    if read is not None:
        for item in inputs:  # a runtime env reads its files again at every reset
            read.setdefault(item if isinstance(item, Path) else id(item), item)


class Env:
    """Base class.  Subclasses set the attributes below and implement ``reset`` and ``step``."""

    #: Registry id, for example ``"vietquant/Trading-v0"``.
    id: ClassVar[str] = ""

    observation_space: Box
    action_space: Discrete | Box
    #: One name per observation component.
    observation_names: tuple[str, ...]
    #: One label per discrete action, or per dimension of a continuous action.
    action_names: tuple[str, ...]

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        raise NotImplementedError

    def step(self, action: Action) -> StepResult:
        raise NotImplementedError

    def action_mask(self) -> tuple[bool, ...] | None:
        """For discrete actions: which ones are valid now.  ``None`` means all of them."""
        return None

    def close(self) -> None:
        """Release resources.  The built-in environments hold none."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Env:
        """Build the environment from a JSON-ready mapping (see each environment's docs)."""
        raise NotImplementedError

    @property
    def unwrapped(self) -> Env:
        return self

    def describe(self) -> dict[str, Any]:
        """A JSON-ready description of the spaces, for reports and UIs."""
        space = self.action_space
        action: dict[str, Any]
        if isinstance(space, Discrete):
            action = {"type": "discrete", "n": space.n, "names": list(self.action_names)}
        else:
            action = {
                "type": "box",
                "low": _finite(space.low),
                "high": _finite(space.high),
                "names": list(self.action_names),
            }
        return {
            "id": self.unwrapped.id,
            "observation": {
                "size": self.observation_space.shape[0],
                "names": list(self.observation_names),
            },
            "action": action,
        }


def _finite(values: Sequence[float]) -> list[float | None]:
    return [v if v not in (float("inf"), float("-inf")) else None for v in values]


class Wrapper(Env):
    """Forwards everything to ``env``; subclasses override what they change."""

    def __init__(self, env: Env) -> None:
        self.env = env
        self.observation_space = env.observation_space
        self.action_space = env.action_space
        self.observation_names = env.observation_names
        self.action_names = env.action_names

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Action) -> StepResult:
        return self.env.step(action)

    def action_mask(self) -> tuple[bool, ...] | None:
        return self.env.action_mask()

    def close(self) -> None:
        self.env.close()

    @property
    def unwrapped(self) -> Env:
        return self.env.unwrapped


def check_env(env: Env, *, seed: int = 0, steps: int = 200) -> None:
    """Assert that ``env`` keeps the contract: spaces, determinism and value types.

    Runs two episodes of up to ``steps`` random valid actions from the same seed and raises
    ``AssertionError`` naming the first violation.
    """
    import math
    import random

    if not isinstance(env.observation_space, Box):
        raise AssertionError("observation_space must be a Box")
    if not isinstance(env.action_space, (Discrete, Box)):
        raise AssertionError("action_space must be Discrete or Box")
    size = env.observation_space.shape[0]
    if len(env.observation_names) != size:
        raise AssertionError("observation_names must name every observation component")
    expected = (
        env.action_space.n if isinstance(env.action_space, Discrete) else env.action_space.shape[0]
    )
    if len(env.action_names) != expected:
        raise AssertionError("action_names must label every action or action dimension")

    def check_observation(observation: object, where: str) -> None:
        if not isinstance(observation, tuple) or len(observation) != size:
            raise AssertionError(f"{where}: observation must be a tuple of {size} floats")
        if not all(isinstance(v, float) and math.isfinite(v) for v in observation):
            raise AssertionError(f"{where}: observation values must be finite floats")
        if not env.observation_space.contains(observation):
            raise AssertionError(f"{where}: observation outside observation_space")

    def check_info(info: object, where: str) -> None:
        if not isinstance(info, dict):
            raise AssertionError(f"{where}: info must be a dict")
        for key, value in info.items():
            if not isinstance(key, str) or not (
                value is None or isinstance(value, (bool, int, float, str))
            ):
                raise AssertionError(f"{where}: info[{key!r}] is not a JSON scalar")

    def episode() -> list[tuple[Any, ...]]:
        rng = random.Random(seed)
        observation, info = env.reset(seed=seed)
        check_observation(observation, "reset")
        check_info(info, "reset")
        trace: list[tuple[Any, ...]] = [(observation,)]
        for index in range(steps):
            space = env.action_space
            if isinstance(space, Discrete):
                mask = env.action_mask()
                if mask is not None and (len(mask) != space.n or not any(mask)):
                    raise AssertionError("action_mask must have n entries and allow an action")
                action: Action = space.sample(rng, mask)
            else:
                if env.action_mask() is not None:
                    raise AssertionError("action_mask applies to discrete actions only")
                action = space.sample(rng)
            result = env.step(action)
            if not isinstance(result, tuple) or len(result) != 5:
                raise AssertionError("step must return a 5-tuple")
            observation, reward, terminated, truncated, info = result
            where = f"step {index}"
            check_observation(observation, where)
            check_info(info, where)
            if not isinstance(reward, float) or not math.isfinite(reward):
                raise AssertionError(f"{where}: reward must be a finite float")
            if not isinstance(terminated, bool) or not isinstance(truncated, bool):
                raise AssertionError(f"{where}: terminated and truncated must be bool")
            trace.append((observation, reward, terminated, truncated))
            if terminated or truncated:
                break
        return trace

    if episode() != episode():
        raise AssertionError("two episodes from the same seed and actions differ")
