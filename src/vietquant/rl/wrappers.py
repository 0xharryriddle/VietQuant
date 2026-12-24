"""Environment wrappers.  Each keeps the contract checked by :func:`vietquant.rl.core.check_env`.

Wrappers change one thing (episode length, observation scale, reward scale, action space) and
forward the rest.  They hold no randomness of their own; every wrapper is deterministic given
the wrapped environment's seed.  Stateful wrappers (``FrameStack``, ``NormalizeObservation``,
``RecordEpisode``) are reset by ``reset``; ``NormalizeObservation`` also restores its running
statistics on a *seeded* reset so that ``reset(seed=s)`` starts a reproducible sequence.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from vietquant.rl.core import Action, Env, Info, Observation, StepResult, Wrapper
from vietquant.rl.spaces import Box, Discrete
from vietquant.tables import Table


def _positive_int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


def _finite_float(name: str, value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0.0):
        raise ValueError(f"{name} must be a finite {'positive ' if positive else ''}number")
    return number


class TimeLimit(Wrapper):
    """Sets ``truncated`` once ``max_steps`` steps were taken in the episode.

    A step that is already ``terminated`` is left alone: terminal states are not truncations.
    """

    def __init__(self, env: Env, max_steps: int) -> None:
        super().__init__(env)
        self.max_steps = _positive_int("max_steps", max_steps)
        self._steps = 0

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        self._steps = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action: Action) -> StepResult:
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        if self._steps >= self.max_steps and not terminated:
            truncated = True
        return observation, reward, terminated, truncated, info


class FrameStack(Wrapper):
    """Concatenates the last ``k`` observations, newest first.

    The stacked observation is ``(o[t], o[t-1], ..., o[t-k+1])`` and the names are ``name``,
    ``name@t-1``, ...  At reset the single first observation fills all ``k`` slots, so no
    information from the future is invented and the size is constant.
    """

    def __init__(self, env: Env, k: int) -> None:
        super().__init__(env)
        self.k = _positive_int("k", k)
        space = env.observation_space
        self.observation_space = Box(space.low * self.k, space.high * self.k)
        self.observation_names = tuple(
            name if lag == 0 else f"{name}@t-{lag}"
            for lag in range(self.k)
            for name in env.observation_names
        )
        self._frames: deque[Observation] = deque(maxlen=self.k)

    def _stacked(self) -> Observation:
        return tuple(itertools.chain.from_iterable(self._frames))

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        observation, info = self.env.reset(seed=seed, options=options)
        self._frames.clear()
        self._frames.extend([observation] * self.k)
        return self._stacked(), info

    def step(self, action: Action) -> StepResult:
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._frames.appendleft(observation)
        return self._stacked(), reward, terminated, truncated, info


class NormalizeObservation(Wrapper):
    """Standardises observations with running mean and variance, then clips to ``±clip``.

    Causal by construction: the statistics used for the observation at time *t* come from
    observations up to and including *t* only (Welford's algorithm, population variance, a
    ``1e-8`` variance floor).  The first observation of an empty tracker maps to zero.

    * ``update=False`` (or :meth:`freeze`) stops learning the statistics: use it for evaluation.
    * :meth:`get_state` / :meth:`set_state` move statistics between environments, so train
      statistics can normalise a test environment: ``test.set_state(train.get_state());
      test.freeze()``.
    * A seeded ``reset(seed=s)`` restores the *baseline*: the statistics held at construction,
      at the last ``set_state`` or at the last ``freeze``, which keeps ``reset(seed=s)`` a
      reproducible start; unseeded resets keep accumulating.  ``freeze`` makes the statistics
      learned so far the baseline, so a frozen tracker keeps them through the seeded resets of
      ``evaluate_policy``, ``compare_policies`` and ``rollout``.  A frozen tracker with no data
      passes observations through (clipped).
    """

    def __init__(self, env: Env, clip: float = 10.0, update: bool = True) -> None:
        super().__init__(env)
        self.clip = _finite_float("clip", clip, positive=True)
        if not isinstance(update, bool):
            raise ValueError("update must be a bool")
        self.update = update
        size = env.observation_space.shape[0]
        self.observation_space = Box.uniform(-self.clip, self.clip, size)
        self._count = 0
        self._mean = [0.0] * size
        self._m2 = [0.0] * size
        self._baseline = self.get_state()

    # ------------------------------------------------------------------ statistics
    def freeze(self) -> None:
        """Stop updating the statistics and keep the current ones as the seeded-reset baseline."""
        self.update = False
        self._baseline = self.get_state()

    def unfreeze(self) -> None:
        """Resume updating the statistics."""
        self.update = True

    def get_state(self) -> dict[str, Any]:
        """JSON-ready running statistics: ``{"count", "mean", "m2"}``."""
        return {"count": self._count, "mean": list(self._mean), "m2": list(self._m2)}

    def set_state(self, state: Mapping[str, Any]) -> None:
        """Load statistics from :meth:`get_state`; they also become the seeded-reset baseline."""
        size = len(self._mean)
        try:
            count = state["count"]
            mean = [float(v) for v in state["mean"]]
            m2 = [float(v) for v in state["m2"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("state needs 'count', 'mean' and 'm2'") from exc
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("state count must be an int >= 0")
        if len(mean) != size or len(m2) != size:
            raise ValueError(f"state mean and m2 must have {size} entries")
        if not all(math.isfinite(v) for v in mean) or not all(
            math.isfinite(v) and v >= 0.0 for v in m2
        ):
            raise ValueError("state values must be finite and m2 non-negative")
        self._count, self._mean, self._m2 = count, mean, m2
        self._baseline = self.get_state()

    def _push(self, observation: Observation) -> None:
        self._count += 1
        for i, x in enumerate(observation):
            delta = x - self._mean[i]
            self._mean[i] += delta / self._count
            self._m2[i] += delta * (x - self._mean[i])

    def _normalize(self, observation: Observation) -> Observation:
        if self.update:
            self._push(observation)
        if self._count == 0:
            return tuple(min(max(x, -self.clip), self.clip) for x in observation)
        out = []
        for x, mean, m2 in zip(observation, self._mean, self._m2, strict=True):
            z = (x - mean) / math.sqrt(m2 / self._count + 1e-8)
            out.append(min(max(z, -self.clip), self.clip))
        return tuple(out)

    # ------------------------------------------------------------------ env API
    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        if seed is not None:
            base = self._baseline
            self._count, self._mean, self._m2 = base["count"], list(base["mean"]), list(base["m2"])
        observation, info = self.env.reset(seed=seed, options=options)
        return self._normalize(observation), info

    def step(self, action: Action) -> StepResult:
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._normalize(observation), reward, terminated, truncated, info


class ScaleReward(Wrapper):
    """Multiplies the reward by ``scale > 0``; ``info["reward_unscaled"]`` keeps the original."""

    def __init__(self, env: Env, scale: float) -> None:
        super().__init__(env)
        self.scale = _finite_float("scale", scale, positive=True)

    def step(self, action: Action) -> StepResult:
        observation, reward, terminated, truncated, info = self.env.step(action)
        return (
            observation,
            reward * self.scale,
            terminated,
            truncated,
            {**info, "reward_unscaled": reward},
        )


class ClipAction(Wrapper):
    """Clips a continuous action into the ``Box`` before the wrapped environment sees it.

    The action space is unchanged; the wrapper only makes out-of-range (for example Gaussian
    policy) actions safe.  Non-finite actions are rejected.
    """

    def __init__(self, env: Env) -> None:
        super().__init__(env)
        if not isinstance(env.action_space, Box):
            raise ValueError("ClipAction needs a Box action space")

    def step(self, action: Action) -> StepResult:
        values = list(action) if isinstance(action, Sequence) else None
        if values is None or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in values
        ):
            raise ValueError("action must be a sequence of finite numbers")
        space = self.env.action_space
        assert isinstance(space, Box)
        return self.env.step(space.clip(values))


class DiscretizeAction(Wrapper):
    """Turns a low-dimensional ``Box`` action into ``Discrete(bins ** dims)`` on a grid.

    Each dimension gets ``bins`` evenly spaced values from ``low`` to ``high`` (inclusive);
    action ``i`` is the ``i``-th grid point with the last dimension varying fastest.  The grid
    grows as ``bins ** dims``, so more than ``max_actions`` points raise ``ValueError``.
    Needs finite bounds.  ``grid`` lists the points.
    """

    def __init__(self, env: Env, bins: int, *, max_actions: int = 1024) -> None:
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, Box):
            raise ValueError("DiscretizeAction needs a Box action space")
        self.bins = _positive_int("bins", bins, 2)
        _positive_int("max_actions", max_actions)
        if not space.bounded:
            raise ValueError("DiscretizeAction needs a Box with finite bounds")
        dims = space.shape[0]
        if self.bins**dims > max_actions:
            raise ValueError(
                f"{self.bins} bins in {dims} dimensions give {self.bins**dims} actions, "
                f"more than max_actions={max_actions}"
            )
        axes = [
            [lo + (hi - lo) * j / (self.bins - 1) for j in range(self.bins)]
            for lo, hi in zip(space.low, space.high, strict=True)
        ]
        self.grid: tuple[tuple[float, ...], ...] = tuple(itertools.product(*axes))
        self.action_space = Discrete(len(self.grid))
        self.action_names = tuple(
            ",".join(f"{n}={v:g}" for n, v in zip(env.action_names, point, strict=True))
            for point in self.grid
        )

    def step(self, action: Action) -> StepResult:
        if not self.action_space.contains(action):
            raise ValueError(f"action must be an int in [0, {len(self.grid)})")
        assert isinstance(action, int)
        return self.env.step(self.grid[action])


class RecordEpisode(Wrapper):
    """Records every step into a :class:`~vietquant.tables.Table`.

    Columns of :meth:`table`: ``episode``, ``step``, ``obs_<name>`` (the observation the
    action was taken on), ``action`` (or ``action_0``...), ``reward``, ``cumulative_reward``,
    ``terminated``, ``truncated`` and ``info_<key>`` (``None`` where a step lacks the key).
    :attr:`episodes` holds one total per episode.  Memory grows with the number of recorded
    steps; call :meth:`clear` to drop them.
    """

    def __init__(self, env: Env) -> None:
        super().__init__(env)
        self._rows: list[dict[str, object]] = []
        self._info_keys: dict[str, None] = {}
        self._episodes: list[dict[str, Any]] = []
        self._observation: Observation | None = None
        self._open = False

    @property
    def episodes(self) -> list[dict[str, Any]]:
        """Per-episode ``{"episode", "reward", "steps", "terminated", "truncated"}``."""
        return [dict(e) for e in self._episodes]

    def clear(self) -> None:
        """Forget everything recorded so far."""
        self._rows.clear()
        self._info_keys.clear()
        self._episodes.clear()
        self._open = False

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        observation, info = self.env.reset(seed=seed, options=options)
        self._observation = observation
        self._open = False
        return observation, info

    def step(self, action: Action) -> StepResult:
        observation, reward, terminated, truncated, info = self.env.step(action)
        if not self._open:
            self._episodes.append(
                {
                    "episode": len(self._episodes),
                    "reward": 0.0,
                    "steps": 0,
                    "terminated": False,
                    "truncated": False,
                }
            )
            self._open = True
        episode = self._episodes[-1]
        episode["reward"] += reward
        episode["steps"] += 1
        episode["terminated"], episode["truncated"] = terminated, truncated
        row: dict[str, object] = {"episode": episode["episode"], "step": episode["steps"] - 1}
        for i, name in enumerate(self.observation_names):
            row[f"obs_{name}"] = None if self._observation is None else self._observation[i]
        if isinstance(self.action_space, Discrete):
            row["action"] = action
        else:
            assert isinstance(action, Sequence)
            for i, v in enumerate(action):
                row[f"action_{i}"] = float(v)
        row["reward"] = reward
        row["cumulative_reward"] = episode["reward"]
        row["terminated"], row["truncated"] = terminated, truncated
        for key, value in info.items():
            row[f"info_{key}"] = value
            self._info_keys[f"info_{key}"] = None
        self._rows.append(row)
        self._observation = observation
        if terminated or truncated:
            self._open = False
        return observation, reward, terminated, truncated, info

    def table(self) -> Table:
        """All recorded steps as a table (empty columns for an empty recording)."""
        base = ["episode", "step", *(f"obs_{n}" for n in self.observation_names)]
        if isinstance(self.action_space, Discrete):
            base.append("action")
        else:
            base.extend(f"action_{i}" for i in range(self.action_space.shape[0]))
        base.extend(["reward", "cumulative_reward", "terminated", "truncated"])
        names = [*base, *self._info_keys]
        return Table({n: [row.get(n) for row in self._rows] for n in names}, name="episode_record")
