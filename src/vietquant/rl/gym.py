"""Optional Gymnasium 1.3 adapter for hypothetical local quote episodes.

This module is optional: install the ``rl`` extra to import it. It does not
connect to a broker, feed or training provider and makes no market-fidelity claim.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np

from vietquant.market.profile import SimulationError
from vietquant.rl import spaces as vq_spaces
from vietquant.rl.core import Env, Wrapper
from vietquant.rl.market_making import OBSERVATION_BOUNDS, MarketMakingEnv
from vietquant.rl.registry import environments
from vietquant.rl.registry import make as make_env
from vietquant.sim.episode import QuoteTapeEnvironment


class QuoteGymEnv(gym.Env[np.ndarray, int]):
    """Wrap the exact-Decimal quote tape as float64 Gymnasium observations.

    Actions are 0 hold, 1 buy one configured quantity, 2 sell that quantity.
    An invalid, unaffordable, or profile-forbidden buy/sell is a hold, reported in
    info. Observations contain price, cash and position only; future quotes are
    never included. Float64 observations/rewards can round: exact accounting
    remains in ``info`` strings.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self._environment = QuoteTapeEnvironment(config)
        self.action_space = gym.spaces.Discrete(3)
        self.observation_space = gym.spaces.Box(
            low=np.zeros(3, dtype=np.float64),
            high=np.full(3, np.finfo(np.float64).max, dtype=np.float64),
            dtype=np.float64,
        )
        self._current: dict[str, str] | None = None

    @staticmethod
    def _vector(observation: dict[str, str]) -> np.ndarray:
        return np.asarray(
            [float(observation[key]) for key in ("price", "cash", "position")], dtype=np.float64
        )

    def _action_mask(self) -> np.ndarray:
        return np.asarray(self._environment.action_mask(), dtype=np.int8)

    def profile_warnings(self) -> list[str]:
        """Describe caller-declared or unchecked hypothetical fill constraints."""
        return self._environment.profile_warnings()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if options is not None and options != {}:
            raise ValueError("reset options are unsupported")
        snapshot = self._environment._snapshot_state()
        try:
            observation, _ = self._environment.reset()
            vector = self._vector(observation)
            mask = self._action_mask()
            output = (
                vector,
                {
                    "at": observation["at"],
                    "action_mask": mask,
                    "mode": "hypothetical_quotes",
                },
            )
            super().reset(seed=seed)
        except Exception:
            self._environment._restore_state(snapshot)
            raise
        self._current = observation
        return output

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._current is None:
            raise SimulationError("reset before stepping")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise SimulationError("action must be 0, 1 or 2")
        action_index = int(action)
        mask = self._action_mask()
        accepted = bool(mask[action_index])
        effective = ("hold", "buy", "sell")[action_index] if accepted else "hold"
        refusal = None
        if not accepted:
            _, refusal = self._environment.action_status(("hold", "buy", "sell")[action_index])
        snapshot = self._environment._snapshot_state()
        try:
            observation, reward, terminated, truncated, accounting = self._environment.step(
                effective
            )
            vector, reward_float, next_mask = (
                self._vector(observation),
                float(reward),
                self._action_mask(),
            )
            output = (
                vector,
                reward_float,
                terminated,
                truncated,
                {
                    **accounting,
                    "at": observation["at"],
                    "action_mask": next_mask,
                    "action_accepted": accepted,
                    "effective_action": effective,
                    "refusal": refusal,
                    "mode": "hypothetical_quotes",
                },
            )
        except Exception:
            self._environment._restore_state(snapshot)
            raise
        self._current = observation
        return output


class MarketMakingGymEnv(gym.Env[np.ndarray, int]):
    """Gymnasium wrapper over the stdlib ``MarketMakingEnv`` order-book simulator.

    Actions index ``action_table`` (0 is no quote); observations are the float64 vector named
    by ``observation_names``.  ``info["action_mask"]`` is an int8 vector hiding actions whose
    quoted side has no inventory capacity left.  The flow is synthetic: results say nothing
    about real markets.
    """

    metadata = {"render_modes": []}

    def __init__(self, environment: MarketMakingEnv) -> None:
        super().__init__()
        self._environment = environment
        self.action_space = gym.spaces.Discrete(environment.action_count)
        self.observation_space = gym.spaces.Box(
            low=np.asarray([low for low, _ in OBSERVATION_BOUNDS], dtype=np.float64),
            high=np.asarray([high for _, high in OBSERVATION_BOUNDS], dtype=np.float64),
            dtype=np.float64,
        )
        self._started = False

    def _mask(self) -> np.ndarray:
        return np.asarray(self._environment.action_mask(), dtype=np.int8)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if options is not None and options != {}:
            raise ValueError("reset options are unsupported")
        super().reset(seed=seed)
        observation, info = self._environment.reset(seed=seed)
        self._started = True
        return np.asarray(observation, dtype=np.float64), {**info, "action_mask": self._mask()}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self._started:
            raise SimulationError("reset before stepping")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise SimulationError("action out of range")
        observation, reward, terminated, truncated, info = self._environment.step(int(action))
        return (
            np.asarray(observation, dtype=np.float64),
            float(reward),
            terminated,
            truncated,
            {**info, "action_mask": self._mask()},
        )


# --------------------------------------------------------------------------------------
# Generic adapter: any ``vietquant.rl.Env`` as a ``gymnasium.Env``.
# --------------------------------------------------------------------------------------

_DTYPES = (np.float32, np.float64)


def _convert_space(space: vq_spaces.Discrete | vq_spaces.Box, dtype: Any) -> gym.Space[Any]:
    if isinstance(space, vq_spaces.Discrete):
        return gym.spaces.Discrete(space.n)
    return gym.spaces.Box(
        low=np.asarray(space.low, dtype=dtype),
        high=np.asarray(space.high, dtype=dtype),
        dtype=dtype,
    )


class GymnasiumEnv(gym.Env[np.ndarray, Any]):
    """Adapt a ``vietquant.rl.Env`` to Gymnasium with NumPy observations.

    ``Discrete`` becomes ``gymnasium.spaces.Discrete`` and ``Box`` becomes a ``Box`` of
    ``dtype`` (``float32`` or ``float64``) with infinite bounds kept.  Observations are
    clipped into the converted space, so float32 rounding at a bound never leaves it.
    Actions may be Python or NumPy ints (discrete) or 1-D arrays (continuous); anything
    outside the space raises ``ValueError``.  For discrete environments ``info["action_mask"]``
    is an ``int8`` vector and ``action_masks()`` returns the same mask as ``bool`` (the
    ``sb3-contrib`` ``MaskablePPO`` convention).  ``vq_env`` is the wrapped stdlib env.
    Environments are simulations: results say nothing about tradable performance.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        env: Env,
        *,
        dtype: type[np.floating[Any]] = np.float32,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(env, Env):
            raise ValueError("env must be a vietquant.rl.Env")
        if dtype not in _DTYPES:
            raise ValueError("dtype must be numpy.float32 or numpy.float64")
        if render_mode not in (None, "ansi"):
            raise ValueError("render_mode must be None or 'ansi'")
        self.vq_env = env
        self.dtype = dtype
        self.render_mode = render_mode
        self.observation_space = _convert_space(env.observation_space, dtype)
        self.action_space = _convert_space(env.action_space, dtype)
        self._discrete = isinstance(env.action_space, vq_spaces.Discrete)
        self._started = False
        self._mask: np.ndarray | None = None
        self._last_info: dict[str, Any] = {}

    @property
    def spec_id(self) -> str:
        return self.vq_env.unwrapped.id

    def _observation(self, observation: Sequence[float]) -> np.ndarray:
        space = self.observation_space
        array = np.asarray(observation, dtype=self.dtype)
        if array.shape != space.shape:
            raise ValueError(f"observation shape {array.shape} != {space.shape}")
        if np.isnan(array).any():
            raise ValueError("observation contains NaN")
        return np.clip(array, space.low, space.high)

    def _info(self, info: dict[str, Any]) -> dict[str, Any]:
        out = dict(info)
        if self._discrete:
            mask = self.vq_env.action_mask()
            n = self.vq_env.action_space.n  # type: ignore[union-attr]
            array = np.ones(n, dtype=np.int8) if mask is None else np.asarray(mask, dtype=np.int8)
            self._mask = array
            out["action_mask"] = array.copy()
        self._last_info = out
        return out

    def _convert_action(self, action: Any) -> int | tuple[float, ...]:
        if self._discrete:
            value = np.asarray(action)
            if value.shape != () or not np.issubdtype(value.dtype, np.integer):
                raise ValueError(f"discrete action must be an integer scalar, got {action!r}")
            index = int(value)
            if not self.action_space.contains(index):
                raise ValueError(f"action {index} outside {self.action_space}")
            return index
        value = np.asarray(action)
        if value.dtype == np.bool_ or not (
            np.issubdtype(value.dtype, np.floating) or np.issubdtype(value.dtype, np.integer)
        ):
            raise ValueError(f"continuous action must be numeric, got dtype {value.dtype}")
        value = value.astype(self.dtype)
        if value.shape != self.action_space.shape:
            raise ValueError(f"action shape {value.shape} != {self.action_space.shape}")
        if not np.isfinite(value).all() or not self.action_space.contains(value):
            raise ValueError(f"action {value.tolist()} outside the action space")
        # float32 rounding of the bounds may leave the stdlib float64 box by one ulp
        return self.vq_env.action_space.clip(value.tolist())  # type: ignore[union-attr]

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        observation, info = self.vq_env.reset(seed=seed, options=options)
        self._started = True
        return self._observation(observation), self._info(info)

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self._started:
            raise RuntimeError("call reset() before step()")
        converted = self._convert_action(action)
        observation, reward, terminated, truncated, info = self.vq_env.step(converted)
        return (
            self._observation(observation),
            float(reward),
            bool(terminated),
            bool(truncated),
            self._info(info),
        )

    def action_masks(self) -> np.ndarray:
        """Boolean mask of valid discrete actions now (``MaskablePPO`` convention)."""
        if not self._discrete:
            raise ValueError("action_masks() needs a discrete action space")
        if self._mask is None:
            raise RuntimeError("call reset() before action_masks()")
        return self._mask.astype(np.bool_)

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        parts = [
            f"{key}={value}"
            for key, value in self._last_info.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        ]
        return f"{self.spec_id} " + " ".join(parts)

    def close(self) -> None:
        self.vq_env.close()


def to_gymnasium(
    env_or_id: Env | str, config: Mapping[str, Any] | None = None, **kwargs: Any
) -> GymnasiumEnv:
    """Gymnasium env from a stdlib env or a registry id plus JSON-ready ``config``.

    ``kwargs`` (``dtype``, ``render_mode``) go to ``GymnasiumEnv``.
    """
    if isinstance(env_or_id, str):
        env = make_env(env_or_id, config)
    elif config is not None:
        raise ValueError("config only applies when building from an environment id")
    else:
        env = env_or_id
    return GymnasiumEnv(env, **kwargs)


class _FirstResetSeed(Wrapper):
    """Gives the first reset that comes without a seed the seed ``seed``."""

    def __init__(self, env: Env, seed: int) -> None:
        super().__init__(env)
        self._first: int | None = seed

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        if seed is None:
            seed = self._first
        self._first = None
        return self.env.reset(seed=seed, options=options)


def make_vec(
    env_id: str,
    num_envs: int,
    config: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> gym.vector.SyncVectorEnv:
    """``num_envs`` independent copies in a ``SyncVectorEnv``.

    ``reset(seed=s)`` seeds copy ``i`` with ``s + i``; a first ``reset()`` without a seed seeds
    copy ``i`` with the config's ``seed`` plus ``i`` (``i`` without a config seed), so the
    copies get different episode seeds.
    """
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
        raise ValueError("num_envs must be a positive int")
    base = (config or {}).get("seed")
    first = 0 if base is None else base
    return gym.vector.SyncVectorEnv(
        [
            lambda i=i: GymnasiumEnv(_FirstResetSeed(make_env(env_id, config), first + i), **kwargs)
            for i in range(num_envs)
        ]
    )


def register_envs() -> None:
    """Register every ``vietquant.rl`` id with Gymnasium (idempotent).

    Afterwards ``gymnasium.make("vietquant/Trading-v0", config={...})`` works.  Gymnasium 1.3
    has no plugin entry-point loading, so import this module first, or name it in the id:
    ``gymnasium.make("vietquant.rl.gym:vietquant/Trading-v0")``.
    """
    for env_id in environments.names():
        existing = gym.registry.get(env_id)
        if existing is not None and existing.entry_point == make_gymnasium_env:
            continue
        gym.register(id=env_id, entry_point=make_gymnasium_env, kwargs={"env_id": env_id})


def make_gymnasium_env(
    env_id: str, config: Mapping[str, Any] | None = None, **kwargs: Any
) -> GymnasiumEnv:
    """Entry point used by ``gymnasium.make``; see ``register_envs``."""
    return to_gymnasium(env_id, config, **kwargs)


register_envs()
