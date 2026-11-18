"""Optional Gymnasium 1.3 adapter for hypothetical local quote episodes.

This module is optional: install the ``rl`` extra to import it. It does not
connect to a broker, feed or training provider and makes no market-fidelity claim.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from vietquant.market.profile import SimulationError
from vietquant.rl.market_making import OBSERVATION_BOUNDS, MarketMakingEnv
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
