"""Small reference learners in pure Python, with one interface.

These are teaching-sized implementations for the VietQuant environments: tabular and linear
value learning, a linear policy gradient and the cross-entropy method.  They are not
replacements for deep-RL libraries; for those, adapt an environment with
``vietquant.rl.gym`` and train it with Gymnasium-compatible code.  Expect them to learn
low-dimensional problems (a handful of features, thousands of episodes), not to find a robust
trading edge by themselves.

Interface shared by every agent:

* ``agent.act(observation, mask=None, *, explore=False)`` -> an ``int`` (discrete) or a tuple
  of floats (``Box``).  ``mask`` is the environment's ``action_mask()``; a masked action is
  never returned.  ``explore=True`` uses the exploration rule of the algorithm.
* ``agent.learn(env, episodes, *, seed, callback=None)`` -> one ``dict`` per episode with
  ``episode``, ``reward`` (undiscounted return), ``steps`` and algorithm diagnostics.  The
  agent's randomness is re-seeded from ``seed`` and the environment is reset with
  ``reset(seed=seed)`` and then ``reset()``, so equal agent state and seed give equal runs.
  ``learn`` can be called again to continue training.  Environments must end episodes on
  their own (wrap them in :class:`~vietquant.rl.wrappers.TimeLimit` if needed).
* ``agent.policy()`` -> greedy ``policy(observation, info=None)`` for the evaluators; the mask
  is read from ``info["action_mask"]`` (see :mod:`vietquant.rl.evaluate`).
* ``agent.to_dict()`` / ``Agent.from_dict(data)`` -> JSON round trip of parameters, learned
  state and random-number state, so a reloaded agent acts and keeps learning identically.

Observations are scaled to ``[-1, 1]`` per dimension from ``bounds``: the observation space
(default, must be finite), explicit ``[(low, high), ...]``, or ``"observed"``, which runs
``calibration`` random-action episodes on the first ``learn`` (or an explicit ``calibrate``)
to take the min/max seen.  Values outside the bounds are clipped.  The bounds are fixed once
set, so tabular states and features do not drift while learning.
"""

from __future__ import annotations

import importlib
import inspect
import itertools
import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from vietquant.distribution import extra_install_command
from vietquant.plugins import PluginError, Registry, lazy
from vietquant.rl.core import Env
from vietquant.rl.spaces import Box, Discrete

Record = dict[str, Any]
Policy = Callable[..., Any]
_FORMAT_VERSION = 1
_MAX_FEATURES = 20_000


# ---------------------------------------------------------------------------- validation
def _int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


def _num(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    open_low: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (number <= minimum if open_low else number < minimum):
        raise ValueError(f"{name} must be {'>' if open_low else '>='} {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _check_mask(mask: Sequence[bool] | None, n: int) -> Sequence[bool] | None:
    if mask is None:
        return None
    if len(mask) != n:
        raise ValueError(f"mask must have {n} entries")
    if not any(mask):
        raise ValueError("mask allows no action")
    return mask


def _argmax(values: Sequence[float], mask: Sequence[bool] | None, rng: random.Random | None) -> int:
    """Index of the largest allowed value; ties go to the lowest index, or random with ``rng``."""
    best = -math.inf
    ties: list[int] = []
    for i, v in enumerate(values):
        if mask is not None and not mask[i]:
            continue
        if not ties or v > best:
            best, ties = v, [i]
        elif v == best:
            ties.append(i)
    if len(ties) == 1 or rng is None:
        return ties[0]
    return ties[rng.randrange(len(ties))]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _space_to_dict(space: Discrete | Box) -> dict[str, Any]:
    if isinstance(space, Discrete):
        return {"type": "discrete", "n": space.n}
    return {
        "type": "box",
        "low": [None if v == -math.inf else v for v in space.low],
        "high": [None if v == math.inf else v for v in space.high],
    }


def _space_from_dict(data: Mapping[str, Any]) -> Discrete | Box:
    try:
        if data["type"] == "discrete":
            return Discrete(data["n"])
        if data["type"] == "box":
            low = [-math.inf if v is None else v for v in data["low"]]
            high = [math.inf if v is None else v for v in data["high"]]
            return Box(tuple(low), tuple(high))
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed space in agent data") from exc
    raise ValueError(f"unknown space type {data.get('type')!r}")


def _rng_to_list(rng: random.Random) -> list[Any]:
    version, internal, gauss = rng.getstate()
    return [version, list(internal), gauss]


def _rng_from_list(data: Sequence[Any]) -> random.Random:
    rng = random.Random()
    try:
        rng.setstate((data[0], tuple(data[1]), data[2]))
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError("malformed random state in agent data") from exc
    return rng


# ---------------------------------------------------------------------------- base class
class Agent:
    """Base class: spaces, observation scaling, persistence and the ``learn`` loop."""

    #: Registry name, also the ``"type"`` in :meth:`to_dict`.
    name: ClassVar[str] = ""
    #: Action space classes the algorithm supports.
    action_kinds: ClassVar[tuple[type, ...]] = (Discrete,)

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        bounds: Sequence[Sequence[float]] | str | None = None,
        calibration: int = 10,
        seed: int = 0,
    ) -> None:
        if not isinstance(observation_space, Box):
            raise ValueError("observation_space must be a Box")
        if not isinstance(action_space, self.action_kinds):
            kinds = " or ".join(k.__name__ for k in self.action_kinds)
            raise ValueError(
                f"agent {self.name!r} needs a {kinds} action space, got "
                f"{type(action_space).__name__}; see AGENTS for the other agents"
            )
        self.observation_space = observation_space
        self.action_space = action_space
        self.seed = _int("seed", seed, minimum=-(2**63))
        self.calibration = _int("calibration", calibration)
        self.episodes_done = 0
        self._rng = random.Random(self.seed)
        size = observation_space.shape[0]
        self._low: list[float] | None
        self._high: list[float] | None
        self._bounds: Any
        if bounds is None:
            if not observation_space.bounded:
                raise ValueError(
                    "bounds: the observation space is unbounded; pass bounds=[(low, high), ...] "
                    "or bounds='observed'"
                )
            self._low, self._high = list(observation_space.low), list(observation_space.high)
            self._bounds = None
        elif isinstance(bounds, str):
            if bounds != "observed":
                raise ValueError("bounds must be None, 'observed' or a list of (low, high)")
            self._low = self._high = None
            self._bounds = "observed"
        else:
            pairs = [tuple(p) for p in bounds]
            if len(pairs) != size or any(len(p) != 2 for p in pairs):
                raise ValueError(f"bounds must have {size} (low, high) pairs")
            if not all(math.isfinite(lo) and math.isfinite(hi) and lo <= hi for lo, hi in pairs):
                raise ValueError("bounds must be finite with low <= high")
            self._low = [float(lo) for lo, _ in pairs]
            self._high = [float(hi) for _, hi in pairs]
            self._bounds = [[lo, hi] for lo, hi in zip(self._low, self._high, strict=True)]
        if isinstance(action_space, Box):
            self._mid = [
                (lo + hi) / 2.0 if math.isfinite(lo) and math.isfinite(hi) else 0.0
                for lo, hi in zip(action_space.low, action_space.high, strict=True)
            ]
            self._half = [
                (hi - lo) / 2.0 if math.isfinite(lo) and math.isfinite(hi) else 1.0
                for lo, hi in zip(action_space.low, action_space.high, strict=True)
            ]

    # ------------------------------------------------------------------ observations
    def _scaled(self, observation: Sequence[float]) -> list[float]:
        """The observation mapped to ``[-1, 1]`` per dimension (clipped)."""
        if self._low is None or self._high is None:
            raise ValueError("bounds='observed' needs calibrate(env) or learn() first")
        if len(observation) != len(self._low):
            raise ValueError(f"observation must have {len(self._low)} values")
        out = []
        for x, lo, hi in zip(observation, self._low, self._high, strict=True):
            if not math.isfinite(x):
                raise ValueError("observation values must be finite")
            u = 0.0 if hi == lo else 2.0 * (x - lo) / (hi - lo) - 1.0
            out.append(min(max(u, -1.0), 1.0))
        return out

    def calibrate(self, env: Env, *, seed: int = 0) -> None:
        """Set ``bounds='observed'`` from ``calibration`` random-action episodes of ``env``."""
        if self._bounds != "observed":
            raise ValueError("calibrate needs bounds='observed'")
        self._check_env(env)
        rng = random.Random(seed)
        size = self.observation_space.shape[0]
        low, high = [math.inf] * size, [-math.inf] * size
        for episode in range(self.calibration):
            observation, _ = env.reset(seed=seed) if episode == 0 else env.reset()
            done = False
            while True:
                for i, x in enumerate(observation):
                    low[i], high[i] = min(low[i], x), max(high[i], x)
                if done:
                    break
                action = self._random_action(env.action_mask(), rng)
                observation, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
        self._low, self._high = low, high

    # ------------------------------------------------------------------ actions
    def _random_action(self, mask: Sequence[bool] | None, rng: random.Random) -> Any:
        space = self.action_space
        if isinstance(space, Discrete):
            return space.sample(rng, mask)
        return tuple(
            rng.uniform(lo, hi) if math.isfinite(lo) and math.isfinite(hi) else rng.gauss(0.0, 1.0)
            for lo, hi in zip(space.low, space.high, strict=True)
        )

    def _unit_to_action(self, unit: Sequence[float]) -> tuple[float, ...]:
        """Map a policy output in unit coordinates (``[-1, 1]`` = the box) to an action."""
        assert isinstance(self.action_space, Box)
        return self.action_space.clip(
            [m + h * u for m, h, u in zip(self._mid, self._half, unit, strict=True)]
        )

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        raise NotImplementedError

    def policy(self) -> Policy:
        """Greedy ``policy(observation, info=None)``; ``info["action_mask"]`` is the mask.

        The callable refers to the live agent, so it follows further training.
        """

        def policy(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
            mask = None if info is None else info.get("action_mask")
            return self.act(observation, mask, explore=False)

        return policy

    # ------------------------------------------------------------------ learning
    def _check_env(self, env: Env) -> None:
        if env.observation_space.shape != self.observation_space.shape:
            raise ValueError("env observation size differs from the agent's")
        mine, theirs = self.action_space, env.action_space
        if type(mine) is not type(theirs) or (
            mine != theirs if isinstance(mine, Discrete) else mine.shape != theirs.shape  # type: ignore[union-attr]
        ):
            raise ValueError("env action space differs from the agent's")

    def _check_episodes(self, episodes: int) -> None:
        """Hook for algorithms that need ``episodes`` to have a special form."""

    def learn(
        self,
        env: Env,
        episodes: int,
        *,
        seed: int,
        callback: Callable[[Record], None] | None = None,
    ) -> list[Record]:
        """Train for ``episodes`` episodes; returns one record per episode."""
        _int("episodes", episodes)
        _int("seed", seed, minimum=-(2**63))
        self._check_env(env)
        self._check_episodes(episodes)
        if self._low is None:
            self.calibrate(env, seed=seed)
        self._rng = random.Random(seed)
        return self._learn(env, episodes, seed, callback)

    def _learn(
        self, env: Env, episodes: int, seed: int, callback: Callable[[Record], None] | None
    ) -> list[Record]:
        records: list[Record] = []
        for index in range(episodes):
            observation, _ = env.reset(seed=seed) if index == 0 else env.reset()
            reward, steps, extra = self._train_episode(env, observation)
            self.episodes_done += 1
            record = {"episode": index, "reward": reward, "steps": steps, **extra}
            records.append(record)
            if callback is not None:
                callback(record)
        return records

    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        raise NotImplementedError

    # ------------------------------------------------------------------ persistence
    def _params(self) -> dict[str, Any]:
        return {"bounds": self._bounds, "calibration": self.calibration, "seed": self.seed}

    def _state(self) -> dict[str, Any]:
        return {}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        return None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready snapshot: constructor parameters, learned state and random state."""
        return {
            "type": self.name,
            "version": _FORMAT_VERSION,
            "observation_space": _space_to_dict(self.observation_space),
            "action_space": _space_to_dict(self.action_space),
            "params": self._params(),
            "state": {
                "low": self._low,
                "high": self._high,
                "episodes_done": self.episodes_done,
                "rng": _rng_to_list(self._rng),
                **self._state(),
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Agent:
        """Rebuild an agent saved with :meth:`to_dict` (also from parsed JSON)."""
        try:
            kind, version = data["type"], data["version"]
            params, state = dict(data["params"]), data["state"]
            obs_space = _space_from_dict(data["observation_space"])
            act_space = _space_from_dict(data["action_space"])
        except (KeyError, TypeError) as exc:
            raise ValueError("malformed agent data") from exc
        if version != _FORMAT_VERSION:
            raise ValueError(f"unsupported agent data version {version!r}")
        if not isinstance(kind, str) or kind not in agents.known():
            raise ValueError(f"unknown agent type {kind!r}; choose from {agents.names()}")
        target = agent_class(kind)
        if cls is not Agent and cls is not target:
            raise ValueError(f"data holds a {kind!r} agent, not {cls.name!r}")
        if not isinstance(obs_space, Box):
            raise ValueError("observation space must be a box")
        agent = target(obs_space, act_space, **params)
        try:
            agent.episodes_done = _int("episodes_done", state["episodes_done"], 0)
            agent._rng = _rng_from_list(state["rng"])
            if state["low"] is not None:
                agent._low = [float(v) for v in state["low"]]
                agent._high = [float(v) for v in state["high"]]
            agent._load_state(state)
        except (KeyError, TypeError) as exc:
            raise ValueError("malformed agent state") from exc
        return agent


# ---------------------------------------------------------------------------- features
class _FeatureAgent(Agent):
    """Adds polynomial features of the scaled observation: ``[1, u, u_i*u_j, ...]``."""

    def _set_degree(self, degree: int) -> None:
        self.degree = _int("degree", degree)
        size = self.observation_space.shape[0]
        self._terms = [
            combo
            for d in range(2, self.degree + 1)
            for combo in itertools.combinations_with_replacement(range(size), d)
        ]
        self.n_features = 1 + size + len(self._terms)
        if self.n_features > _MAX_FEATURES:
            raise ValueError(f"degree={degree} gives {self.n_features} features; lower degree")

    def _phi(self, observation: Sequence[float]) -> list[float]:
        u = self._scaled(observation)
        phi = [1.0, *u]
        for combo in self._terms:
            p = 1.0
            for i in combo:
                p *= u[i]
            phi.append(p)
        return phi


# ---------------------------------------------------------------------------- random
class RandomAgent(Agent):
    """Uniform random actions (respecting masks); the baseline every learner must beat.

    ``act`` ignores ``explore`` and ``learn`` only plays episodes (nothing is learned).
    Works with discrete and with ``Box`` actions; unbounded box dimensions use ``N(0, 1)``.
    """

    name = "random"
    action_kinds = (Discrete, Box)

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        if isinstance(self.action_space, Discrete):
            _check_mask(mask, self.action_space.n)
        return self._random_action(mask, self._rng)

    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        total, steps = 0.0, 0
        while True:
            action = self._random_action(env.action_mask(), self._rng)
            _, reward, terminated, truncated, _ = env.step(action)
            total, steps = total + reward, steps + 1
            if terminated or truncated:
                return total, steps, {}


# ---------------------------------------------------------------------------- value based
class _ValueAgent(_FeatureAgent):
    """Shared epsilon-greedy TD loop for tabular and linear action values.

    Update for a transition ``(s, a, r, s')`` with ``delta = r + gamma * target(s') - Q(s, a)``:
    ``target`` is ``max_a' Q(s', a')`` over allowed actions (Q-learning) or ``Q(s', a')`` for
    the next action actually chosen (SARSA).  A ``terminated`` step bootstraps from 0; a
    ``truncated`` one still bootstraps, since the task did not end.  Epsilon decays per
    episode: ``max(epsilon_end, epsilon_start * epsilon_decay ** episodes_done)``.
    """

    on_policy: ClassVar[bool] = False

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.99,
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.alpha = _num("alpha", alpha, minimum=0.0, maximum=1.0, open_low=True)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        self.epsilon_start = _num("epsilon_start", epsilon_start, minimum=0.0, maximum=1.0)
        self.epsilon_end = _num("epsilon_end", epsilon_end, minimum=0.0, maximum=1.0)
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("epsilon_end must be <= epsilon_start")
        self.epsilon_decay = _num(
            "epsilon_decay", epsilon_decay, minimum=0.0, maximum=1.0, open_low=True
        )
        assert isinstance(action_space, Discrete)
        self._n = action_space.n

    @property
    def epsilon(self) -> float:
        """Current exploration rate."""
        return max(self.epsilon_end, self.epsilon_start * self.epsilon_decay**self.episodes_done)

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay": self.epsilon_decay,
        }

    # hooks -----------------------------------------------------------------
    def _key(self, observation: Sequence[float]) -> Any:
        raise NotImplementedError

    def _qvalues(self, key: Any) -> Sequence[float]:
        raise NotImplementedError

    def _apply(self, key: Any, action: int, delta: float) -> None:
        raise NotImplementedError

    # ----------------------------------------------------------------------
    def _choose(self, key: Any, mask: Sequence[bool] | None, explore: bool) -> int:
        values = self._qvalues(key)
        if explore:
            if self._rng.random() < self.epsilon:
                return Discrete(self._n).sample(self._rng, mask)
            return _argmax(values, mask, self._rng)
        return _argmax(values, mask, None)

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> int:
        return self._choose(self._key(observation), _check_mask(mask, self._n), explore)

    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        epsilon = self.epsilon
        key = self._key(observation)
        action = self._choose(key, _check_mask(env.action_mask(), self._n), True)
        total, steps, td_sum = 0.0, 0, 0.0
        while True:
            next_obs, reward, terminated, truncated, _ = env.step(action)
            total, steps = total + reward, steps + 1
            next_key = self._key(next_obs)
            next_action: int | None = None
            bootstrap = 0.0
            if not terminated:
                mask = _check_mask(env.action_mask(), self._n)
                if self.on_policy:
                    next_action = self._choose(next_key, mask, True)
                    bootstrap = self._qvalues(next_key)[next_action]
                else:
                    values = self._qvalues(next_key)
                    bootstrap = values[_argmax(values, mask, None)]
            delta = reward + self.gamma * bootstrap - self._qvalues(key)[action]
            self._apply(key, action, delta)
            td_sum += abs(delta)
            if terminated or truncated:
                break
            if next_action is None:
                next_action = self._choose(next_key, _check_mask(env.action_mask(), self._n), True)
            key, action = next_key, next_action
        return total, steps, {"epsilon": epsilon, "mean_abs_td": td_sum / steps}


class QLearningAgent(_ValueAgent):
    """Tabular Q-learning over uniformly binned observations (discrete actions).

    State = tuple of per-dimension bin indices (``bins`` is an int or one int per dimension)
    of the observation scaled by ``bounds``.  Update:
    ``Q(s, a) += alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))`` with ``Q`` initialised to
    ``initial_q`` (optimistic values encourage exploration); epsilon-greedy behaviour with
    per-episode decay; greedy ties go to the lowest action index, exploration ties are random.
    Limits: the table grows as ``bins ** dims`` and generalises only within a bin, so use it
    for a few coarse features.
    """

    name = "q_learning"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        bins: int | Sequence[int] = 10,
        initial_q: float = 0.0,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        size = observation_space.shape[0]
        if isinstance(bins, int):  # a bool too: _int rejects it by name
            self._bins = [_int("bins", bins)] * size
        else:
            self._bins = [_int("bins", b) for b in bins]
            if len(self._bins) != size:
                raise ValueError(f"bins must have {size} entries")
        self.initial_q = _num("initial_q", initial_q)
        self._q: dict[tuple[int, ...], list[float]] = {}
        self._default = [self.initial_q] * self._n

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "bins": list(self._bins), "initial_q": self.initial_q}

    def _key(self, observation: Sequence[float]) -> tuple[int, ...]:
        return tuple(
            min(b - 1, int((u + 1.0) / 2.0 * b))
            for u, b in zip(self._scaled(observation), self._bins, strict=True)
        )

    def _qvalues(self, key: tuple[int, ...]) -> Sequence[float]:
        return self._q.get(key, self._default)

    def _apply(self, key: tuple[int, ...], action: int, delta: float) -> None:
        self._q.setdefault(key, list(self._default))[action] += self.alpha * delta

    @property
    def table_size(self) -> int:
        """Number of visited states."""
        return len(self._q)

    def _state(self) -> dict[str, Any]:
        return {"q": [[list(k), list(v)] for k, v in sorted(self._q.items())]}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._q = {tuple(int(i) for i in k): [float(x) for x in v] for k, v in state["q"]}
        if any(len(v) != self._n for v in self._q.values()):
            raise ValueError("malformed agent state: Q rows must have one value per action")


class SarsaAgent(QLearningAgent):
    """Tabular SARSA: :class:`QLearningAgent` with the on-policy target ``Q(s', a')``.

    ``a'`` is the epsilon-greedy action that is then actually taken, so the learned values
    account for exploration (more cautious near costly states).
    """

    name = "sarsa"
    on_policy = True


class LinearQAgent(_ValueAgent):
    """Semi-gradient Q-learning with a linear action-value function (discrete actions).

    ``Q(s, a) = w_a . phi(s)`` with ``phi = [1, u, polynomial terms of u]`` up to ``degree``
    over the scaled observation ``u``.  Update (normalised LMS, stable for ``alpha <= 1``):
    ``w_a += alpha * delta * phi / (phi . phi)`` where ``delta`` is the Q-learning TD error.
    Limits: linear in the chosen features, no convergence guarantee off-policy; pick
    ``degree`` 2-3 for curved value functions and keep the observation small.
    """

    name = "linear_q"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        degree: int = 1,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self._set_degree(degree)
        self._w = [[0.0] * self.n_features for _ in range(self._n)]

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "degree": self.degree}

    def _key(self, observation: Sequence[float]) -> list[float]:
        return self._phi(observation)

    def _qvalues(self, key: list[float]) -> list[float]:
        return [_dot(row, key) for row in self._w]

    def _apply(self, key: list[float], action: int, delta: float) -> None:
        step = self.alpha * delta / _dot(key, key)
        row = self._w[action]
        for j, x in enumerate(key):
            row[j] += step * x

    def _state(self) -> dict[str, Any]:
        return {"w": [list(row) for row in self._w]}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        w = [[float(x) for x in row] for row in state["w"]]
        if len(w) != self._n or any(len(row) != self.n_features for row in w):
            raise ValueError("malformed agent state: weight shape does not match the agent")
        self._w = w


# ---------------------------------------------------------------------------- policy gradient
class ReinforceAgent(_FeatureAgent):
    """REINFORCE with a learned baseline and a linear policy.

    Features ``phi`` as in :class:`LinearQAgent`.  *Discrete*: ``pi(a|s) = softmax(W phi)``
    over allowed actions.  *Box*: Gaussian ``N(mu, sigma^2)`` in unit coordinates
    (``[-1, 1]`` spans the box, so ``sigma`` is relative to the half range) with
    ``mu = W phi`` and a state-independent, learned ``log sigma`` per dimension; samples are
    clipped to the box only when sent to the environment.  After each episode, with discounted
    returns ``G_t`` and baseline ``V(s) = v . phi``, the advantage is ``A_t = G_t - V(s_t)``;
    parameters move by ``alpha * mean_t(A_t / scale * grad log pi(a_t|s_t))`` where ``scale``
    is a running RMS of the advantages (so ``alpha`` does not depend on the reward units), and
    ``v`` takes an NLMS step of size ``alpha_value`` toward ``G_t``.  For the Gaussian mean the
    gradient is multiplied by ``sigma^2`` (its Fisher information), i.e. the step uses
    ``(a - mu) * A`` so it stays bounded as ``sigma`` shrinks.  ``act(explore=False)`` is the
    mode (argmax / mean).  Limits: high variance, one update per episode, linear in the
    features.
    """

    name = "reinforce"
    action_kinds = (Discrete, Box)

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        alpha: float = 0.1,
        alpha_value: float = 0.1,
        gamma: float = 0.99,
        degree: int = 1,
        init_std: float = 0.5,
        min_std: float = 0.05,
        max_std: float = 2.0,
        learn_std: bool = True,
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.alpha = _num("alpha", alpha, minimum=0.0, open_low=True)
        self.alpha_value = _num("alpha_value", alpha_value, minimum=0.0, maximum=1.0, open_low=True)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        self.min_std = _num("min_std", min_std, minimum=0.0, open_low=True)
        self.max_std = _num("max_std", max_std, minimum=self.min_std)
        self.init_std = _num("init_std", init_std, minimum=self.min_std, maximum=self.max_std)
        if not isinstance(learn_std, bool):
            raise ValueError("learn_std must be a bool")
        self.learn_std = learn_std
        self._set_degree(degree)
        rows = action_space.n if isinstance(action_space, Discrete) else action_space.shape[0]
        self._w = [[0.0] * self.n_features for _ in range(rows)]
        self._log_std = [math.log(self.init_std)] * rows
        self._v = [0.0] * self.n_features
        self._adv_ms: float | None = None

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "alpha": self.alpha,
            "alpha_value": self.alpha_value,
            "gamma": self.gamma,
            "degree": self.degree,
            "init_std": self.init_std,
            "min_std": self.min_std,
            "max_std": self.max_std,
            "learn_std": self.learn_std,
        }

    def _state(self) -> dict[str, Any]:
        return {
            "w": [list(r) for r in self._w],
            "log_std": list(self._log_std),
            "v": list(self._v),
            "adv_ms": self._adv_ms,
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        w = [[float(x) for x in row] for row in state["w"]]
        v = [float(x) for x in state["v"]]
        log_std = [float(x) for x in state["log_std"]]
        if (
            len(w) != len(self._w)
            or any(len(r) != self.n_features for r in w)
            or len(v) != self.n_features
            or len(log_std) != len(w)
        ):
            raise ValueError("malformed agent state: shapes do not match the agent")
        self._w, self._v, self._log_std = w, v, log_std
        self._adv_ms = None if state["adv_ms"] is None else float(state["adv_ms"])

    # policy ----------------------------------------------------------------
    def _probs(self, phi: Sequence[float], mask: Sequence[bool] | None) -> list[float]:
        z = [_dot(row, phi) for row in self._w]
        top = max(v for i, v in enumerate(z) if mask is None or mask[i])
        e = [math.exp(v - top) if mask is None or mask[i] else 0.0 for i, v in enumerate(z)]
        total = sum(e)
        return [x / total for x in e]

    def _sample(self, probs: Sequence[float]) -> int:
        u = self._rng.random()
        last = 0
        acc = 0.0
        for i, p in enumerate(probs):
            if p > 0.0:
                last = i
                acc += p
                if u < acc:
                    return i
        return last

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        phi = self._phi(observation)
        if isinstance(self.action_space, Discrete):
            mask = _check_mask(mask, self.action_space.n)
            if explore:
                return self._sample(self._probs(phi, mask))
            return _argmax([_dot(row, phi) for row in self._w], mask, None)
        mean = [_dot(row, phi) for row in self._w]
        if explore:
            mean = [
                m + math.exp(s) * self._rng.gauss(0.0, 1.0)
                for m, s in zip(mean, self._log_std, strict=True)
            ]
        return self._unit_to_action(mean)

    # training --------------------------------------------------------------
    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        discrete = isinstance(self.action_space, Discrete)
        trajectory: list[tuple[list[float], Any, Any]] = []
        rewards: list[float] = []
        while True:
            phi = self._phi(observation)
            if discrete:
                mask = _check_mask(env.action_mask(), len(self._w))
                probs = self._probs(phi, mask)
                choice = self._sample(probs)
                trajectory.append((phi, choice, probs))
                action: Any = choice
            else:
                stds = [math.exp(s) for s in self._log_std]
                mean = [_dot(row, phi) for row in self._w]
                unit = [m + s * self._rng.gauss(0.0, 1.0) for m, s in zip(mean, stds, strict=True)]
                trajectory.append((phi, unit, (mean, stds)))
                action = self._unit_to_action(unit)
            observation, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            if terminated or truncated:
                break
        returns = [0.0] * len(rewards)
        running = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            running = rewards[t] + self.gamma * running
            returns[t] = running
        advantages = [
            g - _dot(self._v, phi) for g, (phi, _, _) in zip(returns, trajectory, strict=True)
        ]
        mean_sq = sum(a * a for a in advantages) / len(advantages)
        self._adv_ms = mean_sq if self._adv_ms is None else 0.9 * self._adv_ms + 0.1 * mean_sq
        scale = math.sqrt(self._adv_ms) + 1e-8
        steps = len(rewards)
        gain = self.alpha / (scale * steps)
        diagnostic = 0.0
        w_grad = [[0.0] * self.n_features for _ in self._w]
        std_grad = [0.0] * len(self._w)
        for adv, (phi, taken, dist) in zip(advantages, trajectory, strict=True):
            if discrete:
                probs = dist
                diagnostic -= sum(p * math.log(p) for p in probs if p > 0.0) / steps
                for i, p in enumerate(probs):
                    g = ((1.0 if i == taken else 0.0) - p) * adv
                    if g:
                        row = w_grad[i]
                        for j, x in enumerate(phi):
                            row[j] += g * x
            else:
                mean, stds = dist
                diagnostic += sum(stds) / len(stds) / steps
                for i, (a, m, s) in enumerate(zip(taken, mean, stds, strict=True)):
                    g = (a - m) * adv
                    row = w_grad[i]
                    for j, x in enumerate(phi):
                        row[j] += g * x
                    std_grad[i] += (((a - m) / s) ** 2 - 1.0) * adv
        for row, grad in zip(self._w, w_grad, strict=True):
            for j, g in enumerate(grad):
                row[j] += gain * g
        if not discrete and self.learn_std:
            lo, hi = math.log(self.min_std), math.log(self.max_std)
            self._log_std = [
                min(max(s + gain * g, lo), hi) for s, g in zip(self._log_std, std_grad, strict=True)
            ]
        for g, (phi, _, _) in zip(returns, trajectory, strict=True):
            step = self.alpha_value * (g - _dot(self._v, phi)) / _dot(phi, phi)
            for j, x in enumerate(phi):
                self._v[j] += step * x
        key = "entropy" if discrete else "mean_std"
        return sum(rewards), steps, {key: diagnostic}


# ---------------------------------------------------------------------------- CEM
class CEMAgent(_FeatureAgent):
    """Cross-entropy method over the weights of a linear policy (derivative-free).

    The policy is ``argmax_a (W phi)_a`` over allowed actions (discrete) or
    ``clip(W phi, -1, 1)`` in unit coordinates mapped onto the box (continuous).  Each
    generation draws ``population - 1`` weight vectors from a diagonal Gaussian around the
    current mean (the mean itself is candidate 0), scores each as its mean return over
    ``rollouts_per_candidate`` episodes, and refits mean and standard deviation to the
    ``elite_fraction`` best (plus ``noise_floor`` on the std).  All candidates face the same
    episode seeds within a generation (common random numbers) so differences are due to the
    weights.  One episode record is produced per rollout, with ``generation`` and
    ``candidate``; the last record of a generation also carries ``generation_mean`` and
    ``elite_mean``.  ``episodes`` must be a multiple of ``population * rollouts_per_candidate``.
    Limits: scores are noisy on stochastic tasks (raise ``rollouts_per_candidate``) and cost
    ``population`` episodes per update; the acting policy is the distribution mean.
    """

    name = "cem"
    action_kinds = (Discrete, Box)

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        population: int = 24,
        elite_fraction: float = 0.25,
        rollouts_per_candidate: int = 1,
        init_std: float = 1.0,
        noise_floor: float = 0.02,
        degree: int = 1,
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.population = _int("population", population, 4)
        self.elite_fraction = _num(
            "elite_fraction", elite_fraction, minimum=0.0, maximum=1.0, open_low=True
        )
        self.rollouts_per_candidate = _int("rollouts_per_candidate", rollouts_per_candidate)
        self.init_std = _num("init_std", init_std, minimum=0.0, open_low=True)
        self.noise_floor = _num("noise_floor", noise_floor, minimum=0.0)
        self._set_degree(degree)
        self._rows = action_space.n if isinstance(action_space, Discrete) else action_space.shape[0]
        size = self._rows * self.n_features
        self._mean = [0.0] * size
        self._std = [self.init_std] * size
        self.generations_done = 0

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "population": self.population,
            "elite_fraction": self.elite_fraction,
            "rollouts_per_candidate": self.rollouts_per_candidate,
            "init_std": self.init_std,
            "noise_floor": self.noise_floor,
            "degree": self.degree,
        }

    def _state(self) -> dict[str, Any]:
        return {
            "mean": list(self._mean),
            "std": list(self._std),
            "generations_done": self.generations_done,
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        mean = [float(x) for x in state["mean"]]
        std = [float(x) for x in state["std"]]
        if len(mean) != len(self._mean) or len(std) != len(self._std):
            raise ValueError("malformed agent state: shapes do not match the agent")
        self._mean, self._std = mean, std
        self.generations_done = _int("generations_done", state["generations_done"], 0)

    def _act_with(
        self, theta: Sequence[float], observation: Sequence[float], mask: Sequence[bool] | None
    ) -> Any:
        phi = self._phi(observation)
        f = self.n_features
        values = [_dot(theta[r * f : (r + 1) * f], phi) for r in range(self._rows)]
        if isinstance(self.action_space, Discrete):
            return _argmax(values, _check_mask(mask, self.action_space.n), None)
        return self._unit_to_action([min(max(v, -1.0), 1.0) for v in values])

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        return self._act_with(self._mean, observation, mask)

    def _check_episodes(self, episodes: int) -> None:
        per_generation = self.population * self.rollouts_per_candidate
        if episodes % per_generation:
            raise ValueError(
                f"episodes must be a multiple of population * rollouts_per_candidate "
                f"({per_generation})"
            )

    def _rollout(self, env: Env, theta: Sequence[float], seed: int) -> tuple[float, int]:
        observation, _ = env.reset(seed=seed)
        total, steps = 0.0, 0
        while True:
            action = self._act_with(theta, observation, env.action_mask())
            observation, reward, terminated, truncated, _ = env.step(action)
            total, steps = total + reward, steps + 1
            if terminated or truncated:
                return total, steps

    def _learn(
        self, env: Env, episodes: int, seed: int, callback: Callable[[Record], None] | None
    ) -> list[Record]:
        records: list[Record] = []
        rollouts = self.rollouts_per_candidate
        n_elite = max(2, round(self.elite_fraction * self.population))
        for local in range(episodes // (self.population * rollouts)):
            candidates = [list(self._mean)] + [
                [
                    m + s * self._rng.gauss(0.0, 1.0)
                    for m, s in zip(self._mean, self._std, strict=True)
                ]
                for _ in range(self.population - 1)
            ]
            scores: list[float] = []
            generation_records: list[Record] = []
            for index, theta in enumerate(candidates):
                total = 0.0
                for r in range(rollouts):
                    reward, steps = self._rollout(env, theta, seed + local * rollouts + r)
                    total += reward
                    generation_records.append(
                        {
                            "episode": len(records) + len(generation_records),
                            "reward": reward,
                            "steps": steps,
                            "generation": self.generations_done,
                            "candidate": index,
                        }
                    )
                    self.episodes_done += 1
                scores.append(total / rollouts)
            order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
            elite = [candidates[i] for i in order[:n_elite]]
            for d in range(len(self._mean)):
                values = [c[d] for c in elite]
                mean = sum(values) / n_elite
                var = sum((v - mean) ** 2 for v in values) / n_elite
                self._mean[d] = mean
                self._std[d] = math.sqrt(var) + self.noise_floor
            generation_records[-1]["generation_mean"] = sum(scores) / len(scores)
            generation_records[-1]["elite_mean"] = sum(scores[i] for i in order[:n_elite]) / n_elite
            self.generations_done += 1
            for record in generation_records:
                records.append(record)
                if callback is not None:
                    callback(record)
        return records


# ---------------------------------------------------------------------------- registry
AGENTS: dict[str, type[Agent]] = {
    "random": RandomAgent,
    "q_learning": QLearningAgent,
    "sarsa": SarsaAgent,
    "linear_q": LinearQAgent,
    "reinforce": ReinforceAgent,
    "cem": CEMAgent,
}

#: Pure-Python agents defined in sibling modules (which import this one), resolved on first use.
EXTRA_AGENTS: dict[str, str] = {
    # policy gradient with a learned baseline/critic
    "a2c": "vietquant.rl.policy_gradient:A2CAgent",
    "ppo": "vietquant.rl.policy_gradient:PPOAgent",
    # risk-sensitive
    "cvar_pg": "vietquant.rl.risk_agents:CVaRPolicyGradientAgent",
    "mean_variance_pg": "vietquant.rl.risk_agents:MeanVariancePolicyGradientAgent",
    "exp_utility_q": "vietquant.rl.risk_agents:ExponentialUtilityQAgent",
    # model-based
    "dyna_q": "vietquant.rl.model_based:DynaQAgent",
    "lg_mpc": "vietquant.rl.model_based:LinearGaussianMPCAgent",
    # bandits (contextual and non-stationary)
    "bandit_epsilon_greedy": "vietquant.rl.bandits:EpsilonGreedyBandit",
    "bandit_ucb1": "vietquant.rl.bandits:UCB1Bandit",
    "bandit_discounted_ucb": "vietquant.rl.bandits:DiscountedUCBBandit",
    "bandit_sliding_window_ucb": "vietquant.rl.bandits:SlidingWindowUCBBandit",
    "bandit_exp3": "vietquant.rl.bandits:Exp3Bandit",
    "bandit_linucb": "vietquant.rl.bandits:LinUCBBandit",
    "bandit_linear_thompson": "vietquant.rl.bandits:LinearThompsonBandit",
    # offline RL from logged transitions
    "fitted_q": "vietquant.rl.offline:FittedQAgent",
    "cql": "vietquant.rl.offline:CQLAgent",
    "behaviour_cloning": "vietquant.rl.offline:BehaviourCloningAgent",
}

#: Deep-RL agents (``vietquant.rl.sb3`` / ``sb3_extra``, ``[drl]`` extra).  They are resolved
#: lazily and kept out of ``AGENTS`` so that listing and importing this module never loads torch.
SB3_AGENTS = (
    "sb3:a2c",
    "sb3:ars",
    "sb3:dqn",
    "sb3:maskable_ppo",
    "sb3:ppo",
    "sb3:qrdqn",
    "sb3:recurrent_ppo",
    "sb3:sac",
    "sb3:td3",
    "sb3:tqc",
    "sb3:trpo",
)
_SB3_CONTRIB = frozenset({"sb3:ars", "sb3:qrdqn", "sb3:recurrent_ppo", "sb3:tqc", "sb3:trpo"})

#: PyTorch agents written here (``[drl]`` extra): the DQN family and deep offline RL.
TORCH_AGENTS: dict[str, str] = {
    **{
        f"torch:{n}": "vietquant.rl.torch_agents"
        for n in (
            "dqn", "double_dqn", "dueling_dqn", "nstep_dqn", "per_dqn", "c51", "qrdqn",
            "rainbow_lite",
        )
    },
    **{f"torch:{n}": "vietquant.rl.offline_torch" for n in ("fqi", "cql", "bc", "bcq", "iql")},
}  # fmt: skip


def _is_agent(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Agent)


_BUILTINS: dict[str, Any] = {**AGENTS, **{n: lazy(t) for n, t in EXTRA_AGENTS.items()}}


def _builtins() -> dict[str, Any]:
    return _BUILTINS


#: The ``rl_agents`` slot: every agent name.  The ``sb3:*`` and ``torch:*`` names are reserved
#: and resolved by ``agent_class``, which checks that their optional packages are installed.
agents: Registry[type[Agent]] = Registry(
    "agent",
    "vietquant.rl_agents",
    _is_agent,
    "a vietquant.rl.agents.Agent subclass whose __init__(observation_space, action_space, *, "
    "...) takes its parameters as keyword-only arguments",
    _builtins,
    reserved=(*SB3_AGENTS, *TORCH_AGENTS),
    reserved_in="vietquant.rl.agents",
    usage='make_agent(N, env, **params); RL lab config: "agent": {"name": N, "params": {...}}',
    name_pattern=r"(?:[a-z][a-z0-9_]{0,15}:)?[a-z][a-z0-9_]{0,47}",
)


def _sb3_available(name: str) -> bool:
    from vietquant.rl import sb3

    algo = name.removeprefix("sb3:")
    if name in _SB3_CONTRIB:
        from vietquant.rl import sb3_extra

        return sb3.available() and sb3_extra.available(algo)
    return sb3.available(algo)


def _torch_available(name: str) -> bool:
    return bool(importlib.import_module(TORCH_AGENTS[name]).available())


def agent_names() -> list[str]:
    """Every agent name usable now: the pure-Python agents and plugged-in ones, plus the
    ``sb3:*`` and ``torch:*`` ones whose optional packages are installed.  Names that are
    switched off are left out."""
    return [
        n
        for n in agents.names()
        if (n not in SB3_AGENTS or _sb3_available(n))
        and (n not in TORCH_AGENTS or _torch_available(n))
    ]


def agent_class(name: str) -> type[Agent]:
    """The agent class for ``name``; ``ValueError`` if unknown, switched off or its optional
    extra is missing."""
    if name in SB3_AGENTS:
        agents.require_enabled(name)
        if not _sb3_available(name):
            packages = "stable-baselines3, sb3-contrib, torch"
            raise ValueError(
                f"agent {name!r} needs the optional [drl] extra ({packages}): "
                f"{extra_install_command('drl')}"
            )
        from vietquant.rl import sb3

        if name in _SB3_CONTRIB:
            from vietquant.rl import sb3_extra

            sb3_extra.register()
        return sb3.AGENT_CLASSES[name]
    if name in TORCH_AGENTS:
        agents.require_enabled(name)
        if not _torch_available(name):
            raise ValueError(
                f"agent {name!r} needs the optional [drl] extra (torch): "
                f"{extra_install_command('drl')}"
            )
        cls = importlib.import_module(TORCH_AGENTS[name]).AGENT_CLASSES[name]
        assert isinstance(cls, type) and issubclass(cls, Agent)
        return cls
    try:
        cls = agents.get(name)
    except PluginError:
        if isinstance(name, str) and name in agents.known():
            raise
        raise ValueError(f"unknown agent {name!r}; choose from {agents.names()}") from None
    assert isinstance(cls, type) and issubclass(cls, Agent)
    return cls


def make_agent(name: str, env: Env, **params: Any) -> Agent:
    """Build agent ``name`` for ``env``'s spaces; ``params`` are its keyword parameters.

    Raises ``ValueError`` for an unknown name, an unknown parameter, an invalid value or an
    action space the algorithm does not support.
    """
    cls = agent_class(name)
    allowed = {
        p.name
        for klass in cls.__mro__
        if "__init__" in vars(klass)
        for p in inspect.signature(klass.__init__).parameters.values()
        if p.kind is inspect.Parameter.KEYWORD_ONLY
    }
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"unknown parameters for agent {name!r}: {unknown}")
    return cls(env.observation_space, env.action_space, **params)
