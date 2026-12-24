"""Multi-armed and contextual bandits, and an environment that turns strategy choice into one.

A bandit chooses one of ``K`` arms each period and sees only the reward of the arm it chose.
In quantitative finance the arms are *strategies* (or allocations, parameter sets, execution
venues, models), the context is what is known at decision time (volatility, trend, regime
indicators) and the reward is the next-period return of the chosen arm.  Unlike a full RL
problem the choice does not change the market, so no credit assignment over time is needed;
the whole difficulty is exploration, non-stationarity and noise.

Agents (all pure Python, discrete actions, JSON round-trip through ``to_dict``/``from_dict``,
deterministic given ``seed``):

* :class:`EpsilonGreedyBandit` -- sample-average (or constant-step) values, epsilon-greedy.
* :class:`UCB1Bandit` -- Auer, Cesa-Bianchi & Fischer (2002), *Finite-time analysis of the
  multiarmed bandit problem*: pulls ``argmax mean_i + scale * sqrt(2 ln t / n_i)``;
  logarithmic regret ``O(sum_i ln T / gap_i)`` for rewards in ``[0, scale]``.
* :class:`DiscountedUCBBandit` and :class:`SlidingWindowUCBBandit` -- Garivier & Moulines
  (2011), *On upper-confidence bound policies for switching bandit problems*: D-UCB
  (geometric discount) and SW-UCB (last ``window`` pulls) track arms whose means switch.
* :class:`Exp3Bandit` -- Auer, Cesa-Bianchi, Freund & Schapire (2002), *The nonstochastic
  multiarmed bandit problem*: exponential weights with importance-weighted rewards; regret
  ``O(sqrt(T K ln K))`` against *any* reward sequence (adversarial markets).
* :class:`LinUCBBandit` -- Li, Chu, Langford & Schapire (2010), *A contextual-bandit approach
  to personalized news article recommendation* (disjoint model): ridge regression per arm and
  the optimistic index ``theta_a . x + alpha sqrt(x' A_a^-1 x)``.
* :class:`LinearThompsonBandit` -- Agrawal & Goyal (2013), *Thompson sampling for contextual
  bandits with linear payoffs*: samples ``theta ~ N(theta_hat_a, v^2 A_a^-1)`` per arm.

Every agent exposes ``select(observation, mask, explore=True)`` and
``update(arm, reward, observation=None, mask=None)`` for use outside an environment; ``act``
is ``select`` and ``learn`` plays episodes of any environment with discrete actions (the
observation is the context; ``terminated``/``truncated`` only end the episode).  Rewards in
the UCB and EXP3 families are assumed to lie in ``[0, scale]`` (``reward_range`` for EXP3);
rescale returns with ``scale`` (or the environment's ``reward_scale``), otherwise the
confidence bonus swamps the signal.

:class:`StrategySelectionEnv` (``vietquant/StrategySelection-v0``) is the finance task.
"""

from __future__ import annotations

import bisect
import copy
import math
import random
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from vietquant.rl.agents import (
    Agent,
    Record,
    _argmax,
    _check_mask,
    _dot,
    _int,
    _num,
)
from vietquant.rl.core import Env, Info, Observation, StepResult
from vietquant.rl.spaces import Box, Discrete

# ---------------------------------------------------------------------------- bandit agents


class _BanditAgent(Agent):
    """Shared plumbing: arm selection with masks, the learning loop, pull counting."""

    action_kinds = (Discrete,)
    #: Whether ``select`` reads the observation (context).
    contextual: ClassVar[bool] = False

    def __init__(self, observation_space: Box, action_space: Discrete, **base: Any) -> None:
        super().__init__(observation_space, action_space, **base)
        self._n = action_space.n
        self.steps = 0

    # to be provided by subclasses ------------------------------------------------------
    def _index(
        self, context: Sequence[float] | None, mask: Sequence[bool] | None, explore: bool
    ) -> int:
        raise NotImplementedError

    def _learn_from(self, arm: int, reward: float, context: Sequence[float] | None) -> None:
        raise NotImplementedError

    def _context(self, observation: Sequence[float] | None) -> list[float] | None:
        return None

    # public API ------------------------------------------------------------------------
    def select(
        self,
        observation: Sequence[float] | None = None,
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = True,
    ) -> int:
        """The arm to pull now (``explore=False`` gives the greedy arm)."""
        mask = _check_mask(mask, self._n)
        return self._index(self._context(observation), mask, explore)

    def update(
        self,
        arm: int,
        reward: float,
        observation: Sequence[float] | None = None,
        mask: Sequence[bool] | None = None,
    ) -> None:
        """Learn from the reward of ``arm`` (``mask`` is the one given to ``select``)."""
        if not isinstance(arm, int) or isinstance(arm, bool) or not 0 <= arm < self._n:
            raise ValueError(f"arm must be an int in [0, {self._n - 1}]")
        reward = _num("reward", reward)
        self._learn_from(arm, reward, self._context(observation))
        self.steps += 1

    def act(
        self,
        observation: Sequence[float] | None = None,
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> int:
        return self.select(observation, mask, explore=explore)

    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        total, steps = 0.0, 0
        while True:
            mask = _check_mask(env.action_mask(), self._n)
            arm = self.select(observation, mask, explore=True)
            next_observation, reward, terminated, truncated, _ = env.step(arm)
            self.update(arm, reward, observation, mask)
            total, steps = total + reward, steps + 1
            observation = next_observation
            if terminated or truncated:
                return total, steps, {}

    def _params(self) -> dict[str, Any]:
        return super()._params()

    def _state(self) -> dict[str, Any]:
        return {"steps": self.steps}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self.steps = _int("steps", state["steps"], 0)


def _allowed(n: int, mask: Sequence[bool] | None) -> list[int]:
    return [i for i in range(n) if mask is None or mask[i]]


def _float_list(values: Any, n: int, what: str) -> list[float]:
    out = [float(v) for v in values]
    if len(out) != n or not all(math.isfinite(v) for v in out):
        raise ValueError(f"malformed agent state: {what} must be {n} finite numbers")
    return out


class EpsilonGreedyBandit(_BanditAgent):
    """Epsilon-greedy on arm value estimates (context-free).

    With probability ``epsilon_t = max(min_epsilon, epsilon * decay ** t)`` (``t`` = pulls so
    far) pull a uniformly random allowed arm, otherwise the arm with the best estimate (ties
    random).  The estimate is the sample average, or an exponential average with
    ``step_size`` (constant step: tracks a drifting mean, Sutton & Barto ch. 2).  Unpulled arms
    start at ``initial_value`` (optimistic values add exploration).  Regret is linear for a
    constant ``epsilon``; use ``decay < 1`` for a decreasing schedule.
    """

    name = "bandit_epsilon_greedy"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete,
        *,
        epsilon: float = 0.1,
        decay: float = 1.0,
        min_epsilon: float = 0.0,
        step_size: float | None = None,
        initial_value: float = 0.0,
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.epsilon = _num("epsilon", epsilon, minimum=0.0, maximum=1.0)
        self.decay = _num("decay", decay, minimum=0.0, maximum=1.0, open_low=True)
        self.min_epsilon = _num("min_epsilon", min_epsilon, minimum=0.0, maximum=self.epsilon)
        self.step_size = (
            None
            if step_size is None
            else _num("step_size", step_size, minimum=0.0, maximum=1.0, open_low=True)
        )
        self.initial_value = _num("initial_value", initial_value)
        self.counts = [0] * self._n
        self.values = [self.initial_value] * self._n

    @property
    def current_epsilon(self) -> float:
        return max(self.min_epsilon, self.epsilon * self.decay**self.steps)

    def _index(self, context: Any, mask: Sequence[bool] | None, explore: bool) -> int:
        if explore and self._rng.random() < self.current_epsilon:
            return Discrete(self._n).sample(self._rng, mask)
        return _argmax(self.values, mask, self._rng if explore else None)

    def _learn_from(self, arm: int, reward: float, context: Any) -> None:
        self.counts[arm] += 1
        step = self.step_size if self.step_size is not None else 1.0 / self.counts[arm]
        if self.counts[arm] == 1 and self.step_size is None:
            self.values[arm] = reward
        else:
            self.values[arm] += step * (reward - self.values[arm])

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "epsilon": self.epsilon,
            "decay": self.decay,
            "min_epsilon": self.min_epsilon,
            "step_size": self.step_size,
            "initial_value": self.initial_value,
        }

    def _state(self) -> dict[str, Any]:
        return {**super()._state(), "counts": list(self.counts), "values": list(self.values)}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        self.counts = [_int("counts", c, 0) for c in state["counts"]]
        if len(self.counts) != self._n:
            raise ValueError("malformed agent state: counts must have one entry per arm")
        self.values = _float_list(state["values"], self._n, "values")


class UCB1Bandit(_BanditAgent):
    """UCB1 (Auer et al. 2002): optimism in the face of uncertainty (context-free).

    Pulls every allowed arm once, then ``argmax_i  mean_i + scale * sqrt(2 ln t / n_i)`` where
    ``t`` is the number of pulls so far and ``n_i`` those of arm ``i``.  For rewards in
    ``[0, scale]`` the expected regret after ``T`` pulls is at most
    ``sum_{i: gap_i > 0} (8 ln T / gap_i + (1 + pi^2 / 3) gap_i)`` (Theorem 1 of the paper).
    ``act(explore=False)`` drops the bonus (best empirical mean).  Not suited to drifting means
    (see the discounted and sliding-window variants).
    """

    name = "bandit_ucb1"

    def __init__(
        self, observation_space: Box, action_space: Discrete, *, scale: float = 1.0, **base: Any
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.scale = _num("scale", scale, minimum=0.0, open_low=True)
        self.counts = [0] * self._n
        self.sums = [0.0] * self._n

    def _scores(self, mask: Sequence[bool] | None, explore: bool) -> list[float]:
        t = max(sum(self.counts), 1)
        scores = []
        for n, s in zip(self.counts, self.sums, strict=True):
            if n == 0:
                scores.append(math.inf if explore else 0.0)
            else:
                bonus = self.scale * math.sqrt(2.0 * math.log(t) / n) if explore else 0.0
                scores.append(s / n + bonus)
        return scores

    def _index(self, context: Any, mask: Sequence[bool] | None, explore: bool) -> int:
        return _argmax(self._scores(mask, explore), mask, None)

    def _learn_from(self, arm: int, reward: float, context: Any) -> None:
        self.counts[arm] += 1
        self.sums[arm] += reward

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "scale": self.scale}

    def _state(self) -> dict[str, Any]:
        return {**super()._state(), "counts": list(self.counts), "sums": list(self.sums)}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        self.counts = [_int("counts", c, 0) for c in state["counts"]]
        if len(self.counts) != self._n:
            raise ValueError("malformed agent state: counts must have one entry per arm")
        self.sums = _float_list(state["sums"], self._n, "sums")


class DiscountedUCBBandit(_BanditAgent):
    """Discounted UCB, D-UCB (Garivier & Moulines 2011), for arms whose means drift or switch.

    Every pull multiplies all past observations by ``gamma`` before adding the new one, so
    ``N_i = sum_s gamma^(t-s) 1{arm_s = i}`` and the mean is the discounted average.  Index:
    ``mean_i + 2 B sqrt(xi ln(sum_j N_j) / N_i)`` with ``B = scale`` the reward bound and
    ``xi = 0.6`` as in the paper (``xi`` is a parameter).  The effective memory is
    ``1 / (1 - gamma)`` pulls; the paper's tuning for ``Y`` breakpoints in ``T`` pulls is
    ``gamma = 1 - (4B)^-1 sqrt(Y / T)``.  Regret is ``O(sqrt(Y T) ln T)``.
    """

    name = "bandit_discounted_ucb"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete,
        *,
        gamma: float = 0.99,
        xi: float = 0.6,
        scale: float = 1.0,
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0, open_low=True)
        if self.gamma >= 1.0:
            raise ValueError("gamma must be < 1 (use UCB1Bandit for stationary arms)")
        self.xi = _num("xi", xi, minimum=0.0, open_low=True)
        self.scale = _num("scale", scale, minimum=0.0, open_low=True)
        self.counts = [0.0] * self._n
        self.sums = [0.0] * self._n

    def _scores(self, explore: bool) -> list[float]:
        total = sum(self.counts)
        log_total = math.log(max(total, 1.0))
        scores = []
        for n, s in zip(self.counts, self.sums, strict=True):
            if n < 1e-12:
                scores.append(math.inf if explore else 0.0)
            else:
                bonus = 2.0 * self.scale * math.sqrt(self.xi * log_total / n) if explore else 0.0
                scores.append(s / n + bonus)
        return scores

    def _index(self, context: Any, mask: Sequence[bool] | None, explore: bool) -> int:
        return _argmax(self._scores(explore), mask, None)

    def _learn_from(self, arm: int, reward: float, context: Any) -> None:
        self.counts = [n * self.gamma for n in self.counts]
        self.sums = [s * self.gamma for s in self.sums]
        self.counts[arm] += 1.0
        self.sums[arm] += reward

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "gamma": self.gamma, "xi": self.xi, "scale": self.scale}

    def _state(self) -> dict[str, Any]:
        return {**super()._state(), "counts": list(self.counts), "sums": list(self.sums)}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        self.counts = _float_list(state["counts"], self._n, "counts")
        self.sums = _float_list(state["sums"], self._n, "sums")


class SlidingWindowUCBBandit(_BanditAgent):
    """Sliding-window UCB, SW-UCB (Garivier & Moulines 2011).

    Uses only the last ``window`` pulls: ``N_i`` and the mean are computed on that window and
    the index is ``mean_i + B sqrt(xi ln(min(t, window)) / N_i)`` (``B = scale``,
    ``xi = 0.6``).  An arm absent from the window is pulled next.  The paper's tuning for ``Y``
    breakpoints in ``T`` pulls is ``window ~ 2 B sqrt(T ln T / Y)``.  Regret
    ``O(sqrt(Y T ln T))``.  Unlike D-UCB it forgets *exactly* beyond the window.
    """

    name = "bandit_sliding_window_ucb"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete,
        *,
        window: int = 200,
        xi: float = 0.6,
        scale: float = 1.0,
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.window = _int("window", window, 2)
        self.xi = _num("xi", xi, minimum=0.0, open_low=True)
        self.scale = _num("scale", scale, minimum=0.0, open_low=True)
        self._history: deque[tuple[int, float]] = deque(maxlen=self.window)

    def _window_stats(self) -> tuple[list[int], list[float]]:
        counts, sums = [0] * self._n, [0.0] * self._n
        for arm, reward in self._history:
            counts[arm] += 1
            sums[arm] += reward
        return counts, sums

    def _index(self, context: Any, mask: Sequence[bool] | None, explore: bool) -> int:
        counts, sums = self._window_stats()
        log_t = math.log(max(min(self.steps, self.window), 1))
        scores = []
        for n, s in zip(counts, sums, strict=True):
            if n == 0:
                scores.append(math.inf if explore else 0.0)
            else:
                bonus = self.scale * math.sqrt(self.xi * log_t / n) if explore else 0.0
                scores.append(s / n + bonus)
        return _argmax(scores, mask, None)

    def _learn_from(self, arm: int, reward: float, context: Any) -> None:
        self._history.append((arm, reward))

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "window": self.window,
            "xi": self.xi,
            "scale": self.scale,
        }

    def _state(self) -> dict[str, Any]:
        return {**super()._state(), "history": [[a, r] for a, r in self._history]}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        history = [(int(a), float(r)) for a, r in state["history"]]
        if len(history) > self.window or any(not 0 <= a < self._n for a, _ in history):
            raise ValueError("malformed agent state: history does not fit the agent")
        self._history = deque(history, maxlen=self.window)


class Exp3Bandit(_BanditAgent):
    """EXP3 (Auer, Cesa-Bianchi, Freund & Schapire 2002) for adversarial reward sequences.

    Keeps weights ``w_i`` and plays arm ``i`` with probability
    ``p_i = (1 - gamma) w_i / sum_j w_j + gamma / K`` (over the allowed arms).  After
    observing the reward ``x`` of arm ``i`` (clipped to ``reward_range`` and mapped to
    ``[0, 1]``), it forms the unbiased estimate ``x / p_i`` and sets
    ``w_i <- w_i exp(gamma x / (p_i K))``.  The expected regret against the best fixed arm
    is ``O(sqrt(T K ln K))`` for the horizon-tuned ``gamma = min(1, sqrt(K ln K / ((e - 1) T)))``
    (see :func:`exp3_gamma`) whatever the rewards are.  Weights are kept in the log domain.
    ``act(explore=False)`` is the arm with the largest weight.
    """

    name = "bandit_exp3"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete,
        *,
        gamma: float = 0.1,
        reward_range: Sequence[float] = (0.0, 1.0),
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0, open_low=True)
        low, high = (_num("reward_range", v) for v in reward_range)
        if not low < high:
            raise ValueError("reward_range must be (low, high) with low < high")
        self.reward_range = (low, high)
        self._log_w = [0.0] * self._n

    def probabilities(self, mask: Sequence[bool] | None = None) -> list[float]:
        """The pull probabilities (zero for masked arms)."""
        allowed = _allowed(self._n, _check_mask(mask, self._n))
        top = max(self._log_w[i] for i in allowed)
        weights = {i: math.exp(self._log_w[i] - top) for i in allowed}
        total = sum(weights.values())
        probs = [0.0] * self._n
        for i, w in weights.items():
            probs[i] = (1.0 - self.gamma) * w / total + self.gamma / len(allowed)
        return probs

    def _index(self, context: Any, mask: Sequence[bool] | None, explore: bool) -> int:
        if not explore:
            return _argmax(self._log_w, mask, None)
        probs = self.probabilities(mask)
        u, acc, last = self._rng.random(), 0.0, 0
        for i, p in enumerate(probs):
            if p > 0.0:
                last, acc = i, acc + p
                if u < acc:
                    return i
        return last

    def update(
        self,
        arm: int,
        reward: float,
        observation: Sequence[float] | None = None,
        mask: Sequence[bool] | None = None,
    ) -> None:
        mask = _check_mask(mask, self._n)
        if mask is not None and not mask[arm]:
            raise ValueError("arm is masked")
        self._mask = mask
        super().update(arm, reward, observation, mask)

    def _learn_from(self, arm: int, reward: float, context: Any) -> None:
        low, high = self.reward_range
        x = (min(max(reward, low), high) - low) / (high - low)
        probs = self.probabilities(self._mask)
        k = sum(1 for p in probs if p > 0.0)
        self._log_w[arm] += self.gamma * x / (probs[arm] * k)
        shift = max(self._log_w)
        self._log_w = [v - shift for v in self._log_w]

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "gamma": self.gamma, "reward_range": list(self.reward_range)}

    def _state(self) -> dict[str, Any]:
        return {**super()._state(), "log_w": list(self._log_w)}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        self._log_w = _float_list(state["log_w"], self._n, "log_w")


def exp3_gamma(n_arms: int, horizon: int) -> float:
    """The EXP3 exploration rate ``min(1, sqrt(K ln K / ((e - 1) T)))`` for a known horizon."""
    k, t = _int("n_arms", n_arms, 2), _int("horizon", horizon)
    return min(1.0, math.sqrt(k * math.log(k) / ((math.e - 1.0) * t)))


# ---- linear algebra for the contextual bandits ----------------------------------------------


def _identity(d: int, scale: float) -> list[list[float]]:
    return [[scale if i == j else 0.0 for j in range(d)] for i in range(d)]


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    return [_dot(row, v) for row in m]


def _sherman_morrison(inv: list[list[float]], x: Sequence[float]) -> None:
    """In place: ``inv <- (A + x x')^-1`` given ``inv = A^-1`` (symmetric)."""
    u = _matvec(inv, x)
    denom = 1.0 + _dot(x, u)
    d = len(x)
    for i in range(d):
        row = inv[i]
        ui = u[i] / denom
        for j in range(d):
            row[j] -= ui * u[j]


def _cholesky(m: Sequence[Sequence[float]]) -> list[list[float]]:
    """Lower-triangular ``L`` with ``L L' = m`` (tiny diagonal jitter if not quite PD)."""
    d = len(m)
    low = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i + 1):
            s = m[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                low[i][i] = math.sqrt(max(s, 1e-12))
            else:
                low[i][j] = s / low[j][j]
    return low


def _check_matrices(raw: Any, n: int, d: int, what: str) -> list[list[list[float]]]:
    out = [[[float(x) for x in row] for row in m] for m in raw]
    if (
        len(out) != n
        or any(len(m) != d or any(len(r) != d for r in m) for m in out)
        or not all(math.isfinite(x) for m in out for r in m for x in r)
    ):
        raise ValueError(f"malformed agent state: {what} shapes do not match the agent")
    return out


class _LinearBandit(_BanditAgent):
    """Per-arm ridge regression ``theta_a = A_a^-1 b_a``; ``A_a = lambda I + sum x x'``.

    The context is ``x = [1, u]`` (``u`` the observation scaled to ``[-1, 1]``), so each arm
    has its own intercept.  ``A_a^-1`` is maintained with the Sherman-Morrison identity.
    """

    contextual = True

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete,
        *,
        ridge: float = 1.0,
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.ridge = _num("ridge", ridge, minimum=0.0, open_low=True)
        self.dim = 1 + observation_space.shape[0]
        self._ainv = [_identity(self.dim, 1.0 / self.ridge) for _ in range(self._n)]
        self._b = [[0.0] * self.dim for _ in range(self._n)]

    def _context(self, observation: Sequence[float] | None) -> list[float]:
        if observation is None:
            raise ValueError(f"agent {self.name!r} needs the observation as context")
        return [1.0, *self._scaled(observation)]

    def theta(self, arm: int) -> list[float]:
        """The ridge estimate for ``arm`` in context coordinates ``[1, scaled observation]``."""
        return _matvec(self._ainv[arm], self._b[arm])

    def _learn_from(self, arm: int, reward: float, context: Any) -> None:
        _sherman_morrison(self._ainv[arm], context)
        self._b[arm] = [b + reward * x for b, x in zip(self._b[arm], context, strict=True)]

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "ridge": self.ridge}

    def _state(self) -> dict[str, Any]:
        return {
            **super()._state(),
            "ainv": [[list(r) for r in m] for m in self._ainv],
            "b": [list(v) for v in self._b],
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        self._ainv = _check_matrices(state["ainv"], self._n, self.dim, "ainv")
        self._b = [_float_list(v, self.dim, "b") for v in state["b"]]
        if len(self._b) != self._n:
            raise ValueError("malformed agent state: b must have one vector per arm")


class LinUCBBandit(_LinearBandit):
    """LinUCB with disjoint linear models (Li, Chu, Langford & Schapire 2010, Algorithm 1).

    Arm ``a`` has reward ``E[r | x] = theta_a . x``.  The index is
    ``theta_hat_a . x + alpha sqrt(x' A_a^-1 x)``, an upper confidence bound on the linear
    payoff; ``alpha`` scales the width (``alpha = 1 + sqrt(ln(2/delta)/2)`` gives the
    paper's confidence level ``1 - delta``).  ``act(explore=False)`` uses ``alpha = 0``.
    Limits: the payoff must be (close to) linear in ``[1, scaled observation]`` and the
    rewards' noise scale should be comparable to ``alpha``; rescale rewards or set ``alpha``
    accordingly.
    """

    name = "bandit_linucb"

    def __init__(
        self, observation_space: Box, action_space: Discrete, *, alpha: float = 1.0, **params: Any
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.alpha = _num("alpha", alpha, minimum=0.0)

    def _index(self, context: Any, mask: Sequence[bool] | None, explore: bool) -> int:
        scores = []
        for a in range(self._n):
            mean = _dot(self.theta(a), context)
            width = 0.0
            if explore:
                width = self.alpha * math.sqrt(
                    max(_dot(context, _matvec(self._ainv[a], context)), 0)
                )
            scores.append(mean + width)
        return _argmax(scores, mask, None)

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "alpha": self.alpha}


class LinearThompsonBandit(_LinearBandit):
    """Linear Thompson sampling (Agrawal & Goyal 2013), disjoint arms.

    Per arm keeps the Gaussian posterior ``N(theta_hat_a, v^2 A_a^-1)`` over its payoff
    weights, draws ``theta~_a`` from it and pulls ``argmax_a theta~_a . x``.  The paper's
    ``v = R sqrt(9 d ln(T / delta))`` is conservative; the default ``v`` is the practical
    scale and should be about the reward noise standard deviation.  ``act(explore=False)``
    uses the posterior means.
    """

    name = "bandit_linear_thompson"

    def __init__(
        self, observation_space: Box, action_space: Discrete, *, v: float = 0.5, **params: Any
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.v = _num("v", v, minimum=0.0, open_low=True)

    def _index(self, context: Any, mask: Sequence[bool] | None, explore: bool) -> int:
        scores = []
        for a in range(self._n):
            theta = self.theta(a)
            if explore:
                low = _cholesky(self._ainv[a])
                z = [self._rng.gauss(0.0, 1.0) for _ in range(self.dim)]
                theta = [
                    t + self.v * _dot(low[i][: i + 1], z[: i + 1]) for i, t in enumerate(theta)
                ]
            scores.append(_dot(theta, context))
        return _argmax(scores, mask, None)

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "v": self.v}


BANDIT_AGENTS: dict[str, type[_BanditAgent]] = {
    cls.name: cls
    for cls in (
        EpsilonGreedyBandit,
        UCB1Bandit,
        DiscountedUCBBandit,
        SlidingWindowUCBBandit,
        Exp3Bandit,
        LinUCBBandit,
        LinearThompsonBandit,
    )
}


# ---------------------------------------------------------------------------- strategies

_DEFAULT_STRATEGIES = ("buy_hold", "short_hold", "cash", "momentum:10", "reversal:10")
_FIXED = {"buy_hold": 1.0, "short_hold": -1.0, "cash": 0.0}
_WINDOWED = ("momentum", "reversal", "trend", "breakout")
_LONG_WINDOW, _SHORT_WINDOW = 60, 10
_WARMUP = _LONG_WINDOW + 1
_EPOCH_NS = 1_577_836_800_000_000_000  # 2020-01-01T00:00:00Z
_DAY_NS = 86_400_000_000_000


def _parse_strategy(spec: object) -> tuple[str, int]:
    if not isinstance(spec, str):
        raise ValueError("strategies must be strings such as 'buy_hold' or 'momentum:10'")
    kind, _, arg = spec.partition(":")
    if kind in _FIXED and not arg:
        return kind, 0
    if kind in _WINDOWED and arg.isdigit() and int(arg) >= 1:
        return kind, int(arg)
    raise ValueError(
        f"unknown strategy {spec!r}; use buy_hold, short_hold, cash or "
        "momentum:N, reversal:N, trend:N, breakout:N with a positive integer N"
    )


def strategy_positions(prices: Sequence[float], spec: str) -> list[float]:
    """Position in ``{-1, 0, 1}`` decided at each close from the closes up to that bar only.

    ``buy_hold``/``short_hold``/``cash`` are constant; ``momentum:N`` is long (short) after a
    positive (negative) ``N``-bar return and ``reversal:N`` the opposite; ``trend:N`` is long
    above the ``N``-bar simple average and flat below; ``breakout:N`` goes long (short) on a
    close above (below) the previous ``N`` bars' high (low) and holds until the opposite break.
    Bars without enough history give position 0.
    """
    kind, n = _parse_strategy(spec)
    size = len(prices)
    if kind in _FIXED:
        return [_FIXED[kind]] * size
    out = [0.0] * size
    held = 0.0
    for t in range(size):
        if kind in ("momentum", "reversal"):
            if t >= n:
                r = prices[t] / prices[t - n] - 1.0
                sign = (r > 0.0) - (r < 0.0)
                out[t] = float(sign if kind == "momentum" else -sign)
        elif kind == "trend":
            if t >= n - 1:
                out[t] = 1.0 if prices[t] > sum(prices[t - n + 1 : t + 1]) / n else 0.0
        elif t >= n:
            window = prices[t - n : t]
            if prices[t] > max(window):
                held = 1.0
            elif prices[t] < min(window):
                held = -1.0
            out[t] = held
    return out


def _synthetic_prices(n: int, seed: int) -> list[float]:
    """Close prices from a persistent 3-regime Markov chain: bull, bear and choppy markets.

    Uses :func:`vietquant.synth.regime_switching_returns`.  Bull: drift +0.15 %/bar, 0.8 %
    vol.  Bear: drift -0.20 %/bar, 1.8 % vol.  Chop: no drift, 1.2 % vol.  Regimes last ~50
    bars on average.
    """
    from vietquant.synth import regime_switching_returns

    transition = [[0.98 if i == j else 0.01 for j in range(3)] for i in range(3)]
    rets, _ = regime_switching_returns(
        (0.0015, -0.002, 0.0),
        (0.008, 0.018, 0.012),
        transition,
        n - 1,
        1,
        random.Random(f"strategy-selection/{seed}"),
    )
    prices = [100.0]
    for r in rets[0]:
        prices.append(prices[-1] * math.exp(r))
    return prices


def _features(prices: Sequence[float]) -> list[tuple[float, ...] | None]:
    """Causal context rows: ``None`` until ``_WARMUP`` bars exist.

    Components (all functions of closes up to the bar itself): the last log return in units of
    the 60-bar volatility, a 20-bar trend t-statistic, the log of 10-bar over 60-bar
    volatility, the 20-bar efficiency ratio (|net move| / path length, the directionality
    axis of :mod:`vietquant.regimes`), the 60-bar lag-1 autocorrelation and the drawdown from
    the 60-bar high.  Squashed with ``tanh`` or clipped, never normalised on the sample.
    """
    logp = [math.log(p) for p in prices]
    rets = [0.0] + [logp[i] - logp[i - 1] for i in range(1, len(logp))]
    rows: list[tuple[float, ...] | None] = [None] * len(prices)
    for t in range(_WARMUP - 1, len(prices)):
        long_r = rets[t - _LONG_WINDOW + 1 : t + 1]
        mean_l = sum(long_r) / _LONG_WINDOW
        var_l = sum((r - mean_l) ** 2 for r in long_r) / (_LONG_WINDOW - 1) or 1e-12
        sd_l = math.sqrt(var_l)
        short_r = rets[t - _SHORT_WINDOW + 1 : t + 1]
        var_s = sum(r * r for r in short_r) / _SHORT_WINDOW or 1e-12
        trend_r = logp[t] - logp[t - 20]
        path = sum(abs(r) for r in rets[t - 19 : t + 1]) or 1e-12
        num = sum(
            (rets[i] - mean_l) * (rets[i - 1] - mean_l) for i in range(t - _LONG_WINDOW + 2, t + 1)
        )
        auto = max(-1.0, min(1.0, num / (var_l * (_LONG_WINDOW - 1))))
        peak = max(prices[t - _LONG_WINDOW + 1 : t + 1])
        rows[t] = (
            math.tanh(rets[t] / sd_l / 2.0),
            math.tanh(trend_r / (sd_l * math.sqrt(20.0)) / 2.0),
            math.tanh(0.5 * math.log(var_s / var_l)),
            min(abs(trend_r) / path, 1.0),
            auto,
            min(max(1.0 - prices[t] / peak, 0.0), 1.0),
        )
    return rows


_FEATURE_NAMES = (
    "return_1",
    "trend_20",
    "vol_ratio",
    "efficiency_20",
    "autocorr_60",
    "drawdown_60",
)
_CONFIG_KEYS = frozenset(
    {
        "prices",
        "data",
        "symbol",
        "strategies",
        "cost_bps",
        "delay",
        "episode_length",
        "reward_scale",
        "n_bars",
        "data_seed",
        "seed",
    }
)


def _config_int(name: str, value: object, low: int, high: int = 10**9) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _config_float(name: str, value: object, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    return number


class StrategySelectionEnv(Env):
    """Each period, pick one of ``K`` trading strategies; earn its next-period return.

    **Model.**  The market is one price series (user ``prices``, a lab ``data`` config +
    ``symbol``, or a built-in seeded synthetic series with bull, bear and choppy regimes).
    Each strategy is a rule mapping the closes seen so far to a position in ``{-1, 0, 1}``
    (:func:`strategy_positions`).  All strategies run *virtually* on the whole series, so
    every arm has a well-defined return whatever the agent picked: the position set at the
    close of bar ``t`` is held over bar ``t + 1 + delay`` (``delay=1``, the default, trades
    one bar after the signal, the conservative convention; ``delay=0`` assumes a fill at the
    signal close) and pays ``cost_bps`` of the traded fraction ``|pos_t - pos_{t-1}|`` (the
    strategy's own turnover).  Switching the arm therefore costs nothing extra: the arm is a
    *selection among running strategies*, like allocating to managers.

    **Observation.**  Six causal context features at the close of bar ``t``
    (:func:`_features`): last return, 20-bar trend t-stat, short/long volatility ratio,
    20-bar efficiency ratio, 60-bar lag-1 autocorrelation and 60-bar drawdown.  They use
    closes up to ``t`` only.  Limits: the first 61 bars are skipped as warm-up, and the
    features are summaries, not the full state.

    **Action.**  ``Discrete(K)``, one per strategy (``action_names``).

    **Reward.**  ``reward_scale * strategy_return`` of the chosen arm for its next period.
    The default ``reward_scale=100`` expresses returns in percent so that UCB/EXP3-type
    bandits (rewards of order one) are not swamped by their confidence bonus; use ``1`` for
    plain returns.  Episodes last ``episode_length`` decisions from a seeded random start and
    end ``terminated``.

    **Info.**  ``arm``, ``strategy``, ``strategy_return`` (raw), ``return:<name>`` for every
    arm, ``best_arm``/``best_return`` (best of this step), ``step_regret`` (best minus
    chosen, in raw returns), ``cum_regret_dynamic`` (sum of the step regrets),
    ``cum_regret_fixed`` (best *fixed* arm in hindsight so far minus the agent's total: the
    usual bandit regret) and ``cum_return``.  Regret needs the counterfactual returns, which
    the environment has because the strategies are virtual; the agent never sees them in the
    observation.

    **Baselines.**  :func:`baseline_policies` gives ``random``, one ``fixed:<name>`` per arm,
    ``trailing_best`` (the arm with the best mean realised return over the last 60 realised
    periods, causal), ``oracle_fixed`` (the best fixed arm *of the current episode*, chosen
    with hindsight: by construction at least as good as every ``fixed:<name>`` on the same
    episode, not tradable) and ``best_fixed_in_sample`` (the best fixed arm over the whole
    series, a single arm for all episodes).
    """

    id = "vietquant/StrategySelection-v0"

    def __init__(
        self,
        prices: Sequence[float] | None = None,
        *,
        strategies: Sequence[str] = _DEFAULT_STRATEGIES,
        cost_bps: float = 1.0,
        delay: int = 1,
        episode_length: int = 250,
        reward_scale: float = 100.0,
        n_bars: int = 1500,
        data_seed: int = 0,
        seed: int = 0,
        timestamps: Sequence[int] | None = None,
    ) -> None:
        self.strategy_names = tuple(strategies)
        if len(self.strategy_names) < 2 or len(set(self.strategy_names)) != len(
            self.strategy_names
        ):
            raise ValueError("strategies must list at least two distinct strategies")
        for spec in self.strategy_names:
            _parse_strategy(spec)
        self.cost_bps = _config_float("cost_bps", cost_bps, 0.0, 10_000.0)
        self.delay = _config_int("delay", delay, 0, 100)
        self.episode_length = _config_int("episode_length", episode_length, 1)
        self.reward_scale = _config_float("reward_scale", reward_scale, 1e-12, 1e12)
        self._seed = _config_int("seed", seed, 0, 2**63 - 1)
        if prices is None:
            n_bars = _config_int("n_bars", n_bars, _WARMUP + 10)
            prices = _synthetic_prices(n_bars, _config_int("data_seed", data_seed, 0, 2**31))
        series = [float(p) for p in prices]
        if any(not math.isfinite(p) or p <= 0.0 for p in series):
            raise ValueError("prices must be finite and positive")
        self.prices = tuple(series)
        n = len(series)
        if timestamps is None:
            stamps = [_EPOCH_NS + i * _DAY_NS for i in range(n)]
        else:
            stamps = [_config_int("timestamps[]", t, 0, 2**63 - 1) for t in timestamps]
            if len(stamps) != n or any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
                raise ValueError("timestamps must be strictly increasing, one per price")
        self._ts = stamps
        self._max_start = n - 1 - self.delay - self.episode_length
        if self._max_start < _WARMUP - 1:
            raise ValueError(
                f"prices has {n} bars; need at least "
                f"{_WARMUP + self.delay + self.episode_length} for episode_length="
                f"{self.episode_length}, delay={self.delay} and the {_WARMUP}-bar warm-up"
            )
        self._rows = _features(series)
        cost = self.cost_bps * 1e-4
        grid = [strategy_positions(series, s) for s in self.strategy_names]
        # _returns[t][k]: arm k's return for a decision at the close of bar t
        self._returns: list[tuple[float, ...]] = []
        for t in range(n - 1 - self.delay):
            move = series[t + 1 + self.delay] / series[t + self.delay] - 1.0
            self._returns.append(
                tuple(
                    pos[t] * move - cost * abs(pos[t] - (pos[t - 1] if t else 0.0)) for pos in grid
                )
            )
        k = len(self.strategy_names)
        self.observation_names = _FEATURE_NAMES
        self.observation_space = Box(
            (-1.0, -1.0, -1.0, 0.0, -1.0, 0.0), (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
        )
        self.action_space = Discrete(k)
        self.action_names = self.strategy_names
        self._lo = _WARMUP - 1
        self._episode = 0
        self._t = self._start = 0
        self._active = False
        self._cum = [0.0] * k
        self._total = 0.0
        self._dynamic = 0.0

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> StrategySelectionEnv:
        """Build from a JSON-ready mapping; unknown keys and invalid values raise ``ValueError``.

        Keys (all optional): ``prices`` (list of closes) or ``data`` (lab data config, as for
        ``vietquant/Trading-v0``) with ``symbol``; neither gives a synthetic series of
        ``n_bars`` bars from ``data_seed``.  ``strategies`` (names such as ``"buy_hold"``,
        ``"momentum:20"``), ``cost_bps``, ``delay``, ``episode_length``, ``reward_scale``, ``seed``.
        """
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping")
        unknown = sorted(set(config) - _CONFIG_KEYS)
        if unknown:
            raise ValueError(f"unknown config keys {unknown}; allowed: {sorted(_CONFIG_KEYS)}")
        options = {k: v for k, v in config.items() if k not in ("prices", "data", "symbol")}
        if "strategies" in options:
            strategies = options["strategies"]
            if isinstance(strategies, str) or not isinstance(strategies, Sequence):
                raise ValueError("strategies must be a list of strings")
            options["strategies"] = tuple(strategies)
        prices = config.get("prices")
        if config.get("data") is not None:
            if prices is not None:
                raise ValueError("give either prices or data, not both")
            from vietquant.rl.trading import load_market

            symbol = config.get("symbol")
            if symbol is not None and not isinstance(symbol, str):
                raise ValueError("symbol must be a string")
            market = load_market(config["data"], [symbol or "SYN"])
            name = symbol or market.symbols[0]
            stamps, closes = market.series(name, "close")
            prices = [float(c) for c in closes]
            options["timestamps"] = list(stamps)
        elif prices is not None and (
            isinstance(prices, str) or not isinstance(prices, Sequence) or len(prices) < 2
        ):
            raise ValueError("prices must be a list of at least two closes")
        return cls(prices, **options)

    @property
    def uses_fixed_data(self) -> bool:
        """Always True: every episode draws from the same series (``data_seed`` is fixed)."""
        return True

    def split(self, *, start: str | None = None, end: str | None = None) -> StrategySelectionEnv:
        """A sibling env whose *decision* bars lie in ``[start, end]`` (ISO with UTC offset).

        Bars before ``start`` remain as causal warm-up, so strategy signals and features at the
        first decision equal the full-series ones.  Bars after ``end`` are dropped: the last
        decision is the latest one whose payoff bar (``t + 1 + delay``) is at or before
        ``end``.  Synthetic or timestamp-less series carry a daily timeline from 2020-01-01
        UTC.  Raises ``ValueError`` if the window leaves fewer decisions than ``episode_length``.
        For disjoint train/test windows give non-overlapping ranges.
        """
        from vietquant.rl.trading import parse_time

        start_ns, end_ns = parse_time(start, "start"), parse_time(end, "end")
        lo = self._lo if start_ns is None else max(self._lo, bisect.bisect_left(self._ts, start_ns))
        hi = len(self._ts) - 1
        if end_ns is not None:
            hi = min(hi, bisect.bisect_right(self._ts, end_ns) - 1)
        max_start = hi - self.delay - self.episode_length
        if max_start < lo:
            raise ValueError(
                "start/end leave too few decision bars for episode_length="
                f"{self.episode_length} and delay={self.delay}"
            )
        child = copy.copy(self)
        child._lo, child._max_start = lo, max_start
        child.prices = self.prices[: hi + 1]
        child._ts = self._ts[: hi + 1]
        child._rows = self._rows[: hi + 1]
        child._returns = self._returns[: hi - self.delay]
        child._active = False
        return child

    # ------------------------------------------------------------------ env API
    def _require_active(self) -> None:
        if not self._active:
            raise RuntimeError("call reset() before step(), and again after an episode ends")

    def _observe(self, t: int) -> Observation:
        row = self._rows[t]
        assert row is not None
        return row

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._seed = _config_int("seed", seed, 0, 2**63 - 1)
            self._episode = 0
        else:
            self._episode += 1
        rng = random.Random(f"strategy-selection-episode/{self._seed}/{self._episode}")
        self._start = self._t = self._lo + rng.randrange(self._max_start - self._lo + 1)
        self._stop = self._start + self.episode_length
        k = len(self.strategy_names)
        self._cum, self._total, self._dynamic = [0.0] * k, 0.0, 0.0
        self._active = True
        return self._observe(self._t), {"episode_start": self._start}

    def step(self, action: int) -> StepResult:
        self._require_active()
        if not self.action_space.contains(action):
            raise ValueError(f"action must be an int in [0, {len(self.strategy_names) - 1}]")
        returns = self._returns[self._t]
        best = max(range(len(returns)), key=lambda i: (returns[i], -i))
        chosen = returns[action]
        self._total += chosen
        self._dynamic += returns[best] - chosen
        self._cum = [c + r for c, r in zip(self._cum, returns, strict=True)]
        info: Info = {
            "arm": action,
            "strategy": self.strategy_names[action],
            "strategy_return": chosen,
            "best_arm": best,
            "best_return": returns[best],
            "step_regret": returns[best] - chosen,
            "cum_return": self._total,
            "cum_regret_dynamic": self._dynamic,
            "cum_regret_fixed": max(self._cum) - self._total,
            "episode_start": self._start,
        }
        for name, r in zip(self.strategy_names, returns, strict=True):
            info[f"return:{name}"] = r
        self._t += 1
        terminated = self._t >= self._stop
        if terminated:
            self._active = False
        return self._observe(self._t), float(chosen * self.reward_scale), terminated, False, info

    # ------------------------------------------------------------------ accessors
    def trailing_returns(self, window: int = 60) -> tuple[float, ...]:
        """Mean *realised* return of each arm over the last ``window`` decisions (causal).

        At decision bar ``t`` only decisions made at bars ``<= t - 1 - delay`` have paid off.
        """
        self._require_active()
        last = self._t - 1 - self.delay
        rows = self._returns[max(0, last - window + 1) : last + 1]
        if not rows:
            return (0.0,) * len(self.strategy_names)
        return tuple(sum(r[k] for r in rows) / len(rows) for k in range(len(self.strategy_names)))

    def full_sample_returns(self) -> tuple[tuple[float, ...], ...]:
        """The per-decision return of every arm over the whole series (look-ahead: analysis)."""
        return tuple(self._returns)

    def episode_totals(self) -> tuple[float, ...]:
        """Summed raw return of each arm over the *current episode* (look-ahead: oracle only)."""
        self._require_active()
        rows = self._returns[self._start : self._stop]
        return tuple(sum(r[k] for r in rows) for k in range(len(self.strategy_names)))


def baseline_policies(env: StrategySelectionEnv) -> dict[str, Callable[..., int]]:
    """Reference policies for ``compare_policies`` on ``env`` (see the class docstring)."""
    unwrapped = env.unwrapped
    if not isinstance(unwrapped, StrategySelectionEnv):
        raise ValueError("baseline_policies needs a StrategySelectionEnv")
    k = len(unwrapped.strategy_names)
    rows = unwrapped.full_sample_returns()
    totals = [sum(r[i] for r in rows) for i in range(k)]
    in_sample = max(range(k), key=lambda i: (totals[i], -i))

    def random_arm(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
        return random.Random(repr(tuple(observation))).randrange(k)

    def trailing_best(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
        means = unwrapped.trailing_returns()
        return max(range(k), key=lambda i: (means[i], -i))

    def oracle_fixed(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
        totals = unwrapped.episode_totals()
        return max(range(k), key=lambda i: (totals[i], -i))

    policies: dict[str, Callable[..., int]] = {"random": random_arm}
    for i, name in enumerate(unwrapped.strategy_names):
        policies[f"fixed:{name}"] = lambda observation, info=None, arm=i: arm
    policies["trailing_best"] = trailing_best
    policies["oracle_fixed"] = oracle_fixed
    policies["best_fixed_in_sample"] = lambda observation, info=None: in_sample
    return policies
