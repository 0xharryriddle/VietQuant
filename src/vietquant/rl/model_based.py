"""Model-based reinforcement learning: learn a model of the environment and plan with it.

Model-free agents need many samples because every update uses one real transition.  A model
turns each real transition into many updates (Dyna) or lets the agent look ahead (MPC).  In
trading the real "environment" is costly (a finite history), so sample efficiency matters.

* :class:`DynaQAgent` -- Dyna-Q (Sutton 1990, *Integrated architectures for learning, planning
  and reacting based on approximating dynamic programming*; Sutton & Barto 2018, ch. 8):
  tabular Q-learning plus a learned table model ``(s, a) -> (reward, next state)``; after every
  real step it does ``planning_steps`` extra Q-updates on transitions replayed from the model.
  ``kappa > 0`` adds the Dyna-Q+ exploration bonus ``kappa sqrt(tau)`` (``tau`` = steps since
  ``(s, a)`` was last tried for real), which keeps probing a changing world.
* :class:`LinearGaussianMPCAgent` -- continuous control with a learned linear-Gaussian
  dynamics model ``u' = A u + B a + c + N(0, diag(sigma^2))`` (ridge regression from real
  transitions, in the unit-scaled observation and action coordinates), a ridge-fit quadratic
  reward model and a random-shooting / cross-entropy-method planner (Rubinstein 1997; Chua
  et al. 2018 for the MPC-with-learned-model recipe): at every step it samples action
  sequences, rolls them through the model, scores the discounted predicted reward and executes
  the first action of the best sequence (model predictive control).  For linear-quadratic
  problems the model class is exact and the controller approaches the LQR solution.

Both are pure Python with JSON round-trip.  Limits: the tabular model needs coarse bins and
assumes stationarity (use ``kappa`` otherwise); the MPC agent assumes the dynamics are
smooth and *roughly* linear in the scaled observation, that the reward is (close to)
quadratic in observation and action, and ignores ``terminated`` inside the plan (episodes are
planned as if they continued, which is right for fixed-horizon tasks).
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from vietquant.rl.agents import (
    Agent,
    QLearningAgent,
    Record,
    _check_mask,
    _dot,
    _int,
    _num,
)
from vietquant.rl.core import Env
from vietquant.rl.spaces import Box, Discrete


# ---------------------------------------------------------------------------- Dyna-Q
class DynaQAgent(QLearningAgent):
    """Dyna-Q / Dyna-Q+ on binned observations (discrete actions).

    Real step ``(s, a, r, s')``: the usual Q-learning update, then the model records the
    outcome (a running mean reward and the *counts* of next states, ``None`` for terminal), and
    ``planning_steps`` simulated updates follow: draw a previously tried ``(s, a)`` uniformly, a
    next state from its observed frequencies, and update ``Q`` toward
    ``r_mean + kappa sqrt(tau) + gamma max_a' Q(s', a')`` (0 bootstrap at terminal states).  The
    model stores one action mask per state (the last seen), so planning respects masks.
    ``planning_steps = 0`` is plain Q-learning; each real sample then carries about
    ``1 + planning_steps`` updates, which is what speeds up learning in sample count.  The model
    is a sample model of a *discretised* process: coarse bins that merge distinct states make it
    stochastic and biased.
    """

    name = "dyna_q"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        planning_steps: int = 10,
        kappa: float = 0.0,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.planning_steps = _int("planning_steps", planning_steps, 0)
        self.kappa = _num("kappa", kappa, minimum=0.0)
        self.real_steps = 0
        # (state, action) -> [visits, reward sum, last real step, {next state or None: count}]
        self._model: dict[tuple[tuple[int, ...], int], list[Any]] = {}
        self._pairs: list[tuple[tuple[int, ...], int]] = []
        self._masks: dict[tuple[int, ...], tuple[bool, ...] | None] = {}

    # -- model ------------------------------------------------------------------------------
    def _record(
        self,
        key: tuple[int, ...],
        action: int,
        reward: float,
        next_key: tuple[int, ...] | None,
    ) -> None:
        entry = self._model.get((key, action))
        if entry is None:
            entry = self._model[(key, action)] = [0, 0.0, 0, {}]
            self._pairs.append((key, action))
        entry[0] += 1
        entry[1] += reward
        entry[2] = self.real_steps
        entry[3][next_key] = entry[3].get(next_key, 0) + 1

    def _sample_outcome(self, entry: list[Any]) -> tuple[float, tuple[int, ...] | None]:
        outcomes = sorted(entry[3].items(), key=lambda kv: (kv[0] is None, kv[0] or ()))
        u = self._rng.random() * entry[0]
        acc = 0
        chosen = outcomes[-1][0]
        for next_key, count in outcomes:
            acc += count
            if u < acc:
                chosen = next_key
                break
        return entry[1] / entry[0], chosen

    def _plan(self) -> None:
        for _ in range(self.planning_steps):
            key, action = self._pairs[self._rng.randrange(len(self._pairs))]
            entry = self._model[(key, action)]
            reward, next_key = self._sample_outcome(entry)
            bonus = self.kappa * math.sqrt(max(self.real_steps - entry[2], 0))
            bootstrap = 0.0
            if next_key is not None:
                values = self._qvalues(next_key)
                mask = self._masks.get(next_key)
                bootstrap = max(v for i, v in enumerate(values) if mask is None or mask[i])
            delta = reward + bonus + self.gamma * bootstrap - self._qvalues(key)[action]
            self._apply(key, action, delta)

    # -- learning ---------------------------------------------------------------------------
    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        epsilon = self.epsilon
        key = self._key(observation)
        mask = _check_mask(env.action_mask(), self._n)
        self._masks[key] = None if mask is None else tuple(mask)
        total, steps, td_sum = 0.0, 0, 0.0
        while True:
            action = self._choose(key, mask, True)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            total, steps = total + reward, steps + 1
            self.real_steps += 1
            next_key = self._key(next_obs)
            next_mask = _check_mask(env.action_mask(), self._n)
            self._masks[next_key] = None if next_mask is None else tuple(next_mask)
            bootstrap = 0.0
            if not terminated:
                values = self._qvalues(next_key)
                bootstrap = max(
                    v for i, v in enumerate(values) if next_mask is None or next_mask[i]
                )
            delta = reward + self.gamma * bootstrap - self._qvalues(key)[action]
            self._apply(key, action, delta)
            td_sum += abs(delta)
            self._record(key, action, reward, None if terminated else next_key)
            self._plan()
            if terminated or truncated:
                break
            key, mask = next_key, next_mask
        return total, steps, {"epsilon": epsilon, "mean_abs_td": td_sum / steps}

    # -- persistence ------------------------------------------------------------------------
    @property
    def model_size(self) -> int:
        """Number of ``(state, action)`` pairs in the model."""
        return len(self._model)

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "planning_steps": self.planning_steps, "kappa": self.kappa}

    def _state(self) -> dict[str, Any]:
        model = [
            [
                list(key),
                action,
                entry[0],
                entry[1],
                entry[2],
                [[None if k is None else list(k), c] for k, c in entry[3].items()],
            ]
            for (key, action), entry in self._model.items()
        ]
        masks = [[list(k), None if m is None else list(m)] for k, m in sorted(self._masks.items())]
        return {**super()._state(), "real_steps": self.real_steps, "model": model, "masks": masks}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        self.real_steps = _int("real_steps", state["real_steps"], 0)
        self._model, self._pairs = {}, []
        for key, action, visits, total, last, outcomes in state["model"]:
            pair = (tuple(int(i) for i in key), int(action))
            if not 0 <= pair[1] < self._n:
                raise ValueError("malformed agent state: model action out of range")
            nxt = {None if k is None else tuple(int(i) for i in k): int(c) for k, c in outcomes}
            self._model[pair] = [int(visits), float(total), int(last), nxt]
            self._pairs.append(pair)
        self._masks = {
            tuple(int(i) for i in k): None if m is None else tuple(bool(x) for x in m)
            for k, m in state["masks"]
        }


# ---------------------------------------------------------------------------- linear algebra
def _solve(matrix: Sequence[Sequence[float]], rhs: Sequence[Sequence[float]]) -> list[list[float]]:
    """Solve ``matrix X = rhs`` by Gauss-Jordan elimination with partial pivoting."""
    n = len(matrix)
    a = [list(matrix[i]) + list(rhs[i]) for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-14:
            raise ValueError("singular system")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [v / scale for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0.0:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[col], strict=True)]
    return [row[n:] for row in a]


class _Ridge:
    """Multi-output ridge regression kept as sufficient statistics ``X'X``, ``X'Y``, ``Y'Y``."""

    def __init__(self, n_in: int, n_out: int, ridge: float) -> None:
        self.n_in, self.n_out, self.ridge = n_in, n_out, ridge
        self.xtx = [[0.0] * n_in for _ in range(n_in)]
        self.xty = [[0.0] * n_out for _ in range(n_in)]
        self.yty = [0.0] * n_out
        self.count = 0
        self.coef: list[list[float]] | None = None
        self.noise: list[float] = [0.0] * n_out

    def add(self, x: Sequence[float], y: Sequence[float]) -> None:
        for i, xi in enumerate(x):
            row = self.xtx[i]
            for j, xj in enumerate(x):
                row[j] += xi * xj
            tail = self.xty[i]
            for k, yk in enumerate(y):
                tail[k] += xi * yk
        for k, yk in enumerate(y):
            self.yty[k] += yk * yk
        self.count += 1

    def fit(self) -> None:
        """Solve ``(X'X + ridge I) W = X'Y`` and the per-output residual standard deviation."""
        gram = [
            [v + (self.ridge if i == j else 0.0) for j, v in enumerate(row)]
            for i, row in enumerate(self.xtx)
        ]
        self.coef = _solve(gram, self.xty)
        for k in range(self.n_out):
            w = [self.coef[i][k] for i in range(self.n_in)]
            fitted = sum(
                w[i] * sum(self.xtx[i][j] * w[j] for j in range(self.n_in))
                for i in range(self.n_in)
            )
            cross = sum(w[i] * self.xty[i][k] for i in range(self.n_in))
            sse = max(self.yty[k] - 2.0 * cross + fitted, 0.0)
            self.noise[k] = math.sqrt(sse / max(self.count, 1))

    def predict(self, x: Sequence[float]) -> list[float]:
        assert self.coef is not None
        return [sum(x[i] * self.coef[i][k] for i in range(self.n_in)) for k in range(self.n_out)]

    def state(self) -> dict[str, Any]:
        return {
            "xtx": [list(r) for r in self.xtx],
            "xty": [list(r) for r in self.xty],
            "yty": list(self.yty),
            "count": self.count,
        }

    def load(self, state: Mapping[str, Any]) -> None:
        xtx = [[float(v) for v in r] for r in state["xtx"]]
        xty = [[float(v) for v in r] for r in state["xty"]]
        yty = [float(v) for v in state["yty"]]
        if (
            len(xtx) != self.n_in
            or any(len(r) != self.n_in for r in xtx)
            or len(xty) != self.n_in
            or any(len(r) != self.n_out for r in xty)
            or len(yty) != self.n_out
        ):
            raise ValueError("malformed agent state: model statistics do not match the agent")
        self.xtx, self.xty, self.yty = xtx, xty, yty
        self.count = _int("count", state["count"], 0)
        self.coef = None
        if self.count:
            self.fit()


class LinearGaussianMPCAgent(Agent):
    """Learned linear-Gaussian dynamics + random-shooting/CEM model predictive control.

    Work in unit coordinates: ``u`` is the observation scaled to ``[-1, 1]`` and ``a`` the
    action with ``[-1, 1]`` spanning the box.  From real transitions it fits by ridge
    regression (``ridge``) ``u' = A u + B a + c`` (noise ``sigma_j`` per component, available as
    :meth:`model`) and the reward ``r ~ w . psi(u, a)`` with ``psi`` the quadratic features
    ``[1, z, z_i z_j]`` of ``z = (u, a)`` (``reward_model="linear"`` drops the quadratic terms).
    To act, the planner draws ``n_candidates`` action sequences of length ``horizon`` (uniform at
    first, then Gaussians refitted to the best ``elite_frac`` for ``iterations - 1`` rounds: the
    cross-entropy method; ``iterations = 1`` is plain random shooting), rolls them through the
    *mean* model and takes the first action of the sequence with the highest discounted
    predicted return.  ``act(explore=False)`` is a deterministic function of the observation
    (the planner's random numbers are seeded from it), so evaluation does not disturb training;
    ``explore=True`` adds ``explore_std`` Gaussian noise to the planned action.

    Training: the first ``warmup_episodes`` episodes use random actions to excite the system;
    afterwards the agent plans with its current model, adds exploration noise and refits after
    every episode (sufficient statistics make the fit exact and incremental).
    Limits: see the module docstring; planning costs ``n_candidates * horizon * iterations`` model
    steps per decision.
    """

    name = "lg_mpc"
    action_kinds = (Box,)

    def __init__(
        self,
        observation_space: Box,
        action_space: Box,
        *,
        horizon: int = 8,
        n_candidates: int = 40,
        iterations: int = 5,
        elite_frac: float = 0.2,
        gamma: float = 0.98,
        explore_std: float = 0.1,
        warmup_episodes: int = 3,
        ridge: float = 1e-3,
        reward_model: str = "quadratic",
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        self.horizon = _int("horizon", horizon)
        self.n_candidates = _int("n_candidates", n_candidates, 4)
        self.iterations = _int("iterations", iterations)
        self.elite_frac = _num("elite_frac", elite_frac, minimum=0.0, open_low=True, maximum=1.0)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        self.explore_std = _num("explore_std", explore_std, minimum=0.0)
        self.warmup_episodes = _int("warmup_episodes", warmup_episodes, 0)
        self.ridge = _num("ridge", ridge, minimum=0.0, open_low=True)
        if reward_model not in ("quadratic", "linear"):
            raise ValueError("reward_model must be 'quadratic' or 'linear'")
        self.reward_model = reward_model
        self._n = observation_space.shape[0]
        self._m = action_space.shape[0]
        k = self._n + self._m
        self._dyn = _Ridge(1 + k, self._n, self.ridge)
        n_reward = 1 + k + (k * (k + 1) // 2 if reward_model == "quadratic" else 0)
        self._rew = _Ridge(n_reward, 1, self.ridge)
        self._pairs = [(i, j) for i in range(k) for j in range(i, k)]

    # -- models -----------------------------------------------------------------------------
    @property
    def fitted(self) -> bool:
        return self._dyn.coef is not None and self._rew.coef is not None

    def _psi(self, u: Sequence[float], a: Sequence[float]) -> list[float]:
        z = [*u, *a]
        feats = [1.0, *z]
        if self.reward_model == "quadratic":
            feats.extend(z[i] * z[j] for i, j in self._pairs)
        return feats

    def model(self) -> dict[str, Any]:
        """The fitted dynamics ``u' = A u + B a + c`` and its residual standard deviations."""
        if self._dyn.coef is None:
            raise ValueError("the model is not fitted yet; call learn() first")
        coef, n, k = self._dyn.coef, self._n, self._n + self._m
        return {
            "A": [[coef[1 + j][i] for j in range(n)] for i in range(n)],
            "B": [[coef[1 + n + j][i] for j in range(self._m)] for i in range(n)],
            "c": [coef[0][i] for i in range(n)],
            "noise_std": list(self._dyn.noise),
            "samples": self._dyn.count,
            "features": k,
        }

    def predict(
        self, observation: Sequence[float], action: Sequence[float]
    ) -> tuple[list[float], float]:
        """Model prediction ``(next scaled observation, reward)`` for a *unit* action."""
        if not self.fitted:
            raise ValueError("the model is not fitted yet; call learn() first")
        u = self._scaled(observation)
        return self._step_model(u, list(action))

    def _step_model(self, u: Sequence[float], a: Sequence[float]) -> tuple[list[float], float]:
        assert self._dyn.coef is not None and self._rew.coef is not None
        nxt = self._dyn.predict([1.0, *u, *a])
        reward = _dot([row[0] for row in self._rew.coef], self._psi(u, a))
        return [min(max(v, -1.0), 1.0) for v in nxt], reward

    # -- planning ---------------------------------------------------------------------------
    def _score(self, u0: Sequence[float], plan: Sequence[Sequence[float]]) -> float:
        u, total, discount = list(u0), 0.0, 1.0
        for a in plan:
            u, reward = self._step_model(u, a)
            total += discount * reward
            discount *= self.gamma
        return total

    def _plan(self, u0: Sequence[float], rng: random.Random) -> list[float]:
        m, h = self._m, self.horizon
        mean = [[0.0] * m for _ in range(h)]
        std = [[1.0] * m for _ in range(h)]
        best_plan: list[list[float]] = [[0.0] * m for _ in range(h)]
        best_score = self._score(u0, best_plan)
        n_elite = max(2, int(self.elite_frac * self.n_candidates))
        for it in range(self.iterations):
            scored = []
            for _ in range(self.n_candidates):
                if it == 0:
                    plan = [[rng.uniform(-1.0, 1.0) for _ in range(m)] for _ in range(h)]
                else:
                    plan = [
                        [min(max(rng.gauss(mean[t][i], std[t][i]), -1.0), 1.0) for i in range(m)]
                        for t in range(h)
                    ]
                scored.append((self._score(u0, plan), plan))
            scored.sort(key=lambda sp: -sp[0])
            if scored[0][0] > best_score:
                best_score, best_plan = scored[0]
            elites = [p for _, p in scored[:n_elite]]
            for t in range(h):
                for i in range(m):
                    values = [p[t][i] for p in elites]
                    mu = sum(values) / len(values)
                    mean[t][i] = mu
                    std[t][i] = max(
                        math.sqrt(sum((v - mu) ** 2 for v in values) / len(values)), 0.02
                    )
        return best_plan[0]

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        if mask is not None:
            raise ValueError("lg_mpc has continuous actions and takes no mask")
        u = self._scaled(observation)
        if not self.fitted:
            unit = [self._rng.uniform(-1.0, 1.0) if explore else 0.0 for _ in range(self._m)]
        elif explore:
            unit = self._plan(u, self._rng)
        else:
            unit = self._plan(u, random.Random(f"{self.seed}/plan/{observation!r}"))
        if explore and self.fitted:
            unit = [min(max(a + self._rng.gauss(0.0, self.explore_std), -1.0), 1.0) for a in unit]
        return self._unit_to_action(unit)

    # -- learning ---------------------------------------------------------------------------
    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        warm = self.episodes_done < self.warmup_episodes or not self.fitted
        total, steps = 0.0, 0
        while True:
            u = self._scaled(observation)
            if warm:
                unit = [self._rng.uniform(-1.0, 1.0) for _ in range(self._m)]
            else:
                unit = self._plan(u, self._rng)
                unit = [
                    min(max(a + self._rng.gauss(0.0, self.explore_std), -1.0), 1.0) for a in unit
                ]
            observation, reward, terminated, truncated, _ = env.step(self._unit_to_action(unit))
            u_next = self._scaled(observation)
            self._dyn.add([1.0, *u, *unit], u_next)
            self._rew.add(self._psi(u, unit), [reward])
            total, steps = total + reward, steps + 1
            if terminated or truncated:
                break
        if self._dyn.count > self._dyn.n_in:
            self._dyn.fit()
            self._rew.fit()
        return total, steps, {"model_samples": self._dyn.count, "warmup": warm}

    # -- persistence ------------------------------------------------------------------------
    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "horizon": self.horizon,
            "n_candidates": self.n_candidates,
            "iterations": self.iterations,
            "elite_frac": self.elite_frac,
            "gamma": self.gamma,
            "explore_std": self.explore_std,
            "warmup_episodes": self.warmup_episodes,
            "ridge": self.ridge,
            "reward_model": self.reward_model,
        }

    def _state(self) -> dict[str, Any]:
        return {"dynamics": self._dyn.state(), "reward": self._rew.state()}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._dyn.load(state["dynamics"])
        self._rew.load(state["reward"])
