"""Vectorised environments on the stdlib contract, plus a NumPy-batched ``Trading-v0``.

``SyncVectorEnv`` steps ``n`` independent :class:`vietquant.rl.Env` copies in one call, in
plain Python (no dependency).  ``make_vec`` builds one from a registry id.  The Gymnasium
vector adapter lives in :func:`vietquant.rl.gym.make_vec`; this module is for code that stays
on the stdlib contract (tuples of floats, plain ``info`` dicts).

Conventions (shared by both classes here)
-----------------------------------------
* ``reset(seed=s)`` seeds copy ``i`` with ``s + i`` and starts episode 0 of its reproducible
  sequence; ``reset()`` without a seed continues each copy's sequence.  ``make_vec(...,
  seed=s)`` remembers ``s`` and uses it for the first ``reset()`` without a seed; without a
  ``seed`` that first reset uses the config's ``seed``, else 0.  Copies therefore get
  different episode seeds, and differ wherever the seed changes an episode (simulated paths,
  a random start); a bar environment without ``random_start`` plays the same window in
  every copy.  A ``SyncVectorEnv`` built from your own callables without a ``seed`` leaves
  each copy the seed it was built with, so copies built alike play the same episodes.
* **Same-step autoreset.**  When copy ``i`` ends an episode (``terminated`` or ``truncated``)
  inside ``step``, that step's observation is already the first one of the next episode
  (``env.reset()`` without a seed).  The terminal observation and the episode statistics are
  in ``infos[i]``: ``final_observation`` and ``episode`` (``{"r": return, "l": length}``);
  the rest of ``infos[i]`` is the terminal transition's own ``info``.  Bootstrapping from
  ``final_observation`` (not from the reset observation) is correct for ``truncated`` steps.
* ``infos`` is a list of dicts for ``SyncVectorEnv``; :func:`stack_infos` turns it into
  ``{key: [value per copy]}`` with ``None`` where a copy has no such key.

``BatchedTradingEnv`` (needs the ``[fast]`` extra, NumPy) reproduces
:class:`vietquant.rl.trading.TradingEnv` for ``n`` copies with array arithmetic: same fills,
costs, rewards, observations, episode seeds and autoreset as ``n`` ``TradingEnv`` copies in a
``SyncVectorEnv`` given equal actions (the tests compare them step by step).  Observations,
rewards and flags are arrays; ``infos`` is a dict of arrays (``equity``, ``position``,
``target_position``, ``price``, ``cost``, ``turnover``, ``pnl``, ``drawdown``, ``step``,
``episode_seed``, ``bar`` and, on terminal steps, ``final_observation``, ``episode_return``,
``episode_length``).  :func:`benchmark_throughput` measures steps per second of either.

These are simulations: throughput numbers say nothing about tradable performance.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vietquant.distribution import extra_install_command
from vietquant.rl.core import Env, Info, Observation
from vietquant.rl.registry import make
from vietquant.rl.spaces import Box, Discrete

__all__ = [
    "BatchedTradingEnv",
    "SyncVectorEnv",
    "benchmark_throughput",
    "make_vec",
    "stack_infos",
]


def _count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int")
    return value


def _seed(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("seed must be a non-negative int or None")
    return value


def stack_infos(infos: Sequence[Mapping[str, Any]]) -> dict[str, list[Any]]:
    """``[{k: v}, ...]`` to ``{k: [v or None per copy]}`` (key order of first appearance)."""
    keys: dict[str, None] = {}
    for info in infos:
        keys.update(dict.fromkeys(info))
    return {key: [info.get(key) for info in infos] for key in keys}


class SyncVectorEnv:
    """``len(env_fns)`` environments stepped one after the other (see the module docstring).

    ``env_fns`` are zero-argument callables returning a fresh :class:`Env` each; all copies
    must share the observation and action spaces.  ``step`` takes one action per copy.
    ``seed`` is used by the first ``reset()`` without a seed: copy ``i`` gets ``seed + i``.
    Without it each copy starts from the seed it was built with.
    """

    def __init__(self, env_fns: Sequence[Callable[[], Env]], *, seed: int | None = None) -> None:
        if isinstance(env_fns, (str, bytes)) or not isinstance(env_fns, Sequence) or not env_fns:
            raise ValueError("env_fns must be a non-empty sequence of callables")
        self.envs: list[Env] = []
        for fn in env_fns:
            if not callable(fn):
                raise ValueError("env_fns must hold callables returning vietquant.rl.Env")
            env = fn()
            if not isinstance(env, Env):
                raise ValueError("env_fns must hold callables returning vietquant.rl.Env")
            self.envs.append(env)
        first = self.envs[0]
        for env in self.envs[1:]:
            if (
                env.observation_space != first.observation_space
                or env.action_space != first.action_space
            ):
                raise ValueError("all environments must share observation and action spaces")
        self.num_envs = len(self.envs)
        self.observation_space: Box = first.observation_space
        self.action_space: Discrete | Box = first.action_space
        self._seed = _seed(seed)
        self._started = False
        self._returns = [0.0] * self.num_envs
        self._lengths = [0] * self.num_envs
        self._sampler = random.Random(self._seed or 0)

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[list[Observation], list[Info]]:
        """Reset every copy (copy ``i`` with ``seed + i``); returns observations and infos."""
        seed = _seed(seed)
        if seed is None and not self._started:
            seed = self._seed
        if seed is not None:
            self._sampler = random.Random(seed)
        observations: list[Observation] = []
        infos: list[Info] = []
        for i, env in enumerate(self.envs):
            obs, info = env.reset(seed=None if seed is None else seed + i, options=options)
            observations.append(obs)
            infos.append(info)
        self._returns = [0.0] * self.num_envs
        self._lengths = [0] * self.num_envs
        self._started = True
        return observations, infos

    def action_masks(self) -> list[tuple[bool, ...] | None]:
        """Each copy's current action mask (``None`` = every action valid)."""
        return [env.action_mask() for env in self.envs]

    def sample_actions(self) -> list[Any]:
        """One random valid action per copy from the vector's own seeded generator."""
        out: list[Any] = []
        for env, mask in zip(self.envs, self.action_masks(), strict=True):
            space = env.action_space
            if isinstance(space, Discrete):
                out.append(space.sample(self._sampler, mask))
            elif space.bounded:
                out.append(space.sample(self._sampler))
            else:
                out.append(tuple(self._sampler.gauss(0.0, 1.0) for _ in range(space.shape[0])))
        return out

    def step(
        self, actions: Sequence[Any]
    ) -> tuple[list[Observation], list[float], list[bool], list[bool], list[Info]]:
        """Step every copy; finished copies autoreset (see the module docstring)."""
        if not self._started:
            raise RuntimeError("call reset() before step()")
        if isinstance(actions, (str, bytes)) or len(actions) != self.num_envs:
            raise ValueError(f"actions must hold one action per environment ({self.num_envs})")
        observations: list[Observation] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        infos: list[Info] = []
        for i, (env, action) in enumerate(zip(self.envs, actions, strict=True)):
            obs, reward, term, trunc, info = env.step(action)
            self._returns[i] += reward
            self._lengths[i] += 1
            if term or trunc:
                info = {
                    **info,
                    "final_observation": obs,
                    "episode": {"r": self._returns[i], "l": self._lengths[i]},
                }
                self._returns[i], self._lengths[i] = 0.0, 0
                obs, _ = env.reset()
            observations.append(obs)
            rewards.append(float(reward))
            terminated.append(bool(term))
            truncated.append(bool(trunc))
            infos.append(info)
        return observations, rewards, terminated, truncated, infos

    def close(self) -> None:
        for env in self.envs:
            env.close()


def make_vec(
    env_id: str,
    n: int,
    config: Mapping[str, Any] | None = None,
    seed: int | None = None,
    *,
    backend: str = "sync",
    **overrides: Any,
) -> Any:
    """``n`` copies of registry environment ``env_id`` as one vector environment.

    ``config`` and ``overrides`` are those of :func:`vietquant.rl.make`.  ``backend="sync"``
    returns a :class:`SyncVectorEnv`; ``backend="numpy"`` (``"vietquant/Trading-v0"`` only,
    needs ``[fast]``) returns a :class:`BatchedTradingEnv`.  ``seed`` (default: the config's
    ``seed``, else 0) is used by the first ``reset()`` without an explicit seed.
    """
    n = _count("n", n)
    if seed is None:  # the seed a single environment of this config would start from
        seed = {**(config or {}), **overrides}.get("seed") or 0
    if backend == "sync":
        return SyncVectorEnv(
            [lambda: make(env_id, config, **overrides) for _ in range(n)], seed=seed
        )
    if backend == "numpy":
        if env_id != "vietquant/Trading-v0":
            raise ValueError("backend 'numpy' only supports 'vietquant/Trading-v0'")
        template = make(env_id, config, **overrides)
        return BatchedTradingEnv(template, n, seed=seed)  # type: ignore[arg-type]
    raise ValueError("backend must be 'sync' or 'numpy'")


# ------------------------------------------------------------------ batched Trading-v0
class BatchedTradingEnv:
    """``n`` copies of a :class:`TradingEnv` advanced together with NumPy (see module docs).

    ``template`` supplies the prepared features, prices, costs, reward and episode settings
    (its own episode state is not used); every copy trades the same bars, copies differ by
    episode seed (and so by start bar when ``random_start`` is set).  ``seed`` (default: the
    template's own seed) is used by the first ``reset()`` without a seed.  Actions: an integer
    array for discrete action sets, a float array of shape ``(n,)`` or ``(n, 1)`` for
    ``"continuous"``.  Rewards are computed exactly as :class:`TradingEnv` does (all four
    reward types).  ``action_masks()`` is always ``None``: Trading-v0 never masks.
    """

    def __init__(self, template: Any, n_envs: int, *, seed: int | None = None) -> None:
        try:
            import numpy as np
        except ModuleNotFoundError:
            raise ValueError(
                f"BatchedTradingEnv needs NumPy; {extra_install_command('fast')}"
            ) from None
        from vietquant.rl.trading import TradingEnv

        if not isinstance(template, TradingEnv):
            raise ValueError("template must be a TradingEnv")
        self.num_envs = _count("n_envs", n_envs)
        self._np = np
        tpl = template
        self.template = tpl
        self.observation_space: Box = tpl.observation_space
        self.action_space: Discrete | Box = tpl.action_space
        self._continuous = isinstance(tpl.action_space, Box)
        self._positions = np.asarray(tpl.positions, dtype=np.float64)
        self._open = np.asarray(tpl._open, dtype=np.float64)
        self._close = np.asarray(tpl._close, dtype=np.float64)
        rows = tpl._rows
        width = len(tpl._prepared.names)
        feat = np.full((len(rows), width), np.nan)
        for i, row in enumerate(rows):
            if row is not None:
                feat[i] = row
        self._features = feat
        self._window = tpl.window
        self._offsets = np.arange(-tpl.window + 1, 1)
        self._rate = tpl._rate
        self._initial = tpl.initial_equity
        self._stop_equity = tpl.stop_equity
        self._t0, self._n_steps = tpl._t0, tpl.n_steps
        self._length = tpl.episode_length or tpl.n_steps
        self._random_start = tpl.random_start
        reward = tpl._reward
        self._kind = reward.kind
        self._eta = reward.eta
        self._dd_pen, self._to_pen = reward.drawdown_penalty, reward.turnover_penalty
        self._clip_low = -1.0 if tpl.allow_short else 0.0
        self._seed = tpl._base_seed if seed is None else _seed(seed)
        self._np_rng = np.random.default_rng(self._seed)
        self._started = False
        n = self.num_envs
        self._base = [self._seed] * n  # replaced by the first reset, which always has a seed
        self._episode = [-1] * n
        self._alloc()

    # ---- state ------------------------------------------------------------------
    def _alloc(self) -> None:
        np, n = self._np, self.num_envs
        self.t = np.zeros(n, dtype=np.int64)
        self.stop = np.zeros(n, dtype=np.int64)
        self.step_count = np.zeros(n, dtype=np.int64)
        self.episode_seed = np.zeros(n, dtype=np.int64)
        self.pos = np.zeros(n)
        self.target = np.zeros(n)
        self.equity = np.zeros(n)
        self.peak = np.zeros(n)
        self.dd = np.zeros(n)
        self.ret_sum = np.zeros(n)
        self.dsr_a = np.zeros(n)
        self.dsr_b = np.zeros(n)

    def _begin(self, i: int, seed: int | None) -> None:
        """Mirror of ``BarEnv._begin`` for copy ``i``."""
        if seed is not None:
            self._base[i] = seed
            self._episode[i] = 0
        else:
            self._episode[i] += 1
        ep_seed = random.Random(f"{self._base[i]}/{self._episode[i]}").getrandbits(31)
        offset = 0
        if self._random_start:
            offset = random.Random(ep_seed).randrange(self._n_steps - self._length + 1)
        start = self._t0 + offset
        self.t[i] = start
        self.stop[i] = start + self._length
        self.step_count[i] = 0
        self.equity[i] = self.peak[i] = self._initial
        self.dd[i] = self.pos[i] = self.target[i] = 0.0
        self.ret_sum[i] = self.dsr_a[i] = self.dsr_b[i] = 0.0
        self.episode_seed[i] = ep_seed

    def _observe(self) -> Any:
        np = self._np
        idx = self.t[:, None] + self._offsets[None, :]
        feats = self._features[idx].reshape(self.num_envs, -1)
        time_left = (self._length - self.step_count) / self._length
        extra = np.stack(
            [np.clip(self.pos, -1.0, 1.0), time_left, np.clip(self.dd, 0.0, 1.0)], axis=1
        )
        return np.concatenate([feats, extra], axis=1)

    def _info(self, cost: Any = None, turnover: Any = None, pnl: Any = None) -> dict[str, Any]:
        np = self._np
        zeros = np.zeros(self.num_envs)
        return {
            "equity": self.equity.copy(),
            "position": self.pos.copy(),
            "target_position": self.target.copy(),
            "price": self._close[self.t],
            "cost": zeros if cost is None else cost,
            "turnover": zeros if turnover is None else turnover,
            "pnl": zeros if pnl is None else pnl,
            "drawdown": self.dd.copy(),
            "step": self.step_count.copy(),
            "episode_seed": self.episode_seed.copy(),
            "bar": self.t.copy(),
        }

    # ---- API --------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        """Reset every copy (copy ``i`` with ``seed + i``); returns observations and infos."""
        seed = _seed(seed)
        if seed is None and not self._started:
            seed = self._seed
        if seed is not None:
            self._np_rng = self._np.random.default_rng(seed)
        for i in range(self.num_envs):
            self._begin(i, None if seed is None else seed + i)
        self._started = True
        return self._observe(), self._info()

    def action_masks(self) -> None:
        return None

    def sample_actions(self) -> Any:
        """Random actions for every copy from the vector's own seeded NumPy generator."""
        if self._continuous:
            low, high = self.action_space.low[0], self.action_space.high[0]  # type: ignore[union-attr]
            return self._np_rng.uniform(low, high, size=(self.num_envs, 1))
        return self._np_rng.integers(0, self.action_space.n, size=self.num_envs)  # type: ignore[union-attr]

    def _targets(self, actions: Any) -> Any:
        np = self._np
        arr = np.asarray(actions)
        if self._continuous:
            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
                raise ValueError("continuous actions must be numeric")
            arr = arr.astype(np.float64).reshape(self.num_envs, -1)
            if arr.shape != (self.num_envs, 1):
                raise ValueError(
                    f"actions must have shape ({self.num_envs},) or ({self.num_envs}, 1)"
                )
            q = arr[:, 0]
            if not np.isfinite(q).all() or (q < self._clip_low).any() or (q > 1.0).any():
                raise ValueError(f"every action must be a position in [{self._clip_low}, 1]")
            return q
        if arr.shape != (self.num_envs,) or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(f"actions must be an integer array of shape ({self.num_envs},)")
        if (arr < 0).any() or (arr >= len(self._positions)).any():
            raise ValueError(f"every action must be in [0, {len(self._positions) - 1}]")
        return self._positions[arr]

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        """Step every copy; finished copies autoreset (see the module docstring)."""
        if not self._started:
            raise RuntimeError("call reset() before step()")
        np = self._np
        q = self._targets(actions)
        t, p, e0 = self.t, self.pos, self.equity
        o, c0, c1 = self._open[t + 1], self._close[t], self._close[t + 1]
        e_open = e0 * (1.0 + p * (o / c0 - 1.0))
        alive = e_open > 0.0
        safe_open = np.where(alive, e_open, 1.0)
        w_open = p * (o / c0) * e0 / safe_open
        turnover = np.where(alive, np.abs(q - w_open), 0.0)
        cost = np.where(alive, turnover * e_open * self._rate, 0.0)
        e_fill = np.where(alive, e_open - cost, 0.0)
        e1 = np.where(alive, np.maximum(e_fill * (1.0 + q * (c1 / o - 1.0)), 0.0), 0.0)
        positive = e1 > 0.0
        w_end = np.where(positive, q * (c1 / o) * e_fill / np.where(positive, e1, 1.0), 0.0)
        peak = np.maximum(self.peak, e1)
        dd_new = 1.0 - e1 / peak
        dd_change = dd_new - self.dd
        simple = e1 / e0 - 1.0
        reward = self._reward(simple, e0, turnover, dd_change)
        pnl = e1 - e0 + cost
        self.peak, self.dd, self.equity = peak, dd_new, e1
        self.t = t + 1
        self.pos, self.target = w_end, q
        self.step_count = self.step_count + 1
        self.ret_sum = self.ret_sum + reward
        done = (e1 <= self._stop_equity * self._initial) | (self.t >= self.stop)
        obs = self._observe()
        info = self._info(cost, turnover, pnl)
        info["episode_return"] = np.where(done, self.ret_sum, 0.0)
        info["episode_length"] = np.where(done, self.step_count, 0)
        if done.any():
            info["final_observation"] = np.where(done[:, None], obs, np.nan)
            for i in np.flatnonzero(done):
                self._begin(int(i), None)
            obs = self._observe()
        return obs, reward, done, np.zeros(self.num_envs, dtype=bool), info

    def _reward(self, ret: Any, equity_before: Any, turnover: Any, dd_change: Any) -> Any:
        np = self._np
        kind = self._kind
        if kind == "pnl":
            return ret * equity_before / self._initial
        if kind == "differential_sharpe":
            a, b = self.dsr_a, self.dsr_b
            da, db = ret - a, ret * ret - b
            variance = b - a * a
            ok = variance > 1e-14
            safe = np.where(ok, variance, 1.0)
            value = np.where(ok, (b * da - 0.5 * a * db) / safe**1.5, 0.0)
            value = np.clip(value, -10.0, 10.0)
            self.dsr_a = a + self._eta * da
            self.dsr_b = b + self._eta * db
            return value
        value = np.log(np.maximum(1.0 + ret, 1e-9))
        if kind == "risk_adjusted":
            value = value - self._dd_pen * dd_change - self._to_pen * turnover
        return value

    def close(self) -> None:
        return None


# ------------------------------------------------------------------ benchmark
def benchmark_throughput(vec: Any, steps: int, *, seed: int = 0, warmup: int = 5) -> dict[str, Any]:
    """Random-action throughput of a vector env: ``{"env_steps_per_second": ...}``.

    ``steps`` vector steps are timed after ``warmup`` untimed ones; each moves
    ``vec.num_envs`` environments, so ``env_steps`` is ``steps * num_envs``.
    """
    steps = _count("steps", steps)
    vec.reset(seed=seed)
    for _ in range(max(0, warmup)):
        vec.step(vec.sample_actions())
    start = time.perf_counter()
    for _ in range(steps):
        vec.step(vec.sample_actions())
    elapsed = time.perf_counter() - start
    env_steps = steps * vec.num_envs
    return {
        "num_envs": vec.num_envs,
        "vector_steps": steps,
        "env_steps": env_steps,
        "seconds": elapsed,
        "env_steps_per_second": env_steps / elapsed if elapsed > 0 else math.inf,
    }
