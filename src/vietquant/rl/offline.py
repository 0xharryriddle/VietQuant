"""Offline reinforcement learning: logged datasets and learners that never touch the environment.

Offline (batch) RL learns a policy from a fixed set of logged transitions, which is the normal
situation in finance: you have a history of decisions and outcomes and no right to experiment.
This module has three parts.

**Datasets.**  :class:`TransitionDataset` holds ``(observation, action, reward, next
observation, terminated, truncated, behaviour probability, episode, step)`` rows plus the
action masks.  :func:`collect` logs them from any :class:`~vietquant.rl.core.Env` with a
behaviour policy whose action probabilities are known (:class:`EpsilonGreedyPolicy`,
:class:`UniformPolicy`, :class:`SoftmaxQPolicy`, a cloned :class:`BehaviourCloningAgent`): the
stored probability ``b(a|s)`` is what makes importance sampling in :mod:`vietquant.rl.ope`
valid.  Datasets convert to a :class:`~vietquant.tables.Table` and save as JSONL or Parquet;
:func:`from_runtime_recording` builds one from the decision log of a live or simulated
:mod:`vietquant.runtime` node.

**Learners** (pure Python, tabular or polynomial-linear features, all
:class:`~vietquant.rl.agents.Agent` subclasses with a JSON round trip, discrete actions unless
noted):

* :class:`FittedQAgent`: Fitted Q Iteration (Ernst, Geurts & Wehenkel 2005, JMLR 6): repeated
  regression of ``r + gamma * max_a' Q_k(s', a')`` on ``(s, a)``.  With ``bcq_threshold`` the
  maximum and the greedy policy only use actions a cloned behaviour model finds plausible
  (Fujimoto, Conti, Ghavamzadeh & Pineau 2019, "Benchmarking Batch Deep RL Algorithms",
  discrete BCQ).  The same regression with ``E_pi Q_k(s', .)`` is Fitted Q Evaluation
  (Le, Voloshin & Yue 2019), see :meth:`FittedQAgent.fit_policy_evaluation`.
* :class:`CQLAgent`: Conservative Q-Learning (Kumar, Zhou, Tucker & Levine 2020, NeurIPS)
  with the ``CQL(H)`` regulariser ``alpha * (logsumexp_a Q(s, a) - Q(s, a_data))`` added to the
  Bellman error; it lowers the value of actions the data does not support, so the greedy
  policy stays inside the data.
* :class:`BehaviourCloningAgent`: supervised imitation of the logged actions (classification
  for discrete, regression for ``Box`` actions); see also :mod:`vietquant.rl.imitation`.

Deep versions (IQL, deep CQL, ...) are in :mod:`vietquant.rl.offline_torch` (``[drl]`` extra).

**Limits.**  Offline learners can only be as good as the data's coverage: an action never
tried in a state has no information, and FQI (without a conservative term) treats it as worth
its prior ``initial_q``.  Evaluate the result with :func:`vietquant.rl.ope.evaluate_offline`
before trusting it, and with the simulator when you have one.  ``Agent.learn(env, episodes)``
on these agents collects ``episodes`` uniformly random episodes and fits on them; use ``fit``
for real data.

The module also holds :class:`FiniteMDP`, a small exactly solvable environment (optimal values
and policy values by dynamic programming) used to test learners and estimators.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from vietquant.rl.agents import (
    Record,
    _argmax,
    _check_mask,
    _dot,
    _FeatureAgent,
    _int,
    _num,
)
from vietquant.rl.core import Env
from vietquant.rl.evaluate import reset_policy_state
from vietquant.rl.spaces import Box, Discrete
from vietquant.tables import Table, require

__all__ = [
    "BehaviourCloningAgent",
    "CQLAgent",
    "EpsilonGreedyPolicy",
    "FiniteMDP",
    "FittedQAgent",
    "SoftmaxQPolicy",
    "StochasticPolicyBase",
    "TransitionDataset",
    "UniformPolicy",
    "action_probabilities",
    "baseline_policies",
    "collect",
    "from_runtime_recording",
]

Policy = Callable[..., Any]
Mask = tuple[bool, ...] | None
_DATASET_VERSION = 1


# ---------------------------------------------------------------------------- policies
def _allowed(mask: Sequence[bool] | None, n: int) -> list[int]:
    if mask is None:
        return list(range(n))
    if len(mask) != n:
        raise ValueError(f"mask must have {n} entries")
    out = [i for i, ok in enumerate(mask) if ok]
    if not out:
        raise ValueError("mask allows no action")
    return out


def _sample(probs: Sequence[float], rng: random.Random) -> int:
    u, acc, last = rng.random(), 0.0, 0
    for i, p in enumerate(probs):
        if p > 0.0:
            acc += p
            last = i
            if u < acc:
                return i
    return last


class StochasticPolicyBase:
    """A policy with explicit probabilities: ``probs(observation, mask) -> [p_0, ..., p_{n-1}]``.

    Calling it samples an action (with its own seeded generator, see :meth:`reseed`), so it
    also works as a plain ``policy(observation, info=None)`` in the evaluators.
    """

    n_actions: int

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def reseed(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def probs(
        self, observation: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        raise NotImplementedError

    def __call__(self, observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
        mask = None if info is None else info.get("action_mask")
        return _sample(self.probs(observation, mask), self._rng)


class UniformPolicy(StochasticPolicyBase):
    """Uniform over the allowed actions."""

    def __init__(self, n_actions: int, seed: int = 0) -> None:
        super().__init__(seed)
        self.n_actions = _int("n_actions", n_actions)

    def probs(
        self, observation: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        allowed = _allowed(mask, self.n_actions)
        out = [0.0] * self.n_actions
        for a in allowed:
            out[a] = 1.0 / len(allowed)
        return out


class EpsilonGreedyPolicy(StochasticPolicyBase):
    """With probability ``1 - epsilon`` the ``base`` policy's action, else uniform (allowed).

    ``base(observation, info)`` follows the evaluator convention (``info["action_mask"]``).
    Every allowed action gets probability ``>= epsilon / k``, which is what makes the logged
    data valid for importance sampling of any other policy.  The probability of the base
    action is ``1 - epsilon + epsilon / k`` with ``k`` allowed actions.
    """

    def __init__(self, base: Policy, n_actions: int, epsilon: float, seed: int = 0) -> None:
        super().__init__(seed)
        if not callable(base):
            raise ValueError("base must be a policy callable")
        self.base = base
        self.n_actions = _int("n_actions", n_actions)
        self.epsilon = _num("epsilon", epsilon, minimum=0.0, maximum=1.0)

    def reset_state(self) -> None:
        """Start a new episode for a stateful ``base``."""
        reset_policy_state(self.base)

    def probs(
        self, observation: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        allowed = _allowed(mask, self.n_actions)
        best = self.base(observation, {"action_mask": None if mask is None else tuple(mask)})
        if best not in allowed:
            raise ValueError(f"base policy chose action {best!r}, which is not allowed")
        out = [0.0] * self.n_actions
        for a in allowed:
            out[a] = self.epsilon / len(allowed)
        out[best] += 1.0 - self.epsilon
        return out


class SoftmaxQPolicy(StochasticPolicyBase):
    """Boltzmann policy ``pi(a|s) ~ exp(Q(s, a) / temperature)`` over allowed actions.

    ``agent`` is any object with ``q_values(observation) -> sequence`` (:class:`FittedQAgent`,
    :class:`CQLAgent`).  A soft target policy keeps importance weights bounded.
    """

    def __init__(self, agent: Any, temperature: float = 1.0, seed: int = 0) -> None:
        super().__init__(seed)
        self.agent = agent
        self.temperature = _num("temperature", temperature, minimum=0.0, open_low=True)
        self.n_actions = agent.action_space.n

    def probs(
        self, observation: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        allowed = _allowed(mask, self.n_actions)
        q = self.agent.q_values(observation)
        top = max(q[a] for a in allowed)
        ex = {a: math.exp((q[a] - top) / self.temperature) for a in allowed}
        total = sum(ex.values())
        out = [0.0] * self.n_actions
        for a, e in ex.items():
            out[a] = e / total
        return out


def action_probabilities(
    policy: Any, observation: Sequence[float], mask: Sequence[bool] | None, n_actions: int
) -> list[float]:
    """``pi(. | observation)`` of ``policy`` as a vector.

    Objects with ``probs(observation, mask)`` give their distribution; a plain callable
    ``policy(observation, info)`` is deterministic and gets probability 1 on its action.
    The callable receives ``info = {"action_mask": mask}`` only, so it must be a function of
    the observation and the mask (a learned agent's ``policy()``, not a rule that reads the
    environment's internals).
    """
    if hasattr(policy, "probs"):
        probs = [float(p) for p in policy.probs(observation, mask)]
        if (
            len(probs) != n_actions
            or any(p < 0.0 or not math.isfinite(p) for p in probs)
            or abs(sum(probs) - 1.0) > 1e-8
        ):
            raise ValueError("policy.probs must return n_actions probabilities summing to 1")
        return probs
    if not callable(policy):
        raise ValueError("policy must be callable or have a probs(observation, mask) method")
    action = policy(observation, {"action_mask": None if mask is None else tuple(mask)})
    if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < n_actions:
        raise ValueError(f"policy returned an invalid discrete action {action!r}")
    if mask is not None and not mask[action]:
        raise ValueError(f"policy chose masked action {action}")
    out = [0.0] * n_actions
    out[action] = 1.0
    return out


# ---------------------------------------------------------------------------- dataset
def _mask_str(mask: Mask) -> str | None:
    return None if mask is None else "".join("1" if m else "0" for m in mask)


def _mask_from(value: object) -> Mask:
    if value is None:
        return None
    if isinstance(value, str):
        if not value or set(value) - {"0", "1"}:
            raise ValueError(f"malformed mask {value!r}")
        return tuple(c == "1" for c in value)
    if isinstance(value, Sequence):
        return tuple(bool(v) for v in value)
    raise ValueError(f"malformed mask {value!r}")


def _raw_mask(data: Mapping[str, Any]) -> object:
    """A logged mask: a ``"0101"`` string or a JSON list; ``None`` when absent."""
    value = data.get("mask")
    if isinstance(value, str) and value.startswith("["):
        return json.loads(value)
    return value or None


def _optional_float(value: object) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return float(value)  # type: ignore[arg-type]


class TransitionDataset:
    """Logged transitions of whole episodes, in order.

    Rows (parallel tuples): ``observations``, ``actions`` (``int`` for ``Discrete``, tuples of
    floats for ``Box``), ``rewards``, ``next_observations``, ``terminated``, ``truncated``,
    ``episodes`` (episode id), ``steps`` (position inside the episode), and optionally
    ``behaviour_probs`` (``b(a|s)`` of the logged action, ``None`` if unknown), ``masks`` and
    ``next_masks`` (action masks before/after the step; ``None`` entries mean all valid).

    Rules checked on construction: episodes are contiguous blocks with steps ``0, 1, ...``,
    only the last row of an episode ends it and it must be ``terminated`` or ``truncated``
    (``terminated`` bootstraps from 0, ``truncated`` still bootstraps).  ``n_actions`` is
    given or inferred as ``max(action) + 1`` for discrete data.
    """

    def __init__(
        self,
        observations: Sequence[Sequence[float]],
        actions: Sequence[Any],
        rewards: Sequence[float],
        next_observations: Sequence[Sequence[float]],
        terminated: Sequence[bool],
        truncated: Sequence[bool],
        episodes: Sequence[int],
        steps: Sequence[int],
        *,
        behaviour_probs: Sequence[float | None] | None = None,
        masks: Sequence[Mask] | None = None,
        next_masks: Sequence[Mask] | None = None,
        n_actions: int | None = None,
        name: str = "",
    ) -> None:
        n = len(observations)
        if n == 0:
            raise ValueError("a dataset needs at least one transition")
        columns = {
            "actions": actions,
            "rewards": rewards,
            "next_observations": next_observations,
            "terminated": terminated,
            "truncated": truncated,
            "episodes": episodes,
            "steps": steps,
        }
        for key, col in columns.items():
            if len(col) != n:
                raise ValueError(f"{key} must have {n} entries, like observations")
        for key, opt in (
            ("behaviour_probs", behaviour_probs),
            ("masks", masks),
            ("next_masks", next_masks),
        ):
            if opt is not None and len(opt) != n:
                raise ValueError(f"{key} must have {n} entries, like observations")
        self.observations = tuple(tuple(float(x) for x in o) for o in observations)
        self.next_observations = tuple(tuple(float(x) for x in o) for o in next_observations)
        size = len(self.observations[0])
        if size == 0:
            raise ValueError("observations must not be empty")
        for o in (*self.observations, *self.next_observations):
            if len(o) != size or not all(math.isfinite(x) for x in o):
                raise ValueError(f"observations must be finite with {size} values")
        self.rewards = tuple(float(r) for r in rewards)
        if not all(math.isfinite(r) for r in self.rewards):
            raise ValueError("rewards must be finite")
        for flags in (terminated, truncated):
            if not all(isinstance(f, bool) for f in flags):
                raise ValueError("terminated and truncated must be bool")
        self.terminated = tuple(terminated)
        self.truncated = tuple(truncated)
        self.episodes = tuple(int(e) for e in episodes)
        self.steps = tuple(int(s) for s in steps)

        discrete = [isinstance(a, int) and not isinstance(a, bool) for a in actions]
        if all(discrete):
            self.actions: tuple[Any, ...] = tuple(int(a) for a in actions)
            low = min(self.actions)
            if low < 0:
                raise ValueError("discrete actions must be >= 0")
            self.n_actions: int | None = (
                max(self.actions) + 1 if n_actions is None else _int("n_actions", n_actions)
            )
            if max(self.actions) >= self.n_actions:  # type: ignore[operator]
                raise ValueError("n_actions is smaller than the largest action + 1")
            self.action_dim = 0
        elif not any(discrete):
            if n_actions is not None:
                raise ValueError("n_actions applies to discrete actions only")
            self.actions = tuple(tuple(float(x) for x in a) for a in actions)
            self.action_dim = len(self.actions[0])
            if self.action_dim == 0 or any(len(a) != self.action_dim for a in self.actions):
                raise ValueError("continuous actions must be equally long, non-empty sequences")
            if not all(math.isfinite(x) for a in self.actions for x in a):
                raise ValueError("actions must be finite")
            self.n_actions = None
        else:
            raise ValueError("actions must be all ints (discrete) or all sequences (box)")

        if behaviour_probs is None:
            self.behaviour_probs: tuple[float, ...] | None = None
        else:
            if any(p is None for p in behaviour_probs):
                if not all(p is None for p in behaviour_probs):
                    raise ValueError("behaviour_probs must be all given or all None")
                self.behaviour_probs = None
            else:
                probs = tuple(float(p) for p in behaviour_probs)  # type: ignore[arg-type]
                if self.n_actions is None:
                    raise ValueError("behaviour_probs need discrete actions")
                if not all(0.0 < p <= 1.0 for p in probs):
                    raise ValueError("behaviour_probs must lie in (0, 1]")
                self.behaviour_probs = probs
        self.masks = (
            None if masks is None else tuple(None if m is None else tuple(m) for m in masks)
        )
        self.next_masks = (
            None
            if next_masks is None
            else tuple(None if m is None else tuple(m) for m in next_masks)
        )
        for key, ms in (("masks", self.masks), ("next_masks", self.next_masks)):
            if ms is None:
                continue
            if self.n_actions is None:
                raise ValueError("masks need discrete actions")
            if any(m is not None and len(m) != self.n_actions for m in ms):
                raise ValueError(f"{key} entries must have n_actions values")
        if self.masks is not None:
            for a, m in zip(self.actions, self.masks, strict=True):
                if m is not None and not m[a]:
                    raise ValueError("a logged action is masked out by its own mask")
        self.name = name
        self.episode_bounds = self._bounds()

    def _bounds(self) -> list[tuple[int, int]]:
        n = len(self)
        bounds: list[tuple[int, int]] = []
        seen: set[int] = set()
        start = 0
        for i in range(n):
            new = i == 0 or self.episodes[i] != self.episodes[i - 1]
            if new:
                if self.steps[i] != 0 or self.episodes[i] in seen:
                    raise ValueError(
                        f"row {i}: episodes must be contiguous blocks whose steps start at 0"
                    )
                seen.add(self.episodes[i])
                start = i
            elif self.steps[i] != self.steps[i - 1] + 1:
                raise ValueError(f"row {i}: steps must increase by 1 inside an episode")
            last = i == n - 1 or self.episodes[i + 1] != self.episodes[i]
            ends = self.terminated[i] or self.truncated[i]
            if last != ends:
                raise ValueError(
                    f"row {i}: exactly the last row of an episode must be terminated or truncated"
                )
            if last:
                bounds.append((start, i + 1))
        return bounds

    # ------------------------------------------------------------------ views
    def __len__(self) -> int:
        return len(self.observations)

    @property
    def n_episodes(self) -> int:
        return len(self.episode_bounds)

    @property
    def observation_size(self) -> int:
        return len(self.observations[0])

    @property
    def discrete(self) -> bool:
        return self.n_actions is not None

    def observation_box(self) -> Box:
        """The smallest box holding every observation (a stand-in observation space)."""
        size = self.observation_size
        low = [
            min(min(o[j] for o in self.observations), min(o[j] for o in self.next_observations))
            for j in range(size)
        ]
        high = [
            max(max(o[j] for o in self.observations), max(o[j] for o in self.next_observations))
            for j in range(size)
        ]
        return Box(tuple(low), tuple(high))

    def returns(self, gamma: float = 1.0) -> list[float]:
        """Discounted return of each logged episode."""
        gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        out = []
        for lo, hi in self.episode_bounds:
            g = 0.0
            for i in range(hi - 1, lo - 1, -1):
                g = self.rewards[i] + gamma * g
            out.append(g)
        return out

    def action_counts(self) -> list[int]:
        if self.n_actions is None:
            raise ValueError("action_counts needs discrete actions")
        counts = [0] * self.n_actions
        for a in self.actions:
            counts[a] += 1
        return counts

    def describe(self) -> dict[str, Any]:
        """JSON-ready summary."""
        returns = self.returns()
        return {
            "name": self.name,
            "transitions": len(self),
            "episodes": self.n_episodes,
            "observation_size": self.observation_size,
            "n_actions": self.n_actions,
            "action_counts": self.action_counts() if self.discrete else None,
            "mean_return": sum(returns) / len(returns),
            "has_behaviour_probs": self.behaviour_probs is not None,
            "min_behaviour_prob": None
            if self.behaviour_probs is None
            else min(self.behaviour_probs),
        }

    def subset(self, episode_positions: Iterable[int]) -> TransitionDataset:
        """A dataset of the given episodes (positions ``0 .. n_episodes - 1``, repeats allowed).

        Episodes are renumbered ``0, 1, ...`` in the order given.
        """
        rows: list[int] = []
        ids: list[int] = []
        for new_id, pos in enumerate(episode_positions):
            lo, hi = self.episode_bounds[pos]
            rows.extend(range(lo, hi))
            ids.extend([new_id] * (hi - lo))
        if not rows:
            raise ValueError("subset needs at least one episode")
        steps = [self.steps[i] for i in rows]

        def pick(col: Sequence[Any] | None) -> list[Any] | None:
            return None if col is None else [col[i] for i in rows]

        return TransitionDataset(
            pick(self.observations),  # type: ignore[arg-type]
            pick(self.actions),  # type: ignore[arg-type]
            pick(self.rewards),  # type: ignore[arg-type]
            pick(self.next_observations),  # type: ignore[arg-type]
            pick(self.terminated),  # type: ignore[arg-type]
            pick(self.truncated),  # type: ignore[arg-type]
            ids,
            steps,
            behaviour_probs=pick(self.behaviour_probs),
            masks=pick(self.masks),
            next_masks=pick(self.next_masks),
            n_actions=self.n_actions,
            name=self.name,
        )

    # ------------------------------------------------------------------ tables
    def to_table(self) -> Table:
        """One row per transition; columns ``episode``, ``step``, ``obs_i``, ``action`` (or
        ``action_i``), ``reward``, ``next_obs_i``, ``terminated``, ``truncated``,
        ``behaviour_prob``, ``mask``, ``next_mask`` (masks as strings of ``0``/``1``)."""
        cols: dict[str, list[object]] = {
            "episode": list(self.episodes),
            "step": list(self.steps),
        }
        for j in range(self.observation_size):
            cols[f"obs_{j}"] = [o[j] for o in self.observations]
        if self.discrete:
            cols["action"] = list(self.actions)
        else:
            for j in range(self.action_dim):
                cols[f"action_{j}"] = [a[j] for a in self.actions]
        cols["reward"] = list(self.rewards)
        for j in range(self.observation_size):
            cols[f"next_obs_{j}"] = [o[j] for o in self.next_observations]
        cols["terminated"] = list(self.terminated)
        cols["truncated"] = list(self.truncated)
        cols["behaviour_prob"] = (
            [None] * len(self) if self.behaviour_probs is None else list(self.behaviour_probs)
        )
        cols["mask"] = (
            [None] * len(self) if self.masks is None else [_mask_str(m) for m in self.masks]
        )
        cols["next_mask"] = (
            [None] * len(self)
            if self.next_masks is None
            else [_mask_str(m) for m in self.next_masks]
        )
        return Table(cols, name=self.name or "transitions")

    @classmethod
    def from_table(cls, table: Table, *, n_actions: int | None = None) -> TransitionDataset:
        """Inverse of :meth:`to_table`.  ``n_actions`` defaults to ``max(action) + 1`` (or the
        mask length when masks are present)."""

        def indexed(prefix: str) -> list[str]:
            found = sorted(
                (int(c[len(prefix) :]), c)
                for c in table.columns
                if c.startswith(prefix) and c[len(prefix) :].isdigit()
            )
            return [c for _, c in found]

        obs_cols, next_cols = indexed("obs_"), indexed("next_obs_")
        if not obs_cols or len(obs_cols) != len(next_cols):
            raise ValueError("table needs matching obs_<i> and next_obs_<i> columns")
        for required in ("episode", "step", "reward", "terminated", "truncated"):
            if required not in table:
                raise ValueError(f"table has no {required!r} column")
        n = len(table)
        if "action" in table:
            actions: list[Any] = [int(a) for a in table["action"]]  # type: ignore[call-overload]
        else:
            acols = indexed("action_")
            if not acols:
                raise ValueError("table needs an 'action' or action_<i> columns")
            actions = [tuple(float(table[c][i]) for c in acols) for i in range(n)]  # type: ignore[arg-type]
        probs = (
            [_optional_float(p) for p in table["behaviour_prob"]]
            if "behaviour_prob" in table
            else None
        )
        masks = [_mask_from(m) for m in table["mask"]] if "mask" in table else None
        next_masks = [_mask_from(m) for m in table["next_mask"]] if "next_mask" in table else None
        if masks is not None and all(m is None for m in masks):
            masks = None
        if next_masks is not None and all(m is None for m in next_masks):
            next_masks = None
        if n_actions is None and masks is not None:
            n_actions = next(len(m) for m in masks if m is not None)
        discrete = not isinstance(actions[0], tuple)
        return cls(
            [[table[c][i] for c in obs_cols] for i in range(n)],  # type: ignore[misc]
            actions,
            [float(r) for r in table["reward"]],  # type: ignore[arg-type]
            [[table[c][i] for c in next_cols] for i in range(n)],  # type: ignore[misc]
            [bool(t) for t in table["terminated"]],
            [bool(t) for t in table["truncated"]],
            [int(e) for e in table["episode"]],  # type: ignore[call-overload]
            [int(s) for s in table["step"]],  # type: ignore[call-overload]
            behaviour_probs=probs if probs is not None and None not in probs else None,
            masks=masks,
            next_masks=next_masks,
            n_actions=n_actions if discrete else None,
            name=table.name,
        )

    # ------------------------------------------------------------------ files
    def save(self, path: str | Path) -> Path:
        """Write ``.jsonl`` (one JSON object per transition after a header line) or
        ``.parquet`` (needs ``pyarrow``, the ``[data]`` extra; ``n_actions`` kept in the file
        metadata).  The format follows the file suffix."""
        target = Path(path)
        suffix = target.suffix.lower()
        if suffix == ".jsonl":
            with target.open("w", encoding="utf-8") as handle:
                header = {
                    "vietquant_dataset": _DATASET_VERSION,
                    "n_actions": self.n_actions,
                    "name": self.name,
                }
                handle.write(json.dumps(header) + "\n")
                for i in range(len(self)):
                    row = {
                        "episode": self.episodes[i],
                        "step": self.steps[i],
                        "observation": list(self.observations[i]),
                        "action": self.actions[i] if self.discrete else list(self.actions[i]),
                        "reward": self.rewards[i],
                        "next_observation": list(self.next_observations[i]),
                        "terminated": self.terminated[i],
                        "truncated": self.truncated[i],
                        "behaviour_prob": None
                        if self.behaviour_probs is None
                        else self.behaviour_probs[i],
                        "mask": None if self.masks is None else _mask_str(self.masks[i]),
                        "next_mask": None
                        if self.next_masks is None
                        else _mask_str(self.next_masks[i]),
                    }
                    handle.write(json.dumps(row) + "\n")
            return target
        if suffix == ".parquet":
            pq = require("pyarrow.parquet")
            arrow = self.to_table().to_arrow()
            meta = {
                b"vietquant_n_actions": json.dumps(self.n_actions).encode(),
                b"vietquant_name": self.name.encode(),
            }
            pq.write_table(arrow.replace_schema_metadata(meta), str(target))
            return target
        raise ValueError("dataset files must end in .jsonl or .parquet")

    @classmethod
    def load(cls, path: str | Path) -> TransitionDataset:
        """Read a file written by :meth:`save`."""
        source = Path(path)
        suffix = source.suffix.lower()
        if suffix == ".parquet":
            pq = require("pyarrow.parquet")
            arrow = pq.read_table(str(source))
            meta = arrow.schema.metadata or {}
            n_actions = json.loads(meta.get(b"vietquant_n_actions", b"null"))
            table = Table.from_frame(arrow, name=meta.get(b"vietquant_name", b"").decode())
            return cls.from_table(table, n_actions=n_actions)
        if suffix != ".jsonl":
            raise ValueError("dataset files must end in .jsonl or .parquet")
        keys = (
            "observation",
            "action",
            "reward",
            "next_observation",
            "terminated",
            "truncated",
            "episode",
            "step",
        )
        rows: list[dict[str, Any]] = []
        header: dict[str, Any] = {}
        with source.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{source}:{number}: {exc}") from None
                if number == 1 and "vietquant_dataset" in obj:
                    header = obj
                    continue
                missing = [k for k in keys if k not in obj]
                if missing:
                    raise ValueError(f"{source}:{number}: missing fields {missing}")
                rows.append(obj)
        if not rows:
            raise ValueError(f"{source} holds no transitions")

        def col(key: str) -> list[Any]:
            return [r.get(key) for r in rows]

        probs = col("behaviour_prob")
        masks = [_mask_from(m) for m in col("mask")]
        next_masks = [_mask_from(m) for m in col("next_mask")]
        discrete = not isinstance(rows[0]["action"], list)
        return cls(
            col("observation"),
            col("action"),
            col("reward"),
            col("next_observation"),
            col("terminated"),
            col("truncated"),
            col("episode"),
            col("step"),
            behaviour_probs=None if all(p is None for p in probs) else probs,
            masks=None if all(m is None for m in masks) else masks,
            next_masks=None if all(m is None for m in next_masks) else next_masks,
            n_actions=header.get("n_actions") if discrete else None,
            name=header.get("name", ""),
        )


# ---------------------------------------------------------------------------- collection
def collect(
    env: Env,
    policy: Policy,
    episodes: int,
    seed: int = 0,
    behaviour_probs: bool = True,
    *,
    max_steps: int = 100_000,
    name: str = "",
) -> TransitionDataset:
    """Log ``episodes`` episodes of ``policy`` on ``env``.

    Episode ``i`` starts with ``env.reset(seed=seed + i)`` (the evaluators' convention).  With
    ``behaviour_probs=True`` (needs discrete actions) the policy must expose
    ``probs(observation, mask)`` such as :class:`EpsilonGreedyPolicy`; the action is drawn from
    those probabilities with ``random.Random(seed)`` and ``b(a|s)`` is stored.  A plain
    deterministic callable has no meaningful probability and is rejected; wrap it in
    ``EpsilonGreedyPolicy`` or pass ``behaviour_probs=False`` (then the data cannot be used
    for importance sampling).  With ``behaviour_probs=False`` a callable is called as
    ``policy(observation, info)`` with the evaluator ``info`` (including ``action_mask``), so
    rules that read the environment work, and ``Box`` actions are supported.
    """
    _int("episodes", episodes)
    _int("seed", seed, minimum=-(2**63))
    _int("max_steps", max_steps)
    discrete = isinstance(env.action_space, Discrete)
    stochastic = hasattr(policy, "probs")
    if behaviour_probs:
        if not discrete:
            raise ValueError("behaviour_probs needs discrete actions; pass behaviour_probs=False")
        if not stochastic:
            raise ValueError(
                "behaviour_probs=True needs a policy with probs(observation, mask) such as "
                "EpsilonGreedyPolicy(baseline, n, epsilon); a deterministic callable has no "
                "action probabilities (or pass behaviour_probs=False)"
            )
    elif not callable(policy) and not stochastic:
        raise ValueError("policy must be callable or have probs()")
    rng = random.Random(seed)
    n_actions = env.action_space.n if isinstance(env.action_space, Discrete) else None
    obs: list[Any] = []
    acts: list[Any] = []
    rews: list[float] = []
    nobs: list[Any] = []
    term: list[bool] = []
    trunc: list[bool] = []
    eps: list[int] = []
    steps: list[int] = []
    probs: list[float | None] = []
    masks: list[Mask] = []
    nmasks: list[Mask] = []
    any_mask = False
    for ep in range(episodes):
        observation, info = env.reset(seed=seed + ep)
        reset_policy_state(policy)
        mask = env.action_mask()
        for t in range(max_steps + 1):
            if t == max_steps:
                raise ValueError(f"episode exceeded max_steps={max_steps}; wrap env in TimeLimit")
            prob: float | None = None
            if behaviour_probs or (stochastic and discrete):
                p = action_probabilities(policy, observation, mask, n_actions)  # type: ignore[arg-type]
                action: Any = _sample(p, rng)
                prob = p[action] if behaviour_probs else None
            else:
                action = policy(observation, {**info, "action_mask": mask})
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_mask = env.action_mask()
            any_mask = any_mask or mask is not None or next_mask is not None
            obs.append(observation)
            acts.append(action if discrete else tuple(action))
            rews.append(float(reward))
            nobs.append(next_obs)
            term.append(terminated)
            trunc.append(truncated and not terminated)
            eps.append(ep)
            steps.append(t)
            probs.append(prob)
            masks.append(None if mask is None else tuple(mask))
            nmasks.append(None if next_mask is None else tuple(next_mask))
            observation, mask = next_obs, next_mask
            if terminated or truncated:
                break
    return TransitionDataset(
        obs,
        acts,
        rews,
        nobs,
        term,
        trunc,
        eps,
        steps,
        behaviour_probs=probs if behaviour_probs else None,
        masks=masks if any_mask else None,
        next_masks=nmasks if any_mask else None,
        n_actions=n_actions,
        name=name,
    )


# ---------------------------------------------------------------------------- recordings
_TRUE = {"1", "true", "True", "TRUE"}


def _json_field(data: Mapping[str, Any], key: str, where: str, required: bool = True) -> Any:
    if key not in data or data[key] in (None, ""):
        if required:
            raise ValueError(f"{where}: decision log entry has no {key!r}")
        return None
    value = data[key]
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            raise ValueError(f"{where}: field {key!r} is not valid JSON: {value!r}") from None
    return value


def from_runtime_recording(
    source: Any,
    *,
    message: str = "rl_decision",
    log_source: str | None = None,
    n_actions: int | None = None,
    name: str = "recording",
) -> TransitionDataset:
    """Build a dataset from the decision log of a :mod:`vietquant.runtime` recording.

    A strategy that wants its decisions usable for offline RL emits one ``LogEvent`` per
    decision with ``message == "rl_decision"`` (``source`` = the strategy name) and ``data``
    (string values; JSON for lists and numbers)::

        observation        JSON list of floats the policy saw             (required)
        action             JSON int (discrete) or list of floats          (required)
        reward             JSON float realised by this decision           (required)
        episode            any string, default "0"                        (grouping key)
        behaviour_prob     probability of the action under the logger     (optional)
        mask               JSON list of 0/1 or a "0101" string            (optional)
        terminal           "1" if this decision ended the episode         (optional)
        next_observation   JSON list; the state after the last decision  (optional)

    ``source`` is a JSONL file or directory written by the runtime's ``JsonlSink`` (read with
    :func:`vietquant.runtime.replay.read_jsonl`), a :class:`vietquant.lake.Lake` (log events
    are read with ``events(kinds=["log"])``), or an iterable of ``LogEvent`` objects or dicts
    with ``message`` and ``data``.  Decisions are grouped by ``episode`` in stream order.  The
    next observation of a decision is the observation of the following one in its episode; the
    last decision needs ``terminal`` or ``next_observation`` (a decision with neither cannot
    form a transition and is dropped).  Episodes without ``terminal`` end ``truncated``.
    ``log_source`` keeps only that ``LogEvent.source``.
    """
    if isinstance(source, str | Path):
        from vietquant.runtime.replay import read_jsonl

        stream: Iterable[Any] = read_jsonl(source)
    elif hasattr(source, "events"):
        stream = source.events(kinds=["log"])
    else:
        stream = source
    groups: dict[str, list[dict[str, Any]]] = {}
    for n, event in enumerate(stream):
        if isinstance(event, Mapping):
            msg, data, src = event.get("message"), event.get("data") or {}, event.get("source", "")
        else:
            msg = getattr(event, "message", None)
            data, src = getattr(event, "data", None) or {}, getattr(event, "source", "")
        if msg != message or (log_source is not None and src != log_source):
            continue
        where = f"decision #{n}"
        record = {
            "observation": _json_field(data, "observation", where),
            "action": _json_field(data, "action", where),
            "reward": _json_field(data, "reward", where),
            "prob": _json_field(data, "behaviour_prob", where, required=False),
            "mask": _raw_mask(data),
            "terminal": str(data.get("terminal", "")) in _TRUE,
            "next": _json_field(data, "next_observation", where, required=False),
        }
        groups.setdefault(str(data.get("episode", "0")), []).append(record)
    cols: dict[str, list[Any]] = {
        k: []
        for k in (
            "obs",
            "act",
            "rew",
            "nobs",
            "term",
            "trunc",
            "ep",
            "step",
            "prob",
            "mask",
            "nmask",
        )
    }
    ep_id = 0
    for records in groups.values():
        rows: list[tuple[dict[str, Any], Any, bool, bool, Mask]] = []
        for t, rec in enumerate(records):
            nxt_mask = (
                _mask_from(records[t + 1]["mask"])
                if t + 1 < len(records) and records[t + 1]["mask"] is not None
                else None
            )
            if t + 1 < len(records):
                rows.append((rec, records[t + 1]["observation"], False, False, nxt_mask))
            elif rec["terminal"]:
                rows.append((rec, rec["observation"], True, False, None))
            elif rec["next"] is not None:
                rows.append((rec, rec["next"], False, True, None))
        if not rows:
            continue
        rec, nxt, term, trunc, nmask = rows[-1]
        if not (term or trunc):
            # the final decision had neither terminal nor next_observation and was dropped: the
            # episode ends truncated at the state that decision observed
            rows[-1] = (rec, nxt, False, True, nmask)
        for t, (rec, nxt, term, trunc, nmask) in enumerate(rows):
            cols["obs"].append(rec["observation"])
            cols["act"].append(
                rec["action"] if isinstance(rec["action"], int) else tuple(rec["action"])
            )
            cols["rew"].append(rec["reward"])
            cols["nobs"].append(nxt)
            cols["term"].append(term)
            cols["trunc"].append(trunc)
            cols["ep"].append(ep_id)
            cols["step"].append(t)
            cols["prob"].append(rec["prob"])
            cols["mask"].append(_mask_from(rec["mask"]))
            cols["nmask"].append(nmask)
        ep_id += 1
    if not cols["obs"]:
        raise ValueError(f"no usable {message!r} decisions in the recording")
    probs = cols["prob"]
    if any(p is None for p in probs) and not all(p is None for p in probs):
        raise ValueError("behaviour_prob must be logged for every decision or for none")
    return TransitionDataset(
        cols["obs"],
        cols["act"],
        cols["rew"],
        cols["nobs"],
        cols["term"],
        cols["trunc"],
        cols["ep"],
        cols["step"],
        behaviour_probs=None if probs[0] is None else probs,
        masks=None if all(m is None for m in cols["mask"]) else cols["mask"],
        next_masks=None if all(m is None for m in cols["nmask"]) else cols["nmask"],
        n_actions=n_actions if isinstance(cols["act"][0], int) else None,
        name=name,
    )


# ---------------------------------------------------------------------------- linear algebra
def _cholesky(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError("normal equations are singular; increase ridge")
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def _chol_solve(low: list[list[float]], b: Sequence[float]) -> list[float]:
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(low[i][k] * y[k] for k in range(i))) / low[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(low[k][i] * x[k] for k in range(i + 1, n))) / low[i][i]
    return x


def _gram(rows: Sequence[Sequence[float]], size: int, ridge: float) -> list[list[float]]:
    g = [[0.0] * size for _ in range(size)]
    for phi in rows:
        for i in range(size):
            pi = phi[i]
            gi = g[i]
            for j in range(i + 1):
                gi[j] += pi * phi[j]
    for i in range(size):
        for j in range(i):
            g[j][i] = g[i][j]
        g[i][i] += ridge
    return g


# ---------------------------------------------------------------------------- offline base
class _QModel:
    """Action values ``Q(s, a)``: a table over bins or linear weights over polynomial features."""

    def __init__(self, tabular: bool, n_actions: int, n_features: int, initial_q: float) -> None:
        self.tabular, self.n, self.q0 = tabular, n_actions, initial_q
        self.default = [initial_q] * n_actions
        self.table: dict[tuple[int, ...], list[float]] = {}
        self.w: list[list[float]] = (
            [] if tabular else [[initial_q] + [0.0] * (n_features - 1) for _ in range(n_actions)]
        )

    def q(self, f: Any) -> list[float]:
        if self.tabular:
            return self.table.get(f, self.default)
        return [_dot(row, f) for row in self.w]

    def copy(self) -> _QModel:
        out = _QModel(self.tabular, self.n, len(self.w[0]) if self.w else 0, self.q0)
        out.table = {k: list(v) for k, v in self.table.items()}
        out.w = [list(r) for r in self.w]
        return out

    def update(self, f: Any, grads: Sequence[tuple[int, float]], lr: float) -> None:
        """``param_b -= lr * g_b`` for ``Q(s, b)`` (normalised by ``phi . phi`` when linear)."""
        if self.tabular:
            row = self.table.get(f)
            if row is None:
                row = self.table[f] = list(self.default)
            for b, g in grads:
                row[b] -= lr * g
            return
        step = lr / _dot(f, f)
        for b, g in grads:
            w, s = self.w[b], step * g
            for j, x in enumerate(f):
                w[j] -= s * x

    def max_change(self, old: _QModel) -> float:
        """Largest parameter change from ``old`` (bins or weights of this model)."""
        if self.tabular:
            return max(
                (
                    abs(u - v)
                    for key, row in self.table.items()
                    for u, v in zip(row, old.table.get(key, old.default), strict=True)
                ),
                default=0.0,
            )
        return max(
            abs(u - v)
            for w, o in zip(self.w, old.w, strict=True)
            for u, v in zip(w, o, strict=True)
        )

    def to_json(self) -> dict[str, Any]:
        if self.tabular:
            return {"table": [[list(k), list(v)] for k, v in sorted(self.table.items())]}
        return {"w": [list(r) for r in self.w]}

    def load_json(self, data: Mapping[str, Any]) -> None:
        if self.tabular:
            table = {tuple(int(i) for i in k): [float(x) for x in v] for k, v in data["table"]}
            if any(len(v) != self.n for v in table.values()):
                raise ValueError("malformed agent state: Q rows must have one value per action")
            self.table = table
        else:
            w = [[float(x) for x in row] for row in data["w"]]
            if len(w) != self.n or any(len(r) != len(self.w[0]) for r in w):
                raise ValueError("malformed agent state: weight shape does not match the agent")
            self.w = w


class _Regression:
    """One regression step of fitted Q iteration on a fixed set of rows.

    Tabular: per (bin, action) the mean target, shrunk toward ``initial_q`` by ``ridge``
    pseudo-counts.  Linear: ridge least squares on the features per action, the intercept
    shrunk toward ``initial_q``.  Actions (or bins) without rows keep ``initial_q``.
    """

    def __init__(
        self, agent: FittedQAgent, feats: Sequence[Any], actions: Sequence[int], rows: Iterable[int]
    ) -> None:
        self.agent, self.feats = agent, feats
        self.groups: dict[Any, list[int]] = {}
        self.by_action: list[list[int]] = [[] for _ in range(agent._n)]
        for i in rows:
            if agent.features == "tabular":
                self.groups.setdefault((feats[i], actions[i]), []).append(i)
            else:
                self.by_action[actions[i]].append(i)
        self.chols = [
            _cholesky(_gram([feats[i] for i in r], agent.n_features, agent.ridge)) if r else None
            for r in self.by_action
        ]

    def fit(self, y: Sequence[float]) -> _QModel:
        """A fresh model fitted to the targets ``y[i]`` of the rows."""
        agent = self.agent
        lam, q0 = agent.ridge, agent.initial_q
        model = agent._new_model()
        for (key, a), rows in self.groups.items():
            row = model.table.setdefault(key, list(model.default))
            row[a] = (sum(y[i] for i in rows) + lam * q0) / (len(rows) + lam)
        width = agent.n_features
        for a, chol in enumerate(self.chols):
            if chol is None:
                continue
            b = [lam * (q0 if j == 0 else 0.0) for j in range(width)]
            for i in self.by_action[a]:
                phi, yi = self.feats[i], y[i]
                for j in range(width):
                    b[j] += phi[j] * yi
            model.w[a] = _chol_solve(chol, b)
        return model


class _OfflineBase(_FeatureAgent):
    """Features (``tabular`` bins or ``linear`` polynomial), dataset checks and ``learn``."""

    #: whether ``learn(env)`` (random-policy data collection) makes sense
    learn_from_random: ClassVar[bool] = True

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        features: str = "tabular",
        bins: int | Sequence[int] = 10,
        degree: int = 1,
        bounds: Sequence[Sequence[float]] | str | None = None,
        **base: Any,
    ) -> None:
        if bounds is None and isinstance(observation_space, Box) and not observation_space.bounded:
            bounds = "observed"
        super().__init__(observation_space, action_space, bounds=bounds, **base)
        if features not in ("tabular", "linear"):
            raise ValueError("features must be 'tabular' or 'linear'")
        self.features = features
        size = observation_space.shape[0]
        if isinstance(bins, int):  # a bool too: _int rejects it by name
            self._bins = [_int("bins", bins)] * size
        else:
            self._bins = [_int("bins", b) for b in bins]
            if len(self._bins) != size:
                raise ValueError(f"bins must have {size} entries")
        self._set_degree(degree)
        self._n = action_space.n if isinstance(action_space, Discrete) else 0

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "features": self.features,
            "bins": list(self._bins),
            "degree": self.degree,
        }

    def _feat(self, observation: Sequence[float]) -> Any:
        u = self._scaled(observation)
        if self.features == "tabular":
            return tuple(
                min(b - 1, int((x + 1.0) / 2.0 * b)) for x, b in zip(u, self._bins, strict=True)
            )
        phi = [1.0, *u]
        for combo in self._terms:
            p = 1.0
            for i in combo:
                p *= u[i]
            phi.append(p)
        return phi

    def _check_dataset(self, dataset: TransitionDataset, *, discrete: bool = True) -> None:
        if dataset.observation_size != self.observation_space.shape[0]:
            raise ValueError("dataset observation size differs from the agent's")
        if discrete:
            if dataset.n_actions != self._n:
                raise ValueError(
                    f"dataset has n_actions={dataset.n_actions}, the agent has {self._n}"
                )
        elif isinstance(self.action_space, Box):
            if dataset.discrete or dataset.action_dim != self.action_space.shape[0]:
                raise ValueError("dataset actions do not match the agent's Box action space")
        elif dataset.n_actions != self._n:
            raise ValueError(f"dataset has n_actions={dataset.n_actions}, the agent has {self._n}")
        if self._low is None:
            self._set_observed_bounds(dataset.observations, dataset.next_observations)

    def _set_observed_bounds(self, *groups: Iterable[Sequence[float]]) -> None:
        size = self.observation_space.shape[0]
        low, high = [math.inf] * size, [-math.inf] * size
        for group in groups:
            for o in group:
                for j, x in enumerate(o):
                    low[j], high[j] = min(low[j], x), max(high[j], x)
        self._low, self._high = low, high

    def learn(
        self,
        env: Env,
        episodes: int,
        *,
        seed: int,
        callback: Callable[[Record], None] | None = None,
    ) -> list[Record]:
        """Collect ``episodes`` uniformly random episodes from ``env`` and :meth:`fit` on them."""
        _int("episodes", episodes)
        _int("seed", seed, minimum=-(2**63))
        if not self.learn_from_random:
            raise ValueError(
                f"{self.name} needs demonstrations: use fit(dataset) or vietquant.rl.imitation"
            )
        self._check_env(env)
        data = collect(env, UniformPolicy(self._n, seed), episodes, seed, True)
        self._rng = random.Random(seed)
        history = self.fit(data)
        last = history[-1] if history else {}
        extra = {f"fit_{k}": v for k, v in last.items() if k != "iteration"}
        records: list[Record] = []
        for i, (lo, hi) in enumerate(data.episode_bounds):
            self.episodes_done += 1
            record = {"episode": i, "reward": sum(data.rewards[lo:hi]), "steps": hi - lo, **extra}
            records.append(record)
            if callback is not None:
                callback(record)
        return records

    def fit(self, dataset: TransitionDataset) -> list[Record]:
        raise NotImplementedError


class _QAgentBase(_OfflineBase):
    """Shared by FQI and CQL: ``gamma``, ``initial_q`` and the Q model."""

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        gamma: float = 0.99,
        initial_q: float = 0.0,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        self.initial_q = _num("initial_q", initial_q)
        self._model = self._new_model()

    def _new_model(self) -> _QModel:
        return _QModel(self.features == "tabular", self._n, self.n_features, self.initial_q)

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "gamma": self.gamma, "initial_q": self.initial_q}

    def q_values(self, observation: Sequence[float]) -> list[float]:
        """``Q(observation, a)`` for every action."""
        return list(self._model.q(self._feat(observation)))

    def _allowed(
        self, observation: Sequence[float], mask: Sequence[bool] | None
    ) -> Sequence[bool] | None:
        return mask

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> int:
        """Greedy action over allowed actions (``explore`` is ignored: offline agents are
        evaluated greedily); ties go to the lowest index."""
        mask = _check_mask(mask, self._n)
        return _argmax(self.q_values(observation), self._allowed(observation, mask), None)

    def _state(self) -> dict[str, Any]:
        return {"model": self._model.to_json()}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._model.load_json(state["model"])

    # -- shared dataset preparation
    def _prepare(self, dataset: TransitionDataset) -> dict[str, Any]:
        self._check_dataset(dataset)
        n = len(dataset)
        feats = [self._feat(o) for o in dataset.observations]
        nfeats = [self._feat(o) for o in dataset.next_observations]
        cur_allowed = [tuple(_allowed(m, self._n)) for m in (dataset.masks or [None] * n)]
        next_allowed = [tuple(_allowed(m, self._n)) for m in (dataset.next_masks or [None] * n)]
        return {"feats": feats, "nfeats": nfeats, "cur": cur_allowed, "next": next_allowed}

    def _backup(
        self,
        model: _QModel,
        dataset: TransitionDataset,
        prep: Mapping[str, Any],
        next_probs: Sequence[Sequence[float]] | None,
        next_allowed: Sequence[Sequence[int]],
    ) -> list[float]:
        gamma, out = self.gamma, []
        for i in range(len(dataset)):
            r = dataset.rewards[i]
            if dataset.terminated[i]:
                out.append(r)
                continue
            qn = model.q(prep["nfeats"][i])
            if next_probs is None:
                allowed = next_allowed[i]
                boot = max(qn[a] for a in allowed) if allowed else 0.0
            else:
                boot = sum(p * q for p, q in zip(next_probs[i], qn, strict=True))
            out.append(r + gamma * boot)
        return out


# ---------------------------------------------------------------------------- FQI
class FittedQAgent(_QAgentBase):
    """Fitted Q Iteration with a tabular or ridge-linear regressor (Ernst et al. 2005).

    ``Q_0 = initial_q``; ``Q_{k+1}`` regresses ``y = r + gamma * max_{a'} Q_k(s', a')`` (0 for
    ``terminated`` rows) on ``(s, a)``: per action, the mean of ``y`` in each bin
    (``features="tabular"``, ``bins`` per dimension, ``ridge`` pseudo-count shrinking toward
    ``initial_q``) or ridge least squares on ``[1, u, polynomial terms]`` up to ``degree``
    (``features="linear"``).  Iterates until the parameters move less than ``tol`` or
    ``iterations`` is reached.  The max is over the next state's allowed actions
    (``next_masks`` in the data).

    ``bcq_threshold=tau`` (discrete BCQ, Fujimoto et al. 2019) first clones the behaviour with
    :class:`BehaviourCloningAgent` and then only allows actions with ``p(a|s) >= tau *
    max_a p(a|s)`` in the backup and the greedy policy, which avoids bootstrapping from
    unsupported actions.  ``tau = 0`` or ``None`` disables it.

    **Limits.**  A (state, action) pair absent from the data keeps ``initial_q``, however bad
    the action: with negative rewards FQI is then over-optimistic exactly where it knows
    nothing (compare :class:`CQLAgent`).  There is no convergence guarantee with linear
    features off-policy.
    """

    name = "fitted_q"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        iterations: int = 60,
        tol: float = 1e-8,
        ridge: float = 1e-6,
        bcq_threshold: float | None = None,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.iterations = _int("iterations", iterations)
        self.tol = _num("tol", tol, minimum=0.0)
        self.ridge = _num("ridge", ridge, minimum=0.0, open_low=True)
        self.bcq_threshold = (
            None
            if bcq_threshold is None
            else _num("bcq_threshold", bcq_threshold, minimum=0.0, maximum=1.0)
        )
        self._bc: BehaviourCloningAgent | None = None

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "iterations": self.iterations,
            "tol": self.tol,
            "ridge": self.ridge,
            "bcq_threshold": self.bcq_threshold,
        }

    # -- BCQ filter
    def _plausible(
        self, observation: Sequence[float], mask: Sequence[bool] | None
    ) -> list[bool] | None:
        if self._bc is None or not self.bcq_threshold:
            return None if mask is None else list(mask)
        p = self._bc.probs(observation, mask)
        top = max(p)
        return [p[a] >= self.bcq_threshold * top and p[a] > 0.0 for a in range(self._n)]

    def _allowed(
        self, observation: Sequence[float], mask: Sequence[bool] | None
    ) -> Sequence[bool] | None:
        keep = self._plausible(observation, mask)
        return keep if keep is not None and any(keep) else mask

    # -- fitting
    def fit(self, dataset: TransitionDataset) -> list[Record]:
        """Run FQI on ``dataset``; returns one record per iteration (``iteration``, ``delta``,
        ``mean_target``).  Starts from ``initial_q`` every time."""
        return self._fit(dataset, None)

    def fit_policy_evaluation(
        self, dataset: TransitionDataset, next_probs: Sequence[Sequence[float]]
    ) -> list[Record]:
        """Fitted Q Evaluation (Le, Voloshin & Yue 2019): the same regression with the target
        ``r + gamma * sum_a' pi(a'|s') Q_k(s', a')``.  ``next_probs[i]`` is ``pi(. | s'_i)``
        of the evaluated policy for row ``i``.  Afterwards :meth:`q_values` is ``Q^pi``."""
        if len(next_probs) != len(dataset):
            raise ValueError("next_probs needs one distribution per transition")
        return self._fit(dataset, next_probs)

    def _fit(
        self, dataset: TransitionDataset, next_probs: Sequence[Sequence[float]] | None
    ) -> list[Record]:
        prep = self._prepare(dataset)
        next_allowed: Sequence[Sequence[int]] = prep["next"]
        if next_probs is None and self.bcq_threshold:
            bc = BehaviourCloningAgent(
                self.observation_space,
                self.action_space,
                features=self.features,
                bins=self._bins,
                degree=self.degree,
                bounds=[[lo, hi] for lo, hi in zip(self._low, self._high, strict=True)],  # type: ignore[arg-type]
                seed=self.seed,
            )
            bc.fit(dataset)
            self._bc = bc
            filtered = []
            for i in range(len(dataset)):
                keep = self._plausible(
                    dataset.next_observations[i],
                    dataset.next_masks[i] if dataset.next_masks else None,
                )
                allowed = [a for a in next_allowed[i] if keep is None or keep[a]]
                filtered.append(allowed or list(next_allowed[i]))
            next_allowed = filtered
        else:
            self._bc = None
        regression = _Regression(self, prep["feats"], dataset.actions, range(len(dataset)))
        model = self._new_model()
        records: list[Record] = []
        for k in range(self.iterations):
            y = self._backup(model, dataset, prep, next_probs, next_allowed)
            new = regression.fit(y)
            delta = new.max_change(model)
            model = new
            records.append({"iteration": k, "delta": delta, "mean_target": sum(y) / len(y)})
            if delta < self.tol:
                break
        self._model = model
        return records

    def _state(self) -> dict[str, Any]:
        state = super()._state()
        if self._bc is not None:
            state["bc"] = {
                "params": self._bc._params(),
                "low": self._bc._low,
                "high": self._bc._high,
                "state": self._bc._state(),
            }
        return state

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        data = state.get("bc")
        if data is not None:
            bc = BehaviourCloningAgent(self.observation_space, self.action_space, **data["params"])
            bc._low = [float(v) for v in data["low"]]
            bc._high = [float(v) for v in data["high"]]
            bc._load_state(data["state"])
            self._bc = bc


# ---------------------------------------------------------------------------- CQL
class CQLAgent(_QAgentBase):
    """Conservative Q-Learning, discrete actions, tabular or linear ``Q`` (Kumar et al. 2020).

    Per outer iteration a frozen copy of ``Q`` gives targets ``y = r + gamma * max Q_tgt(s', .)``
    and ``Q`` is trained by SGD (``epochs`` passes over the shuffled data) on the per-sample loss

        ``0.5 * (Q(s, a) - y)^2 + alpha * (logsumexp_{a'} Q(s, a') - Q(s, a))``

    where the log-sum-exp runs over the allowed actions of ``s``.  The second term (CQL(H),
    eq. 4 of the paper) pushes down the values of actions in proportion to their softmax
    weight and up for the logged action, so unsupported actions get low values: the learned
    ``Q`` lower-bounds the true value of the learned policy in the tabular case for large
    enough ``alpha``.  ``alpha = 0`` gives plain (SGD) fitted Q iteration.  The learning rate
    decays geometrically from ``lr`` to ``lr * lr_final`` over the run; updates are normalised
    by ``phi . phi`` for linear features.

    **Limits.**  Too large an ``alpha`` makes the policy imitate the behaviour (values of
    taken actions win regardless of reward); too small gives FQI's over-optimism.  SGD noise
    means values are accurate to about the noise of the final learning rate.
    """

    name = "cql"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        alpha: float = 1.0,
        iterations: int = 30,
        epochs: int = 3,
        lr: float = 0.2,
        lr_final: float = 0.05,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.alpha = _num("alpha", alpha, minimum=0.0)
        self.iterations = _int("iterations", iterations)
        self.epochs = _int("epochs", epochs)
        self.lr = _num("lr", lr, minimum=0.0, maximum=1.0, open_low=True)
        self.lr_final = _num("lr_final", lr_final, minimum=0.0, maximum=1.0, open_low=True)

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "alpha": self.alpha,
            "iterations": self.iterations,
            "epochs": self.epochs,
            "lr": self.lr,
            "lr_final": self.lr_final,
        }

    def fit(self, dataset: TransitionDataset, *, seed: int | None = None) -> list[Record]:
        """Train on ``dataset`` from ``initial_q``; ``seed`` (optional) reseeds the shuffling.
        Returns one record per outer iteration: ``td_loss``, ``cql_penalty`` (mean over the
        last epoch) and ``mean_q``."""
        prep = self._prepare(dataset)
        if seed is not None:
            self._rng = random.Random(seed)
        rng = self._rng
        model = self._new_model()
        feats, acts, cur = prep["feats"], dataset.actions, prep["cur"]
        n, alpha = len(dataset), self.alpha
        order = list(range(n))
        total_epochs = self.iterations * self.epochs
        decay = self.lr_final ** (1.0 / max(1, total_epochs - 1))
        lr, records = self.lr, []
        exp = math.exp
        for k in range(self.iterations):
            target = model.copy()
            y = self._backup(target, dataset, prep, None, prep["next"])
            td_sum = pen_sum = 0.0
            for epoch in range(self.epochs):
                rng.shuffle(order)
                last = epoch == self.epochs - 1
                for i in order:
                    f, a, allowed = feats[i], acts[i], cur[i]
                    q = model.q(f)
                    top = max(q[b] for b in allowed)
                    ex = [exp(q[b] - top) for b in allowed]
                    z = sum(ex)
                    td = q[a] - y[i]
                    grads = []
                    for b, e in zip(allowed, ex, strict=True):
                        g = alpha * e / z
                        if b == a:
                            g += td - alpha
                        grads.append((b, g))
                    if last:
                        td_sum += td * td
                        pen_sum += top + math.log(z) - q[a]
                    model.update(f, grads, lr)
                lr *= decay
            records.append(
                {
                    "iteration": k,
                    "td_loss": 0.5 * td_sum / n,
                    "cql_penalty": pen_sum / n,
                    "mean_q": sum(sum(model.q(f)) / self._n for f in feats[:: max(1, n // 200)])
                    / len(feats[:: max(1, n // 200)]),
                }
            )
        self._model = model
        return records


# ---------------------------------------------------------------------------- BC
class BehaviourCloningAgent(_OfflineBase):
    """Supervised imitation of logged actions (``Discrete`` and ``Box`` action spaces).

    *Discrete*: ``p(a|s)`` is a smoothed frequency per bin (``features="tabular"``:
    ``(count_sa + smoothing * p_global(a)) / (count_s + smoothing)``, so an unseen state falls
    back to the data's most common action) or a softmax regression on polynomial features
    (``features="linear"``, SGD for ``epochs`` passes with learning rate ``lr`` and weight decay
    ``l2``).  ``act`` is the most probable allowed action, :meth:`probs` the distribution
    (usable as a stochastic behaviour or target policy).  *Box*: the action in unit coordinates
    (``[-1, 1]`` spans the box) is the per-bin mean (shrunk toward the global mean with
    ``smoothing``) or ridge regression on the features, clipped to the box.

    Plain BC suffers compounding error: a small mistake drives the agent to states the
    demonstrations never visited, where it has no data (Ross, Gordon & Bagnell 2011); see
    :func:`vietquant.rl.imitation.dagger`.  ``learn(env)`` is not supported (no demonstrations).
    """

    name = "behaviour_cloning"
    action_kinds = (Discrete, Box)
    learn_from_random = False

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        smoothing: float = 1.0,
        ridge: float = 1e-3,
        l2: float = 1e-4,
        epochs: int = 30,
        lr: float = 0.3,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.smoothing = _num("smoothing", smoothing, minimum=0.0)
        self.ridge = _num("ridge", ridge, minimum=0.0, open_low=True)
        self.l2 = _num("l2", l2, minimum=0.0)
        self.epochs = _int("epochs", epochs)
        self.lr = _num("lr", lr, minimum=0.0, maximum=1.0, open_low=True)
        self._dim = action_space.shape[0] if isinstance(action_space, Box) else self._n
        # tabular: key -> counts (discrete) or [sum_u..., n] (box); linear: weights
        self._table: dict[tuple[int, ...], list[float]] = {}
        self._prior = [1.0 / self._dim] * self._dim if self._n else [0.0] * self._dim
        self._w: list[list[float]] = [[0.0] * self.n_features for _ in range(self._dim)]
        self._fitted = False

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "smoothing": self.smoothing,
            "ridge": self.ridge,
            "l2": self.l2,
            "epochs": self.epochs,
            "lr": self.lr,
        }

    # -- fitting
    def fit(self, dataset: TransitionDataset, *, seed: int | None = None) -> list[Record]:
        """Fit to the logged ``(observation, action)`` pairs; returns one record
        (``samples``, ``loss``: cross-entropy or mean squared error on the data)."""
        self._check_dataset(dataset, discrete=self._n > 0)
        return self.fit_arrays(dataset.observations, dataset.actions, seed=seed)

    def fit_arrays(
        self,
        observations: Sequence[Sequence[float]],
        actions: Sequence[Any],
        *,
        seed: int | None = None,
    ) -> list[Record]:
        """Fit to parallel sequences of observations and expert actions (ints or float
        sequences).  Replaces any earlier fit."""
        if len(observations) != len(actions) or not observations:
            raise ValueError("observations and actions must be non-empty and equally long")
        if self._low is None:
            self._set_observed_bounds(observations)
        if seed is not None:
            self._rng = random.Random(seed)
        feats = [self._feat(o) for o in observations]
        n = len(feats)
        if self._n:
            targets: list[Any] = [int(a) for a in actions]
            if any(not 0 <= a < self._n for a in targets):
                raise ValueError("expert actions must be in 0 .. n_actions - 1")
            counts = [0.0] * self._n
            for a in targets:
                counts[a] += 1.0
            self._prior = [c / n for c in counts]
        else:
            assert isinstance(self.action_space, Box)
            targets = []
            for a in actions:
                if len(a) != self._dim:
                    raise ValueError(f"actions must have {self._dim} values")
                targets.append(
                    [
                        max(-1.0, min(1.0, (float(x) - m) / h))
                        for x, m, h in zip(a, self._mid, self._half, strict=True)
                    ]
                )
            self._prior = [sum(t[j] for t in targets) / n for j in range(self._dim)]
        loss = 0.0
        if self.features == "tabular":
            table: dict[tuple[int, ...], list[float]] = {}
            width = self._dim if self._n else self._dim + 1
            for f, t in zip(feats, targets, strict=True):
                row = table.setdefault(f, [0.0] * width)
                if self._n:
                    row[t] += 1.0
                else:
                    for j in range(self._dim):
                        row[j] += t[j]
                    row[-1] += 1.0
            self._table = table
            self._fitted = True
            loss = self._loss(feats, targets)
        elif self._n:
            self._fit_softmax(feats, targets)
            loss = self._loss(feats, targets)
        else:
            low = _cholesky(_gram(feats, self.n_features, self.ridge))
            for j in range(self._dim):
                b = [0.0] * self.n_features
                for f, t in zip(feats, targets, strict=True):
                    for k in range(self.n_features):
                        b[k] += f[k] * t[j]
                self._w[j] = _chol_solve(low, b)
            self._fitted = True
            loss = self._loss(feats, targets)
        return [{"iteration": 0, "samples": n, "loss": loss}]

    def _fit_softmax(self, feats: Sequence[Sequence[float]], targets: Sequence[int]) -> None:
        rng = self._rng
        w = [[0.0] * self.n_features for _ in range(self._n)]
        order = list(range(len(feats)))
        decay = 0.1 ** (1.0 / max(1, self.epochs - 1))
        lr = self.lr
        for _ in range(self.epochs):
            rng.shuffle(order)
            for i in order:
                f = feats[i]
                logits = [_dot(row, f) for row in w]
                top = max(logits)
                ex = [math.exp(v - top) for v in logits]
                z = sum(ex)
                step = lr / _dot(f, f)
                for b in range(self._n):
                    g = ex[b] / z - (1.0 if b == targets[i] else 0.0)
                    row = w[b]
                    for j, x in enumerate(f):
                        row[j] -= step * g * x + lr * self.l2 * row[j]
            lr *= decay
        self._w = w
        self._fitted = True

    def _loss(self, feats: Sequence[Any], targets: Sequence[Any]) -> float:
        total = 0.0
        for f, t in zip(feats, targets, strict=True):
            if self._n:
                total -= math.log(max(self._probs_f(f, None)[t], 1e-12))
            else:
                u = self._unit_f(f)
                total += sum((a - b) ** 2 for a, b in zip(u, t, strict=True)) / self._dim
        return total / len(feats)

    # -- prediction
    def _probs_f(self, f: Any, mask: Sequence[bool] | None) -> list[float]:
        if self.features == "tabular":
            row = self._table.get(f)
            if row is None:
                p = list(self._prior)
            else:
                s, tot = self.smoothing, sum(row)
                p = [
                    (c + s * q) / (tot + s) if tot + s > 0 else q
                    for c, q in zip(row, self._prior, strict=True)
                ]
        else:
            logits = [_dot(row, f) for row in self._w]
            top = max(logits)
            ex = [math.exp(v - top) for v in logits]
            z = sum(ex)
            p = [e / z for e in ex]
        if mask is not None:
            p = [v if ok else 0.0 for v, ok in zip(p, mask, strict=True)]
            total = sum(p)
            if total <= 0.0:
                allowed = _allowed(mask, self._n)
                p = [1.0 / len(allowed) if i in allowed else 0.0 for i in range(self._n)]
            else:
                p = [v / total for v in p]
        return p

    def _unit_f(self, f: Any) -> list[float]:
        if self.features == "tabular":
            row = self._table.get(f)
            if row is None:
                return list(self._prior)
            n, s = row[-1], self.smoothing
            return [
                (row[j] + s * self._prior[j]) / (n + s) if n + s > 0 else self._prior[j]
                for j in range(self._dim)
            ]
        return [max(-1.0, min(1.0, _dot(w, f))) for w in self._w]

    def probs(
        self, observation: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        """Action distribution of the cloned behaviour (discrete actions only)."""
        if not self._n:
            raise ValueError("probs needs discrete actions")
        return self._probs_f(self._feat(observation), _check_mask(mask, self._n))

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        """Most probable allowed action (discrete) or the regressed action (box); ``explore``
        is ignored."""
        f = self._feat(observation)
        if self._n:
            return _argmax(self._probs_f(f, _check_mask(mask, self._n)), mask, None)
        return self._unit_to_action(self._unit_f(f))

    def _state(self) -> dict[str, Any]:
        return {
            "fitted": self._fitted,
            "prior": list(self._prior),
            "table": [[list(k), list(v)] for k, v in sorted(self._table.items())],
            "w": [list(r) for r in self._w],
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._fitted = bool(state["fitted"])
        self._prior = [float(x) for x in state["prior"]]
        self._table = {tuple(int(i) for i in k): [float(x) for x in v] for k, v in state["table"]}
        w = [[float(x) for x in r] for r in state["w"]]
        if len(w) != self._dim or any(len(r) != self.n_features for r in w):
            raise ValueError("malformed agent state: weight shape does not match the agent")
        self._w = w


# ---------------------------------------------------------------------------- FiniteMDP
class FiniteMDP(Env):
    """A small finite MDP with exact solutions, for testing learners and estimators.

    ``transitions[s][a]`` lists ``(probability, next_state, reward)`` outcomes; states in
    ``terminal`` end the episode (``terminated``) when entered; after ``horizon`` steps a
    non-terminal episode is ``truncated``.  The initial state is drawn from ``start``
    (probabilities per state).  The observation is the state index as a one-element tuple.

    Reward: the outcome's reward, paid on the step.  Information: ``info`` holds ``state`` and
    ``next_state``.  Seeding: ``reset(seed=s)`` seeds one generator that all later episodes
    continue.

    **Reference solutions** (the point of this class): :meth:`optimal_q` (value iteration, the
    stationary ``gamma``-discounted optimum), :meth:`policy_q` (stationary ``Q^pi``) and
    :meth:`policy_value` (expected discounted return from ``start``; with ``horizon`` set it
    is the exact finite-horizon value of the episodes this environment plays, including the
    truncation).  Baselines: :func:`baseline_policies`.
    """

    id: ClassVar[str] = "vietquant/FiniteMDP-v0"
    action_names: tuple[str, ...]

    def __init__(
        self,
        transitions: Sequence[Sequence[Sequence[tuple[float, int, float]]]],
        *,
        start: Sequence[float] | None = None,
        terminal: Iterable[int] = (),
        horizon: int = 50,
    ) -> None:
        n = len(transitions)
        if n < 2:
            raise ValueError("transitions needs at least 2 states")
        k = len(transitions[0])
        if k < 1:
            raise ValueError("transitions[s] needs at least one action")
        self.terminal = frozenset(_int("terminal state", s, 0) for s in terminal)
        if any(s >= n for s in self.terminal):
            raise ValueError("terminal states must be valid state indices")
        rows: list[list[list[tuple[float, int, float]]]] = []
        for s, per_action in enumerate(transitions):
            if len(per_action) != k:
                raise ValueError(f"state {s} must have {k} actions")
            out_s = []
            for a, outcomes in enumerate(per_action):
                total = 0.0
                clean = []
                for p, nxt, r in outcomes:
                    p = _num(f"transitions[{s}][{a}] probability", p, minimum=0.0, maximum=1.0)
                    if isinstance(nxt, bool) or not isinstance(nxt, int) or not 0 <= nxt < n:
                        raise ValueError(f"transitions[{s}][{a}] has an invalid next state")
                    clean.append((p, nxt, _num(f"transitions[{s}][{a}] reward", r)))
                    total += p
                if abs(total - 1.0) > 1e-9:
                    raise ValueError(f"transitions[{s}][{a}] probabilities must sum to 1")
                out_s.append(clean)
            rows.append(out_s)
        self.transitions = rows
        start = [1.0 / n] * n if start is None else [float(p) for p in start]
        if (
            len(start) != n
            or abs(sum(start)) < 1e-12
            or abs(sum(start) - 1.0) > 1e-9
            or any(p < 0 for p in start)
        ):
            raise ValueError("start must be n probabilities summing to 1")
        if any(p > 0 and s in self.terminal for s, p in enumerate(start)):
            raise ValueError("start must not put probability on terminal states")
        self.start = start
        self.horizon = _int("horizon", horizon)
        self.n_states, self.n_actions = n, k
        self.observation_space = Box((0.0,), (float(n - 1),))
        self.action_space = Discrete(k)
        self.observation_names = ("state",)
        self.action_names = tuple(f"a{i}" for i in range(k))
        self._rng = random.Random(0)
        self._state = 0
        self._t = 0

    # -- environment
    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        if seed is not None:
            self._rng = random.Random(seed)
        self._state = _sample(self.start, self._rng)
        self._t = 0
        return (float(self._state),), {"state": self._state}

    def step(self, action: Any) -> Any:
        if (
            not isinstance(action, int)
            or isinstance(action, bool)
            or not (0 <= action < self.n_actions)
        ):
            raise ValueError(f"invalid action {action!r}")
        outcomes = self.transitions[self._state][action]
        i = _sample([p for p, _, _ in outcomes], self._rng)
        _, nxt, reward = outcomes[i]
        prev, self._state, self._t = self._state, nxt, self._t + 1
        terminated = nxt in self.terminal
        truncated = not terminated and self._t >= self.horizon
        return (
            (float(nxt),),
            float(reward),
            terminated,
            truncated,
            {"state": prev, "next_state": nxt},
        )

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> FiniteMDP:
        """Keys: ``transitions`` (required, ``[s][a] -> [[p, next, reward], ...]``), ``start``,
        ``terminal``, ``horizon``.  Unknown keys raise ``ValueError``."""
        allowed = {"transitions", "start", "terminal", "horizon"}
        unknown = sorted(set(config) - allowed)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        if "transitions" not in config:
            raise ValueError("transitions is required")
        try:
            transitions = [
                [[(p, nxt, r) for p, nxt, r in outcomes] for outcomes in per]
                for per in config["transitions"]
            ]
        except (TypeError, ValueError):
            raise ValueError(
                "transitions must be [state][action] -> [[p, next, reward], ...]"
            ) from None
        return cls(
            transitions,
            start=config.get("start"),
            terminal=config.get("terminal", ()),
            horizon=config.get("horizon", 50),
        )

    # -- exact solutions
    def _policy_matrix(self, policy: Sequence[Sequence[float]]) -> list[list[float]]:
        if len(policy) != self.n_states or any(len(r) != self.n_actions for r in policy):
            raise ValueError("policy must be an [n_states][n_actions] probability matrix")
        for row in policy:
            if abs(sum(row)) < 1e-12 or abs(sum(row) - 1.0) > 1e-9 or any(p < 0 for p in row):
                raise ValueError("policy rows must be probability vectors")
        return [list(r) for r in policy]

    def optimal_q(self, gamma: float, *, tol: float = 1e-12) -> list[list[float]]:
        """Stationary optimal ``Q*[s][a]`` by value iteration (terminal states have value 0)."""
        gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        q = [[0.0] * self.n_actions for _ in range(self.n_states)]
        for _ in range(100_000):
            delta = 0.0
            new = []
            for s in range(self.n_states):
                row = []
                for a in range(self.n_actions):
                    val = 0.0
                    for p, nxt, r in self.transitions[s][a]:
                        v = 0.0 if nxt in self.terminal else max(q[nxt])
                        val += p * (r + gamma * v)
                    row.append(val)
                    delta = max(delta, abs(val - q[s][a]))
                new.append(row)
            q = new
            if delta < tol:
                return q
        raise ValueError("value iteration did not converge; gamma too close to 1")

    def policy_q(
        self, policy: Sequence[Sequence[float]], gamma: float, *, tol: float = 1e-12
    ) -> list[list[float]]:
        """Stationary ``Q^pi[s][a]`` of ``policy[s][a]`` (policy evaluation by iteration)."""
        pi = self._policy_matrix(policy)
        gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        q = [[0.0] * self.n_actions for _ in range(self.n_states)]
        for _ in range(100_000):
            delta = 0.0
            new = []
            for s in range(self.n_states):
                row = []
                for a in range(self.n_actions):
                    val = 0.0
                    for p, nxt, r in self.transitions[s][a]:
                        v = 0.0 if nxt in self.terminal else _dot(pi[nxt], q[nxt])
                        val += p * (r + gamma * v)
                    row.append(val)
                    delta = max(delta, abs(val - q[s][a]))
                new.append(row)
            q = new
            if delta < tol:
                return q
        raise ValueError("policy evaluation did not converge; gamma too close to 1")

    def policy_value(
        self, policy: Sequence[Sequence[float]], gamma: float, *, horizon: int | None = None
    ) -> float:
        """Expected discounted return of ``policy`` from ``start``.

        ``horizon=None``: stationary (ignores truncation).  ``horizon=H``: exactly the
        expectation over episodes of this environment cut after ``H`` steps (use
        ``env.horizon``).
        """
        pi = self._policy_matrix(policy)
        gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        if horizon is None:
            q = self.policy_q(pi, gamma)
            return sum(p * _dot(pi[s], q[s]) for s, p in enumerate(self.start) if p > 0)
        v = [0.0] * self.n_states
        for _ in range(_int("horizon", horizon)):
            new = [0.0] * self.n_states
            for s in range(self.n_states):
                if s in self.terminal:
                    continue
                for a in range(self.n_actions):
                    for p, nxt, r in self.transitions[s][a]:
                        new[s] += (
                            pi[s][a] * p * (r + gamma * (0.0 if nxt in self.terminal else v[nxt]))
                        )
            v = new
        return sum(p * v[s] for s, p in enumerate(self.start))


def baseline_policies(env: FiniteMDP, gamma: float = 0.95) -> dict[str, Policy]:
    """``{"optimal", "uniform"}`` policies for ``compare_policies``.

    ``optimal`` is greedy in :meth:`FiniteMDP.optimal_q` (the analytic reference);
    ``uniform`` plays uniformly random actions with a generator seeded 0.
    """
    q = env.optimal_q(gamma)
    rng = random.Random(0)

    def optimal(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
        return _argmax(q[int(observation[0])], None, None)

    def uniform(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
        return rng.randrange(env.n_actions)

    return {"optimal": optimal, "uniform": uniform}
