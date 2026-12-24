"""Imitation learning: behaviour cloning of an expert and DAgger.

An *expert* is any ``expert(observation, info) -> action`` following the evaluator convention
(``info["action_mask"]`` holds the mask).  Unlike the policies used for offline evaluation, an
expert may read the environment it was built for: it is only ever called while the live
environment sits in the state being labelled.  Typical experts are the model-based baselines of
the environments (Almgren-Chriss trajectory for execution, Avellaneda-Stoikov quotes for market
making, Black-Scholes delta for hedging) and learners are
:class:`~vietquant.rl.offline.BehaviourCloningAgent` s, which then run without the expert's
privileged state (they see the observation only).

* :func:`behaviour_cloning` (BC): record expert episodes, fit the agent to ``(observation,
  expert action)`` pairs.  Cheap but brittle: the learner's small mistakes lead it to states
  the expert never visited, where it has no data, and errors compound: the loss over a
  horizon ``T`` can grow like ``T^2 * eps`` instead of ``T * eps`` (Ross & Bagnell 2010).
* :func:`dagger` (Ross, Gordon & Bagnell 2011, AISTATS, "A Reduction of Imitation Learning and
  Structured Prediction to No-Regret Online Learning", Algorithm 1): iteratively run a mixture
  policy that follows the expert with probability ``beta_i`` and the current learner otherwise,
  ask the expert for the right action in *every visited state*, aggregate all labelled states
  and refit.  Training on the learner's own state distribution removes the compounding.
  ``beta_i = beta0 * beta_decay ** i`` (the first round, ``beta = 1``, is plain BC).

Limits: the expert is queried for every visited state, so DAgger needs a live oracle (a
simulator); the data are labels, not an honest transition log, hence they are not returned as a
:class:`~vietquant.rl.offline.TransitionDataset`.  Results on the simulators say nothing about
tradable performance.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.rl.agents import _int, _num
from vietquant.rl.core import Env
from vietquant.rl.evaluate import reset_policy_state
from vietquant.rl.offline import BehaviourCloningAgent, TransitionDataset, collect
from vietquant.rl.spaces import Discrete
from vietquant.tables import Table

__all__ = ["DAggerResult", "behaviour_cloning", "dagger", "expert_dataset"]

Expert = Callable[..., Any]


@dataclass
class DAggerResult:
    """Outcome of :func:`dagger` / :func:`behaviour_cloning`.

    ``agent`` is the returned learner (the last iterate, or the best one by
    ``learner_return`` with ``keep_best``); ``history`` has one row per round: ``round``,
    ``beta``, ``episodes``, ``new_samples``, ``total_samples``, ``agreement`` (share of
    visited states where the learner matched the expert's label, ``None`` before the first fit),
    ``mixture_return`` (mean return of the mixture-policy episodes) and ``learner_return``
    (pure learner after the refit, ``None`` unless ``eval_episodes > 0``).
    """

    agent: BehaviourCloningAgent
    history: Table
    samples: int


def expert_dataset(
    env: Env, expert: Expert, episodes: int, *, seed: int = 0, name: str = "expert"
) -> TransitionDataset:
    """Expert demonstrations as a valid transition log (the expert acts; no behaviour
    probabilities, so it is not suitable for importance sampling)."""
    return collect(env, expert, episodes, seed, behaviour_probs=False, name=name)


def _run(
    env: Env,
    expert: Expert,
    agent: BehaviourCloningAgent,
    beta: float,
    seed: int,
    rng: random.Random,
    obs_out: list[Sequence[float]],
    act_out: list[Any],
) -> tuple[float, int, int]:
    """One mixture episode; appends expert labels.  Returns ``(return, agree, visited)``."""
    observation, info = env.reset(seed=seed)
    reset_policy_state(expert)
    total, agree, visited = 0.0, 0, 0
    discrete = isinstance(env.action_space, Discrete)
    while True:
        mask = env.action_mask()
        label = expert(observation, {**info, "action_mask": mask})
        obs_out.append(observation)
        act_out.append(label if discrete else tuple(label))
        if agent._fitted:
            mine = agent.act(observation, mask)
            visited += 1
            agree += (
                mine == label
                if discrete
                else all(
                    abs(a - b) <= 1e-6 * (1.0 + abs(b)) for a, b in zip(mine, label, strict=True)
                )
            )
        else:
            mine = label
        action = label if (not agent._fitted or rng.random() < beta) else mine
        observation, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            return total, agree, visited


def _evaluate(env: Env, agent: BehaviourCloningAgent, episodes: int, seed: int) -> float:
    total = 0.0
    for i in range(episodes):
        observation, info = env.reset(seed=seed + i)
        while True:
            action = agent.act(observation, env.action_mask())
            observation, reward, terminated, truncated, info = env.step(action)
            total += reward
            if terminated or truncated:
                break
    return total / episodes


def dagger(
    env: Env,
    expert: Expert,
    agent: BehaviourCloningAgent,
    *,
    rounds: int = 6,
    episodes_per_round: int = 10,
    beta0: float = 1.0,
    beta_decay: float = 0.5,
    seed: int = 0,
    eval_episodes: int = 0,
    keep_best: bool = False,
) -> DAggerResult:
    """Train ``agent`` with DAgger (Ross et al. 2011); see the module docstring.

    Round ``i`` plays ``episodes_per_round`` episodes (seeds ``seed + i * episodes_per_round +
    k``) with the mixture policy of weight ``beta = beta0 * beta_decay ** i`` on the expert,
    labels every visited state with the expert, aggregates, and refits ``agent`` on all labels
    so far.  A round with an unfitted agent always follows the expert.  With ``eval_episodes >
    0`` the refit learner is also run alone on episodes seeded ``seed + 10**6 + k``
    (``learner_return``); ``keep_best`` returns the iterate with the best such return.
    """
    _int("rounds", rounds)
    _int("episodes_per_round", episodes_per_round)
    _int("eval_episodes", eval_episodes, 0)
    _int("seed", seed, -(2**63))
    beta0 = _num("beta0", beta0, minimum=0.0, maximum=1.0)
    beta_decay = _num("beta_decay", beta_decay, minimum=0.0, maximum=1.0)
    if keep_best and not eval_episodes:
        raise ValueError("keep_best needs eval_episodes > 0")
    agent._check_env(env)
    rng = random.Random(seed)
    obs: list[Sequence[float]] = []
    labels: list[Any] = []
    best: tuple[float, BehaviourCloningAgent] | None = None
    rows: list[dict[str, object]] = []
    for i in range(rounds):
        beta = beta0 * beta_decay**i
        before = len(obs)
        returns, agree, visited = [], 0, 0
        for k in range(episodes_per_round):
            ret, a, v = _run(
                env, expert, agent, beta, seed + i * episodes_per_round + k, rng, obs, labels
            )
            returns.append(ret)
            agree, visited = agree + a, visited + v
        agent.fit_arrays(obs, labels, seed=seed + i)
        learner = _evaluate(env, agent, eval_episodes, seed + 10**6) if eval_episodes else None
        if learner is not None and (best is None or learner > best[0]):
            best = (learner, copy.deepcopy(agent))
        rows.append(
            {
                "round": i,
                "beta": beta,
                "episodes": episodes_per_round,
                "new_samples": len(obs) - before,
                "total_samples": len(obs),
                "agreement": agree / visited if visited else None,
                "mixture_return": sum(returns) / len(returns),
                "learner_return": learner,
            }
        )
    final = best[1] if keep_best and best is not None else agent
    columns = list(rows[0])
    return DAggerResult(final, Table.from_rows(rows, columns, name="dagger"), len(obs))


def behaviour_cloning(
    env: Env,
    expert: Expert,
    agent: BehaviourCloningAgent,
    *,
    episodes: int = 20,
    seed: int = 0,
    eval_episodes: int = 0,
) -> DAggerResult:
    """Plain BC: label the states of ``episodes`` expert episodes and fit once.

    Equivalent to one DAgger round with ``beta = 1``; same result type for comparison.
    """
    return dagger(
        env,
        expert,
        agent,
        rounds=1,
        episodes_per_round=episodes,
        beta0=1.0,
        seed=seed,
        eval_episodes=eval_episodes,
    )
