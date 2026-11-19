"""Evaluate policies on environments: rollouts, statistics and paired comparisons.

**Policy convention.**  A policy is a callable ``policy(observation, info=None) -> action``.
The evaluators call it with the observation and ``info``: the ``info`` dict of the last
``reset``/``step`` *plus* the key ``"action_mask"`` holding ``env.action_mask()`` (a tuple of
bools, or ``None`` when every action is valid).  That augmented dict is only handed to the
policy; it is a copy, and the ``info`` values stored in tables stay JSON scalars.  Policies
for environments with masks must not return a masked action.  ``Agent.policy()`` follows this
convention.

**Seeds.**  Episode ``i`` of an evaluation starts with ``env.reset(seed=seed + i)``, so every
policy compared with the same ``seed`` sees the same episodes (paired) and results do not
depend on episode order.  Environments must end their episodes (use
:class:`~vietquant.rl.wrappers.TimeLimit` for a cap).  Wrappers that keep running statistics
should be frozen before evaluation.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vietquant.rl.core import Env, Info
from vietquant.rl.spaces import Discrete
from vietquant.stats import bootstrap_ci, bootstrap_pvalue
from vietquant.tables import Table

Policy = Callable[..., Any]


def _int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


def _for_policy(env: Env, info: Info) -> dict[str, Any]:
    return {**info, "action_mask": env.action_mask()}


def _play(env: Env, policy: Policy, seed: int) -> tuple[list[dict[str, Any]], float]:
    """One episode; rows hold the action, reward, flags and the step's info."""
    observation, info = env.reset(seed=seed)
    rows: list[dict[str, Any]] = []
    total = 0.0
    while True:
        action = policy(observation, _for_policy(env, info))
        observation, reward, terminated, truncated, info = env.step(action)
        total += reward
        rows.append(
            {
                "action": action,
                "reward": reward,
                "cumulative_reward": total,
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
            }
        )
        if terminated or truncated:
            return rows, total


def rollout(env: Env, policy: Policy, *, seed: int) -> Table:
    """Play one episode (``env.reset(seed=seed)``) and return one row per step.

    Columns: ``step``, ``action`` (or ``action_0``, ``action_1``... for ``Box`` actions),
    ``reward``, ``cumulative_reward``, ``terminated``, ``truncated`` and ``info_<key>`` for
    each scalar key of the step's ``info`` (``None`` where absent).
    """
    rows, _ = _play(env, policy, seed)
    columns: dict[str, list[object]] = {"step": list(range(len(rows)))}
    if isinstance(env.action_space, Discrete):
        columns["action"] = [row["action"] for row in rows]
    else:
        for i in range(env.action_space.shape[0]):
            columns[f"action_{i}"] = [float(row["action"][i]) for row in rows]
    for key in ("reward", "cumulative_reward", "terminated", "truncated"):
        columns[key] = [row[key] for row in rows]
    info_keys = dict.fromkeys(k for row in rows for k in row["info"])
    for key in info_keys:
        columns[f"info_{key}"] = [row["info"].get(key) for row in rows]
    return Table(columns, name="rollout")


def _numeric_info(final_infos: Sequence[Info], key: str) -> list[float]:
    values: list[float] = []
    for info in final_infos:
        value = info.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"info key {key!r} is missing or not numeric in a final info")
        values.append(float(value))
    return values


def _episodes(
    env: Env, policy: Policy, episodes: int, seed: int
) -> tuple[list[float], list[int], list[Info]]:
    returns: list[float] = []
    steps: list[int] = []
    finals: list[Info] = []
    for i in range(episodes):
        rows, total = _play(env, policy, seed + i)
        returns.append(total)
        steps.append(len(rows))
        finals.append(rows[-1]["info"])
    return returns, steps, finals


def evaluate_policy(
    env: Env,
    policy: Policy,
    *,
    episodes: int,
    seed: int,
    info_keys: Sequence[str] = (),
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run ``episodes`` episodes (seeds ``seed .. seed + episodes - 1``) and summarise them.

    Returns ``mean_return``, ``std_return`` (sample, ``n - 1``), ``min_return``,
    ``max_return``, ``mean_steps``, the percentile-bootstrap ``(1 - alpha)`` interval of the
    mean (``ci_low``, ``ci_high``; deterministic given the returns), the per-episode
    ``returns`` and ``steps``, and ``info_means``: the mean over episodes of each requested
    key of the *final* ``info`` (which must be numeric).  At least 2 episodes are needed for
    the interval and the standard deviation.
    """
    _int("episodes", episodes, 2)
    _int("seed", seed, -(2**63))
    returns, steps, finals = _episodes(env, policy, episodes, seed)
    ci_low, ci_high = bootstrap_ci(returns, "mean", n_boot=n_boot, alpha=alpha, seed=seed)
    return {
        "episodes": episodes,
        "seed": seed,
        "mean_return": statistics.fmean(returns),
        "std_return": statistics.stdev(returns),
        "min_return": min(returns),
        "max_return": max(returns),
        "mean_steps": statistics.fmean(steps),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_alpha": alpha,
        "returns": returns,
        "steps": steps,
        "info_means": {k: statistics.fmean(_numeric_info(finals, k)) for k in info_keys},
    }


def compare_policies(
    env: Env,
    policies: Mapping[str, Policy],
    *,
    episodes: int,
    seed: int,
    baseline: str | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> Table:
    """Evaluate every policy on the same episode seeds and test each against ``baseline``.

    One row per policy: ``policy``, ``episodes``, ``mean_return``, ``std_return``, ``ci_low``,
    ``ci_high`` and ``mean_steps``, plus the paired difference to the baseline (same episode
    seeds, ``policy - baseline`` per episode): ``diff_mean``, ``diff_ci_low``, ``diff_ci_high``
    and ``diff_pvalue`` (two-sided bootstrap test of a zero mean difference, see
    :func:`vietquant.stats.bootstrap_pvalue`).  ``baseline`` defaults to the first policy;
    its own difference columns are ``None``.  Pairing is exact when the seed fixes the
    environment's exogenous randomness, whatever the policy does.
    """
    if not policies:
        raise ValueError("policies must not be empty")
    _int("episodes", episodes, 2)
    _int("seed", seed, -(2**63))
    names = list(policies)
    baseline = names[0] if baseline is None else baseline
    if baseline not in policies:
        raise ValueError(f"baseline {baseline!r} is not one of the policies {names}")
    results = {name: _episodes(env, policies[name], episodes, seed) for name in names}
    base_returns = results[baseline][0]
    columns: dict[str, list[object]] = {
        key: []
        for key in (
            "policy",
            "episodes",
            "mean_return",
            "std_return",
            "ci_low",
            "ci_high",
            "mean_steps",
            "diff_mean",
            "diff_ci_low",
            "diff_ci_high",
            "diff_pvalue",
        )
    }
    for name in names:
        returns, steps, _ = results[name]
        low, high = bootstrap_ci(returns, "mean", n_boot=n_boot, alpha=alpha, seed=seed)
        row: dict[str, object] = {
            "policy": name,
            "episodes": episodes,
            "mean_return": statistics.fmean(returns),
            "std_return": statistics.stdev(returns),
            "ci_low": low,
            "ci_high": high,
            "mean_steps": statistics.fmean(steps),
            "diff_mean": None,
            "diff_ci_low": None,
            "diff_ci_high": None,
            "diff_pvalue": None,
        }
        if name != baseline:
            diffs = [a - b for a, b in zip(returns, base_returns, strict=True)]
            d_low, d_high = bootstrap_ci(diffs, "mean", n_boot=n_boot, alpha=alpha, seed=seed)
            row["diff_mean"] = statistics.fmean(diffs)
            row["diff_ci_low"], row["diff_ci_high"] = d_low, d_high
            row["diff_pvalue"] = bootstrap_pvalue(diffs, null=0.0, n_boot=n_boot, seed=seed)
        for key, value in row.items():
            columns[key].append(value)
    return Table(columns, name="policy_comparison")


def learning_curve(records: Sequence[Mapping[str, Any]], window: int) -> Table:
    """Trailing moving averages of ``reward`` and ``steps`` over training ``records``.

    ``records`` are what ``Agent.learn`` returns.  Entry *i* averages the records
    ``max(0, i - window + 1) .. i`` (so early entries use fewer episodes and no entry sees
    later ones).  Columns: ``episode`` (the position, so records from several ``learn`` calls
    can be concatenated), ``reward``, ``steps``, ``reward_smoothed``, ``steps_smoothed``.
    """
    _int("window", window, 1)
    if not records:
        raise ValueError("records must not be empty")
    rewards: list[float] = []
    steps: list[float] = []
    for i, record in enumerate(records):
        for key in ("reward", "steps"):
            value = record.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"record {i} needs a finite numeric {key!r}")
        rewards.append(float(record["reward"]))
        steps.append(float(record["steps"]))

    return Table(
        {
            "episode": list(range(len(records))),
            "reward": rewards,
            "steps": [int(s) for s in steps],
            "reward_smoothed": [
                statistics.fmean(rewards[max(0, i - window + 1) : i + 1])
                for i in range(len(rewards))
            ],
            "steps_smoothed": [
                statistics.fmean(steps[max(0, i - window + 1) : i + 1]) for i in range(len(steps))
            ],
        },
        name="learning_curve",
    )
