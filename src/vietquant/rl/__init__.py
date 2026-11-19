"""Reinforcement-learning environments for trading research.

Everything here runs on the standard library: environments, wrappers, reference agents and
evaluation.  The Gymnasium adapters in :mod:`vietquant.rl.gym` need the ``[rl]`` extra.
Names resolve lazily, so ``import vietquant.rl`` loads no simulator.  See ``docs/rl.md``.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    # contract
    "Box": "spaces",
    "Discrete": "spaces",
    "Env": "core",
    "Wrapper": "core",
    "check_env": "core",
    "env_class": "registry",
    "list_envs": "registry",
    "make": "registry",
    "register": "registry",
    "unregister": "registry",
    # environments
    "TradingEnv": "trading",
    "PortfolioEnv": "portfolio",
    "ExecutionEnv": "execution",
    "MarketMakingEnv": "market_making",
    # wrappers
    "ClipAction": "wrappers",
    "DiscretizeAction": "wrappers",
    "FrameStack": "wrappers",
    "NormalizeObservation": "wrappers",
    "RecordEpisode": "wrappers",
    "ScaleReward": "wrappers",
    "TimeLimit": "wrappers",
    # agents
    "AGENTS": "agents",
    "CEMAgent": "agents",
    "LinearQAgent": "agents",
    "QLearningAgent": "agents",
    "RandomAgent": "agents",
    "ReinforceAgent": "agents",
    "SarsaAgent": "agents",
    "make_agent": "agents",
    # evaluation and experiments
    "compare_policies": "evaluate",
    "evaluate_policy": "evaluate",
    "learning_curve": "evaluate",
    "rollout": "evaluate",
    "RLExperiment": "experiment",
    "run_rl_experiment": "experiment",
}
_SUBMODULES = frozenset(
    {
        "agents",
        "book_policies",
        "core",
        "evaluate",
        "execution",
        "experiment",
        "gym",
        "market_making",
        "policies",
        "portfolio",
        "registry",
        "spaces",
        "tabular_q",
        "trading",
        "wrappers",
    }
)

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        value = getattr(importlib.import_module(f"vietquant.rl.{_EXPORTS[name]}"), name)
    elif name in _SUBMODULES:
        value = importlib.import_module(f"vietquant.rl.{name}")
    else:
        raise AttributeError(f"module 'vietquant.rl' has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS, *_SUBMODULES})
