"""Reinforcement learning for quantitative finance.

The core runs on the standard library: environments, wrappers, reference agents (tabular,
linear, policy-gradient, actor-critic, risk-sensitive, model-based, bandits, offline RL),
off-policy evaluation, validation and robustness tools and multi-agent training.  Gymnasium
adapters need the ``[rl]`` extra; ``sb3:*`` and ``torch:*`` agents need ``[drl]``.  Names
resolve lazily, so ``import vietquant.rl`` loads no simulator.  See ``docs/rl.md``.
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
    "MultiAgentMarketEnv": "multiagent",
    "ParallelMarketEnv": "multiagent",
    "HedgingEnv": "hedging",
    "AmericanOptionEnv": "optimal_stopping",
    "LiquidationEnv": "liquidation",
    "OrderRoutingEnv": "routing",
    "RuntimeTradingEnv": "runtime_env",
    "PolicyStrategy": "runtime_env",
    "WealthEnv": "wealth",
    "PairsTradingEnv": "pairs",
    "StatArbEnv": "statarb",
    "VNTradingEnv": "vn_trading",
    "StrategySelectionEnv": "bandits",
    "FiniteMDP": "offline",
    # wrappers
    "ClipAction": "wrappers",
    "DiscretizeAction": "wrappers",
    "FrameStack": "wrappers",
    "NormalizeObservation": "wrappers",
    "RecordEpisode": "wrappers",
    "ScaleReward": "wrappers",
    "TimeLimit": "wrappers",
    "RewardWrapper": "rewards",
    "DomainRandomization": "robustness",
    "LatencyWrapper": "robustness",
    # agents
    "AGENTS": "agents",
    "CEMAgent": "agents",
    "LinearQAgent": "agents",
    "QLearningAgent": "agents",
    "RandomAgent": "agents",
    "ReinforceAgent": "agents",
    "SarsaAgent": "agents",
    "make_agent": "agents",
    "agent_names": "agents",
    "agent_class": "agents",
    "A2CAgent": "policy_gradient",
    "PPOAgent": "policy_gradient",
    "CVaRPolicyGradientAgent": "risk_agents",
    "MeanVariancePolicyGradientAgent": "risk_agents",
    "ExponentialUtilityQAgent": "risk_agents",
    "DynaQAgent": "model_based",
    "LinearGaussianMPCAgent": "model_based",
    "FittedQAgent": "offline",
    "CQLAgent": "offline",
    "BehaviourCloningAgent": "offline",
    # offline data, off-policy evaluation, imitation
    "TransitionDataset": "offline",
    "collect": "offline",
    "from_runtime_recording": "offline",
    "evaluate_offline": "ope",
    "dagger": "imitation",
    # evaluation and experiments
    "compare_policies": "evaluate",
    "evaluate_policy": "evaluate",
    "learning_curve": "evaluate",
    "rollout": "evaluate",
    "RLExperiment": "experiment",
    "run_rl_experiment": "experiment",
    # validation, robustness, tuning, scale
    "walk_forward": "validation",
    "cscv": "validation",
    "overfitting_report": "validation",
    "evaluate_robustness": "robustness",
    "sensitivity_curve": "robustness",
    "grid_search": "tune",
    "random_search": "tune",
    "successive_halving": "tune",
    "hyperband": "tune",
    "SyncVectorEnv": "vector",
    "make_vec": "vector",
    # multi-agent
    "MarketGame": "marl",
    "train_marl": "marl",
    # analytic baselines
    "AvellanedaStoikov": "analytic",
    "CarteaJaimungalExecution": "analytic",
    "as_maker_policy": "analytic",
}
_SUBMODULES = frozenset(
    {
        "agents",
        "analytic",
        "bandits",
        "book_policies",
        "core",
        "evaluate",
        "execution",
        "experiment",
        "gym",
        "hedging",
        "imitation",
        "liquidation",
        "market_making",
        "marl",
        "model_based",
        "multiagent",
        "offline",
        "offline_torch",
        "ope",
        "optimal_stopping",
        "pairs",
        "policies",
        "policy_gradient",
        "portfolio",
        "registry",
        "rewards",
        "risk_agents",
        "robustness",
        "routing",
        "runtime_env",
        "sb3",
        "sb3_extra",
        "spaces",
        "tabular_q",
        "torch_agents",
        "trading",
        "tune",
        "validation",
        "vector",
        "vn_trading",
        "wealth",
        "wrappers",
    }
)

__all__ = sorted(_EXPORTS)  # noqa: PLE0605 - a sorted list of str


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
