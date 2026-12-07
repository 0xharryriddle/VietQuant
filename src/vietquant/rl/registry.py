"""Environment registry: ``make("vietquant/Trading-v0", ...)`` and ``list_envs()``.

Built-in environments are named by module path, so listing them imports nothing.
``register`` adds your own for the life of the process.  Every id lives in ``environments``,
the ``rl_environments`` slot of :mod:`vietquant.layers`, so an installed package can add one
through the ``vietquant.rl_environments`` entry-point group and any id can be switched off.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from vietquant.plugins import PluginError, Registry, lazy
from vietquant.rl.core import Env

_ID = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+-v\d+")

#: id -> ("module:Class", one-line summary)
_BUILTIN: dict[str, tuple[str, str]] = {
    "vietquant/Trading-v0": (
        "vietquant.rl.trading:TradingEnv",
        "Single-asset position taking on OHLCV bars with costs and next-bar fills.",
    ),
    "vietquant/Portfolio-v0": (
        "vietquant.rl.portfolio:PortfolioEnv",
        "Multi-asset allocation: target weights, turnover costs, leverage limits.",
    ),
    "vietquant/Execution-v0": (
        "vietquant.rl.execution:ExecutionEnv",
        "Optimal execution of a parent order in the limit-order-book simulator.",
    ),
    "vietquant/MarketMaking-v0": (
        "vietquant.rl.market_making:MarketMakingEnv",
        "Two-sided quoting in the limit-order-book simulator with inventory limits.",
    ),
    "vietquant/MultiAgentMarket-v0": (
        "vietquant.rl.multiagent:MultiAgentMarketEnv",
        "A market maker or trader among simulated noise, value, trend, maker and informed agents.",
    ),
    "vietquant/Hedging-v0": (
        "vietquant.rl.hedging:HedgingEnv",
        "Deep hedging of a short option book with costs under GBM, Heston or Merton dynamics.",
    ),
    "vietquant/AmericanOption-v0": (
        "vietquant.rl.optimal_stopping:AmericanOptionEnv",
        "American/Bermudan exercise as optimal stopping, with LSM and binomial baselines.",
    ),
    "vietquant/Liquidation-v0": (
        "vietquant.rl.liquidation:LiquidationEnv",
        "Almgren-Chriss optimal liquidation: mean-variance, multi-asset, stochastic liquidity.",
    ),
    "vietquant/OrderRouting-v0": (
        "vietquant.rl.routing:OrderRoutingEnv",
        "Smart order routing across venues with drifting hidden fill quality; regret vs oracle.",
    ),
    "vietquant/RuntimeTrading-v0": (
        "vietquant.rl.runtime_env:RuntimeTradingEnv",
        "Position taking through the event runtime (risk engine, OMS, simulated venue).",
    ),
    "vietquant/Wealth-v0": (
        "vietquant.rl.wealth:WealthEnv",
        "Merton consumption-investment and goal-based wealth management (risky asset and cash).",
    ),
    "vietquant/PairsTrading-v0": (
        "vietquant.rl.pairs:PairsTradingEnv",
        "Cointegrated-pair statistical arbitrage with a Kalman or rolling-OLS hedge ratio.",
    ),
    "vietquant/StatArb-v0": (
        "vietquant.rl.statarb:StatArbEnv",
        "Multi-asset statistical arbitrage on out-of-sample PCA factor residuals (OU baseline).",
    ),
    "vietquant/VNTrading-v0": (
        "vietquant.rl.vn_trading:VNTradingEnv",
        "Vietnamese stocks under HOSE/HNX/UPCoM rules: price bands, lots, T+2, sell tax, ATO/ATC.",
    ),
    "vietquant/StrategySelection-v0": (
        "vietquant.rl.bandits:StrategySelectionEnv",
        "Pick one of several trading strategies each period (bandit); regret vs best in hindsight.",
    ),
}
#: summaries given to ``register`` for the environments added in this process
_SUMMARIES: dict[str, str] = {}


def _is_env(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Env)


def _builtins() -> dict[str, Any]:
    return _LAZY


_LAZY: dict[str, Any] = {env_id: lazy(target) for env_id, (target, _) in _BUILTIN.items()}

#: The ``rl_environments`` slot: every environment id, built in, registered or installed.
environments: Registry[type[Env]] = Registry(
    "environment",
    "vietquant.rl_environments",
    _is_env,
    "a vietquant.rl.Env subclass with a from_config(config) classmethod; the first line of "
    "its docstring is the summary shown in listings",
    _builtins,
    usage='vietquant.rl.make(N, config); RL lab config: "env": {"id": N, "config": {...}}',
    name_pattern=_ID.pattern,
)


def register(env_id: str, cls: type[Env], summary: str = "") -> None:
    """Register ``cls`` under ``env_id`` (``namespace/Name-vN``) for this process."""
    if not isinstance(env_id, str) or not _ID.fullmatch(env_id):
        raise ValueError("env id must look like 'namespace/Name-v0'")
    if env_id in environments.known():
        raise ValueError(f"environment {env_id!r} is already registered")
    if not _is_env(cls):
        raise ValueError("cls must be a vietquant.rl.Env subclass")
    environments.register(env_id, cls)
    _SUMMARIES[env_id] = summary


def unregister(env_id: str) -> None:
    """Remove an environment added with ``register``."""
    try:
        environments.unregister(env_id)
    except PluginError:
        raise ValueError(f"environment {env_id!r} is not a registered custom environment") from None
    _SUMMARIES.pop(env_id, None)


def _summary(env_id: str) -> str:
    if env_id in _BUILTIN:
        return _BUILTIN[env_id][1]
    if env_id in _SUMMARIES:
        return _SUMMARIES[env_id]
    try:
        doc = environments.get(env_id).__doc__
    except PluginError:
        return ""
    return doc.strip().partition("\n")[0] if doc and doc.strip() else ""


def list_envs() -> dict[str, str]:
    """``{id: summary}`` for every registered environment, sorted by id.

    Environments that are switched off are left out.  A plugged-in environment without a
    summary shows the first line of its class docstring.
    """
    return {env_id: _summary(env_id) for env_id in environments.names()}


def env_class(env_id: str) -> type[Env]:
    """The class registered under ``env_id``."""
    try:
        cls = environments.get(env_id)
    except PluginError:
        if isinstance(env_id, str) and env_id in environments.known():
            raise
        raise ValueError(
            f"unknown environment {env_id!r}; choose from {environments.names()}"
        ) from None
    assert isinstance(cls, type) and issubclass(cls, Env)
    return cls


def make(env_id: str, config: Mapping[str, Any] | None = None, **overrides: Any) -> Env:
    """Build an environment from its JSON-ready config.

    ``make(id)`` uses the environment's defaults (synthetic data).  ``overrides`` are merged
    over ``config`` at the top level.  Invalid configs raise ``ValueError``.
    """
    merged = {**(config or {}), **overrides}
    return env_class(env_id).from_config(merged)
