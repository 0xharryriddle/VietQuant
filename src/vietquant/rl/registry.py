"""Environment registry: ``make("vietquant/Trading-v0", ...)`` and ``list_envs()``.

Built-in environments are named by module path, so listing them imports nothing.
``register`` adds your own for the life of the process.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Mapping
from typing import Any

from vietquant.rl.core import Env

_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+-v\d+$")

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
_CUSTOM: dict[str, tuple[type[Env], str]] = {}


def register(env_id: str, cls: type[Env], summary: str = "") -> None:
    """Register ``cls`` under ``env_id`` (``namespace/Name-vN``) for this process."""
    if not isinstance(env_id, str) or not _ID.fullmatch(env_id):
        raise ValueError("env id must look like 'namespace/Name-v0'")
    if env_id in _BUILTIN or env_id in _CUSTOM:
        raise ValueError(f"environment {env_id!r} is already registered")
    if not (isinstance(cls, type) and issubclass(cls, Env)):
        raise ValueError("cls must be a vietquant.rl.Env subclass")
    _CUSTOM[env_id] = (cls, summary)


def unregister(env_id: str) -> None:
    """Remove an environment added with ``register``."""
    if env_id not in _CUSTOM:
        raise ValueError(f"environment {env_id!r} is not a registered custom environment")
    del _CUSTOM[env_id]


def list_envs() -> dict[str, str]:
    """``{id: summary}`` for every registered environment, sorted by id."""
    out = {env_id: summary for env_id, (_, summary) in _BUILTIN.items()}
    out.update({env_id: summary for env_id, (_, summary) in _CUSTOM.items()})
    return dict(sorted(out.items()))


def env_class(env_id: str) -> type[Env]:
    """The class registered under ``env_id``."""
    if env_id in _CUSTOM:
        return _CUSTOM[env_id][0]
    if env_id not in _BUILTIN:
        raise ValueError(f"unknown environment {env_id!r}; choose from {list(list_envs())}")
    module, _, name = _BUILTIN[env_id][0].partition(":")
    cls = getattr(importlib.import_module(module), name)
    assert isinstance(cls, type) and issubclass(cls, Env)
    return cls


def make(env_id: str, config: Mapping[str, Any] | None = None, **overrides: Any) -> Env:
    """Build an environment from its JSON-ready config.

    ``make(id)`` uses the environment's defaults (synthetic data).  ``overrides`` are merged
    over ``config`` at the top level.  Invalid configs raise ``ValueError``.
    """
    merged = {**(config or {}), **overrides}
    return env_class(env_id).from_config(merged)
