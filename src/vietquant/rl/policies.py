"""Rule-based baseline policies for ``TradingEnv`` and ``PortfolioEnv``.

A policy is a plain callable ``policy(observation, info=None) -> action`` built by a factory
bound to one env.  They are the benchmarks an RL agent has to beat.  None of them peeks ahead:
the rule-based ones read the env's causal ``price_history`` (closes up to and including the
current decision bar), so call them between ``reset``/``step`` on the env they were built for,
passing that env's latest observation.  ``random_policy`` ignores the observation.

Limits: with too little history for a rule (e.g. fewer than ``slow`` closes) the trend and
momentum policies stay flat and ``inverse_volatility`` falls back to equal weights; none of them
models costs.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from vietquant.rl.core import Action, Env
from vietquant.rl.portfolio import PortfolioEnv
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.trading import TradingEnv, check_int

Policy = Callable[[Sequence[float], dict[str, Any] | None], Action]


def _need(env: object, cls: type, factory: str) -> None:
    if not isinstance(env, cls):
        raise ValueError(f"{factory} needs a {cls.__name__}")


def buy_and_hold(env: TradingEnv) -> Policy:
    """Always the largest position (long 100%); the first step buys at the next open."""
    _need(env, TradingEnv, "buy_and_hold")
    action = env.action_for_position(1.0)
    return lambda observation, info=None: action


def flat(env: TradingEnv) -> Policy:
    """Always the zero position."""
    _need(env, TradingEnv, "flat")
    action = env.action_for_position(0.0)
    return lambda observation, info=None: action


def random_policy(env: Env, seed: int) -> Policy:
    """Uniform random valid actions (respecting the action mask), from ``random.Random(seed)``."""
    rng = random.Random(check_int(seed, "seed", 0, 2**63 - 1))
    space = env.action_space

    def policy(observation: Sequence[float], info: dict[str, Any] | None = None) -> Action:
        if isinstance(space, Discrete):
            return space.sample(rng, env.action_mask())
        assert isinstance(space, Box)
        return space.sample(rng)

    return policy


def _sma(closes: Sequence[float], n: int) -> float:
    return sum(closes[-n:]) / n


def sma_trend(env: TradingEnv, fast: int = 10, slow: int = 50) -> Policy:
    """Long when the ``fast`` simple moving average of closes is above the ``slow`` one.

    Short otherwise when the env allows shorting, else flat; flat until ``slow`` closes exist.
    """
    _need(env, TradingEnv, "sma_trend")
    fast = check_int(fast, "fast", 1, 10**6)
    slow = check_int(slow, "slow", 2, 10**6)
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")
    short = -1.0 if env.allow_short else 0.0

    def policy(observation: Sequence[float], info: dict[str, Any] | None = None) -> Action:
        closes = env.price_history(slow)
        if len(closes) < slow:
            return env.action_for_position(0.0)
        return env.action_for_position(1.0 if _sma(closes, fast) > _sma(closes, slow) else short)

    return policy


def momentum(env: TradingEnv, lookback: int = 20) -> Policy:
    """Long when the close is above the close ``lookback`` bars ago, short (or flat) otherwise."""
    _need(env, TradingEnv, "momentum")
    lookback = check_int(lookback, "lookback", 1, 10**6)
    short = -1.0 if env.allow_short else 0.0

    def policy(observation: Sequence[float], info: dict[str, Any] | None = None) -> Action:
        closes = env.price_history(lookback + 1)
        if len(closes) < lookback + 1:
            return env.action_for_position(0.0)
        return env.action_for_position(1.0 if closes[-1] > closes[0] else short)

    return policy


def equal_weight(env: PortfolioEnv) -> Policy:
    """Equal weights ``1/n`` in every asset, rebalanced at every decision.

    Exact for ``long_only``/``long_short``; under ``softmax`` about ``exp(-10)`` stays in cash.
    """
    _need(env, PortfolioEnv, "equal_weight")
    n = len(env.symbols)
    action = env.action_for_weights([1.0 / n] * n)
    return lambda observation, info=None: action


def inverse_volatility(env: PortfolioEnv, window: int = 21) -> Policy:
    """Long-only weights proportional to 1 / (std of the last ``window`` log returns).

    Equal weights until ``window`` returns exist or when any asset has zero volatility.
    """
    _need(env, PortfolioEnv, "inverse_volatility")
    window = check_int(window, "window", 2, 10**6)
    n = len(env.symbols)

    def policy(observation: Sequence[float], info: dict[str, Any] | None = None) -> Action:
        vols = []
        for closes in env.price_history(window + 1):
            if len(closes) < window + 1:
                return env.action_for_weights([1.0 / n] * n)
            rets = [math.log(b / a) for a, b in zip(closes, closes[1:], strict=False)]
            mean = sum(rets) / window
            vols.append(math.sqrt(sum((r - mean) ** 2 for r in rets) / (window - 1)))
        if min(vols) <= 0.0:
            return env.action_for_weights([1.0 / n] * n)
        inverse = [1.0 / v for v in vols]
        total = sum(inverse)
        return env.action_for_weights([x / total for x in inverse])

    return policy
