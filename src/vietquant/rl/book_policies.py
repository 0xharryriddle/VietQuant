"""Reference policies for the limit-order-book environments.

Each factory takes the environment (to read its action table and horizon) and returns a pure
``policy(observation, info=None) -> action``.  They anchor any learned policy: a trained agent
is only interesting if it beats these on the same seeds.

Execution (``ExecutionEnv``): ``twap`` trades one slice per interval with marketable orders on
a straight-line schedule, ``aggressive`` sweeps the whole order at once, ``passive`` only rests
at the touch and relies on the end-of-horizon forced completion.

Market making (``MarketMakingEnv``): ``fixed_spread`` quotes a constant offset, ``inventory_skew``
quotes tight on the side that reduces inventory and wide on the other, ``avellaneda_stoikov``
maps the Avellaneda-Stoikov (2008) reservation price and spread, computed in ticks, onto the
discrete offset table.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from vietquant.rl.execution import ACTION_NAMES, ExecutionEnv
from vietquant.rl.market_making import MarketMakingEnv


def twap(env: ExecutionEnv) -> Callable[..., int]:
    """One marketable slice per interval while behind the straight-line schedule."""
    cross = ACTION_NAMES.index("cross_1x")
    wait = ACTION_NAMES.index("wait")
    remaining = env.observation_names.index("remaining_fraction")
    left = env.observation_names.index("time_remaining")
    interval = 1.0 / env.n_steps

    def policy(observation: tuple[float, ...], info: Mapping[str, Any] | None = None) -> int:
        behind = observation[remaining] > observation[left] - interval + 1e-9
        return cross if behind else wait

    return policy


def aggressive(env: ExecutionEnv) -> Callable[..., int]:
    """Sweep everything that remains immediately."""
    action = ACTION_NAMES.index("cross_all")
    return lambda observation, info=None: action


def passive(env: ExecutionEnv) -> Callable[..., int]:
    """Rest one slice at the touch every interval; leftovers are force-completed at the end."""
    action = ACTION_NAMES.index("post_touch")
    return lambda observation, info=None: action


def fixed_spread(env: MarketMakingEnv, offset: int) -> Callable[..., int]:
    """Quote both sides ``offset`` ticks from the mid."""
    index = _quote_index(env, offset, offset)
    return lambda observation, info=None: index


def inventory_skew(env: MarketMakingEnv) -> Callable[..., int]:
    """Quote tight on the side that reduces inventory, wide on the side that adds to it."""
    widest = _widest(env)

    def policy(observation: tuple[float, ...], info: Mapping[str, Any] | None = None) -> int:
        shift = round(observation[0] * (widest - 1))
        return _quote_index(env, min(widest, max(1, 1 + shift)), min(widest, max(1, 1 - shift)))

    return policy


def avellaneda_stoikov(
    env: MarketMakingEnv, gamma: float = 0.05, k: float = 1.0, sigma: float | None = None
) -> Callable[..., int]:
    """Avellaneda-Stoikov quotes in tick units, rounded onto the offset table.

    ``gamma`` is the risk aversion per tick and order-size unit, ``k`` the order-arrival
    decay per tick and ``sigma`` the volatility in ticks per sqrt(second) (default: the flow's
    ``fair_value_vol``).  Inventory is measured in ``order_size`` units and ``tau`` is the time
    left in the episode.  The bid offset is ``half_spread + skew`` and the ask offset
    ``half_spread - skew`` with ``skew = q * gamma * sigma^2 * tau``.
    """
    if not 0 < gamma < math.inf or not 0 < k < math.inf:
        raise ValueError("gamma and k must be positive and finite")
    vol = env.params.fair_value_vol if sigma is None else sigma
    if not 0 <= vol < math.inf:
        raise ValueError("sigma must be nonnegative and finite")
    widest = _widest(env)
    horizon_s = env.n_steps * env.decision_ms / 1000.0
    scale = env.max_inventory / env.order_size
    risk = math.log1p(gamma / k) * 2 / gamma

    def policy(observation: tuple[float, ...], info: Mapping[str, Any] | None = None) -> int:
        tau = observation[6] * horizon_s
        shift = observation[0] * scale * gamma * vol**2 * tau
        half = (gamma * vol**2 * tau + risk) / 2
        bid = min(widest, max(1, round(half + shift)))
        ask = min(widest, max(1, round(half - shift)))
        return _quote_index(env, bid, ask)

    return policy


def _widest(env: MarketMakingEnv) -> int:
    return max(bid for bid, _ in env.action_table if bid is not None)


def _quote_index(env: MarketMakingEnv, bid: int, ask: int) -> int:
    try:
        return env.action_table.index((bid, ask))
    except ValueError:
        raise ValueError(f"offsets ({bid}, {ask}) are outside 1..{_widest(env)}") from None
