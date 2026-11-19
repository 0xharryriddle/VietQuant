"""Optimal-execution environment on the ``vietquant.market.flow`` limit-order-book simulator.

Task: buy or sell a parent order of ``quantity`` units within ``horizon_s``.  Every
``decision_ms`` the agent chooses how aggressively to trade; its child orders go into the same
simulated book as the synthetic Hawkes flow, so passive orders queue behind existing liquidity
(price-time priority) and marketable orders walk the book and consume it.

Timeline.  ``reset`` consumes one warm-up interval and records the *arrival mid price* of that
first snapshot.  Step ``i`` (``i = 1..n_steps``, ``n_steps = horizon_s * 1000 // decision_ms``)
applies the chosen action at the decision instant, after the observation the agent saw, and
returns the observation one interval later.  When the horizon is reached any leftover quantity
is **force-completed with a market order** at the horizon instant (repeated on later intervals
if the book cannot absorb it at once); its cost is in the final reward and in
``info["forced_quantity"]``.  The episode ends (``terminated``) when nothing remains or at the
horizon, always with ``executed == quantity``, never more.

Action table (``TWAP slice`` = ``quantity / n_steps`` rounded to at least one lot; sizes are
capped at what remains):

====  ===============  =====================================================================
0     ``wait``         cancel any resting child order, trade nothing
1     ``post_inside``  rest 1 slice one tick better than the own-side touch (clamped so it
                       does not cross)
2     ``post_touch``   rest 1 slice at the own-side touch
3     ``post_touch2``  rest 2 slices at the own-side touch
4     ``post_back``    rest 1 slice one tick behind the touch
5     ``cross_half``   marketable (immediate-or-cancel) order of 0.5 slice
6     ``cross_1x``     marketable order of 1 slice
7     ``cross_2x``     marketable order of 2 slices
8     ``cross_all``    marketable order for everything that remains
====  ===============  =====================================================================

A posting action replaces the resting child order; re-posting at the same price with at least
the resting size keeps its queue position.  A resting order that is not refreshed is cancelled
by the next action (``wait`` included), so at most one child order rests at a time and
``remaining >= resting size`` always.

Observation (``imbalance_*``, ``ofi``, ``mid_return_ticks`` and ``mid_drift_ticks`` are
signed so that positive means price pressure *against* the order: up for a buy, down for a
sell; this makes policies side-symmetric): ``remaining_fraction``, ``time_remaining``,
``spread_ticks``, ``imbalance_top``, ``imbalance_depth5``, ``ofi`` (tanh-squashed), 5-interval
``mid_return_ticks``, ``mid_drift_ticks`` (mid minus arrival mid), ``has_resting_order`` and
``own_order_distance_ticks`` (ticks behind the own-side touch; 0 without an order).

Reward is the negative *implementation shortfall* in ticks per unit of the parent order::

    reward_t = - sum_fills side * (fill_price - arrival_mid) * fill_qty / (quantity * tick_size)
               - risk_aversion * (remaining_t / quantity)^2 / n_steps

with ``side = +1`` for a buy and ``-1`` for a sell and ``remaining_t`` the quantity still open
after the interval's fills, before any forced completion (the second term is an
Almgren-Chriss style penalty on the inventory still exposed to price moves).  Hence the
episode's rewards sum to ``-shortfall_ticks - risk_penalty`` exactly, and
``shortfall_ticks = side * (avg_price - arrival_mid) / tick_size`` once complete.

Limits.  The agent's orders consume book liquidity and move the mid through the simulated
book and fair-value feedback, but the flow's Hawkes intensity does not react to them, and the
shortfall excludes fees.  The simulator is synthetic: results say nothing about real markets.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, ClassVar

from vietquant.core.domain import Instrument, Side
from vietquant.market.book import BookSnapshot, Trade
from vietquant.market.flow import AgentFill, AgentState, FlowParams, Quote, iter_market
from vietquant.market.micro import order_flow_imbalance
from vietquant.rl.core import Env
from vietquant.rl.market_making import book_config, check_keys, config_number
from vietquant.rl.spaces import Box, Discrete

OBSERVATION_BOUNDS = (
    (0.0, 1.0),
    (0.0, 1.0),
    (0.0, 1e6),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1e6, 1e6),
    (-1e6, 1e6),
    (0.0, 1.0),
    (0.0, 1e6),
)
OBSERVATION_NAMES = (
    "remaining_fraction",
    "time_remaining",
    "spread_ticks",
    "imbalance_top",
    "imbalance_depth5",
    "ofi",
    "mid_return_ticks",
    "mid_drift_ticks",
    "has_resting_order",
    "own_order_distance_ticks",
)

#: ``(name, kind, price offset in ticks, size in TWAP slices)``; ``None`` size means "all".
ACTIONS: tuple[tuple[str, str, int, float | None], ...] = (
    ("wait", "wait", 0, 0.0),
    ("post_inside", "post", 1, 1.0),
    ("post_touch", "post", 0, 1.0),
    ("post_touch2", "post", 0, 2.0),
    ("post_back", "post", -1, 1.0),
    ("cross_half", "cross", 0, 0.5),
    ("cross_1x", "cross", 0, 1.0),
    ("cross_2x", "cross", 0, 2.0),
    ("cross_all", "cross", 0, None),
)
ACTION_NAMES = tuple(name for name, *_ in ACTIONS)

_RETURN_WINDOW = 5
_SEED_STRIDE = 1_000_003
_MAX_FORCED_ROUNDS = 20
_CONFIG_KEYS = frozenset(
    {
        "instrument",
        "flow",
        "side",
        "quantity",
        "horizon_s",
        "decision_ms",
        "depth",
        "risk_aversion",
        "seed",
    }
)

Frame = tuple[BookSnapshot, tuple[Trade, ...], AgentState | None]


@dataclass(slots=True)
class _ChildOrders:
    """``MarketMaker`` that sends the environment's current child-order instruction."""

    buy: bool
    refresh_s: float
    post_price: float | None = None
    post_size: float = 0.0
    take_size: float = 0.0
    name: str = "rl-execution"

    def quote(self, now_s: float, inventory: float, mid: float) -> Quote:
        take = self.take_size
        if self.buy:
            return Quote(self.post_price, None, self.post_size, 0.0, market_buy=take)
        return Quote(None, self.post_price, 0.0, self.post_size, market_sell=take)


class ExecutionEnv(Env):
    """Discrete-action optimal execution of one parent order; deterministic given the seed."""

    id: ClassVar[str] = "vietquant/Execution-v0"

    def __init__(
        self,
        instrument: Instrument,
        params: FlowParams,
        *,
        side: str = "buy",
        quantity: float = 60.0,
        horizon_s: float = 20.0,
        decision_ms: int = 1000,
        depth: int = 10,
        risk_aversion: float = 0.0,
        seed: int = 0,
    ) -> None:
        if side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if decision_ms < 1:
            raise ValueError("decision_ms must be at least 1")
        if not horizon_s * 1000 >= decision_ms:
            raise ValueError("horizon_s must cover at least one decision")
        if depth < 5:
            raise ValueError("depth must be at least 5")
        if not 0 <= risk_aversion < math.inf:
            raise ValueError("risk_aversion must be finite and nonnegative")
        lots = Decimal(str(quantity)) / instrument.lot_size
        if not quantity > 0 or lots != lots.to_integral_value():
            raise ValueError("quantity must be a positive multiple of the lot size")
        self.instrument = instrument
        self.params = params
        self.side = side
        self.sign = 1 if side == "buy" else -1
        self.depth = depth
        self.decision_ms = decision_ms
        self.risk_aversion = float(risk_aversion)
        self.n_steps = round(horizon_s * 1000) // decision_ms
        self.quantity_lots = int(lots)
        self.quantity = self.quantity_lots * float(instrument.lot_size)
        self.slice_lots = max(1, round(self.quantity_lots / self.n_steps))
        self.observation_names = OBSERVATION_NAMES
        self.observation_space = Box(
            tuple(low for low, _ in OBSERVATION_BOUNDS),
            tuple(high for _, high in OBSERVATION_BOUNDS),
        )
        self.action_space = Discrete(len(ACTIONS))
        self.action_names = ACTION_NAMES
        self._tick = instrument.tick_size
        self._tick_f = float(self._tick)
        self._lot = instrument.lot_size
        self._lot_f = float(self._lot)
        self._base_seed = seed
        self._episode = 0
        self._orders = _ChildOrders(side == "buy", decision_ms / 1000.0)
        self._frames: Iterator[Frame] | None = None
        self._snapshot: BookSnapshot | None = None
        self._state: AgentState | None = None
        self._mids: deque[float] = deque(maxlen=_RETURN_WINDOW + 1)
        self.episode_seed = seed
        self._init_episode_state()

    def _init_episode_state(self) -> None:
        self._step = 0
        self._arrival = Decimal(0)
        self._remaining = self.quantity_lots
        self._value = Decimal(0)
        self._shortfall = Decimal(0)  # price units x quantity units
        self._fills = 0
        self._forced = 0
        self._risk_total = 0.0

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> ExecutionEnv:
        """Build from a JSON-ready mapping; every key is optional.

        ``instrument`` / ``flow``: as in the lab's order-book config (default: synthetic
        ``SIM-PERP`` and ``FlowParams()``).  ``side`` (``"buy"``), ``quantity`` (60, a
        multiple of the lot size), ``horizon_s`` (20), ``decision_ms`` (1000), ``depth`` (10),
        ``risk_aversion`` (0, ticks of penalty per step at full inventory) and ``seed`` (0).
        """
        check_keys(config, _CONFIG_KEYS)
        instrument, params = book_config(config)
        side = config.get("side", "buy")
        if not isinstance(side, str):
            raise ValueError("side must be 'buy' or 'sell'")
        return cls(
            instrument,
            params,
            side=side,
            quantity=config_number(config, "quantity", 60.0, 1e-12, 1e12),
            horizon_s=config_number(config, "horizon_s", 20.0, 0.001, 86_400.0),
            decision_ms=config_number(config, "decision_ms", 1000, 1, 3_600_000, integer=True),
            depth=config_number(config, "depth", 10, 5, 200, integer=True),
            risk_aversion=config_number(config, "risk_aversion", 0.0, 0.0, 1e12),
            seed=config_number(config, "seed", 0, 0, 2**32 - 1, integer=True),
        )

    # ---- API ---------------------------------------------------------------------------

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._base_seed, self._episode = seed, 0
        self.episode_seed = self._base_seed * _SEED_STRIDE + self._episode
        self._episode += 1
        self._init_episode_state()
        self._orders.post_price, self._orders.post_size, self._orders.take_size = None, 0.0, 0.0
        self._frames = iter_market(
            self.instrument,
            self.params,
            duration_s=(self.n_steps + 2 + _MAX_FORCED_ROUNDS) * self.decision_ms / 1000.0,
            seed=self.episode_seed,
            snapshot_interval_ms=self.decision_ms,
            depth=self.depth,
            agent=self._orders,
        )
        self._mids.clear()
        snapshot, _, state = next(self._frames)
        assert state is not None and snapshot.mid is not None
        self._snapshot, self._state = snapshot, state
        self._arrival = snapshot.mid
        return self._observe(None), self._info(0.0, 0.0)

    def step(self, action: int) -> tuple[tuple[float, ...], float, bool, bool, dict[str, Any]]:
        if self._frames is None or self._snapshot is None or self._state is None:
            raise ValueError("call reset() before step()")
        if self._step >= self.n_steps or self._remaining == 0:
            raise ValueError("episode has ended; call reset()")
        if not isinstance(action, int) or isinstance(action, bool):
            raise ValueError("action must be an int")
        if not 0 <= action < len(ACTIONS):
            raise ValueError("action out of range")
        previous = self._snapshot
        self._instruct(action, previous)
        self._advance()
        step_shortfall = self._account(self._state.fills if self._state else ())
        self._step += 1
        risk = self.risk_aversion * (self._remaining / self.quantity_lots) ** 2 / self.n_steps
        self._risk_total += risk
        if self._remaining > 0 and self._step == self.n_steps:
            step_shortfall += self._force()
        terminated = self._remaining == 0 or self._step == self.n_steps
        reward = -float(step_shortfall) / self.quantity_ticks - risk
        return self._observe(previous), reward, terminated, False, self._info(step_shortfall, risk)

    # ---- internals ---------------------------------------------------------------------

    @property
    def quantity_ticks(self) -> float:
        """Parent quantity times tick size: the divisor turning shortfall into ticks/unit."""
        return self.quantity * self._tick_f

    def _advance(self) -> None:
        assert self._frames is not None
        snapshot, _, state = next(self._frames)
        assert state is not None
        self._snapshot, self._state = snapshot, state

    def _instruct(self, action: int, snapshot: BookSnapshot) -> None:
        _, kind, offset, size = ACTIONS[action]
        orders = self._orders
        orders.post_price, orders.post_size, orders.take_size = None, 0.0, 0.0
        if kind == "wait":
            return
        lots = self._remaining if size is None else int(size * self.slice_lots + 0.5)
        lots = min(self._remaining, max(1, lots))
        size_units = lots * self._lot_f
        if kind == "cross":
            orders.take_size = size_units
            return
        bid, ask = self._touch(snapshot)
        if self.sign > 0:
            ticks = bid - 1 if offset < 0 else bid if offset == 0 else min(bid + offset, ask - 1)
            ticks = max(ticks, 1)
            orders.post_price = (ticks + 0.25) * self._tick_f  # floors to ``ticks``
        else:
            ticks = ask + 1 if offset < 0 else ask if offset == 0 else max(ask - offset, bid + 1)
            orders.post_price = (ticks - 0.25) * self._tick_f  # ceils to ``ticks``
        orders.post_size = size_units

    def _touch(self, snapshot: BookSnapshot) -> tuple[int, int]:
        assert snapshot.best_bid is not None and snapshot.best_ask is not None
        return round(snapshot.best_bid / self._tick), round(snapshot.best_ask / self._tick)

    def _account(self, fills: Sequence[AgentFill]) -> Decimal:
        """Book ``fills``; returns their shortfall in price units x quantity units."""
        shortfall = Decimal(0)
        for fill in fills:
            if (fill.side is Side.BUY) != (self.sign > 0):
                raise RuntimeError("fill on the wrong side of the parent order")
            lots = int(fill.quantity / self._lot)
            if lots > self._remaining:
                raise RuntimeError("fill exceeds the remaining quantity")
            self._remaining -= lots
            self._fills += 1
            self._value += fill.price * fill.quantity
            shortfall += self.sign * (fill.price - self._arrival) * fill.quantity
        self._shortfall += shortfall
        return shortfall

    def _force(self) -> Decimal:
        """Market-order whatever remains at the horizon; retried while the book is too thin."""
        shortfall = Decimal(0)
        orders = self._orders
        for _ in range(_MAX_FORCED_ROUNDS):
            before = self._remaining
            orders.post_price, orders.post_size = None, 0.0
            orders.take_size = self._remaining * self._lot_f
            self._advance()
            assert self._state is not None
            shortfall += self._account(self._state.fills)
            self._forced += before - self._remaining
            if self._remaining == 0:
                orders.take_size = 0.0
                return shortfall
        raise RuntimeError("forced completion failed: the simulated book has no liquidity")

    def _observe(self, previous: BookSnapshot | None) -> tuple[float, ...]:
        snapshot, state = self._snapshot, self._state
        assert snapshot is not None and state is not None
        bid, ask = snapshot.best_bid, snapshot.best_ask
        assert bid is not None and ask is not None  # the flow simulator never leaves a side empty
        mid = (float(bid) + float(ask)) / 2
        self._mids.append(mid)
        ofi = 0.0 if previous is None else order_flow_imbalance([previous, snapshot])[1]
        order_price = state.bid if self.sign > 0 else state.ask
        distance = 0.0
        if order_price is not None:
            gap = (bid - order_price) if self.sign > 0 else (order_price - ask)
            distance = max(0.0, float(gap / self._tick))
        sign = float(self.sign)
        return (
            self._remaining / self.quantity_lots,
            (self.n_steps - min(self._step, self.n_steps)) / self.n_steps,
            float((ask - bid) / self._tick),
            sign * snapshot.imbalance(1),
            sign * snapshot.imbalance(5),
            sign * math.tanh(ofi / (10.0 * self.params.mean_order_size)),
            sign * (mid - self._mids[0]) / self._tick_f,
            sign * (mid - float(self._arrival)) / self._tick_f,
            0.0 if order_price is None else 1.0,
            distance,
        )

    def _info(self, step_shortfall: Decimal | float, risk: float) -> dict[str, Any]:
        executed = self.quantity_lots - self._remaining
        arrival = float(self._arrival)
        avg_price = None if executed == 0 else float(self._value / (executed * self._lot))
        shortfall_bps = (
            0.0 if avg_price is None else self.sign * (avg_price - arrival) / arrival * 1e4
        )
        return {
            "remaining": self._remaining * self._lot_f,
            "executed": executed * self._lot_f,
            "avg_price": avg_price,
            "arrival_mid": arrival,
            "shortfall_bps": shortfall_bps,
            "shortfall_ticks": float(self._shortfall) / self.quantity_ticks,
            "step_shortfall_ticks": float(step_shortfall) / self.quantity_ticks,
            "risk_penalty": risk,
            "risk_penalty_total": self._risk_total,
            "fills": self._fills,
            "step": self._step,
            "episode_seed": self.episode_seed,
            "forced_quantity": self._forced * self._lot_f,
        }
