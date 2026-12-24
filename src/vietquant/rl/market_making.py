"""Market-making reinforcement-learning environment on the ``vietquant.market.flow`` simulator.

Gymnasium-style (``reset``/``step``) but stdlib only.  The agent chooses, every
``decision_ms``, passive quotes expressed as tick offsets from the mid; they rest in the same
simulated book as the synthetic flow, so queue priority and fills are realistic.  The episode
is driven by ``iter_market`` with a controllable maker whose ``quote`` returns the current
action, so the environment adds no matching logic of its own.

Action table: index 0 is "no quote"; then every two-sided ``(bid_offset, ask_offset)`` pair in
``1..max_offset_ticks``; then bid-only and ask-only quotes, which are the way to unwind
inventory at a limit.  Quote sizes are capped by remaining inventory capacity, so
``|inventory| <= max_inventory`` holds by construction.  ``action_mask`` hides actions whose
quoted side has no capacity left; executing a masked action simply withdraws that side.

``reset`` consumes one warm-up decision interval without quoting, so the first observation
already contains book dynamics.  The action chosen on an observation governs the interval
after it (it is never filled against a price the agent has already seen).

Reward per step is ``delta mark-to-mid PnL - dampening - inventory_penalty *
(inventory / order_size)^2 - terminal_penalty`` where (inventory measured in order-size units
to keep both terms on a comparable scale):

* ``reward="pnl_inventory"`` (default): no dampening;
* ``reward="pnl"``: plain PnL change, no inventory term;
* ``reward={"type": "asymmetric", "eta": e}``: Spooner et al. (2018) asymmetrically dampened
  PnL.  The PnL change is split into *inventory PnL* (inventory held at the start of the step
  times the mid move) and trading PnL (the rest); gains of the first are damped by
  ``max(0, e * inventory_pnl)`` while losses are kept, which discourages speculating on
  price moves.  The inventory penalty still applies.
* ``terminal_penalty`` (ticks per unit, default 0) charges the last step
  ``terminal_penalty * tick_size * |inventory|`` as a stand-in for the cost of flattening
  the leftover position, which the simulation itself never does.

The simulator is synthetic: results say nothing about real markets.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, ClassVar

from vietquant.core.domain import Instrument
from vietquant.market.book import BookSnapshot, Trade
from vietquant.market.flow import AgentState, FlowParams, Quote, iter_market
from vietquant.market.micro import order_flow_imbalance
from vietquant.rl.core import Env
from vietquant.rl.evaluate import reset_policy_state
from vietquant.rl.spaces import Box, Discrete

OBSERVATION_BOUNDS = (
    (-1.0, 1.0),
    (0.0, 1e6),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1e6, 1e6),
    (0.0, 1.0),
)
OBSERVATION_NAMES = (
    "inventory",
    "spread_ticks",
    "imbalance_top",
    "imbalance_depth5",
    "ofi",
    "mid_return_ticks",
    "time_remaining",
)
_RETURN_WINDOW = 5
_SEED_STRIDE = 1_000_003
_REWARDS = ("pnl_inventory", "pnl", "asymmetric")
_CONFIG_KEYS = frozenset(
    {
        "instrument",
        "flow",
        "episode_s",
        "decision_ms",
        "depth",
        "order_size",
        "max_inventory",
        "inventory_penalty",
        "max_offset_ticks",
        "seed",
        "reward",
        "terminal_penalty",
    }
)

ActionTable = tuple[tuple[int | None, int | None], ...]


def _build_action_table(max_offset: int) -> ActionTable:
    offsets = range(1, max_offset + 1)
    table: list[tuple[int | None, int | None]] = [(None, None)]
    table += [(bid, ask) for bid in offsets for ask in offsets]
    table += [(bid, None) for bid in offsets]
    table += [(None, ask) for ask in offsets]
    return tuple(table)


def _action_name(bid: int | None, ask: int | None) -> str:
    if bid is None and ask is None:
        return "none"
    if ask is None:
        return f"bid-{bid}"
    if bid is None:
        return f"ask+{ask}"
    return f"bid-{bid}/ask+{ask}"


# ---- config parsing shared with the execution environment -------------------------------


def check_keys(config: Mapping[str, Any], allowed: frozenset[str]) -> None:
    """Reject non-mapping configs and unknown keys with a ``ValueError`` naming them."""
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown config keys {unknown}; allowed: {sorted(allowed)}")


def config_number(
    config: Mapping[str, Any],
    key: str,
    default: float,
    low: float,
    high: float,
    *,
    integer: bool = False,
) -> Any:
    """``config[key]`` (or ``default``) as an int/float in ``[low, high]``."""
    value = config.get(key, default)
    kind = "an integer" if integer else "a number"
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        raise ValueError(f"{key} must be {kind}")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} must be {kind} in [{low}, {high}]")
    return value if integer else float(value)


def book_config(config: Mapping[str, Any]) -> tuple[Instrument, FlowParams]:
    """Instrument and flow parameters from ``config["instrument"]`` / ``config["flow"]``.

    Parsed by the lab's order-book config parser, so the accepted fields (and the error
    messages) match ``vietquant.market.spec.book_spec``.  Instrument fields default to the lab's
    synthetic ``SIM-PERP`` perpetual.
    """
    from vietquant.market.spec import book_spec

    instrument = config.get("instrument", {})
    if isinstance(instrument, Mapping):
        instrument = {"symbol": "SIM-PERP", "asset_class": "perpetual", **instrument}
    spec = book_spec({"instrument": instrument, "flow": config.get("flow", {})})
    return spec.instrument, spec.params


def _parse_reward(reward: object) -> tuple[str, float]:
    if isinstance(reward, str):
        if reward not in ("pnl_inventory", "pnl"):
            raise ValueError(
                "reward must be 'pnl_inventory', 'pnl' or {'type': 'asymmetric', 'eta': x}"
            )
        return reward, 0.0
    if isinstance(reward, Mapping) and reward.get("type") == "asymmetric":
        if set(reward) != {"type", "eta"}:
            raise ValueError("reward asymmetric needs exactly the keys 'type' and 'eta'")
        eta = reward["eta"]
        if isinstance(eta, bool) or not isinstance(eta, (int, float)) or not 0 <= eta <= 1:
            raise ValueError("reward.eta must be a number in [0, 1]")
        return "asymmetric", float(eta)
    raise ValueError("reward must be 'pnl_inventory', 'pnl' or {'type': 'asymmetric', 'eta': x}")


@dataclass(slots=True)
class _ActionMaker:
    """``MarketMaker`` whose quotes follow ``action`` (an ``action_table`` index)."""

    table: ActionTable
    tick: float
    order_size: float
    max_inventory: float
    refresh_s: float
    action: int = 0
    name: str = "rl-market-maker"

    def quote(self, now_s: float, inventory: float, mid: float) -> Quote:
        bid_offset, ask_offset = self.table[self.action]
        bid_size = min(self.order_size, self.max_inventory - inventory)
        ask_size = min(self.order_size, self.max_inventory + inventory)
        return Quote(
            None if bid_offset is None else mid - bid_offset * self.tick,
            None if ask_offset is None else mid + ask_offset * self.tick,
            max(bid_size, 0.0),
            max(ask_size, 0.0),
        )


Frame = tuple[BookSnapshot, tuple[Trade, ...], AgentState | None]


class MarketMakingEnv(Env):
    """Discrete-action market-making episode; deterministic given the seed."""

    id: ClassVar[str] = "vietquant/MarketMaking-v0"

    def __init__(
        self,
        instrument: Instrument,
        params: FlowParams,
        *,
        episode_s: float = 60.0,
        decision_ms: int = 500,
        depth: int = 10,
        order_size: float = 5.0,
        max_inventory: float = 50.0,
        inventory_penalty: float = 0.01,
        max_offset_ticks: int = 5,
        seed: int = 0,
        reward: str | Mapping[str, Any] = "pnl_inventory",
        terminal_penalty: float = 0.0,
    ) -> None:
        if decision_ms < 1:
            raise ValueError("decision_ms must be at least 1")
        if not episode_s * 1000 >= decision_ms:
            raise ValueError("episode_s must cover at least one decision")
        if depth < 5:
            raise ValueError("depth must be at least 5")
        if not order_size > 0 or not max_inventory >= order_size:
            raise ValueError("need 0 < order_size <= max_inventory")
        if not inventory_penalty >= 0:
            raise ValueError("inventory_penalty must be nonnegative")
        if max_offset_ticks < 1:
            raise ValueError("max_offset_ticks must be at least 1")
        if not 0 <= terminal_penalty < math.inf:
            raise ValueError("terminal_penalty must be finite and nonnegative")
        self.reward_type, self.eta = _parse_reward(reward)
        self.terminal_penalty = float(terminal_penalty)
        self.instrument = instrument
        self.params = params
        self.depth = depth
        self.order_size = order_size
        self.max_inventory = max_inventory
        self.inventory_penalty = inventory_penalty
        self.decision_ms = decision_ms
        self.n_steps = round(episode_s * 1000) // decision_ms
        self.action_table = _build_action_table(max_offset_ticks)
        self.action_count = len(self.action_table)
        self.observation_names = OBSERVATION_NAMES
        self.observation_space = Box(
            tuple(low for low, _ in OBSERVATION_BOUNDS),
            tuple(high for _, high in OBSERVATION_BOUNDS),
        )
        self.action_space = Discrete(self.action_count)
        self.action_names = tuple(_action_name(bid, ask) for bid, ask in self.action_table)
        self._tick = float(instrument.tick_size)
        self._lot = float(instrument.lot_size)
        self._base_seed = seed
        self._episode = 0
        self._maker = _ActionMaker(
            self.action_table,
            self._tick,
            order_size,
            max_inventory,
            decision_ms / 1000.0,
        )
        self._frames: Iterator[Frame] | None = None
        self._step = 0
        self._snapshot: BookSnapshot | None = None
        self._state: AgentState | None = None
        self._mids: deque[float] = deque(maxlen=_RETURN_WINDOW + 1)
        self.episode_seed = seed

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> MarketMakingEnv:
        """Build from a JSON-ready mapping; every key is optional.

        ``instrument`` / ``flow``: as in the lab's order-book config (default: synthetic
        ``SIM-PERP`` and ``FlowParams()``).  ``episode_s`` (60), ``decision_ms`` (500),
        ``depth`` (10), ``order_size`` (5), ``max_inventory`` (50), ``inventory_penalty``
        (0.01), ``max_offset_ticks`` (5), ``seed`` (0), ``reward`` (``"pnl_inventory"``,
        ``"pnl"`` or ``{"type": "asymmetric", "eta": e}``) and ``terminal_penalty`` (0, ticks
        per unit of leftover inventory charged on the last step).
        """
        check_keys(config, _CONFIG_KEYS)
        instrument, params = book_config(config)
        return cls(
            instrument,
            params,
            episode_s=config_number(config, "episode_s", 60.0, 0.001, 86_400.0),
            decision_ms=config_number(config, "decision_ms", 500, 1, 3_600_000, integer=True),
            depth=config_number(config, "depth", 10, 5, 200, integer=True),
            order_size=config_number(config, "order_size", 5.0, 1e-12, 1e12),
            max_inventory=config_number(config, "max_inventory", 50.0, 1e-12, 1e12),
            inventory_penalty=config_number(config, "inventory_penalty", 0.01, 0.0, 1e12),
            max_offset_ticks=config_number(config, "max_offset_ticks", 5, 1, 100, integer=True),
            seed=config_number(config, "seed", 0, 0, 2**32 - 1, integer=True),
            reward=config.get("reward", "pnl_inventory"),
            terminal_penalty=config_number(config, "terminal_penalty", 0.0, 0.0, 1e12),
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
        self._maker.action = 0
        self._frames = iter_market(
            self.instrument,
            self.params,
            duration_s=(self.n_steps + 1) * self.decision_ms / 1000.0,
            seed=self.episode_seed,
            snapshot_interval_ms=self.decision_ms,
            depth=self.depth,
            agent=self._maker,
        )
        self._step = 0
        self._mids.clear()
        self._snapshot = None
        snapshot, _, state = next(self._frames)
        assert state is not None
        self._snapshot, self._state = snapshot, state
        return self._observe(None), {"episode_seed": self.episode_seed}

    def step(self, action: int) -> tuple[tuple[float, ...], float, bool, bool, dict[str, Any]]:
        if self._frames is None or self._snapshot is None or self._state is None:
            raise ValueError("call reset() before step()")
        if self._step >= self.n_steps:
            raise ValueError("episode has ended; call reset()")
        if not isinstance(action, int) or isinstance(action, bool):
            raise ValueError("action must be an int")
        if not 0 <= action < self.action_count:
            raise ValueError("action out of range")
        before, previous = self._state, self._snapshot
        self._maker.action = action
        snapshot, _, state = next(self._frames)
        assert state is not None
        self._step += 1
        self._snapshot, self._state = snapshot, state

        pnl_change = float(state.pnl - before.pnl)
        inventory = float(state.inventory)
        terminated = self._step == self.n_steps
        inventory_pnl = float(before.inventory) * (_mid(snapshot) - _mid(previous))
        dampening = max(0.0, self.eta * inventory_pnl) if self.reward_type == "asymmetric" else 0.0
        penalty = (
            0.0
            if self.reward_type == "pnl"
            else self.inventory_penalty * (inventory / self.order_size) ** 2
        )
        terminal = self.terminal_penalty * self._tick * abs(inventory) if terminated else 0.0
        info: dict[str, Any] = {
            "pnl_change": pnl_change,
            "inventory_pnl": inventory_pnl,
            "dampening": dampening,
            "inventory_penalty": penalty,
            "terminal_penalty": terminal,
            "pnl": float(state.pnl),
            "inventory": inventory,
            "fills": len(state.fills),
            "fill_quantity": float(sum((f.quantity for f in state.fills), Decimal(0))),
            "step": self._step,
            "episode_seed": self.episode_seed,
        }
        reward = pnl_change - dampening - penalty - terminal
        return self._observe(previous), reward, terminated, False, info

    def action_mask(self) -> tuple[bool, ...]:
        """``True`` where every quoted side still has at least one lot of inventory room."""
        if self._state is None:
            raise ValueError("call reset() before action_mask()")
        inventory = float(self._state.inventory)
        bid_ok = self.max_inventory - inventory >= self._lot
        ask_ok = self.max_inventory + inventory >= self._lot
        return tuple(
            (bid is None or bid_ok) and (ask is None or ask_ok) for bid, ask in self.action_table
        )

    # ---- observation -------------------------------------------------------------------

    def _observe(self, previous: BookSnapshot | None) -> tuple[float, ...]:
        snapshot, state = self._snapshot, self._state
        assert snapshot is not None and state is not None
        bid, ask = snapshot.best_bid, snapshot.best_ask
        assert bid is not None and ask is not None  # the flow simulator never leaves a side empty
        mid = (float(bid) + float(ask)) / 2
        self._mids.append(mid)
        ofi = 0.0 if previous is None else order_flow_imbalance([previous, snapshot])[1]
        remaining = (self.n_steps - self._step) / self.n_steps
        values = (
            float(state.inventory) / self.max_inventory,
            float((ask - bid) / self.instrument.tick_size),
            snapshot.imbalance(1),
            snapshot.imbalance(5),
            math.tanh(ofi / (10.0 * self.order_size)),
            (mid - self._mids[0]) / self._tick,
            remaining,
        )
        return values


def _mid(snapshot: BookSnapshot) -> float:
    assert snapshot.best_bid is not None and snapshot.best_ask is not None
    return (float(snapshot.best_bid) + float(snapshot.best_ask)) / 2


def run_policy(
    env: MarketMakingEnv, policy: Callable[[tuple[float, ...]], int], episodes: int, seed: int
) -> dict[str, float]:
    """Evaluate ``policy`` on ``episodes`` episodes seeded ``seed, seed + 1, ...``."""
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    returns: list[float] = []
    final_pnl: list[float] = []
    fills: list[float] = []
    abs_inventory: list[float] = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=seed + episode)
        reset_policy_state(policy)
        total, done, info = 0.0, False, {}
        while not done:
            observation, reward, done, _, info = env.step(policy(observation))
            total += reward
            fills.append(float(info["fills"]))
            abs_inventory.append(abs(float(info["inventory"])))
        returns.append(total)
        final_pnl.append(float(info["pnl"]))
    return {
        "mean_reward": statistics.fmean(returns),
        "std_reward": statistics.pstdev(returns),
        "mean_final_pnl": statistics.fmean(final_pnl),
        "mean_abs_inventory": statistics.fmean(abs_inventory),
        "mean_fills_per_step": statistics.fmean(fills),
    }
