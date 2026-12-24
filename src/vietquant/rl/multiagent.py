"""``vietquant/MultiAgentMarket-v0``: a learner trading against a simulated population.

The learner is one participant of the agent-based market in :mod:`vietquant.market.multiagent`
(noise traders, fundamentalists, chartists, market makers, Avellaneda-Stoikov makers, informed
traders).  Its orders go into the same price-time priority book, so it queues behind and trades
with the population, and the population reacts to it: nothing is a fixed fill model.

Two roles (``role`` config key):

* ``"market_maker"`` - every ``decision_ms`` the learner cancels its quotes and posts new
  post-only ones of ``order_size`` lots per side.  Action ``4 * b + a`` picks the bid style ``b``
  and ask style ``a`` from ``none, improve, touch, back`` (``improve`` = one tick inside the own
  touch without crossing, ``touch`` = at it, ``back`` = two ticks behind); action 0 withdraws both
  sides.  ``|inventory| <= max_inventory`` holds by construction: ``action_mask`` hides actions
  quoting a side with no capacity left and executing one withdraws that side.
* ``"trader"`` - actions ``short``, ``flat``, ``long`` set the target position
  ``-max_inventory, 0, +max_inventory`` lots, reached with one immediate-or-cancel market order
  (it walks the book, pays the spread and may fill only partly).

Timeline.  ``reset`` runs ``warmup_s`` of the market before the first observation.  Step *i*
applies the action at the decision instant, after the observation the agent saw, and returns the
observation ``decision_ms`` later; the episode ends (``terminated``) after
``n_steps = horizon_s * 1000 // decision_ms`` steps, with no forced liquidation.  Orders rest
between decisions and are replaced at the next one, so queue priority is lost at each re-quote.

Observation (prices in ticks; the latent fundamental is never shown): ``inventory_fraction``,
``time_remaining``, ``spread_ticks`` (capped at 50), ``imbalance_top``, ``imbalance_depth5``,
``trade_imbalance`` (signed market-order volume of the last interval), ``mid_return_ticks`` (over
5 intervals), ``volatility_ticks`` (EWMA of ``|mid change|`` per interval) and ``last_fill_lots``
(own signed fills of the last interval over ``order_size``, clipped to +-5).

Reward: change of mark-to-mid PnL in ticks, per ``order_size`` lots (maker) or per
``max_inventory`` lots (trader), minus ``inventory_penalty * (inventory / max_inventory)^2`` for
makers.  Episode return = sum of rewards.

Config (all optional): ``role``, ``seed`` (0), ``horizon_s`` (60), ``decision_ms`` (1000),
``warmup_s`` (20), ``depth`` (10), ``order_size`` (5), ``max_inventory`` (50), ``inventory_penalty``
(0.05), ``initial_price`` (100), ``tick_size`` (0.01), ``population`` (see
:meth:`vietquant.market.multiagent.Population.from_mapping`) and ``fundamental`` (a
:class:`~vietquant.market.multiagent.FundamentalSpec` field mapping) and ``pipeline`` (an
:class:`~vietquant.market.latency.ExchangePipeline` mapping; the built-in participants then act
with order-entry, matching and market-data delay, the learners keep the immediate gateway;
default none).

:class:`ParallelMarketEnv` runs several learners (a PettingZoo-style parallel API without the
dependency: ``reset`` returns ``(observations, infos)`` and ``step`` returns dictionaries keyed by
agent) in one market.  Everything is synthetic; results say nothing about real markets.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
from typing import Any, ClassVar

from vietquant.core.domain import Side
from vietquant.market.book import BookSnapshot
from vietquant.market.latency import ExchangePipeline
from vietquant.market.multiagent import (
    Account,
    AgentMarket,
    FundamentalSpec,
    Population,
    default_instrument,
)
from vietquant.rl.analytic import as_maker_policy
from vietquant.rl.core import Env, StepResult
from vietquant.rl.market_making import check_keys, config_number
from vietquant.rl.spaces import Box, Discrete

__all__ = ["MultiAgentMarketEnv", "ParallelMarketEnv", "baseline_policies"]

_SEED_STRIDE = 1_000_003
_SPREAD_CAP = 50.0
_STYLES = ("none", "improve", "touch", "back")
_OBSERVATION_BOUNDS = (
    (-1.0, 1.0),  # inventory_fraction
    (0.0, 1.0),  # time_remaining
    (0.0, _SPREAD_CAP),  # spread_ticks
    (-1.0, 1.0),  # imbalance_top
    (-1.0, 1.0),  # imbalance_depth5
    (-1.0, 1.0),  # trade_imbalance
    (-_SPREAD_CAP, _SPREAD_CAP),  # mid_return_ticks
    (0.0, _SPREAD_CAP),  # volatility_ticks
    (-5.0, 5.0),  # last_fill_lots
)
OBSERVATION_NAMES = (
    "inventory_fraction",
    "time_remaining",
    "spread_ticks",
    "imbalance_top",
    "imbalance_depth5",
    "trade_imbalance",
    "mid_return_ticks",
    "volatility_ticks",
    "last_fill_lots",
)
_CONFIG_KEYS = frozenset(
    {
        "role",
        "seed",
        "horizon_s",
        "decision_ms",
        "warmup_s",
        "depth",
        "order_size",
        "max_inventory",
        "inventory_penalty",
        "initial_price",
        "tick_size",
        "population",
        "fundamental",
        "pipeline",
    }
)
_TRADER_ACTIONS = ("short", "flat", "long")
_MAKER_ACTIONS = tuple(f"bid:{b}/ask:{a}" for b in _STYLES for a in _STYLES)


def _clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


class _Features:
    """Market-level observation features, updated once per decision interval."""

    def __init__(self, market: AgentMarket, depth: int) -> None:
        self.market, self.depth = market, depth
        self.mids = [market.mid_ticks]
        self.vol = 0.0
        self.snapshot = market.snapshot(depth)
        self.trade_imbalance = 0.0

    def update(self, trades: Sequence[Any]) -> None:
        market = self.market
        self.snapshot = market.snapshot(self.depth)
        mid = market.mid_ticks
        self.vol += 0.2 * (abs(mid - self.mids[-1]) - self.vol)
        self.mids.append(mid)
        buy = sell = Decimal(0)
        for trade in trades:
            if trade.aggressor is Side.BUY:
                buy += trade.quantity
            else:
                sell += trade.quantity
        total = buy + sell
        self.trade_imbalance = float((buy - sell) / total) if total else 0.0

    def spread_ticks(self) -> float:
        snap: BookSnapshot = self.snapshot
        if not snap.bids or not snap.asks:
            return _SPREAD_CAP
        return _clip(
            float((snap.asks[0].price - snap.bids[0].price) / self.market.tick), 0.0, _SPREAD_CAP
        )

    def mid_return(self) -> float:
        past = self.mids[max(0, len(self.mids) - 6)]
        return _clip(self.mids[-1] - past, -_SPREAD_CAP, _SPREAD_CAP)


class _Session:
    """One learner's account, action semantics, reward and observation."""

    def __init__(
        self,
        name: str,
        role: str,
        market: AgentMarket,
        features: _Features,
        *,
        order_size: int,
        max_inventory: int,
        inventory_penalty: float,
        n_steps: int,
    ) -> None:
        self.name, self.role = name, role
        self.market, self.features = market, features
        self.order_size, self.max_inventory = order_size, max_inventory
        self.inventory_penalty = inventory_penalty
        self.n_steps = n_steps
        self.account: Account = market.add_account(name, f"learner:{role}")
        self.steps = 0
        self.last_fill = 0.0
        self.step_fills = 0
        self.previous_pnl = 0.0

    # ---- actions ------------------------------------------------------------------------
    def mask(self) -> tuple[bool, ...] | None:
        if self.role != "market_maker":
            return None
        inv, size, cap = self.account.inventory, self.order_size, self.max_inventory
        bid_ok, ask_ok = inv + size <= cap, -inv + size <= cap
        return tuple(
            (b == 0 or bid_ok) and (a == 0 or ask_ok)
            for b in range(len(_STYLES))
            for a in range(len(_STYLES))
        )

    def apply(self, action: int) -> None:
        market, acct = self.market, self.account
        if self.role == "trader":
            target = (-self.max_inventory, 0, self.max_inventory)[action]
            delta = target - acct.inventory
            if delta:
                market.market(acct, delta > 0, abs(delta))
            return
        market.cancel_all(acct)
        bid_style, ask_style = divmod(action, len(_STYLES))
        inv, size, cap = acct.inventory, self.order_size, self.max_inventory
        bid, ask = market.best_bid, market.best_ask
        mid = market.mid_ticks
        if bid_style and inv + size <= cap:
            ref = bid if bid is not None else math.floor(mid)
            price = {1: ref + 1, 2: ref, 3: ref - 2}[bid_style]
            if ask is not None:
                price = min(price, ask - 1)
            market.post_only(acct, True, price, size)
        if ask_style and -inv + size <= cap:
            ref = ask if ask is not None else math.ceil(mid)
            price = {1: ref - 1, 2: ref, 3: ref + 2}[ask_style]
            if bid is not None:
                price = max(price, bid + 1)
            market.post_only(acct, False, price, size)

    # ---- observation, reward ------------------------------------------------------------
    def settle(self) -> float:
        """Consume this interval's fills and return the reward."""
        fills = self.account.fills
        signed = sum(lots if buy else -lots for _, buy, _, lots in fills)
        self.step_fills = sum(lots for _, _, _, lots in fills)
        fills.clear()
        self.last_fill = _clip(signed / self.order_size, -5.0, 5.0)
        pnl = self.account.pnl_ticks(self.market.mid_ticks)
        change, self.previous_pnl = pnl - self.previous_pnl, pnl
        self.steps += 1
        if self.role == "trader":
            return change / self.max_inventory
        penalty = self.inventory_penalty * (self.account.inventory / self.max_inventory) ** 2
        return change / self.order_size - penalty

    def observation(self) -> tuple[float, ...]:
        feats = self.features
        snap = feats.snapshot
        values = (
            self.account.inventory / self.max_inventory,
            1.0 - self.steps / self.n_steps,
            feats.spread_ticks(),
            snap.imbalance(1),
            snap.imbalance(5),
            feats.trade_imbalance,
            feats.mid_return(),
            _clip(feats.vol, 0.0, _SPREAD_CAP),
            self.last_fill,
        )
        return tuple(
            _clip(float(v), lo, hi) for v, (lo, hi) in zip(values, _OBSERVATION_BOUNDS, strict=True)
        )

    def info(self) -> dict[str, Any]:
        market = self.market
        scale = market.tick_f * float(market.lot)
        return {
            "pnl": self.account.pnl_ticks(market.mid_ticks) * scale,
            "inventory": int(self.account.inventory),
            "fills": int(self.step_fills),
            "spread_ticks": self.features.spread_ticks(),
            "mid": market.mid_ticks * market.tick_f,
            "step": self.steps,
        }


class _Setup:
    """Validated configuration shared by the single and the parallel environment."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        check_keys(config, _CONFIG_KEYS)
        self.seed = config_number(config, "seed", 0, 0, 2**32 - 1, integer=True)
        self.horizon_s = config_number(config, "horizon_s", 60.0, 0.001, 86_400.0)
        self.decision_ms = config_number(config, "decision_ms", 1000, 1, 3_600_000, integer=True)
        self.warmup_s = config_number(config, "warmup_s", 20.0, 0.0, 86_400.0)
        self.depth = config_number(config, "depth", 10, 5, 200, integer=True)
        self.order_size = config_number(config, "order_size", 5, 1, 1_000_000, integer=True)
        self.max_inventory = config_number(config, "max_inventory", 50, 1, 10**9, integer=True)
        self.inventory_penalty = config_number(config, "inventory_penalty", 0.05, 0.0, 1e9)
        if self.max_inventory < self.order_size:
            raise ValueError("max_inventory must be at least order_size")
        self.n_steps = int(self.horizon_s * 1000) // self.decision_ms
        if self.n_steps < 1:
            raise ValueError("horizon_s is shorter than one decision interval")
        price = config.get("initial_price", "100")
        tick = config.get("tick_size", "0.01")
        for key, value in (("initial_price", price), ("tick_size", tick)):
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise ValueError(f"{key} must be a number or numeric string")
        try:
            self.instrument = replace(default_instrument(), tick_size=Decimal(str(tick)))
            self.initial_price = Decimal(str(price))
        except (ArithmeticError, ValueError):
            raise ValueError(
                "initial_price and tick_size must be positive decimal numbers"
            ) from None
        self.population = Population.from_mapping(config.get("population"))
        fundamental = config.get("fundamental", {})
        if not isinstance(fundamental, Mapping):
            raise ValueError("fundamental must be a mapping")
        self.fundamental = FundamentalSpec(**fundamental)
        pipeline = config.get("pipeline")
        self.pipeline = None if pipeline is None else ExchangePipeline.from_mapping(pipeline)

    def market(self, episode_seed: int) -> AgentMarket:
        market = AgentMarket(
            self.instrument,
            population=self.population,
            fundamental=self.fundamental,
            seed=episode_seed,
            initial_price=self.initial_price,
            pipeline=self.pipeline,
        )
        market.advance(self.warmup_s)
        market.drain_trades()
        return market


def _spaces(role: str) -> tuple[Box, Discrete, tuple[str, ...]]:
    low = tuple(lo for lo, _ in _OBSERVATION_BOUNDS)
    high = tuple(hi for _, hi in _OBSERVATION_BOUNDS)
    names = _MAKER_ACTIONS if role == "market_maker" else _TRADER_ACTIONS
    return Box(low, high), Discrete(len(names)), names


def _role(value: object) -> str:
    if value not in ("market_maker", "trader"):
        raise ValueError("role must be 'market_maker' or 'trader'")
    return str(value)


class MultiAgentMarketEnv(Env):
    """One learner (maker or trader) in the agent-based market; see the module docstring."""

    id: ClassVar[str] = "vietquant/MultiAgentMarket-v0"

    def __init__(self, role: str = "market_maker", **config: Any) -> None:
        self.role = _role(role)
        self.config = {"role": self.role, **config}
        self._setup = _Setup(config)
        self.observation_space, self.action_space, self.action_names = _spaces(self.role)
        self.observation_names = OBSERVATION_NAMES
        self.n_steps = self._setup.n_steps
        self._base_seed, self._episode = self._setup.seed, 0
        self.episode_seed = 0
        self._session: _Session | None = None
        self._market: AgentMarket | None = None
        self._features: _Features | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> MultiAgentMarketEnv:
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping")
        rest = {k: v for k, v in config.items() if k != "role"}
        return cls(config.get("role", "market_maker"), **rest)

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._base_seed, self._episode = seed, 0
        self.episode_seed = self._base_seed * _SEED_STRIDE + self._episode
        self._episode += 1
        setup = self._setup
        self._market = setup.market(self.episode_seed)
        self._features = _Features(self._market, setup.depth)
        self._session = _Session(
            "learner",
            self.role,
            self._market,
            self._features,
            order_size=setup.order_size,
            max_inventory=setup.max_inventory,
            inventory_penalty=setup.inventory_penalty,
            n_steps=setup.n_steps,
        )
        return self._session.observation(), self._session.info()

    def action_mask(self) -> tuple[bool, ...] | None:
        if self._session is None:
            raise ValueError("call reset() before action_mask()")
        return self._session.mask()

    def step(self, action: Any) -> StepResult:
        session, market, feats = self._session, self._market, self._features
        if session is None or market is None or feats is None:
            raise ValueError("call reset() before step()")
        if session.steps >= session.n_steps:
            raise ValueError("episode is over; call reset()")
        if not self.action_space.contains(action):
            raise ValueError(f"action must be an int in [0, {len(self.action_names) - 1}]")
        session.apply(action)
        market.advance(market.now + self._setup.decision_ms / 1000.0)
        feats.update(market.drain_trades())
        reward = session.settle()
        done = session.steps >= session.n_steps
        return session.observation(), float(reward), done, False, session.info()

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["role"] = self.role
        return out


class ParallelMarketEnv:
    """Several learners in one market (PettingZoo-style parallel API, no dependency).

    ``agents`` maps agent name to ``{"role": "market_maker" | "trader"}``; ``config`` is the
    shared market configuration of :class:`MultiAgentMarketEnv`.  ``reset(seed)`` returns
    ``(observations, infos)`` and ``step(actions)`` returns ``(observations, rewards,
    terminations, truncations, infos)``, every value a dictionary keyed by agent name; all agents
    must act at each step.  ``infos[name]["action_mask"]`` is the agent's mask (or ``None``).  All
    agents see the same market and act simultaneously, in agent order, at the decision instant.
    """

    metadata: ClassVar[dict[str, Any]] = {"name": "vietquant/ParallelMarket-v0"}

    def __init__(self, agents: Mapping[str, Mapping[str, Any]], **config: Any) -> None:
        if not isinstance(agents, Mapping) or not agents:
            raise ValueError("agents must be a non-empty mapping of name -> {'role': ...}")
        self._roles: dict[str, str] = {}
        for name, spec in agents.items():
            if not isinstance(name, str) or not name or name == "seed":
                raise ValueError("agent names must be non-empty strings")
            if not isinstance(spec, Mapping) or set(spec) - {"role"}:
                raise ValueError(f"agents[{name!r}] must be a mapping with the key 'role'")
            self._roles[name] = _role(spec.get("role", "market_maker"))
        self._setup = _Setup(config)
        self.possible_agents = tuple(self._roles)
        self.agents: list[str] = []
        spaces = {name: _spaces(role) for name, role in self._roles.items()}
        self.observation_spaces = {n: s[0] for n, s in spaces.items()}
        self.action_spaces = {n: s[1] for n, s in spaces.items()}
        self.action_names = {n: s[2] for n, s in spaces.items()}
        self._base_seed, self._episode = self._setup.seed, 0
        self._sessions: dict[str, _Session] = {}
        self._market: AgentMarket | None = None
        self._features: _Features | None = None

    @property
    def market(self) -> AgentMarket | None:
        """The simulated market of the current episode (``None`` before ``reset``).

        For evaluation only (fundamental, book, trades); it is never part of an observation.
        """
        return self._market

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[dict[str, tuple[float, ...]], dict[str, dict[str, Any]]]:
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._base_seed, self._episode = seed, 0
        episode_seed = self._base_seed * _SEED_STRIDE + self._episode
        self._episode += 1
        setup = self._setup
        self._market = setup.market(episode_seed)
        self._features = _Features(self._market, setup.depth)
        self._sessions = {
            name: _Session(
                name,
                role,
                self._market,
                self._features,
                order_size=setup.order_size,
                max_inventory=setup.max_inventory,
                inventory_penalty=setup.inventory_penalty,
                n_steps=setup.n_steps,
            )
            for name, role in self._roles.items()
        }
        self.agents = list(self.possible_agents)
        return self._observations(), self._infos()

    def _observations(self) -> dict[str, tuple[float, ...]]:
        return {n: s.observation() for n, s in self._sessions.items()}

    def _infos(self) -> dict[str, dict[str, Any]]:
        return {n: {**s.info(), "action_mask": s.mask()} for n, s in self._sessions.items()}

    def step(
        self, actions: Mapping[str, int]
    ) -> tuple[
        dict[str, tuple[float, ...]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        market, feats = self._market, self._features
        if market is None or feats is None or not self.agents:
            raise ValueError("call reset() before step()")
        if set(actions) != set(self.agents):
            raise ValueError(f"actions must name exactly the agents {self.agents}")
        for name in self.agents:
            if not self.action_spaces[name].contains(actions[name]):
                raise ValueError(f"action of {name!r} must be an int in the action space")
        for name in self.agents:
            self._sessions[name].apply(actions[name])
        market.advance(market.now + self._setup.decision_ms / 1000.0)
        feats.update(market.drain_trades())
        rewards = {n: float(self._sessions[n].settle()) for n in self.agents}
        done = all(s.steps >= s.n_steps for s in self._sessions.values())
        terminations = {n: done for n in self.agents}
        truncations = {n: False for n in self.agents}
        observations, infos = self._observations(), self._infos()
        if done:
            self.agents = []
        return observations, rewards, terminations, truncations, infos


def baseline_policies(env: MultiAgentMarketEnv, analytic: bool = False) -> dict[str, Any]:
    """Reference policies for :func:`vietquant.rl.evaluate.compare_policies` on ``env``.

    Maker: ``quote_touch`` (both sides at the touch), ``quote_back`` (two ticks behind),
    ``inventory_skew`` (improve the side that reduces inventory, back off the other),
    ``pause`` (never quote); with ``analytic=True`` also ``avellaneda_stoikov``
    (:func:`vietquant.rl.analytic.as_maker_policy` with gamma 0.1, k 1.5, sigma 2 ticks/sqrt(s)).
    Trader: ``flat``, ``long``, ``short``, ``imbalance`` (follow the
    top-of-book imbalance).  Each is ``policy(observation, info=None) -> int``.
    """
    names = env.action_names
    index = {name: i for i, name in enumerate(names)}
    inv_at = OBSERVATION_NAMES.index("inventory_fraction")
    imb_at = OBSERVATION_NAMES.index("imbalance_top")
    if env.role == "market_maker":
        touch, back, pause = index["bid:touch/ask:touch"], index["bid:back/ask:back"], 0

        def skew(observation: Sequence[float], info: Any = None) -> int:
            inv = observation[inv_at]
            if inv > 0.2:  # long: sell eagerly, buy cautiously
                return index["bid:back/ask:improve"]
            if inv < -0.2:
                return index["bid:improve/ask:back"]
            return touch

        policies: dict[str, Any] = {
            "quote_touch": lambda observation, info=None: touch,
            "quote_back": lambda observation, info=None: back,
            "inventory_skew": skew,
            "pause": lambda observation, info=None: pause,
        }
        if analytic:
            policies["avellaneda_stoikov"] = as_maker_policy(env, gamma=0.1, k=1.5, sigma_ticks=2.0)
        return policies
    return {
        "flat": lambda observation, info=None: 1,
        "long": lambda observation, info=None: 2,
        "short": lambda observation, info=None: 0,
        "imbalance": lambda observation, info=None: (
            2 if observation[imb_at] > 0.2 else (0 if observation[imb_at] < -0.2 else 1)
        ),
    }
