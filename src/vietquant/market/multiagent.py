"""Agent-based limit-order-book market with heterogeneous participants.

Model.  One instrument trades in a price-time priority :class:`~vietquant.market.book.OrderBook`
(integer ticks/lots, public API only).  A seeded event scheduler wakes each participant at its own
random (Poisson) or jittered-periodic times and lets it submit/cancel orders against the book,
so every fill, queue position and spread is *emergent*, not drawn from a distribution.  The
participants:

* **Noise traders** - random side; market orders with probability ``market_prob``, otherwise
  limit orders a geometric number of ticks inside the opposite quote (Cont-Stoikov-Talreja style),
  cancelled after ``lifetime_s``.
* **Fundamentalists** - see the latent fundamental value plus private noise and trade toward it.
* **Chartists** - trend followers on the mid-price history (fast minus slow moving average); they
  trade harder after bigger trends, which feeds volatility clustering.
* **Market makers** - cancel/replace a ladder around the mid every ``refresh_s``, skewed against
  inventory with a hard inventory limit; the half-spread widens with recent realised volatility.
* **Avellaneda-Stoikov makers** - reservation price ``r = mid - q*gamma*sigma^2*tau`` and spread
  ``gamma*sigma^2*tau + (2/gamma)*ln(1 + gamma/k)`` in ticks, with ``sigma`` estimated online.
* **Informed traders** - know the exact fundamental and take liquidity when it is more than
  ``edge_ticks`` away from the mid, so market makers face adverse selection.

The fundamental is a random walk in ticks with compound-Poisson jumps and an optional two-state
volatility regime (calm / turbulent).  Both the jumps and the regimes are exogenous sources of
heavy tails and volatility clustering; the participants amplify and propagate them, which
:func:`stylised_facts` measures.  With ``jump_rate = 0`` and ``regime_vol_mult = 1`` the price
process is driven by order flow alone.

Limits.  Fees, hidden orders, order-to-trade limits and self-trade prevention are not
modelled (a participant can trade with its own resting order); sizes are integer lots; the market
is synthetic and results say nothing about real markets.  Latency is off by default; pass
``pipeline=ExchangePipeline(...)`` (:mod:`vietquant.market.latency`) to delay the orders and the
book view of the built-in participants.  Everything is driven by
``random.Random`` instances derived from ``seed``, so equal arguments give equal runs.

``AgentMarket`` also lets an outside participant (a learning agent, see
:mod:`vietquant.rl.multiagent`) trade through ``Account`` objects obtained from ``add_account``.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from vietquant.core.domain import AssetClass, Instrument, OrderStatus, Side, TimeInForce
from vietquant.market.book import BookSnapshot, OrderBook, Trade
from vietquant.market.flow import (
    DEFAULT_START_NS,
    AgentFill,
    AgentReport,
    MarketSimulation,
)
from vietquant.market.latency import ExchangePipeline
from vietquant.market.payload import book_payload as build_book_payload

__all__ = [
    "Account",
    "AgentMarket",
    "AvellanedaStoikovMakers",
    "Chartists",
    "Fundamentalists",
    "FundamentalSpec",
    "InformedTraders",
    "MarketMakers",
    "MultiAgentResult",
    "NoiseTraders",
    "Population",
    "default_instrument",
    "simulate_agents",
    "stylised_facts",
]

_NS = 1_000_000_000
_SEED_STRIDE = 1_000_003


def _num(name: str, value: object, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    out = float(value)
    if not math.isfinite(out) or not low <= out <= high:
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    return out


def _count(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


# --------------------------------------------------------------------------------- specs
@dataclass(frozen=True, slots=True)
class NoiseTraders:
    """Zero-intelligence traders (``rate`` orders/s each, sizes geometric with ``mean_size``)."""

    count: int = 30
    rate: float = 0.5
    market_prob: float = 0.35
    mean_offset_ticks: float = 2.5
    max_offset_ticks: int = 12
    mean_size: float = 4.0
    lifetime_s: float = 4.0

    def __post_init__(self) -> None:
        _count("noise.count", self.count, 0, 10_000)
        _num("noise.rate", self.rate, 1e-6, 1e4)
        _num("noise.market_prob", self.market_prob, 0.0, 1.0)
        _num("noise.mean_offset_ticks", self.mean_offset_ticks, 1.0, 1e3)
        _count("noise.max_offset_ticks", self.max_offset_ticks, 1, 10_000)
        _num("noise.mean_size", self.mean_size, 1.0, 1e6)
        _num("noise.lifetime_s", self.lifetime_s, 0.01, 1e6)


@dataclass(frozen=True, slots=True)
class Fundamentalists:
    """Value traders: act when ``fundamental + N(0, noise_ticks)`` is ``threshold_ticks`` away."""

    count: int = 8
    rate: float = 0.4
    noise_ticks: float = 3.0
    threshold_ticks: float = 1.5
    market_prob: float = 0.2
    mean_size: float = 4.0

    def __post_init__(self) -> None:
        _count("fundamentalists.count", self.count, 0, 10_000)
        _num("fundamentalists.rate", self.rate, 1e-6, 1e4)
        _num("fundamentalists.noise_ticks", self.noise_ticks, 0.0, 1e4)
        _num("fundamentalists.threshold_ticks", self.threshold_ticks, 0.0, 1e4)
        _num("fundamentalists.market_prob", self.market_prob, 0.0, 1.0)
        _num("fundamentalists.mean_size", self.mean_size, 1.0, 1e6)


@dataclass(frozen=True, slots=True)
class Chartists:
    """Trend followers on grid mids: ``mean(last fast) - mean(last slow)`` beyond a threshold."""

    count: int = 4
    rate: float = 0.4
    fast: int = 4
    slow: int = 24
    threshold_ticks: float = 0.6
    market_prob: float = 0.15
    mean_size: float = 2.0

    def __post_init__(self) -> None:
        _count("chartists.count", self.count, 0, 10_000)
        _num("chartists.rate", self.rate, 1e-6, 1e4)
        _count("chartists.fast", self.fast, 1, 10_000)
        _count("chartists.slow", self.slow, 2, 10_000)
        if self.fast >= self.slow:
            raise ValueError("chartists.fast must be smaller than chartists.slow")
        _num("chartists.threshold_ticks", self.threshold_ticks, 0.0, 1e4)
        _num("chartists.market_prob", self.market_prob, 0.0, 1.0)
        _num("chartists.mean_size", self.mean_size, 1.0, 1e6)


@dataclass(frozen=True, slots=True)
class MarketMakers:
    """Ladder quoters refreshed every ``refresh_s``; ``vol_sensitivity`` widens in volatility."""

    count: int = 3
    refresh_s: float = 1.0
    half_spread_ticks: float = 1.0
    vol_sensitivity: float = 1.0
    levels: int = 2
    size: int = 4
    max_inventory: int = 120
    skew_ticks: float = 2.0
    max_half_spread_ticks: float = 20.0

    def __post_init__(self) -> None:
        _count("market_makers.count", self.count, 0, 1000)
        _num("market_makers.refresh_s", self.refresh_s, 0.01, 1e4)
        _num("market_makers.half_spread_ticks", self.half_spread_ticks, 0.5, 1e3)
        _num("market_makers.vol_sensitivity", self.vol_sensitivity, 0.0, 1e3)
        _count("market_makers.levels", self.levels, 1, 50)
        _count("market_makers.size", self.size, 1, 1_000_000)
        _count("market_makers.max_inventory", self.max_inventory, 1, 10**9)
        _num("market_makers.skew_ticks", self.skew_ticks, 0.0, 1e3)
        _num("market_makers.max_half_spread_ticks", self.max_half_spread_ticks, 0.5, 1e6)


@dataclass(frozen=True, slots=True)
class AvellanedaStoikovMakers:
    """Avellaneda-Stoikov quoters; ``gamma`` and ``k`` are per tick, ``horizon_s`` restarts."""

    count: int = 1
    gamma: float = 0.1
    k: float = 1.5
    horizon_s: float = 8.0
    refresh_s: float = 1.0
    size: int = 8
    max_inventory: int = 120
    max_spread_ticks: float = 40.0

    def __post_init__(self) -> None:
        _count("avellaneda_stoikov.count", self.count, 0, 1000)
        _num("avellaneda_stoikov.gamma", self.gamma, 1e-6, 1e3)
        _num("avellaneda_stoikov.k", self.k, 1e-6, 1e6)
        _num("avellaneda_stoikov.horizon_s", self.horizon_s, 0.01, 1e6)
        _num("avellaneda_stoikov.refresh_s", self.refresh_s, 0.01, 1e4)
        _count("avellaneda_stoikov.size", self.size, 1, 1_000_000)
        _count("avellaneda_stoikov.max_inventory", self.max_inventory, 1, 10**9)
        _num("avellaneda_stoikov.max_spread_ticks", self.max_spread_ticks, 1.0, 1e6)


@dataclass(frozen=True, slots=True)
class InformedTraders:
    """Know the exact fundamental; take liquidity when it is ``edge_ticks`` from the mid."""

    count: int = 3
    rate: float = 0.6
    edge_ticks: float = 1.5
    mean_size: float = 8.0

    def __post_init__(self) -> None:
        _count("informed.count", self.count, 0, 10_000)
        _num("informed.rate", self.rate, 1e-6, 1e4)
        _num("informed.edge_ticks", self.edge_ticks, 0.0, 1e4)
        _num("informed.mean_size", self.mean_size, 1.0, 1e6)


@dataclass(frozen=True, slots=True)
class FundamentalSpec:
    """Latent value in ticks: Brownian (``sigma_ticks`` per sqrt-second) plus Poisson jumps.

    ``regime_vol_mult > 1`` adds a two-state volatility regime: the diffusion volatility is
    multiplied by it in the turbulent state, which is entered at rate ``to_turbulent_rate`` and
    left at rate ``to_calm_rate`` (per second).  Set it to 1 to switch the regimes off.
    """

    sigma_ticks: float = 0.8
    jump_rate: float = 0.02
    jump_sd_ticks: float = 5.0
    regime_vol_mult: float = 3.0
    to_turbulent_rate: float = 0.01
    to_calm_rate: float = 0.03

    def __post_init__(self) -> None:
        _num("fundamental.sigma_ticks", self.sigma_ticks, 0.0, 1e4)
        _num("fundamental.jump_rate", self.jump_rate, 0.0, 1e4)
        _num("fundamental.jump_sd_ticks", self.jump_sd_ticks, 0.0, 1e6)
        _num("fundamental.regime_vol_mult", self.regime_vol_mult, 1.0, 1e3)
        _num("fundamental.to_turbulent_rate", self.to_turbulent_rate, 1e-9, 1e4)
        _num("fundamental.to_calm_rate", self.to_calm_rate, 1e-9, 1e4)


@dataclass(frozen=True, slots=True)
class Population:
    """Who trades: one spec per participant type (``count = 0`` removes a type)."""

    noise: NoiseTraders = field(default_factory=NoiseTraders)
    fundamentalists: Fundamentalists = field(default_factory=Fundamentalists)
    chartists: Chartists = field(default_factory=Chartists)
    market_makers: MarketMakers = field(default_factory=MarketMakers)
    avellaneda_stoikov: AvellanedaStoikovMakers = field(default_factory=AvellanedaStoikovMakers)
    informed: InformedTraders = field(default_factory=InformedTraders)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> Population:
        """Build from ``{"noise": {"count": 50, ...}, ...}``; unknown keys raise ``ValueError``."""
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("population must be a mapping")
        types = {f.name: f.type for f in fields(cls)}
        specs: dict[str, Any] = {}
        for key, value in data.items():
            if key not in types:
                raise ValueError(f"population.{key} is unknown; choose from {sorted(types)}")
            spec_cls = _SPEC_CLASSES[key]
            if not isinstance(value, Mapping):
                raise ValueError(f"population.{key} must be a mapping")
            allowed = {f.name for f in fields(spec_cls)}
            unknown = sorted(set(value) - allowed)
            if unknown:
                raise ValueError(
                    f"population.{key} has unknown keys {unknown}; allowed {sorted(allowed)}"
                )
            specs[key] = spec_cls(**value)
        return cls(**specs)

    def to_dict(self) -> dict[str, Any]:
        return {
            f.name: {
                g.name: getattr(getattr(self, f.name), g.name)
                for g in fields(getattr(self, f.name))
            }
            for f in fields(self)
        }


_SPEC_CLASSES: dict[str, type] = {
    "noise": NoiseTraders,
    "fundamentalists": Fundamentalists,
    "chartists": Chartists,
    "market_makers": MarketMakers,
    "avellaneda_stoikov": AvellanedaStoikovMakers,
    "informed": InformedTraders,
}


def default_instrument(symbol: str = "SIM") -> Instrument:
    """Synthetic equity-like instrument: tick 0.01, lot 1, USD."""
    return Instrument(symbol, AssetClass.EQUITY, "USD", Decimal("0.01"), Decimal("1"))


# --------------------------------------------------------------------------------- accounts
class Account:
    """One participant's inventory (lots), cash (price-ticks x lots) and resting orders.

    ``orders`` maps order id to ``(buy, price_ticks, placed_at_s)``.  ``fills`` collects
    ``(t_s, buy, price_ticks, lots)`` when ``record`` is true.
    """

    __slots__ = ("cash", "fills", "inventory", "kind", "name", "orders", "record", "volume")

    def __init__(self, name: str, kind: str, record: bool = False) -> None:
        self.name = name
        self.kind = kind
        self.inventory = 0
        self.cash = 0
        self.volume = 0
        self.orders: dict[int, tuple[bool, int, float]] = {}
        self.fills: list[tuple[float, bool, int, int]] = []
        self.record = record

    def pnl_ticks(self, mid_ticks: float) -> float:
        """Mark-to-mid profit in price-ticks x lots."""
        return self.cash + self.inventory * mid_ticks

    def best_quotes(self) -> tuple[int | None, int | None]:
        """Highest resting bid and lowest resting ask of this account (ticks)."""
        bid = ask = None
        for buy, price, _ in self.orders.values():
            if buy:
                bid = price if bid is None else max(bid, price)
            else:
                ask = price if ask is None else min(ask, price)
        return bid, ask


_FUNDAMENTAL_STEP_S = 0.1


class _Fundamental:
    """Latent fundamental value in ticks on a fixed 0.1 s grid.

    ``update(t)`` advances the path to the last grid point at or before ``t``; because the random
    draws are tied to the grid, the path does not depend on how often or when it is read.
    """

    def __init__(self, spec: FundamentalSpec, start: float, rng: random.Random) -> None:
        self.spec, self.rng = spec, rng
        self.value = start
        self.turbulent = False
        self._t = 0.0
        self._switch_at = self._next_switch(0.0) if spec.regime_vol_mult > 1.0 else math.inf

    def _next_switch(self, now: float) -> float:
        rate = self.spec.to_calm_rate if self.turbulent else self.spec.to_turbulent_rate
        return now + self.rng.expovariate(rate)

    def update(self, t: float) -> float:
        spec, rng, step = self.spec, self.rng, _FUNDAMENTAL_STEP_S
        while self._t + step <= t:
            self._t += step
            if self._t >= self._switch_at:
                self.turbulent = not self.turbulent
                self._switch_at = self._next_switch(self._t)
            vol = spec.sigma_ticks * (spec.regime_vol_mult if self.turbulent else 1.0)
            self.value += vol * math.sqrt(step) * rng.gauss(0.0, 1.0)
            if spec.jump_rate > 0.0 and rng.random() < spec.jump_rate * step:
                self.value += rng.gauss(0.0, spec.jump_sd_ticks)
        return self.value


# --------------------------------------------------------------------------------- participants
class _Participant:
    """Base: an account plus a wake-up schedule and an ``act`` that trades through the market."""

    kind = ""

    def __init__(self, name: str, rng: random.Random) -> None:
        self.account = Account(name, self.kind)
        self.rng = rng

    def delay(self) -> float:
        raise NotImplementedError

    def act(self, market: AgentMarket) -> None:
        raise NotImplementedError


class _Poisson(_Participant):
    def __init__(self, name: str, rng: random.Random, rate: float) -> None:
        super().__init__(name, rng)
        self.rate = rate

    def delay(self) -> float:
        return self.rng.expovariate(self.rate)


class _Periodic(_Participant):
    def __init__(self, name: str, rng: random.Random, refresh_s: float) -> None:
        super().__init__(name, rng)
        self.refresh_s = refresh_s

    def delay(self) -> float:
        return self.refresh_s * self.rng.uniform(0.8, 1.2)


class _Noise(_Poisson):
    kind = "noise"

    def __init__(self, name: str, rng: random.Random, spec: NoiseTraders) -> None:
        super().__init__(name, rng, spec.rate)
        self.spec = spec

    def act(self, m: AgentMarket) -> None:
        spec, rng, acct = self.spec, self.rng, self.account
        if acct.orders:
            stale = [oid for oid, (_, _, t0) in acct.orders.items() if m.now - t0 > spec.lifetime_s]
            for oid in stale:
                m.cancel(acct, oid)
        buy = rng.random() < 0.5
        lots = m.draw_size(rng, spec.mean_size)
        if rng.random() < spec.market_prob:
            m.market(acct, buy, lots)
            return
        offset = 1 + min(
            spec.max_offset_ticks - 1,
            int(math.log(1.0 - rng.random()) / math.log(1.0 - 1.0 / spec.mean_offset_ticks))
            if spec.mean_offset_ticks > 1.0
            else 0,
        )
        m.passive(acct, buy, offset, lots)


class _Fundamentalist(_Poisson):
    kind = "fundamentalist"

    def __init__(self, name: str, rng: random.Random, spec: Fundamentalists) -> None:
        super().__init__(name, rng, spec.rate)
        self.spec = spec

    def act(self, m: AgentMarket) -> None:
        spec, rng = self.spec, self.rng
        belief = m.fundamental_ticks + rng.gauss(0.0, spec.noise_ticks)
        gap = belief - m.mid_ticks
        if abs(gap) <= spec.threshold_ticks:
            return
        buy = gap > 0
        scale = min(3.0, abs(gap) / max(spec.threshold_ticks, 1.0))
        lots = m.draw_size(rng, spec.mean_size * scale)
        if rng.random() < spec.market_prob:
            m.market(self.account, buy, lots)
        else:
            m.improve(self.account, buy, lots)


class _Chartist(_Poisson):
    kind = "chartist"

    def __init__(self, name: str, rng: random.Random, spec: Chartists) -> None:
        super().__init__(name, rng, spec.rate)
        self.spec = spec

    def act(self, m: AgentMarket) -> None:
        spec, rng = self.spec, self.rng
        hist = m.seen_history()
        if len(hist) < spec.slow:
            return
        recent = list(hist)[-spec.slow :]
        trend = sum(recent[-spec.fast :]) / spec.fast - sum(recent) / spec.slow
        if abs(trend) <= spec.threshold_ticks:
            return
        buy = trend > 0
        scale = min(4.0, abs(trend) / max(spec.threshold_ticks, 0.5))
        lots = m.draw_size(rng, spec.mean_size * scale)
        if rng.random() < min(1.0, spec.market_prob * scale):
            m.market(self.account, buy, lots)
        else:
            m.improve(self.account, buy, lots)


class _Informed(_Poisson):
    kind = "informed"

    def __init__(self, name: str, rng: random.Random, spec: InformedTraders) -> None:
        super().__init__(name, rng, spec.rate)
        self.spec = spec

    def act(self, m: AgentMarket) -> None:
        spec = self.spec
        gap = m.fundamental_ticks - m.mid_ticks
        if abs(gap) <= spec.edge_ticks:
            return
        scale = min(4.0, abs(gap) / max(spec.edge_ticks, 1.0))
        m.market(self.account, gap > 0, m.draw_size(self.rng, spec.mean_size * scale))


class _LadderMaker(_Periodic):
    """Shared quoting plumbing: cancel the old ladder, post a new one with post-only orders."""

    def requote(
        self, m: AgentMarket, centre: float, half: float, size: int, levels: int, max_inv: int
    ) -> None:
        acct = self.account
        m.cancel_all(acct)
        inv = acct.inventory
        for level in range(levels):
            if inv + size * (level + 1) <= max_inv:
                price = math.floor(centre - half) - level
                m.post_only(acct, True, price, size)
            if -inv + size * (level + 1) <= max_inv:
                price = math.ceil(centre + half) + level
                m.post_only(acct, False, price, size)


class _Maker(_LadderMaker):
    kind = "market_maker"

    def __init__(self, name: str, rng: random.Random, spec: MarketMakers) -> None:
        super().__init__(name, rng, spec.refresh_s)
        self.spec = spec

    def act(self, m: AgentMarket) -> None:
        spec = self.spec
        half = min(
            spec.max_half_spread_ticks, spec.half_spread_ticks + spec.vol_sensitivity * m.vol_ticks
        )
        skew = -spec.skew_ticks * self.account.inventory / spec.max_inventory
        self.requote(m, m.mid_ticks + skew, half, spec.size, spec.levels, spec.max_inventory)


class _AvellanedaStoikov(_LadderMaker):
    kind = "avellaneda_stoikov"

    def __init__(self, name: str, rng: random.Random, spec: AvellanedaStoikovMakers) -> None:
        super().__init__(name, rng, spec.refresh_s)
        self.spec = spec

    def act(self, m: AgentMarket) -> None:
        spec = self.spec
        tau = spec.horizon_s - m.now % spec.horizon_s
        # sigma in ticks per sqrt(second) from the mean absolute grid change (normal: E|x|=0.8 sd)
        sigma = m.vol_ticks / 0.7979 / math.sqrt(m.history_dt)
        cap = spec.max_spread_ticks
        shift = self.account.inventory * spec.gamma * sigma**2 * tau
        reservation = m.mid_ticks - max(-cap / 2.0, min(cap / 2.0, shift))
        spread = spec.gamma * sigma**2 * tau + 2.0 / spec.gamma * math.log1p(spec.gamma / spec.k)
        half = min(cap, max(spread, 1.0)) / 2.0
        self.requote(m, reservation, half, spec.size, 1, spec.max_inventory)


class _Pending:
    """An order or cancel message in flight to the matching engine."""

    __slots__ = ("fn",)

    def __init__(self, fn: Callable[[], object]) -> None:
        self.fn = fn


# --------------------------------------------------------------------------------- market
class AgentMarket:
    """The simulated venue: book, clock, scheduler, participants and the trading gateway.

    ``seed`` fixes everything.  ``advance(t)`` runs the scheduled participants up to time ``t``
    (events strictly before ``t``); ``snapshot`` reads the book.  Outside participants get an
    :class:`Account` from ``add_account`` and trade through ``limit``, ``market``, ``cancel`` and
    ``cancel_all`` - the same gateway the built-in participants use.
    """

    def __init__(
        self,
        instrument: Instrument | None = None,
        *,
        population: Population | None = None,
        fundamental: FundamentalSpec | None = None,
        seed: int = 0,
        initial_price: Decimal | str = "100.00",
        seed_levels: int = 10,
        seed_size: int = 20,
        history_dt: float = 0.5,
        history_len: int = 256,
        start_ns: int = DEFAULT_START_NS,
        pipeline: ExchangePipeline | Mapping[str, Any] | None = None,
    ) -> None:
        self.instrument = instrument or default_instrument()
        self.population = population or Population()
        self.seed = _count("seed", seed, 0, 2**63 - 1)
        _count("seed_levels", seed_levels, 1, 1000)
        _count("seed_size", seed_size, 1, 10**9)
        self.history_dt = _num("history_dt", history_dt, 1e-3, 1e4)
        _count("history_len", history_len, 2, 10**6)
        self.start_ns = start_ns
        self.tick = self.instrument.tick_size
        self.lot = self.instrument.lot_size
        self.tick_f = float(self.tick)
        start = self.instrument.to_ticks(Decimal(initial_price))
        if start <= 2 * seed_levels + 2:
            raise ValueError("initial_price is too close to zero for seed_levels")
        self.now = 0.0
        self.book = OrderBook(self.instrument)
        self.counts = {"limit": 0, "market": 0, "cancel": 0, "trade": 0}
        self.trades: list[Trade] = []
        self.accounts: list[Account] = []
        self._owner: dict[int, Account] = {}
        self._next_id = 1
        self._ref = start + 0.5  # last two-sided mid, the fallback reference
        self._last: int | None = None
        self.history: deque[float] = deque([self._ref], maxlen=history_len)
        self._grid_next = history_dt
        self._vol = 0.0  # EWMA of |mid change| per grid step, ticks
        self._seq = 0
        self._heap: list[tuple[float, int, _Participant | _Pending]] = []
        self._makers: list[_LadderMaker] = []
        self._reacting = False
        self._pipeline: ExchangePipeline | None = None
        self._latency_rng = random.Random(self.seed * _SEED_STRIDE + 500_000)
        self._actor: _Participant | None = None
        self._view: tuple[int | None, int | None, float] | None = None
        self._view_lag = 0.0
        self._qlog: deque[tuple[float, int | None, int | None, float]] | None = None
        self._keep_s = 1.0
        if pipeline is not None:
            self._pipeline = (
                pipeline
                if isinstance(pipeline, ExchangePipeline)
                else ExchangePipeline.from_mapping(pipeline)
            )
            self._keep_s = self._pipeline.max_data_delay() + 1.0

        self._fundamental = _Fundamental(
            fundamental or FundamentalSpec(), start + 0.5, random.Random(self.seed * _SEED_STRIDE)
        )
        self._seed_book(start, seed_levels, seed_size)
        self._build_participants()
        if self._pipeline is not None:
            self._qlog = deque([(0.0, self.best_bid, self.best_ask, self._peek_mid())])

    # ---- construction ------------------------------------------------------------------
    def _seed_book(self, start: int, levels: int, size: int) -> None:
        seeder = self._seeder = Account("seed", "seed")
        self._seed_size = size
        self.accounts.append(seeder)
        for i in range(levels):
            self.limit(seeder, True, start - i, size)
            self.limit(seeder, False, start + 1 + i, size)
        self.counts["limit"] = 0

    def _build_participants(self) -> None:
        pop = self.population
        plan: list[tuple[str, int, Any]] = [
            ("mm", pop.market_makers.count, (_Maker, pop.market_makers)),
            ("as", pop.avellaneda_stoikov.count, (_AvellanedaStoikov, pop.avellaneda_stoikov)),
            ("informed", pop.informed.count, (_Informed, pop.informed)),
            ("fund", pop.fundamentalists.count, (_Fundamentalist, pop.fundamentalists)),
            ("chart", pop.chartists.count, (_Chartist, pop.chartists)),
            ("noise", pop.noise.count, (_Noise, pop.noise)),
        ]
        index = 0
        for prefix, count, (cls, spec) in plan:
            for i in range(count):
                index += 1
                rng = random.Random(self.seed * _SEED_STRIDE + index)
                participant = cls(f"{prefix}{i}", rng, spec)
                self.accounts.append(participant.account)
                if isinstance(participant, _LadderMaker):
                    self._makers.append(participant)
                # first wake-up uniformly inside one mean delay so makers quote early
                first = participant.delay() * rng.random()
                self._push(first, participant)

    def _push(self, t: float, participant: _Participant) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (t, self._seq, participant))

    def add_account(self, name: str, kind: str = "external", *, record: bool = True) -> Account:
        """A new account for an outside participant (it is never scheduled)."""
        if any(a.name == name for a in self.accounts):
            raise ValueError(f"account {name!r} already exists")
        acct = Account(name, kind, record)
        self.accounts.append(acct)
        return acct

    def account(self, name: str) -> Account:
        for acct in self.accounts:
            if acct.name == name:
                return acct
        raise ValueError(f"unknown account {name!r}")

    # ---- market state ------------------------------------------------------------------
    @property
    def best_bid(self) -> int | None:
        return self._view[0] if self._view is not None else self.book.best_bid_ticks()

    @property
    def best_ask(self) -> int | None:
        return self._view[1] if self._view is not None else self.book.best_ask_ticks()

    @property
    def mid_ticks(self) -> float:
        """Mid in ticks; with one side empty, the last mid kept on the right side of the touch.

        Inside the wake-up of a participant under a market-data delay this is the delayed mid.
        """
        if self._view is not None:
            return self._view[2]
        bid, ask = self.book.best_bid_ticks(), self.book.best_ask_ticks()
        if bid is not None and ask is not None:
            self._ref = (bid + ask) / 2.0
        elif ask is not None:
            self._ref = min(self._ref, ask - 0.5)
        elif bid is not None:
            self._ref = max(self._ref, bid + 0.5)
        return self._ref

    def seen_history(self) -> Sequence[float]:
        """The mid history a participant sees: older by the market-data delay of its wake-up."""
        hist = self.history
        lag = round(self._view_lag / self.history_dt)
        if lag <= 0:
            return hist
        return list(hist)[: max(len(hist) - lag, 1)]

    def _peek_mid(self) -> float:
        """The mid ``mid_ticks`` would return from the live book, without updating the fallback."""
        bid, ask = self.book.best_bid_ticks(), self.book.best_ask_ticks()
        if bid is not None and ask is not None:
            return (bid + ask) / 2.0
        if ask is not None:
            return min(self._ref, ask - 0.5)
        if bid is not None:
            return max(self._ref, bid + 0.5)
        return self._ref

    def _log_quote(self) -> None:
        """Record the live touch for market-data delays (only when a pipeline is configured)."""
        log = self._qlog
        if log is None:
            return
        entry = (
            self.now,
            self.book.best_bid_ticks(),
            self.book.best_ask_ticks(),
            self._peek_mid(),
        )
        if log[-1][1:] == entry[1:]:
            return
        log.append(entry)
        horizon = self.now - self._keep_s
        while len(log) > 1 and log[1][0] <= horizon:
            log.popleft()

    def _view_at(self, t: float) -> tuple[int | None, int | None, float]:
        """The ``(bid, ask, mid)`` that was live at time ``t`` (the oldest kept one before that)."""
        log = self._qlog
        assert log is not None
        for entry in reversed(log):
            if entry[0] <= t:
                return entry[1], entry[2], entry[3]
        return log[0][1], log[0][2], log[0][3]

    @property
    def fundamental_ticks(self) -> float:
        """The latent value at the current time (private information of informed traders)."""
        return self._fundamental.update(self.now)

    @property
    def vol_ticks(self) -> float:
        """EWMA of the absolute mid change per ``history_dt`` step, in ticks."""
        return self._vol

    @property
    def last_trade_ticks(self) -> int | None:
        return self._last

    def now_ns(self) -> int:
        return self.start_ns + round(self.now * _NS)

    def draw_size(self, rng: random.Random, mean: float) -> int:
        """Geometric lot count (at least 1) with the given mean."""
        if mean <= 1.0:
            return 1
        return 1 + int(math.log(1.0 - rng.random()) / math.log(1.0 - 1.0 / mean))

    def snapshot(self, depth: int = 10) -> BookSnapshot:
        return self.book.snapshot(self.now_ns(), depth)

    def drain_trades(self) -> tuple[Trade, ...]:
        out = tuple(self.trades)
        self.trades.clear()
        return out

    # ---- gateway -----------------------------------------------------------------------
    def limit(
        self, acct: Account, buy: bool, price: int, lots: int, *, post_only: bool = False
    ) -> int | None:
        """Submit a GTC limit order (marketable ones trade); the resting order id or ``None``.

        A built-in participant under an :class:`ExchangePipeline` only sends the order: it
        reaches the book after the order-entry and matching delay and this returns ``None``.
        """
        if self._deferring(acct):
            self._defer(acct, lambda: self._limit_now(acct, buy, price, lots, post_only))
            return None
        out = self._limit_now(acct, buy, price, lots, post_only)
        self._log_quote()
        return out

    def _limit_now(
        self, acct: Account, buy: bool, price: int, lots: int, post_only: bool
    ) -> int | None:
        if price <= 0 or lots <= 0:
            return None
        order_id = self._next_id
        self._next_id += 1
        out = self.book.submit_ticks(order_id, buy, price, lots, TimeInForce.GTC, post_only)
        if out.status is OrderStatus.REJECTED:
            return None
        self.counts["limit"] += 1
        self._settle(acct, buy, order_id, out.fills)
        if out.fills:
            self._react()
        if out.status in (OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED):
            self._owner[order_id] = acct
            acct.orders[order_id] = (buy, price, self.now)
            return order_id
        return None

    def post_only(self, acct: Account, buy: bool, price: int, lots: int) -> int | None:
        """A limit order that is rejected rather than crossing the book."""
        return self.limit(acct, buy, price, lots, post_only=True)

    def market(self, acct: Account, buy: bool, lots: int) -> int:
        """Immediate-or-cancel market order; the number of lots filled (0 on an empty side).

        Under an :class:`ExchangePipeline` a built-in participant's order is delayed and this
        returns 0.
        """
        if self._deferring(acct):
            self._defer(acct, lambda: self._market_now(acct, buy, lots))
            return 0
        out = self._market_now(acct, buy, lots)
        self._log_quote()
        return out

    def _market_now(self, acct: Account, buy: bool, lots: int) -> int:
        if lots <= 0:
            return 0
        order_id = self._next_id
        self._next_id += 1
        out = self.book.submit_ticks(order_id, buy, None, lots, TimeInForce.IOC)
        if out.status is OrderStatus.REJECTED:
            return 0
        self.counts["market"] += 1
        self._settle(acct, buy, order_id, out.fills)
        self._react()
        return out.filled

    def _react(self) -> None:
        """Restore a side of the book that a sweep or cancel emptied, with zero latency.

        Market makers re-quote first; if a side is still empty the ``seed`` account acts as a
        liquidity provider of last resort and posts three post-only levels of ``seed_size``
        lots one to three ticks from the reference mid.  Real venues keep
        two-sided quotes through designated makers or circuit breakers in the same spirit.
        """
        if self._reacting:
            return
        if self.book.best_bid_ticks() is not None and self.book.best_ask_ticks() is not None:
            return
        view, self._view = self._view, None
        self._reacting = True
        try:
            for maker in self._makers:
                maker.act(self)
            for buy in (True, False):
                touch = self.book.best_bid_ticks() if buy else self.book.best_ask_ticks()
                if touch is None:
                    ref = self.mid_ticks
                    for level in range(3):
                        price = math.floor(ref - 1 - level) if buy else math.ceil(ref + 1 + level)
                        self.post_only(self._seeder, buy, price, self._seed_size)
        finally:
            self._reacting = False
            self._view = view

    def passive(self, acct: Account, buy: bool, offset: int, lots: int) -> int | None:
        """Limit order ``offset`` ticks inside the opposite quote (never crossing it)."""
        bid, ask = self.best_bid, self.best_ask
        if buy:
            price = (ask if ask is not None else math.ceil(self.mid_ticks) + 1) - offset
            if ask is not None:
                price = min(price, ask - 1)
        else:
            price = (bid if bid is not None else math.floor(self.mid_ticks) - 1) + offset
            if bid is not None:
                price = max(price, bid + 1)
        return self.limit(acct, buy, price, lots)

    def improve(self, acct: Account, buy: bool, lots: int) -> int | None:
        """Limit order one tick better than the own-side touch, never crossing."""
        bid, ask = self.best_bid, self.best_ask
        if buy:
            price = (bid + 1) if bid is not None else math.floor(self.mid_ticks)
            if ask is not None:
                price = min(price, ask - 1)
        else:
            price = (ask - 1) if ask is not None else math.ceil(self.mid_ticks)
            if bid is not None:
                price = max(price, bid + 1)
        return self.limit(acct, buy, price, lots)

    def cancel(self, acct: Account, order_id: int) -> bool:
        if order_id not in acct.orders:
            return False
        if self._deferring(acct):
            self._defer(acct, lambda: self._cancel_now(acct, order_id))
            return True
        done = self._cancel_now(acct, order_id)
        self._log_quote()
        return done

    def _cancel_now(self, acct: Account, order_id: int) -> bool:
        if order_id not in acct.orders:
            return False
        self.book.cancel_ticks(order_id)
        del acct.orders[order_id]
        self._owner.pop(order_id, None)
        self.counts["cancel"] += 1
        return True

    def cancel_all(self, acct: Account) -> None:
        ids = list(acct.orders)
        if self._deferring(acct):
            if ids:
                self._defer(acct, lambda: [self._cancel_now(acct, i) for i in ids])
            return
        for order_id in ids:
            self._cancel_now(acct, order_id)
        if ids:
            self._log_quote()

    # ---- exchange pipeline ---------------------------------------------------------------
    def _deferring(self, acct: Account) -> bool:
        actor = self._actor
        return actor is not None and actor.account is acct and not self._reacting

    def _defer(self, acct: Account, fn: Callable[[], object]) -> float:
        pipeline = self._pipeline
        assert pipeline is not None
        arrival = self.now + pipeline.entry_delay(acct.name, acct.kind, self._latency_rng)
        self._seq += 1
        heapq.heappush(self._heap, (arrival, self._seq, _Pending(fn)))
        return arrival

    def _need_pipeline(self) -> None:
        if self._pipeline is None:
            raise ValueError(
                "this market has no ExchangePipeline; pass pipeline=... to AgentMarket"
            )

    def send(
        self,
        acct: Account,
        *,
        buy: bool,
        lots: int,
        price: int | None = None,
        post_only: bool = False,
    ) -> float:
        """Send an order of an outside account through the pipeline; its arrival time (seconds).

        ``price=None`` is a market order.  The order is processed by the matching engine at
        ``now + order-entry delay + matching_s``; orders that arrive at the same instant are
        processed in the order they were sent.  Run :meth:`advance` past the arrival time for
        the order to take effect.
        """
        self._need_pipeline()
        if price is None:
            return self._defer(acct, lambda: self._market_now(acct, buy, lots))
        return self._defer(acct, lambda: self._limit_now(acct, buy, price, lots, post_only))

    def send_cancel(self, acct: Account, order_id: int) -> float:
        """Send a cancel of an outside account's resting order; its arrival time (seconds)."""
        self._need_pipeline()
        return self._defer(acct, lambda: self._cancel_now(acct, order_id))

    def quote_for(self, acct: Account) -> tuple[int | None, int | None, float]:
        """``(best bid, best ask, mid)`` in ticks as ``acct`` sees them now.

        Under a market-data delay this is the touch as it stood one sampled delay ago; without
        a pipeline it is the live touch.
        """
        if self._pipeline is None:
            return self.book.best_bid_ticks(), self.book.best_ask_ticks(), self._peek_mid()
        delay = self._pipeline.data_delay(acct.name, acct.kind, self._latency_rng)
        return self._view_at(self.now - delay)

    def _act_delayed(self, participant: _Participant) -> None:
        pipeline = self._pipeline
        assert pipeline is not None
        acct = participant.account
        delay = pipeline.data_delay(acct.name, acct.kind, self._latency_rng)
        if delay > 0.0:
            self._view = self._view_at(self.now - delay)
            self._view_lag = delay
        self._actor = participant
        try:
            participant.act(self)
        finally:
            self._actor = None
            self._view = None
            self._view_lag = 0.0

    def _settle(self, taker: Account, buy: bool, taker_id: int, fills: Sequence[Any]) -> None:
        if not fills:
            return
        side = Side.BUY if buy else Side.SELL
        ts = self.now_ns()
        for fill in fills:
            maker = self._owner[fill.maker_id]
            lots, price = fill.lots, fill.price
            for acct, acct_buy in ((taker, buy), (maker, not buy)):
                if acct_buy:
                    acct.inventory += lots
                    acct.cash -= price * lots
                else:
                    acct.inventory -= lots
                    acct.cash += price * lots
                acct.volume += lots
                if acct.record:
                    acct.fills.append((self.now, acct_buy, price, lots))
            if not fill.maker_remaining:
                del maker.orders[fill.maker_id]
                del self._owner[fill.maker_id]
            self._last = price
            self.counts["trade"] += 1
            self.trades.append(
                Trade(
                    ts,
                    self.instrument.from_ticks(price),
                    self.instrument.from_lots(lots),
                    side,
                    fill.maker_id,
                    taker_id,
                )
            )

    # ---- time --------------------------------------------------------------------------
    def _grid_to(self, t: float) -> None:
        while self._grid_next <= t:
            mid = self.mid_ticks
            self._vol += 0.1 * (abs(mid - self.history[-1]) - self._vol)
            self.history.append(mid)
            self._grid_next += self.history_dt

    def advance(self, t_stop: float) -> None:
        """Run scheduled events with time < ``t_stop`` and leave the clock at ``t_stop``."""
        if t_stop < self.now:
            raise ValueError("cannot advance backwards")
        heap = self._heap
        while heap and heap[0][0] < t_stop:
            t, _, item = heapq.heappop(heap)
            self._grid_to(t)
            self.now = t
            if isinstance(item, _Pending):
                item.fn()
                self._react()
                self._log_quote()
                continue
            if self._pipeline is None:
                item.act(self)
            else:
                self._act_delayed(item)
            self._react()
            self._log_quote()
            self._push(t + item.delay(), item)
        self._grid_to(t_stop)
        self.now = t_stop

    def frames(
        self, duration_s: float, interval_ms: int = 100, depth: int = 10
    ) -> Iterator[tuple[BookSnapshot, tuple[Trade, ...]]]:
        """Yield ``(snapshot, trades since the previous one)`` every ``interval_ms``."""
        _num("duration_s", duration_s, 0.001, 1e9)
        _count("interval_ms", interval_ms, 1, 3_600_000)
        _count("depth", depth, 1, 200)
        n_frames = round(duration_s * 1000) // interval_ms
        if n_frames < 1:
            raise ValueError("duration_s is shorter than one snapshot interval")
        base = self.now
        for frame in range(1, n_frames + 1):
            self.advance(base + frame * interval_ms / 1000.0)
            yield self.snapshot(depth), self.drain_trades()

    def run(
        self,
        duration_s: float,
        *,
        snapshot_interval_ms: int = 100,
        depth: int = 10,
        track: str | None = None,
    ) -> MultiAgentResult:
        """Simulate ``duration_s`` more seconds and collect snapshots, trades and accounts.

        ``track`` names an account whose state is reported per snapshot as the dashboard's agent
        panel (``"mm0"``, ``"as0"``, ``"noise3"``...); its fills are then recorded.
        """
        tracked = self.account(track) if track is not None else None
        if tracked is not None:
            tracked.record = True
        before = dict(self.counts)
        snapshots: list[BookSnapshot] = []
        trades: list[Trade] = []
        fundamental: list[float] = []
        states: list[tuple[int, int, int, float, int | None, int | None]] = []
        for snapshot, frame_trades in self.frames(duration_s, snapshot_interval_ms, depth):
            snapshots.append(snapshot)
            trades.extend(frame_trades)
            fundamental.append(self.fundamental_ticks * self.tick_f)
            if tracked is not None:
                bid, ask = tracked.best_quotes()
                states.append(
                    (snapshot.ts_ns, tracked.inventory, tracked.cash, self.mid_ticks, bid, ask)
                )
        report = self._report(tracked, states) if tracked is not None else None
        counts = {key: value - before[key] for key, value in self.counts.items()}
        simulation = MarketSimulation(
            self.instrument, tuple(snapshots), tuple(trades), counts, report
        )
        return MultiAgentResult(
            simulation=simulation,
            fundamental=tuple(fundamental),
            accounts=self.account_summary(),
            seed=self.seed,
            population=self.population,
        )

    def _report(
        self, acct: Account, states: list[tuple[int, int, int, float, int | None, int | None]]
    ) -> AgentReport:
        inst, tick_f = self.instrument, self.tick_f
        lot_f = float(self.lot)
        fills = [
            AgentFill(
                self.start_ns + round(t * _NS),
                Side.BUY if buy else Side.SELL,
                inst.from_ticks(price),
                inst.from_lots(lots),
            )
            for t, buy, price, lots in acct.fills
        ]

        def money(ticks: float) -> Decimal:
            return Decimal(repr(round(ticks * tick_f * lot_f, 10)))

        return AgentReport(
            acct.name,
            tuple(s[0] for s in states),
            tuple(inst.from_lots(s[1]) for s in states),
            tuple(money(s[2]) for s in states),
            tuple(money(s[2] + s[1] * s[3]) for s in states),
            tuple(None if s[4] is None else inst.from_ticks(s[4]) for s in states),
            tuple(None if s[5] is None else inst.from_ticks(s[5]) for s in states),
            tuple(fills),
        )

    def account_summary(self) -> dict[str, dict[str, Any]]:
        """Per-account kind, inventory (lots), cash and mark-to-mid PnL in price units."""
        mid = self.mid_ticks
        scale = self.tick_f * float(self.lot)
        return {
            a.name: {
                "kind": a.kind,
                "inventory": a.inventory,
                "cash": a.cash * scale,
                "pnl": a.pnl_ticks(mid) * scale,
                "volume": a.volume,
                "open_orders": len(a.orders),
            }
            for a in self.accounts
        }


# --------------------------------------------------------------------------------- results
@dataclass(frozen=True, slots=True)
class MultiAgentResult:
    """A finished run: the standard :class:`MarketSimulation`, the fundamental path and accounts.

    ``simulation`` is the same type the single-agent order-flow simulator returns, so the
    microstructure analytics and the order-book dashboard work on it unchanged.
    ``fundamental`` holds the latent value in price units at each snapshot.
    """

    simulation: MarketSimulation
    fundamental: tuple[float, ...]
    accounts: dict[str, dict[str, Any]]
    seed: int
    population: Population

    def mids(self) -> list[float]:
        """Snapshot mid prices (a missing side repeats the previous mid)."""
        out: list[float] = []
        for snap in self.simulation.snapshots:
            mid = snap.mid
            out.append(float(mid) if mid is not None else (out[-1] if out else math.nan))
        return out

    def stylised_facts(self, horizon_s: float = 1.0, *, max_lag: int = 10) -> dict[str, Any]:
        """:func:`stylised_facts` of this run's mids, spreads and depth at ``horizon_s`` returns."""
        snaps = self.simulation.snapshots
        if len(snaps) < 2:
            raise ValueError("the run has fewer than two snapshots")
        interval_s = (snaps[1].ts_ns - snaps[0].ts_ns) / _NS
        return stylised_facts(
            self.mids(),
            interval_s=interval_s,
            horizon_s=horizon_s,
            tick_size=float(self.simulation.instrument.tick_size),
            snapshots=snaps,
            trades=self.simulation.trades,
            max_lag=max_lag,
        )

    def book_payload(self, title: str | None = None, *, depth: int | None = None) -> dict[str, Any]:
        """The ``kind = "orderbook"`` dashboard payload of this run (see ``market.payload``).

        Needs two-sided books at every snapshot (the default population keeps them).
        """
        from vietquant.market.flow import FlowParams
        from vietquant.market.spec import BookSpec

        snaps = self.simulation.snapshots
        interval_ms = round((snaps[1].ts_ns - snaps[0].ts_ns) / 1e6)
        spec = BookSpec(
            title=title or f"{self.simulation.instrument.symbol} agent-based market",
            instrument=self.simulation.instrument,
            params=FlowParams(),
            duration_s=len(snaps) * interval_ms / 1000.0,
            seed=self.seed,
            snapshot_interval_ms=interval_ms,
            depth=depth or max(len(s.bids) for s in snaps),
            agent=None,
        )
        payload = build_book_payload(spec, self.simulation)
        payload["subtitle"] = (
            f"{spec.instrument.symbol} · agent-based · {spec.duration_s:g}s · seed {self.seed} · "
            f"{len(snaps)} snapshots @ {interval_ms}ms"
        )
        payload["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        return payload


def simulate_agents(
    duration_s: float,
    *,
    seed: int = 0,
    instrument: Instrument | None = None,
    population: Population | Mapping[str, Any] | None = None,
    fundamental: FundamentalSpec | None = None,
    snapshot_interval_ms: int = 100,
    depth: int = 10,
    warmup_s: float = 20.0,
    track: str | None = None,
    **market_kwargs: Any,
) -> MultiAgentResult:
    """Build an :class:`AgentMarket`, run ``warmup_s`` unrecorded, then ``duration_s`` recorded.

    The warm-up lets the seeded initial ladder and the participants settle; it is not part of
    the result.  ``population`` may be a mapping (see :meth:`Population.from_mapping`).
    """
    _num("warmup_s", warmup_s, 0.0, 1e9)
    pop = population if isinstance(population, Population) else Population.from_mapping(population)
    market = AgentMarket(
        instrument, population=pop, fundamental=fundamental, seed=seed, **market_kwargs
    )
    if warmup_s > 0:
        market.advance(warmup_s)
        market.drain_trades()
        for acct in market.accounts:
            acct.fills.clear()
    return market.run(
        duration_s, snapshot_interval_ms=snapshot_interval_ms, depth=depth, track=track
    )


# --------------------------------------------------------------------------------- diagnostics
def _moments(x: Sequence[float]) -> tuple[float, float, float]:
    n = len(x)
    mean = sum(x) / n
    m2 = sum((v - mean) ** 2 for v in x) / n
    if m2 <= 0.0:
        raise ValueError("series is constant; moments are undefined")
    m3 = sum((v - mean) ** 3 for v in x) / n
    m4 = sum((v - mean) ** 4 for v in x) / n
    return math.sqrt(m2), m3 / m2**1.5, m4 / m2**2


def _hill(values: Sequence[float], fraction: float = 0.05) -> float | None:
    """Hill tail-index estimate on the largest ``fraction`` of positive values."""
    positive = sorted((v for v in values if v > 0.0), reverse=True)
    k = max(10, int(len(positive) * fraction))
    if len(positive) <= k:
        return None
    logs = [math.log(positive[i] / positive[k]) for i in range(k)]
    mean = sum(logs) / k
    return 1.0 / mean if mean > 0 else None


def stylised_facts(
    mids: Sequence[float],
    *,
    interval_s: float,
    horizon_s: float = 1.0,
    tick_size: float = 0.01,
    snapshots: Sequence[BookSnapshot] | None = None,
    trades: Sequence[Trade] | None = None,
    max_lag: int = 10,
) -> dict[str, Any]:
    """Empirical stylised facts of a simulated mid-price path.

    Log returns are taken over ``horizon_s`` (a multiple of the snapshot ``interval_s``).
    Reported: ``kurtosis`` (4th standardised moment; 3 for a Gaussian), ``skewness``, ``hill_alpha``
    (tail index of ``|r|``, upper 5%), ``acf_returns`` / ``acf_abs`` / ``acf_squared`` at lags
    ``1..max_lag`` (via :mod:`vietquant.stats.acf`) and the two facts as booleans:
    ``fat_tails`` (kurtosis > 3) and ``volatility_clustering`` (|r| autocorrelation at lag 1
    above the return autocorrelation and above the 95% white-noise band).  With ``snapshots`` it
    adds spread and depth statistics, with ``trades`` the trade count, volume and the lag-1
    autocorrelation of trade signs.  Needs about 200+ returns to be meaningful.
    """
    from vietquant.stats import acf

    if not interval_s > 0 or not horizon_s >= interval_s:
        raise ValueError("need interval_s > 0 and horizon_s >= interval_s")
    step = round(horizon_s / interval_s)
    if abs(step * interval_s - horizon_s) > 1e-6 * horizon_s:
        raise ValueError("horizon_s must be a multiple of interval_s")
    if any(not (m > 0.0) for m in mids):
        raise ValueError("mids must be positive and finite")
    sampled = list(mids)[::step]
    returns = [math.log(b / a) for a, b in zip(sampled, sampled[1:], strict=False)]
    if len(returns) < max_lag + 20:
        raise ValueError(f"only {len(returns)} returns; run longer or use a shorter horizon_s")
    std, skew, kurt = _moments(returns)
    absolute = [abs(r) for r in returns]
    squared = [r * r for r in returns]
    r_acf = acf(returns, max_lag)[1:]
    a_acf = acf(absolute, max_lag)[1:]
    s_acf = acf(squared, max_lag)[1:]
    band = 1.96 / math.sqrt(len(returns))
    out: dict[str, Any] = {
        "horizon_s": horizon_s,
        "n_returns": len(returns),
        "return_std": std,
        "skewness": skew,
        "kurtosis": kurt,
        "hill_alpha": _hill(absolute),
        "acf_returns": r_acf,
        "acf_abs": a_acf,
        "acf_squared": s_acf,
        "white_noise_band": band,
        "fat_tails": kurt > 3.0,
        "volatility_clustering": a_acf[0] > max(r_acf[0], band),
        "zero_return_fraction": sum(1 for r in returns if r == 0.0) / len(returns),
    }
    if snapshots:
        tick = tick_size
        spreads, tops, depths = [], [], []
        for snap in snapshots:
            if snap.bids and snap.asks:
                spreads.append(float(snap.asks[0].price - snap.bids[0].price) / tick)
                tops.append(float(snap.bids[0].quantity + snap.asks[0].quantity) / 2.0)
                depths.append(
                    float(sum(level.quantity for level in snap.bids[:5] + snap.asks[:5])) / 2.0
                )
        ordered = sorted(spreads)
        out["spread_ticks"] = {
            "mean": sum(spreads) / len(spreads),
            "median": ordered[len(ordered) // 2],
            "p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            "one_tick_fraction": sum(1 for s in spreads if s <= 1.0 + 1e-9) / len(spreads),
            "two_sided_fraction": len(spreads) / len(snapshots),
        }
        out["depth"] = {
            "top_of_book_mean": sum(tops) / len(tops),
            "five_level_mean": sum(depths) / len(depths),
        }
    if trades:
        signs = [1.0 if t.aggressor is Side.BUY else -1.0 for t in trades]
        trade_out: dict[str, Any] = {
            "count": len(trades),
            "volume": float(sum(t.quantity for t in trades)),
        }
        if len(signs) > max_lag + 2 and len(set(signs)) > 1:
            trade_out["sign_acf_lag1"] = acf(signs, 1)[1]
        out["trades"] = trade_out
    return out
