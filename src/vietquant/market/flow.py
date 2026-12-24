"""Continuous-time order-flow simulator with an optional market-making agent.

The flow follows Cont-Stoikov-Talreja (2010): limit orders arrive at distance ``i`` ticks from
the opposite best quote with Poisson rate ``limit_rate * i**-limit_decay``; every resting flow
order is cancelled at rate ``cancel_rate``; market orders arrive with an exponential Hawkes
intensity.  A latent fair value (Ornstein-Uhlenbeck, in ticks) tilts both the side of market
orders and the aggressiveness of limit orders, so the mid price discovers it.

Events are sampled exactly (Ogata thinning against the current total intensity, which can only
decay between events).  The optional agent trades in the same book and therefore obeys queue
priority.  Prices and sizes are integer ticks/lots internally; tick and lot sizes come from the
instrument.  Everything is driven by ``random.Random(seed)``.

Sessions.  Without a ``schedule`` the simulator is the single continuous session described
above, bit for bit.  With ``schedule=[(Phase.OPENING_AUCTION, 900), (Phase.CONTINUOUS, 14400),
(Phase.CLOSING_AUCTION, 900)]`` the day runs through those phases (durations in seconds; the
book's phase appears in every ``BookSnapshot``).  In an accumulating phase (``PRE_OPEN``,
``OPENING_AUCTION``, ``CLOSING_AUCTION``) the flow sends limit orders scattered around the latent
fair value and a share of ATO/ATC market orders (``AuctionParams``); the book accumulates them
and, at the end of an opening/closing auction, uncrosses at the reference price (initial price for
the first auction, otherwise the last trade) with the rules of :mod:`vietquant.market.auction`
(``AuctionParams(price_rule="vnx")`` for the rule of listed stocks in Vietnam).
Auction trades are time-stamped at the end of the phase.  ``BREAK``/``POST_CLOSE``/``CLOSED`` only
advance time.  ``band=(floor, ceiling)`` makes the book reject limit orders outside it; flow
limit orders in an auction are clamped into the band.  The market-making agent quotes only in
``CONTINUOUS`` phases; its resting quotes can still be filled by an auction uncross.  A schedule
starting with an accumulating phase begins with an empty book (no seeded depth); a continuous
phase after an auction reseeds a missing side as usual.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Protocol

from vietquant.core.domain import Instrument, OrderStatus, Side, TimeInForce, to_ns
from vietquant.market.auction import PRICE_RULES, AuctionResult
from vietquant.market.book import ACCUMULATING_PHASES, BookSnapshot, OrderBook, RawOutcome, Trade
from vietquant.markets.base import Phase

AGENT_ID_BASE = 1 << 40
DEFAULT_START_NS = to_ns(datetime(2024, 1, 2, 14, 30, tzinfo=UTC))
_BIAS_CLIP_TICKS = 6.0


@dataclass(frozen=True, slots=True)
class FlowParams:
    """Order-flow intensities (per second) and fair-value dynamics.

    ``fair_value_vol`` is in ticks per sqrt(second); ``fair_value_reversion`` pulls the fair
    value toward ``initial_price`` (0 gives pure Brownian motion); ``fair_value_bias`` scales
    how strongly the fair-value/mid gap (in ticks) skews market-order side and limit rates.
    The Hawkes branching ratio ``hawkes_excitation / hawkes_decay`` must stay below one.
    """

    initial_price: Decimal = Decimal("100.00")
    levels: int = 10
    limit_rate: float = 5.0
    limit_decay: float = 0.8
    market_rate: float = 10.0
    hawkes_excitation: float = 6.0
    hawkes_decay: float = 12.0
    cancel_rate: float = 0.4
    mean_order_size: float = 5.0
    fair_value_vol: float = 1.5
    fair_value_reversion: float = 0.02
    fair_value_bias: float = 0.6

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.initial_price, Decimal) or not self.initial_price > 0:
            raise ValueError("initial_price must be a positive Decimal")
        if self.levels < 1:
            raise ValueError("levels must be at least 1")
        for name in ("limit_rate", "market_rate", "cancel_rate", "hawkes_decay"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "limit_decay",
            "hawkes_excitation",
            "fair_value_vol",
            "fair_value_reversion",
            "fair_value_bias",
        ):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.hawkes_excitation >= self.hawkes_decay:
            raise ValueError("hawkes branching ratio must be below one")
        if self.mean_order_size < 1:
            raise ValueError("mean_order_size must be at least 1 lot")


@dataclass(frozen=True, slots=True)
class AuctionParams:
    """Order flow during accumulating phases: ``rate`` orders per second in total.

    ``market_share`` of them are ATO/ATC market orders; the rest are limit orders priced
    ``Normal(fair value, dispersion_ticks)``.  Order sides follow the fair-value/reference gap
    through the same logistic tilt as continuous market orders.  ``price_rule`` is the clearing
    rule of :func:`vietquant.market.auction.uncross`.
    """

    rate: float = 20.0
    market_share: float = 0.15
    dispersion_ticks: float = 4.0
    price_rule: str = "generic"

    def __post_init__(self) -> None:
        if not self.rate > 0:
            raise ValueError("auction rate must be positive")
        if not 0.0 <= self.market_share < 1.0:
            raise ValueError("auction market_share must be in [0, 1)")
        if not self.dispersion_ticks > 0:
            raise ValueError("auction dispersion_ticks must be positive")
        if self.price_rule not in PRICE_RULES:
            raise ValueError(f"auction price_rule must be one of {PRICE_RULES}")


Schedule = Sequence[tuple[Phase, float]]


def _timeline(schedule: Schedule) -> list[tuple[Phase, float]]:
    """Validate a schedule and return ``(phase, end time in seconds)`` segments."""
    if isinstance(schedule, (str, bytes)) or not len(schedule):
        raise ValueError("schedule must be a non-empty sequence of (Phase, seconds)")
    out: list[tuple[Phase, float]] = []
    end = 0.0
    for index, item in enumerate(schedule):
        try:
            phase, seconds = item
        except (TypeError, ValueError):
            raise ValueError(f"schedule[{index}] must be a (Phase, seconds) pair") from None
        if not isinstance(phase, Phase):
            raise ValueError(f"schedule[{index}]: phase must be a Phase")
        if not (isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > 0):
            raise ValueError(f"schedule[{index}]: duration must be a positive number of seconds")
        end += float(seconds)
        out.append((phase, end))
    for (phase, _), (nxt, _) in zip(out, out[1:], strict=False):
        if phase is Phase.PRE_OPEN and nxt not in ACCUMULATING_PHASES:
            raise ValueError("PRE_OPEN must be followed by an auction phase")
    return out


@dataclass(frozen=True, slots=True)
class Quote:
    """Desired quotes in price units; ``None`` withdraws that side.

    ``market_buy`` / ``market_sell`` (units, default 0) additionally send an immediate-or-cancel
    market order at the refresh instant, after the passive quotes were updated.  It walks the
    book, consumes real queue liquidity and shows up in the agent's fills and inventory; the
    flow's Hawkes intensity does not react to it.
    """

    bid: float | None
    ask: float | None
    bid_size: float
    ask_size: float
    market_buy: float = 0.0
    market_sell: float = 0.0


class MarketMaker(Protocol):
    """Agent quoting every ``refresh_s`` seconds; ``inventory`` is signed units."""

    @property
    def name(self) -> str: ...

    @property
    def refresh_s(self) -> float: ...

    def quote(self, now_s: float, inventory: float, mid: float) -> Quote: ...


@dataclass(frozen=True, slots=True)
class AvellanedaStoikovMaker:
    """Avellaneda-Stoikov (2008) quotes with hard inventory limits.

    ``r = mid - q*gamma*sigma^2*tau`` and ``delta = gamma*sigma^2*tau + (2/gamma)*ln(1+gamma/k)``
    with bid/ask at ``r -/+ delta/2``.  ``tau`` is the time left in the current horizon, which
    restarts every ``horizon_s`` (infinite-horizon trading).  ``sigma`` is in price units per
    sqrt(second).  Sizes are capped so ``|inventory| <= max_inventory`` can never be breached,
    and the side that would extend inventory is withdrawn at the limit.
    """

    gamma: float
    k: float
    sigma: float
    horizon_s: float
    order_size: float
    max_inventory: float
    refresh_s: float = 0.5
    name: str = "avellaneda-stoikov"

    def __post_init__(self) -> None:
        for field_name in ("gamma", "k", "horizon_s", "order_size", "max_inventory", "refresh_s"):
            if not getattr(self, field_name) > 0:
                raise ValueError(f"{field_name} must be positive")
        if not self.sigma >= 0:
            raise ValueError("sigma must be nonnegative")

    def _tau(self, now_s: float) -> float:
        return self.horizon_s - now_s % self.horizon_s

    def reservation_price(self, mid: float, inventory: float, now_s: float) -> float:
        return mid - inventory * self.gamma * self.sigma**2 * self._tau(now_s)

    def optimal_spread(self, now_s: float) -> float:
        return self.gamma * self.sigma**2 * self._tau(now_s) + (2 / self.gamma) * math.log1p(
            self.gamma / self.k
        )

    def quote(self, now_s: float, inventory: float, mid: float) -> Quote:
        reservation = self.reservation_price(mid, inventory, now_s)
        half = self.optimal_spread(now_s) / 2
        bid_size = min(self.order_size, self.max_inventory - inventory)
        ask_size = min(self.order_size, self.max_inventory + inventory)
        return Quote(
            reservation - half if bid_size > 0 else None,
            reservation + half if ask_size > 0 else None,
            max(bid_size, 0.0),
            max(ask_size, 0.0),
        )


@dataclass(frozen=True, slots=True)
class AgentFill:
    ts_ns: int
    side: Side
    price: Decimal
    quantity: Decimal


@dataclass(frozen=True, slots=True)
class AgentState:
    """Agent snapshot at a sampling instant; ``fills`` are those since the previous one."""

    ts_ns: int
    inventory: Decimal
    cash: Decimal
    pnl: Decimal
    bid: Decimal | None
    ask: Decimal | None
    fills: tuple[AgentFill, ...]


@dataclass(frozen=True, slots=True)
class AgentReport:
    name: str
    ts_ns: tuple[int, ...]
    inventory: tuple[Decimal, ...]
    cash: tuple[Decimal, ...]
    pnl: tuple[Decimal, ...]
    bid: tuple[Decimal | None, ...]
    ask: tuple[Decimal | None, ...]
    fills: tuple[AgentFill, ...]


@dataclass(frozen=True, slots=True)
class MarketSimulation:
    instrument: Instrument
    snapshots: tuple[BookSnapshot, ...]
    trades: tuple[Trade, ...]
    event_counts: dict[str, int]
    agent_report: AgentReport | None


class _AgentOrder:
    __slots__ = ("buy", "id", "price", "remaining")

    def __init__(self, order_id: int, buy: bool, price: int, remaining: int) -> None:
        self.id = order_id
        self.buy = buy
        self.price = price
        self.remaining = remaining


class _Engine:
    """Mutable simulation state; ``advance`` runs random events up to a given time."""

    def __init__(
        self,
        instrument: Instrument,
        params: FlowParams,
        seed: int,
        agent: MarketMaker | None,
        start_ns: int,
        timeline: list[tuple[Phase, float]] | None = None,
        band: tuple[Decimal, Decimal] | None = None,
        auction: AuctionParams | None = None,
    ) -> None:
        self.instrument = instrument
        self.params = params
        self.agent = agent
        self.start_ns = start_ns
        self.rng = random.Random(seed)
        self.book = OrderBook(instrument)
        self.tick = instrument.tick_size
        self.lot = instrument.lot_size
        self.tick_f = float(self.tick)
        self.lot_f = float(self.lot)
        self.t = 0.0
        self.counts = {"limit": 0, "market": 0, "cancel": 0, "reseed": 0}
        if timeline is not None:
            self.counts.update({"auction_limit": 0, "auction_market": 0, "uncross": 0})
        self.timeline = timeline
        self.auction = auction or AuctionParams()
        self.seg = 0
        self.last_ticks: int | None = None  # last trade price (ticks) for auction references
        self.ref_ticks = 0
        self.trades: list[Trade] = []

        start = instrument.to_ticks(params.initial_price)
        if start <= 2 * params.levels:
            raise ValueError("initial_price is too close to zero for the configured levels")
        self.anchor = float(start)
        self.fair = self.anchor + 0.5
        self.excess = 0.0  # Hawkes intensity above the baseline
        self._next_id = 1
        self.pool: list[int] = []  # cancellable flow orders
        self.pool_pos: dict[int, int] = {}

        weights = [i**-params.limit_decay for i in range(1, params.levels + 1)]
        self.cum_weights = [sum(weights[: i + 1]) for i in range(len(weights))]
        self.level_total = self.cum_weights[-1]
        mean = params.mean_order_size
        self.log_q = math.log(1.0 - 1.0 / mean) if mean > 1 else 0.0

        self.inventory = 0  # lots
        self.cash = 0  # price-ticks x lots
        self.quotes: dict[bool, _AgentOrder | None] = {True: None, False: None}
        self.agent_seq = AGENT_ID_BASE
        self.agent_fills: list[AgentFill] = []

        self.floor: int | None = None
        self.ceiling: int | None = None
        if band is not None:
            self.floor, self.ceiling = instrument.to_ticks(band[0]), instrument.to_ticks(band[1])
            if not self.floor <= start <= self.ceiling:
                raise ValueError("initial_price must lie inside band")
            self.book.set_price_band_ticks(self.floor, self.ceiling)
        first = timeline[0][0] if timeline is not None else Phase.CONTINUOUS
        if first not in ACCUMULATING_PHASES:
            self._seed_side(True, start)
            self._seed_side(False, start + 1)
        self._enter(first)

    # ---- time evolution ----------------------------------------------------------------

    def now_ns(self) -> int:
        return self.start_ns + int(self.t * 1e9)

    def _elapse(self, dt: float) -> None:
        params = self.params
        self.t += dt
        self.excess *= math.exp(-params.hawkes_decay * dt)
        drift = params.fair_value_reversion * (self.anchor + 0.5 - self.fair) * dt
        self.fair += drift + params.fair_value_vol * math.sqrt(dt) * self.rng.gauss(0.0, 1.0)

    def advance(self, t_stop: float) -> None:
        """Process random events with time < ``t_stop`` and leave the clock at ``t_stop``."""
        if self.timeline is None:
            self._advance_continuous(t_stop)
        else:
            self._advance_session(t_stop)

    def _advance_session(self, t_stop: float) -> None:
        timeline = self.timeline
        assert timeline is not None
        while self.t < t_stop:
            if self.seg >= len(timeline):
                self._elapse(t_stop - self.t)
                self.t = t_stop
                return
            phase, seg_end = timeline[self.seg]
            end = seg_end if seg_end <= t_stop else t_stop
            if phase is Phase.CONTINUOUS:
                self._advance_continuous(end)
            elif phase in ACCUMULATING_PHASES:
                self._advance_auction(end)
            else:
                self._elapse(end - self.t)
            self.t = end
            if end == seg_end:
                self._finish_segment(phase)

    def _advance_continuous(self, t_stop: float) -> None:
        """Process random events with time < ``t_stop`` and leave the clock at ``t_stop``."""
        params = self.params
        rng = self.rng
        bias = params.fair_value_bias
        base_limit = params.limit_rate * self.level_total
        while True:
            bid, ask = self.book.best_bid_ticks(), self.book.best_ask_ticks()
            if bid is None or ask is None:
                self._reseed()
                bid, ask = self.book.best_bid_ticks(), self.book.best_ask_ticks()
            if bid is None or ask is None:
                raise ValueError("price band leaves no room to quote both sides of the book")
            gap = max(-_BIAS_CLIP_TICKS, min(_BIAS_CLIP_TICKS, self.fair - (bid + ask) / 2))
            tilt = math.exp(bias * gap)
            buy_rate = base_limit * tilt
            sell_rate = base_limit / tilt
            cancel_rate = params.cancel_rate * len(self.pool)
            total = buy_rate + sell_rate + cancel_rate + params.market_rate + self.excess
            dt = rng.expovariate(total)
            if self.t + dt >= t_stop:
                self._elapse(t_stop - self.t)
                return
            self._elapse(dt)
            pick = rng.random() * total
            if pick < buy_rate:
                self._limit(True, ask - self._level())
            elif pick < buy_rate + sell_rate:
                self._limit(False, bid + self._level())
            elif pick < buy_rate + sell_rate + cancel_rate:
                self._cancel()
            elif pick < buy_rate + sell_rate + cancel_rate + params.market_rate + self.excess:
                self._market(bid, ask)

    # ---- event handlers ----------------------------------------------------------------

    def _new_id(self) -> int:
        order_id = self._next_id
        self._next_id += 1
        return order_id

    def _level(self) -> int:
        return bisect_left(self.cum_weights, self.rng.random() * self.level_total) + 1

    def _size(self) -> int:
        """Geometric lot count with the configured mean."""
        if not self.log_q:
            return 1
        return 1 + int(math.log(1.0 - self.rng.random()) / self.log_q)

    def _pool_add(self, order_id: int) -> None:
        self.pool_pos[order_id] = len(self.pool)
        self.pool.append(order_id)

    def _pool_remove(self, order_id: int) -> None:
        index = self.pool_pos.pop(order_id)
        last = self.pool.pop()
        if last != order_id:
            self.pool[index] = last
            self.pool_pos[last] = index

    def _limit(self, buy: bool, price: int) -> None:
        if price < 1:
            return
        order_id = self._new_id()
        outcome = self.book.submit_ticks(order_id, buy, price, self._size())
        if outcome.status is OrderStatus.ACCEPTED:
            self._pool_add(order_id)
        self.counts["limit"] += 1

    def _cancel(self) -> None:
        order_id = self.pool[int(self.rng.random() * len(self.pool))]
        self.book.cancel_ticks(order_id)
        self._pool_remove(order_id)
        self.counts["cancel"] += 1

    def _market(self, bid: int, ask: int) -> None:
        gap = max(-_BIAS_CLIP_TICKS, min(_BIAS_CLIP_TICKS, self.fair - (bid + ask) / 2))
        p_buy = 1.0 / (1.0 + math.exp(-self.params.fair_value_bias * gap))
        buy = self.rng.random() < p_buy
        order_id = self._new_id()
        outcome = self.book.submit_ticks(order_id, buy, None, self._size(), TimeInForce.IOC)
        self._settle(order_id, buy, outcome)
        self.excess += self.params.hawkes_excitation
        self.counts["market"] += 1

    def _settle(self, taker_id: int, taker_buy: bool, outcome: RawOutcome) -> None:
        if outcome.fills:
            self.last_ticks = outcome.fills[-1].price
        ts = self.now_ns()
        aggressor = Side.BUY if taker_buy else Side.SELL
        for fill in outcome.fills:
            price = fill.price * self.tick
            quantity = fill.lots * self.lot
            self.trades.append(Trade(ts, price, quantity, aggressor, fill.maker_id, taker_id))
            if fill.maker_id >= AGENT_ID_BASE:
                self._agent_filled(fill.maker_id, fill.price, fill.lots, fill.maker_remaining, ts)
            elif not fill.maker_remaining:
                self._pool_remove(fill.maker_id)

    # ---- book seeding ------------------------------------------------------------------

    def _seed_side(self, buy: bool, top: int) -> None:
        """Place one order per level, deeper levels first-order larger, away from ``top``."""
        step = -1 if buy else 1
        for i in range(self.params.levels):
            price = top + step * i
            if price < 1:
                break
            order_id = self._new_id()
            lots = self._size() + int(self.params.mean_order_size)
            outcome = self.book.submit_ticks(order_id, buy, price, lots)
            if outcome.status is OrderStatus.ACCEPTED:
                self._pool_add(order_id)

    def _reseed(self) -> None:
        bid, ask = self.book.best_bid_ticks(), self.book.best_ask_ticks()
        if bid is None and ask is None:
            top = max(1, int(self.fair))
            self._seed_side(True, top)
            self._seed_side(False, top + 1)
        elif bid is None:
            assert ask is not None
            self._seed_side(True, ask - 1)
        else:
            self._seed_side(False, bid + 1)
        self.counts["reseed"] += 1

    # ---- sessions ----------------------------------------------------------------------

    def _enter(self, phase: Phase) -> None:
        self.book.set_phase(phase)
        if phase in ACCUMULATING_PHASES:
            self.ref_ticks = (
                self.last_ticks
                if self.last_ticks is not None
                else self.instrument.to_ticks(self.params.initial_price)
            )

    def _finish_segment(self, phase: Phase) -> None:
        if phase in (Phase.OPENING_AUCTION, Phase.CLOSING_AUCTION):
            self._uncross()
        self.seg += 1
        assert self.timeline is not None
        if self.seg < len(self.timeline):
            self._enter(self.timeline[self.seg][0])

    def _advance_auction(self, t_stop: float) -> None:
        rate = self.auction.rate
        while True:
            dt = self.rng.expovariate(rate)
            if self.t + dt >= t_stop:
                self._elapse(t_stop - self.t)
                return
            self._elapse(dt)
            self._auction_order()

    def _auction_order(self) -> None:
        rng = self.rng
        gap = max(-_BIAS_CLIP_TICKS, min(_BIAS_CLIP_TICKS, self.fair - self.ref_ticks))
        buy = rng.random() < 1.0 / (1.0 + math.exp(-self.params.fair_value_bias * gap))
        order_id = self._new_id()
        if rng.random() < self.auction.market_share:
            self.book.submit_ticks(order_id, buy, None, self._size(), TimeInForce.DAY)
            self.counts["auction_market"] += 1
            return
        price = max(1, round(self.fair + rng.gauss(0.0, self.auction.dispersion_ticks)))
        if self.floor is not None and self.ceiling is not None:
            price = max(self.floor, min(self.ceiling, price))
        outcome = self.book.submit_ticks(order_id, buy, price, self._size())
        if outcome.status is OrderStatus.ACCEPTED:
            self._pool_add(order_id)
        self.counts["auction_limit"] += 1

    def _uncross(self) -> AuctionResult:
        result = self.book.uncross_ticks(self.ref_ticks, price_rule=self.auction.price_rule)
        self.counts["uncross"] += 1
        if result.price is None:
            return result
        ts = self.now_ns()
        aggressor = Side.SELL if result.imbalance < 0 else Side.BUY
        price = result.price * self.tick
        agent_left: dict[int, int] = {}  # open lots of agent orders, walked down fill by fill
        for fill in result.fills:
            taker, maker = (
                (fill.bid_id, fill.ask_id) if aggressor is Side.BUY else (fill.ask_id, fill.bid_id)
            )
            self.trades.append(Trade(ts, price, fill.quantity * self.lot, aggressor, maker, taker))
            for order_id in (fill.bid_id, fill.ask_id):
                if order_id >= AGENT_ID_BASE:
                    if order_id not in agent_left:
                        quote = next(q for q in self.quotes.values() if q and q.id == order_id)
                        agent_left[order_id] = quote.remaining
                    agent_left[order_id] -= fill.quantity
                    left = agent_left[order_id]
                    self._agent_filled(order_id, result.price, fill.quantity, left, ts)
                elif order_id in self.pool_pos and self.book.order(order_id) is None:
                    self._pool_remove(order_id)
        self.last_ticks = result.price
        return result

    # ---- agent -------------------------------------------------------------------------

    def requote(self) -> None:
        agent = self.agent
        assert agent is not None
        if self.book.phase is not Phase.CONTINUOUS:
            return
        bid, ask = self.book.best_bid_ticks(), self.book.best_ask_ticks()
        if bid is None or ask is None:
            return
        mid = (bid + ask) / 2 * self.tick_f
        inventory = self.inventory * self.lot_f
        quote = agent.quote(self.t, inventory, mid)
        self._place_quote(True, quote.bid, quote.bid_size)
        self._place_quote(False, quote.ask, quote.ask_size)
        if quote.market_buy > 0:
            self._take(True, quote.market_buy)
        if quote.market_sell > 0:
            self._take(False, quote.market_sell)

    def _take(self, buy: bool, size: float) -> None:
        """Send an IOC market order for ``size`` units and book the agent's fills."""
        lots = int(size / self.lot_f + 1e-9)
        if lots < 1:
            return
        self.agent_seq += 1
        order_id = self.agent_seq
        outcome = self.book.submit_ticks(order_id, buy, None, lots, TimeInForce.IOC)
        self._settle(order_id, buy, outcome)
        ts = self.now_ns()
        side = Side.BUY if buy else Side.SELL
        for fill in outcome.fills:
            if buy:
                self.inventory += fill.lots
                self.cash -= fill.price * fill.lots
            else:
                self.inventory -= fill.lots
                self.cash += fill.price * fill.lots
            self.agent_fills.append(
                AgentFill(ts, side, fill.price * self.tick, fill.lots * self.lot)
            )

    def _target(self, buy: bool, price: float | None, size: float) -> tuple[int, int] | None:
        """Passive tick price and lot size for a desired quote, or ``None`` to withdraw."""
        lots = int(size / self.lot_f + 1e-9)
        if price is None or lots < 1:
            return None
        if buy:
            ticks = math.floor(price / self.tick_f)
            ask = self.book.best_ask_ticks()
            if ask is not None:
                ticks = min(ticks, ask - 1)
        else:
            ticks = math.ceil(price / self.tick_f)
            bid = self.book.best_bid_ticks()
            if bid is not None:
                ticks = max(ticks, bid + 1)
        return (ticks, lots) if ticks >= 1 else None

    def _place_quote(self, buy: bool, price: float | None, size: float) -> None:
        current = self.quotes[buy]
        target = self._target(buy, price, size)
        if current is not None:
            if target is not None and current.price == target[0] and current.remaining <= target[1]:
                return  # unchanged: keep queue priority
            self.book.cancel_ticks(current.id)
            self.quotes[buy] = None
            target = self._target(buy, price, size)  # best prices may have moved
        if target is None:
            return
        self.agent_seq += 1
        order_id = self.agent_seq
        outcome = self.book.submit_ticks(
            order_id, buy, target[0], target[1], TimeInForce.GTC, post_only=True
        )
        if outcome.status is OrderStatus.ACCEPTED:
            self.quotes[buy] = _AgentOrder(order_id, buy, target[0], target[1])

    def _agent_filled(self, order_id: int, price: int, lots: int, remaining: int, ts: int) -> None:
        resting = next(q for q in self.quotes.values() if q is not None and q.id == order_id)
        resting.remaining = remaining
        if resting.buy:
            self.inventory += lots
            self.cash -= price * lots
        else:
            self.inventory -= lots
            self.cash += price * lots
        side = Side.BUY if resting.buy else Side.SELL
        self.agent_fills.append(AgentFill(ts, side, price * self.tick, lots * self.lot))
        if not remaining:
            self.quotes[resting.buy] = None

    def agent_state(self, snapshot: BookSnapshot) -> AgentState:
        cash = self.cash * self.tick * self.lot
        inventory = self.inventory * self.lot
        mid = snapshot.mid
        pnl = cash if mid is None else cash + inventory * mid
        bid, ask = self.quotes[True], self.quotes[False]
        fills = tuple(self.agent_fills)
        self.agent_fills.clear()
        return AgentState(
            snapshot.ts_ns,
            inventory,
            cash,
            pnl,
            None if bid is None else bid.price * self.tick,
            None if ask is None else ask.price * self.tick,
            fills,
        )


def _iterate(
    engine: _Engine, n_frames: int, interval_ms: int, depth: int
) -> Iterator[tuple[BookSnapshot, tuple[Trade, ...], AgentState | None]]:
    agent = engine.agent
    interval_s = interval_ms / 1000.0
    refresh = agent.refresh_s if agent is not None else math.inf
    frame, refresh_count = 1, 0
    while frame <= n_frames:
        t_snapshot = frame * interval_s
        t_refresh = refresh_count * refresh if agent is not None else math.inf
        # A refresh due exactly at a snapshot boundary runs after the yield, so a quote
        # decided from that snapshot (e.g. an RL action) governs the following interval.
        if t_refresh < t_snapshot:
            engine.advance(t_refresh)
            engine.requote()
            refresh_count += 1
            continue
        engine.advance(t_snapshot)
        snapshot = engine.book.snapshot(engine.start_ns + frame * interval_ms * 1_000_000, depth)
        trades = tuple(engine.trades)
        engine.trades.clear()
        state = engine.agent_state(snapshot) if agent is not None else None
        yield snapshot, trades, state
        frame += 1


def _prepare(
    instrument: Instrument,
    params: FlowParams,
    duration_s: float | None,
    seed: int,
    interval_ms: int,
    depth: int,
    agent: MarketMaker | None,
    start_ns: int,
    schedule: Schedule | None = None,
    band: tuple[Decimal, Decimal] | None = None,
    auction: AuctionParams | None = None,
) -> tuple[_Engine, int]:
    timeline = None
    if schedule is not None:
        timeline = _timeline(schedule)
        total = timeline[-1][1]
        if duration_s is not None and abs(duration_s - total) > 1e-9:
            raise ValueError(f"duration_s must equal the schedule total ({total}) or be omitted")
        duration_s = total
    elif auction is not None:
        raise ValueError("auction requires a schedule")
    if duration_s is None:
        raise ValueError("duration_s is required without a schedule")
    if not duration_s > 0:
        raise ValueError("duration_s must be positive")
    if interval_ms < 1:
        raise ValueError("snapshot_interval_ms must be at least 1")
    if depth < 1:
        raise ValueError("depth must be at least 1")
    if band is not None and not (len(band) == 2 and 0 < band[0] <= band[1]):
        raise ValueError("band must be (floor, ceiling) with 0 < floor <= ceiling")
    n_frames = round(duration_s * 1000) // interval_ms
    if n_frames < 1:
        raise ValueError("duration_s is shorter than one snapshot interval")
    engine = _Engine(instrument, params, seed, agent, start_ns, timeline, band, auction)
    return engine, n_frames


def iter_market(
    instrument: Instrument,
    params: FlowParams,
    *,
    duration_s: float | None = None,
    seed: int,
    snapshot_interval_ms: int = 100,
    depth: int = 20,
    agent: MarketMaker | None = None,
    start_ns: int = DEFAULT_START_NS,
    schedule: Schedule | None = None,
    band: tuple[Decimal, Decimal] | None = None,
    auction: AuctionParams | None = None,
) -> Iterator[tuple[BookSnapshot, tuple[Trade, ...], AgentState | None]]:
    """Yield ``(snapshot, trades since previous snapshot, agent state)`` every interval.

    Same arguments give exactly the sequence ``simulate_market`` collects.  Arguments are
    validated eagerly, before the first frame is requested.  ``schedule`` (``(Phase, seconds)``
    pairs), ``band`` (``(floor, ceiling)`` prices) and ``auction`` (``AuctionParams``) switch
    on the session model described in the module docstring; with a schedule ``duration_s`` may
    be omitted (it is the schedule total).  Without them the output is the plain continuous
    simulation.
    """
    engine, n_frames = _prepare(
        instrument,
        params,
        duration_s,
        seed,
        snapshot_interval_ms,
        depth,
        agent,
        start_ns,
        schedule,
        band,
        auction,
    )
    return _iterate(engine, n_frames, snapshot_interval_ms, depth)


def simulate_market(
    instrument: Instrument,
    params: FlowParams,
    *,
    duration_s: float | None = None,
    seed: int,
    snapshot_interval_ms: int = 100,
    depth: int = 20,
    agent: MarketMaker | None = None,
    start_ns: int = DEFAULT_START_NS,
    schedule: Schedule | None = None,
    band: tuple[Decimal, Decimal] | None = None,
    auction: AuctionParams | None = None,
) -> MarketSimulation:
    """Run the full simulation through the same generator ``iter_market`` exposes."""
    engine, n_frames = _prepare(
        instrument,
        params,
        duration_s,
        seed,
        snapshot_interval_ms,
        depth,
        agent,
        start_ns,
        schedule,
        band,
        auction,
    )
    snapshots: list[BookSnapshot] = []
    trades: list[Trade] = []
    states: list[AgentState] = []
    for snapshot, frame_trades, state in _iterate(engine, n_frames, snapshot_interval_ms, depth):
        snapshots.append(snapshot)
        trades.extend(frame_trades)
        if state is not None:
            states.append(state)
    report = _report(agent, states) if agent is not None else None
    return MarketSimulation(
        instrument, tuple(snapshots), tuple(trades), dict(engine.counts), report
    )


def _report(agent: MarketMaker, states: list[AgentState]) -> AgentReport:
    return AgentReport(
        agent.name,
        tuple(s.ts_ns for s in states),
        tuple(s.inventory for s in states),
        tuple(s.cash for s in states),
        tuple(s.pnl for s in states),
        tuple(s.bid for s in states),
        tuple(s.ask for s in states),
        tuple(fill for s in states for fill in s.fills),
    )
